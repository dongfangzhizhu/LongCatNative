#include "lcat_rng.h"

#include <math.h>
#include <string.h>

/* std::mt19937 reimplemented the way PyTorch does it
 * (torch/include/ATen/core/MT19937RNGEngine.h): 624-word state, Knuth's
 * init_genrand seeding, and `left_` starting at 1 so the first draw twists the
 * freshly seeded state before reading it. */
typedef struct {
    uint32_t mt[624];
    int idx;
    int has_spare;
    double spare;
} lcat_torch_rng;

#define LCAT_MT_N 624
#define LCAT_MT_M 397
#define LCAT_MT_MATRIX_A 0x9908b0dfu
#define LCAT_MT_UPPER 0x80000000u
#define LCAT_MT_LOWER 0x7fffffffu

static void mt_seed(lcat_torch_rng *r, uint32_t seed) {
    r->mt[0] = seed;
    for (int i = 1; i < LCAT_MT_N; ++i) {
        uint32_t prev = r->mt[i - 1];
        r->mt[i] = 1812433253u * (prev ^ (prev >> 30)) + (uint32_t)i;
    }
    r->idx = LCAT_MT_N;
    r->has_spare = 0;
    r->spare = 0.0;
}

static uint32_t mt_next(lcat_torch_rng *r) {
    if (r->idx >= LCAT_MT_N) {
        for (int i = 0; i < LCAT_MT_N; ++i) {
            uint32_t y = (r->mt[i] & LCAT_MT_UPPER) |
                         (r->mt[(i + 1) % LCAT_MT_N] & LCAT_MT_LOWER);
            uint32_t next = r->mt[(i + LCAT_MT_M) % LCAT_MT_N] ^ (y >> 1);
            if (y & 1u) next ^= LCAT_MT_MATRIX_A;
            r->mt[i] = next;
        }
        r->idx = 0;
    }
    uint32_t y = r->mt[r->idx++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

/* CPUGeneratorImpl::random64(): two 32-bit draws, first one in the high half. */
static uint64_t mt_random64(lcat_torch_rng *r) {
    uint32_t hi = mt_next(r);
    uint32_t lo = mt_next(r);
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

/* torch.randn on CPU draws through normal_distribution<double> even for a
 * float32 tensor: transformation::uniform_real<double> keeps 53 bits of the
 * 64-bit draw, Box-Muller runs in double, and only the result is narrowed to
 * float.  Verified bit-exact against torch 2.9.1 (see lcat_rng_test.c). */
static double mt_uniform53(lcat_torch_rng *r) {
    const uint64_t mask = (1ULL << 53) - 1ULL;
    return (double)(mt_random64(r) & mask) / (double)(1ULL << 53);
}

static float mt_normal(lcat_torch_rng *r) {
    if (r->has_spare) {
        r->has_spare = 0;
        return (float)r->spare;
    }
    double u1 = mt_uniform53(r);
    double u2 = mt_uniform53(r);
    double radius = sqrt(-2.0 * log1p(-u2));
    double theta = 2.0 * 3.14159265358979323846 * u1;
    r->spare = radius * sin(theta);
    r->has_spare = 1;
    return (float)(radius * cos(theta));
}

static float mt_uniform24(lcat_torch_rng *r) {
    return (float)(mt_next(r) & 0x00ffffffu) * (1.0f / 16777216.0f);
}

/* torch's CPU `normal_kernel` branches on size (DistributionTemplates.h:231):
 * a contiguous float32 tensor of 16+ elements goes through normal_fill_AVX2,
 * which first draws `size` uniforms and then rewrites them 16 at a time as
 *     u1 = 1 - d[i..i+7],  u2 = d[i+8..i+15]
 *     radius = sqrt(-2 * log256_ps(u1)),  theta = 2*pi * u2
 *     d[i..i+7] = radius*cos(theta),  d[i+8..i+15] = radius*sin(theta)
 * with torch's own Cephes log/sincos approximations.  Smaller tensors use the
 * scalar normal_distribution<double> path instead, which mt_normal() above
 * reproduces.  Both are needed: ComfyUI asks for the whole latent at once. */
#if defined(__AVX2__)
#include <immintrin.h>
#include "lcat_avxmath.h"

static void normal_fill_16_avx2(float *data, __m256 two_pi) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 u1 = _mm256_sub_ps(one, _mm256_loadu_ps(data));
    const __m256 u2 = _mm256_loadu_ps(data + 8);
    const __m256 radius =
        _mm256_sqrt_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0f), lcat_log256_ps(u1)));
    const __m256 theta = _mm256_mul_ps(two_pi, u2);
    __m256 sintheta, costheta;
    lcat_sincos256_ps(theta, &sintheta, &costheta);
    /* torch ends with _mm256_fmadd_ps(n, std, mean); std=1 and mean=0 make
     * that an identity, so the store is exact. */
    _mm256_storeu_ps(data, _mm256_mul_ps(radius, costheta));
    _mm256_storeu_ps(data + 8, _mm256_mul_ps(radius, sintheta));
}

static void normal_fill_avx2(float *dst, size_t n, lcat_torch_rng *rng) {
    for (size_t i = 0; i < n; ++i) dst[i] = mt_uniform24(rng);

    const __m256 two_pi = _mm256_set1_ps((float)(2.0 * 3.14159265358979323846));
    size_t i = 0;
    for (; i + 16 <= n; i += 16) normal_fill_16_avx2(dst + i, two_pi);

    if (i < n) {
        /* torch recomputes the trailing 16 slots from freshly drawn uniforms
         * (the buffer is not 16-aligned), so those elements use the last
         * draws rather than the ones written above. */
        for (size_t j = 0; j < 16; ++j) dst[n - 16 + j] = mt_uniform24(rng);
        normal_fill_16_avx2(dst + n - 16, two_pi);
    }
}
#endif

int lcat_torch_randn(float *dst, size_t n, uint64_t seed) {
    if (!dst || n == 0) return 0;
    lcat_torch_rng rng;
    memset(&rng, 0, sizeof(rng));
    /* at::mt19937_engine takes a 64-bit seed but stores 32 bits of it. */
    mt_seed(&rng, (uint32_t)(seed & 0xffffffffu));
#if defined(__AVX2__)
    if (n >= 16) {
        normal_fill_avx2(dst, n, &rng);
        return 1;
    }
#endif
    for (size_t i = 0; i < n; ++i) dst[i] = mt_normal(&rng);
    return 1;
}
