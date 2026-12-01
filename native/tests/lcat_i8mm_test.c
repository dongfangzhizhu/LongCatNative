/* M11g: validate and time the hand-written int8 mma.sync GEMM.
 *
 * The question this answers is the one §39.4 left open: cuBLAS int8 gets
 * 162 TOPS on the DiT shapes (49% of the 330 dense peak on a 4090) which is
 * no better than the 150 TFLOPS the bf16 path already reaches, so int8 was
 * rejected.  A direct mma.sync.m16n8k32 kernel has to clear ~220 TOPS before
 * wiring it into the forward is worth the numeric change.
 *
 * Integer accumulation is exact (|acc| <= 127*127*k = 66M at k=4096, well
 * inside int32), so the check against cuBLAS is an exact equality rather than
 * a tolerance.
 *
 *   build-cuda/bin/lcat_i8mm_test.exe            # timing only
 *   build-cuda/bin/lcat_i8mm_test.exe verify     # + exact check vs cuBLAS
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include "lcat_cuda.h"

static double now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER f;
    static int init = 0;
    if (!init) { QueryPerformanceFrequency(&f); init = 1; }
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static int8_t rint8(void) {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (int8_t)(int)((g_rng >> 33) % 255) - 127;
}

static int cmp_i32(const int32_t *a, const int32_t *b, size_t n,
                   long *ndiff, long *maxd) {
    long d = 0, m = 0;
    for (size_t i = 0; i < n; ++i) {
        long e = (long)a[i] - (long)b[i];
        if (e) { d++; if (labs(e) > m) m = labs(e); }
    }
    *ndiff = d; *maxd = m;
    return d == 0;
}

static int run_shape(int m, int k, int n, int verify, int reps) {
    const double tflop = 2.0 * (double)m * k * n / 1e12;
    printf("\n=== m=%d k=%d n=%d  (%.2f TFLOP/call) ===\n", m, k, n, tflop);

    int8_t *a = (int8_t *)malloc((size_t)m * k);
    int8_t *b = (int8_t *)malloc((size_t)n * k);
    int8_t *bt = (int8_t *)malloc((size_t)n * k);
    if (!a || !b || !bt) { printf("host OOM\n"); return 0; }
    for (size_t i = 0; i < (size_t)m * k; ++i) a[i] = rint8();
    for (size_t i = 0; i < (size_t)n * k; ++i) b[i] = rint8();

    int8_t *d_a = (int8_t *)lcat_cuda_dev_alloc_bytes((size_t)m * k);
    int8_t *d_b = (int8_t *)lcat_cuda_dev_alloc_bytes((size_t)n * k);
    int8_t *d_bt = (int8_t *)lcat_cuda_dev_alloc_bytes((size_t)n * k);
    int32_t *d_c1 = (int32_t *)lcat_cuda_dev_alloc_bytes((size_t)m * n * 4);
    int32_t *d_c2 = (int32_t *)lcat_cuda_dev_alloc_bytes((size_t)m * n * 4);
    int ok = 0;
    if (!d_a || !d_b || !d_bt || !d_c1 || !d_c2) goto done;
    if (!lcat_cuda_dev_upload_bytes(d_a, a, (size_t)m * k) ||
        !lcat_cuda_dev_upload_bytes(d_b, b, (size_t)n * k)) goto done;
    if (!lcat_cuda_i8_transpose_into(d_b, n, k, d_bt)) goto done;

    /* ---- correctness: cuBLAS (k-major B) vs mma.sync (n-major B) ------- */
    if (verify) {
        const int rows = m < 512 ? m : 512;
        if (!lcat_cuda_dev_gemm_i8(d_a, rows, k, d_bt, n, d_c1) ||
            !lcat_cuda_dev_gemm_i8_mma(d_a, rows, k, d_b, n, d_c2)) {
            printf("FAIL gemm: %s\n", lcat_cuda_last_error()); goto done;
        }
        lcat_cuda_dev_sync();
        int32_t *h1 = (int32_t *)malloc((size_t)rows * n * 4);
        int32_t *h2 = (int32_t *)malloc((size_t)rows * n * 4);
        if (!h1 || !h2) { free(h1); free(h2); goto done; }
        if (!lcat_cuda_dev_download_bytes(h1, d_c1, (size_t)rows * n * 4) ||
            !lcat_cuda_dev_download_bytes(h2, d_c2, (size_t)rows * n * 4)) {
            free(h1); free(h2); goto done;
        }
        long ndiff = 0, maxd = 0;
        int same = cmp_i32(h1, h2, (size_t)rows * n, &ndiff, &maxd);
        printf("exact vs cuBLAS: %ld/%zu differ (max |d| %ld) -> %s\n",
               ndiff, (size_t)rows * n, maxd, same ? "IDENTICAL" : "MISMATCH");
        free(h1); free(h2);
        if (!same) goto done;
    }

    /* ---- throughput ---------------------------------------------------- */
    /* cuBLAS int8 needs a one-off transpose; it is excluded from the timed
     * region because the DiT would keep the transposed copy resident. */
    double t0 = now_ms();
    for (int r = 0; r < reps; ++r)
        if (!lcat_cuda_dev_gemm_i8(d_a, m, k, d_bt, n, d_c1)) goto done;
    lcat_cuda_dev_sync();
    double t_cublas = (now_ms() - t0) / reps;

    t0 = now_ms();
    for (int r = 0; r < reps; ++r)
        if (!lcat_cuda_dev_gemm_i8_mma(d_a, m, k, d_b, n, d_c2)) goto done;
    lcat_cuda_dev_sync();
    double t_mma = (now_ms() - t0) / reps;

    printf("  cuBLAS  int8 : %8.2f ms  %7.1f TOPS\n", t_cublas,
           1000.0 * tflop / t_cublas);
    printf("  mma.sync int8: %8.2f ms  %7.1f TOPS   (%.2fx cuBLAS)\n", t_mma,
           1000.0 * tflop / t_mma, t_cublas / t_mma);
    ok = 1;

done:
    if (!ok) printf("FAIL: %s\n", lcat_cuda_last_error());
    lcat_cuda_dev_free(d_a); lcat_cuda_dev_free(d_b); lcat_cuda_dev_free(d_bt);
    lcat_cuda_dev_free(d_c1); lcat_cuda_dev_free(d_c2);
    free(a); free(b); free(bt);
    return ok;
}

int main(int argc, char **argv) {
    int verify = argc > 1 && !strcmp(argv[1], "verify");
    int reps = 5;
    if (!lcat_cuda_build_enabled()) { printf("SKIP: needs a CUDA build.\n"); return 0; }
    printf("lcatrt M11g int8 mma.sync GEMM\n");

    /* the three shapes the DiT actually calls, at the production token count */
    if (!run_shape(35880, 4096, 4096, verify, reps)) return 1;   /* q / o */
    if (!run_shape(35880, 4096, 11008, verify, reps)) return 1;  /* ffn w1/w3 */
    if (!run_shape(35880, 11008, 4096, verify, reps)) return 1;  /* ffn w2 */
    printf("\nALL PASS\n");
    return 0;
}
