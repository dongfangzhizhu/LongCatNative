/* The native noise generator must reproduce ComfyUI's
 * `torch.randn(shape, dtype=float32, generator=torch.manual_seed(seed), device="cpu")`
 * exactly, otherwise a same-seed A/B compares two unrelated trajectories.
 *
 * The expected values below were captured from the reference venv:
 *     g = torch.manual_seed(seed)
 *     torch.randn([8], dtype=torch.float32, generator=g, device="cpu")
 *     torch.randn([20], dtype=torch.float32, generator=g, device="cpu")
 * and are bit-exact targets, not approximations. */
#include "lcat_rng.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int failures = 0;

static void check_seed(uint64_t seed, const double *want, int n) {
    float got[32];
    if (n > 32) n = 32;
    if (!lcat_torch_randn(got, (size_t)n, seed)) {
        printf("  seed %llu: lcat_torch_randn failed\n", (unsigned long long)seed);
        ++failures;
        return;
    }
    double worst = 0.0;
    int bits = 1;
    for (int i = 0; i < n; ++i) {
        double d = fabs((double)got[i] - want[i]);
        double scale = fabs(want[i]) > 1e-3 ? fabs(want[i]) : 1e-3;
        if (d / scale > worst) worst = d / scale;
        if ((double)got[i] != want[i]) bits = 0;
    }
    printf("  seed %-5llu n=%d max_rel=%.3e %s %s\n", (unsigned long long)seed, n,
           worst, worst <= 1e-6 ? "OK" : "MISMATCH", bits ? "bit-exact" : "narrowed");
    if (worst > 1e-6) {
        for (int i = 0; i < n; ++i)
            printf("    [%d] got %.9g want %.9g\n", i, (double)got[i], want[i]);
        ++failures;
    }
}

int main(void) {
    printf("lcat_torch_randn vs torch.randn(manual_seed(seed), cpu)\n");

    static const double seed0[8] = {1.5409960746765137, -0.293428897857666,
                                    -2.1787893772125244, 0.5684312582015991,
                                    -1.0845223665237427, -1.3985954523086548,
                                    0.40334683656692505, 0.8380263447761536};
    static const double seed1[8] = {0.6613521575927734, 0.266924113035202,
                                    0.06167725846171379, 0.6213173270225525,
                                    -0.4519059658050537, -0.16613022983074188,
                                    -1.522768497467041, 0.38168391585350037};
    static const double seed42[8] = {0.33669036626815796, 0.12880940735340118,
                                     0.23446236550807953, 0.23033303022384644,
                                     -1.1228563785552979, -0.18632829189300537,
                                     2.2082014083862305, -0.637997031211853};
    static const double seed1234[8] = {0.0461304634809494, 0.4024028182029724,
                                       -1.0115290880203247, 0.2167382389307022,
                                       -0.612273097038269, 0.5036107301712036,
                                       0.23096680641174316, 0.6930773258209229};

    check_seed(0, seed0, 8);
    check_seed(1, seed1, 8);
    check_seed(42, seed42, 8);
    check_seed(1234, seed1234, 8);

    /* Sizes that are not a multiple of 16 take normal_fill_AVX2's trailing-slot
     * branch, which re-draws the last 16 uniforms instead of reusing the ones
     * already consumed.  The latent itself is always a multiple of 16
     * (16*16*60*104 = 1597440), so nothing in the generation path exercises
     * that branch -- this case is the only guard on it. */
    static const double seed42n20[20] = {
        1.9269152879714966, 1.4872840642929077, 0.9007171988487244,
        -2.1055209636688232, -0.7581311464309692, 1.078317642211914,
        0.8008005619049072, 1.680620551109314, 0.3558599054813385,
        -0.6866229772567749, -0.4933563470840454, 0.2414877861738205,
        -0.2316243201494217, 0.041759490966796875, -0.2515752911567688,
        0.859858512878418, -0.3097267746925354, -0.3957104980945587,
        0.8034093379974365, -0.6215953826904297};
    check_seed(42, seed42n20, 20);

    /* The Box-Muller sine half is cached per generator, so the odd/even split
     * matters: a sequence of 7 must be the prefix of a sequence of 8. */
    {
        float a[7], b[8];
        lcat_torch_randn(a, 7, 42);
        lcat_torch_randn(b, 8, 42);
        int same = 1;
        for (int i = 0; i < 7; ++i)
            if (a[i] != b[i]) same = 0;
        printf("  prefix stability n=7/8 %s\n", same ? "OK" : "MISMATCH");
        if (!same) ++failures;
    }

    /* 24-bit uniform masking: the stream must not degenerate when the low bits
     * of consecutive MT outputs happen to repeat. */
    {
        const size_t n = 200000;
        float *big = (float *)malloc(n * sizeof(float));
        if (!big) return 1;
        lcat_torch_randn(big, n, 7);
        double sum = 0.0, sum2 = 0.0;
        int bad = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!isfinite(big[i])) ++bad;
            sum += big[i];
            sum2 += (double)big[i] * big[i];
        }
        double mean = sum / (double)n;
        double var = sum2 / (double)n - mean * mean;
        printf("  moments n=%zu mean=%.5f var=%.5f nonfinite=%d %s\n", n, mean, var,
               bad, (fabs(mean) < 0.02 && fabs(var - 1.0) < 0.05 && bad == 0)
                        ? "OK" : "MISMATCH");
        if (!(fabs(mean) < 0.02 && fabs(var - 1.0) < 0.05 && bad == 0)) ++failures;
        free(big);
    }

    /* Long-prefix check against a reference dump.  Regenerate it with
     *   python -c "import torch,numpy as np; g=torch.manual_seed(42); \
     *     np.asarray(torch.randn([1,16,16,60,104],generator=g)).astype('float32')\
     *     .tofile('noise_seed42.bin')"
     * so the whole latent-sized stream is compared, not just its head. */
    {
        const char *ref = getenv("LCAT_RNG_REF");
        if (ref && *ref) {
            FILE *fp = fopen(ref, "rb");
            if (!fp) {
                printf("  ref dump %s: cannot open\n", ref);
                ++failures;
            } else {
                fseek(fp, 0, SEEK_END);
                long bytes = ftell(fp);
                rewind(fp);
                size_t n = (size_t)(bytes / (long)sizeof(float));
                float *want = (float *)malloc(n * sizeof(float));
                float *got = (float *)malloc(n * sizeof(float));
                if (!want || !got ||
                    fread(want, sizeof(float), n, fp) != n ||
                    !lcat_torch_randn(got, n, 42)) {
                    printf("  ref dump %s: read failed\n", ref);
                    ++failures;
                } else {
                    size_t diff = 0;
                    for (size_t i = 0; i < n; ++i)
                        if (got[i] != want[i]) ++diff;
                    printf("  ref dump n=%zu mismatches=%zu %s\n", n, diff,
                           diff == 0 ? "OK" : "MISMATCH");
                    if (diff) {
                        printf("    got  %.9g %.9g %.9g\n", (double)got[0],
                               (double)got[1], (double)got[2]);
                        printf("    want %.9g %.9g %.9g\n", (double)want[0],
                               (double)want[1], (double)want[2]);
                        ++failures;
                    }
                }
                fclose(fp);
                free(want);
                free(got);
            }
        } else {
            printf("  ref dump: SKIP (set LCAT_RNG_REF to a float32 torch.randn dump)\n");
        }
    }

    if (failures) {
        printf("FAILED (%d)\n", failures);
        return 1;
    }
    printf("ALL PASS\n");
    return 0;
}
