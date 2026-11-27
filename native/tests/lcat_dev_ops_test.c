/* M8e: correctness and speed of the device-resident DiT ops.
 *
 * The host-facing ops upload their input and download their output, which
 * LCAT_GEMM_PROF showed to be 92% of a linear layer's wall time at 37k tokens.
 * This test runs the same products both ways and reports the numeric
 * difference plus the wall-time gap, so the block rewrite has a baseline.
 *
 *   lcat_dev_ops_test.exe                 (31200 x 4096 x 4096)
 *   DEV_M=... DEV_K=... DEV_N=...         (override the shape)
 */
#include "lcat_cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static void fill(float *p, size_t n, int seed) {
    for (size_t i = 0; i < n; ++i)
        p[i] = 0.02f * (float)((int)((i * (size_t)seed) % 199) - 99) / 99.0f;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int64_t m = getenv("DEV_M") ? atoll(getenv("DEV_M")) : 31200;
    int64_t k = getenv("DEV_K") ? atoll(getenv("DEV_K")) : 4096;
    int64_t n = getenv("DEV_N") ? atoll(getenv("DEV_N")) : 4096;
    if (m <= 0 || k <= 0 || n <= 0) { printf("bad shape\n"); return 1; }

    printf("lcatrt M8e device-resident ops test\n");
    printf("  shape: m=%lld k=%lld n=%lld\n", (long long)m, (long long)k,
           (long long)n);
    if (!lcat_cuda_build_enabled()) {
        printf("SKIP: requires a CUDA build.\n");
        return 0;
    }

    float *x = (float *)malloc((size_t)m * k * sizeof(float));
    float *w = (float *)malloc((size_t)k * n * sizeof(float));
    float *bias = (float *)malloc((size_t)n * sizeof(float));
    float *ref = (float *)malloc((size_t)m * n * sizeof(float));
    float *got = (float *)malloc((size_t)m * n * sizeof(float));
    if (!x || !w || !bias || !ref || !got) { printf("FAIL host OOM\n"); return 1; }
    fill(x, (size_t)m * k, 7);
    fill(w, (size_t)k * n, 13);
    fill(bias, (size_t)n, 3);

    /* ---- host path: one round trip per op ------------------------------- */
    {
        lcat_f32_tensor ta = {0}, tb = {0}, to = {0};
        ta.ndim = 2; ta.shape[0] = m; ta.shape[1] = k; ta.data = x;
        tb.ndim = 2; tb.shape[0] = k; tb.shape[1] = n; tb.data = w;
        double t0 = now_ms();
        if (!lcat_cuda_matmul_f32(&ta, &tb, &to)) {
            printf("FAIL host matmul: %s\n", lcat_cuda_last_error());
            return 1;
        }
        double dt = now_ms() - t0;
        /* The device path adds the bias inside the product, so the reference
         * has to as well or the comparison is meaningless. */
        memcpy(ref, to.data, (size_t)m * n * sizeof(float));
        for (int64_t r = 0; r < m; ++r)
            for (int64_t c = 0; c < n; ++c)
                ref[(size_t)r * n + c] += bias[c];
        lcat_f32_free(&to);
        printf("  host round-trip matmul      %8.1f ms\n", dt);
    }

    /* ---- device path: upload once, product, download once --------------- */
    float *d_x = lcat_cuda_dev_alloc((size_t)m * k);
    float *d_w = lcat_cuda_dev_alloc((size_t)k * n);
    float *d_b = lcat_cuda_dev_alloc((size_t)n);
    float *d_o = lcat_cuda_dev_alloc((size_t)m * n);
    if (!d_x || !d_w || !d_b || !d_o) { printf("FAIL device alloc\n"); return 1; }

    double t_up = now_ms();
    int up_ok = lcat_cuda_dev_upload(d_x, x, (size_t)m * k) &&
                lcat_cuda_dev_upload(d_w, w, (size_t)k * n) &&
                lcat_cuda_dev_upload(d_b, bias, (size_t)n);
    t_up = now_ms() - t_up;
    if (!up_ok) { printf("FAIL device upload\n"); return 1; }

    double t_gemm = now_ms();
    if (!lcat_cuda_dev_linear(d_x, m, k, d_w, n, d_b, d_o)) {
        printf("FAIL device linear: %s\n", lcat_cuda_last_error());
        return 1;
    }
    double t_gemm_only = now_ms() - t_gemm;

    double t_dn = now_ms();
    int dn_ok = lcat_cuda_dev_download(got, d_o, (size_t)m * n) &&
                lcat_cuda_dev_sync();
    t_dn = now_ms() - t_dn;
    if (!dn_ok) { printf("FAIL device download\n"); return 1; }

    printf("  device path: upload %.1f ms, gemm %.1f ms, download %.1f ms "
           "(total %.1f)\n", t_up, t_gemm_only, t_dn, t_up + t_gemm_only + t_dn);

    /* ---- numeric comparison -------------------------------------------- */
    double max_abs = 0.0, sref = 0.0, sgot = 0.0, sdot = 0.0;
    size_t total = (size_t)m * n;
    for (size_t i = 0; i < total; ++i) {
        double d = fabs((double)ref[i] - (double)got[i]);
        if (d > max_abs) max_abs = d;
        sref += (double)ref[i] * ref[i];
        sgot += (double)got[i] * got[i];
        sdot += (double)ref[i] * got[i];
    }
    double cos = (sref > 0 && sgot > 0) ? sdot / sqrt(sref * sgot) : 0.0;
    printf("  device vs host: max abs %.3e  cosine %.9f  rms %.6f / %.6f\n",
           max_abs, cos, sqrt(sref / (double)total), sqrt(sgot / (double)total));

    /* ---- repeated product on resident data ------------------------------ */
    {
        const int reps = 8;
        double t0 = now_ms();
        for (int i = 0; i < reps; ++i)
            if (!lcat_cuda_dev_linear(d_x, m, k, d_w, n, d_b, d_o)) {
                printf("FAIL device linear (repeat)\n"); return 1;
            }
        lcat_cuda_dev_sync();
        double dt = now_ms() - t0;
        printf("  %d resident products: %.1f ms total, %.1f ms each\n",
               reps, dt, dt / reps);
    }

    lcat_cuda_dev_free(d_x); lcat_cuda_dev_free(d_w);
    lcat_cuda_dev_free(d_b); lcat_cuda_dev_free(d_o);
    free(x); free(w); free(bias); free(ref); free(got);

    int pass = max_abs < 1e-3 && cos > 0.99999;
    printf("\n%s\n", pass ? "ALL PASS" : "FAILED");
    return pass ? 0 : 1;
}
