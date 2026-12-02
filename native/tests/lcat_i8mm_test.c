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

    /* M11h: the GEMM is only part of a linear layer.  The DiT profile showed
     * qkv at 42 ms/layer against 13 ms of GEMM, so the rotate+quantise and the
     * int32->f32 rescale have to be measured on their own before anything is
     * blamed on the kernel. */
    {
        /* host staging: d_x / d_ws are device pointers, so they can only be
         * filled through an upload (writing them from here segfaults). */
        float *h_x = (float *)malloc((size_t)m * k * 4);
        float *h_ws = (float *)malloc((size_t)n * 4);
        float *d_x = lcat_cuda_dev_alloc((size_t)m * k);
        int8_t *d_q = (int8_t *)lcat_cuda_dev_alloc_bytes((size_t)m * k);
        float *d_xs = lcat_cuda_dev_alloc((size_t)m);
        float *d_ws = lcat_cuda_dev_alloc((size_t)n);
        float *d_out = lcat_cuda_dev_alloc((size_t)m * n);
        if (h_x && h_ws && d_x && d_q && d_xs && d_ws && d_out) {
            for (size_t i = 0; i < (size_t)m * k; ++i) h_x[i] = 0.01f;
            for (size_t i = 0; i < (size_t)n; ++i) h_ws[i] = 0.001f;
            if (!lcat_cuda_dev_upload(d_x, h_x, (size_t)m * k) ||
                !lcat_cuda_dev_upload(d_ws, h_ws, (size_t)n)) {
                printf("upload failed: %s\n", lcat_cuda_last_error());
            } else {
                double t_rq, t_sc, t_all;
                t0 = now_ms();
                for (int r = 0; r < reps; ++r)
                    if (!lcat_cuda_dev_rotquant(d_x, m, k, d_q, d_xs)) goto skip;
                lcat_cuda_dev_sync();
                t_rq = (now_ms() - t0) / reps;

                t0 = now_ms();
                for (int r = 0; r < reps; ++r)
                    if (!lcat_cuda_dev_scale_i32(d_c2, d_xs, d_ws, NULL, m, n,
                                                 d_out)) goto skip;
                lcat_cuda_dev_sync();
                t_sc = (now_ms() - t0) / reps;

                /* end-to-end, which is what the forward actually calls */
                t0 = now_ms();
                for (int r = 0; r < reps; ++r)
                    if (!lcat_cuda_dev_linear_i8_mma(d_x, m, k, d_b, d_ws, n,
                                                     NULL, d_q, d_xs, d_c2, d_out))
                        goto skip;
                lcat_cuda_dev_sync();
                t_all = (now_ms() - t0) / reps;

                /* rotquant touches m*k floats (read 4B) + m*k int8 (write 1B) */
                printf("  rotquant     : %8.2f ms  (%.1f GB/s effective)\n", t_rq,
                       t_rq > 0 ? (double)((size_t)m * k * 5) / (t_rq * 1e6) : 0.0);
                /* scale reads m*n int32 + writes m*n f32 */
                printf("  scale_i32    : %8.2f ms  (%.1f GB/s effective)\n", t_sc,
                       t_sc > 0 ? (double)((size_t)m * n * 8) / (t_sc * 1e6) : 0.0);
                printf("  rq+gemm+scale: %8.2f ms   (sum of parts %.2f)\n", t_all,
                       t_rq + t_mma + t_sc);
                printf("  overhead     : %8.2f ms   (%.0f%% of the layer)\n",
                       t_all - (t_rq + t_mma + t_sc),
                       100.0 * (t_all - (t_rq + t_mma + t_sc)) / t_all);
            }
        }
    skip:
        free(h_x); free(h_ws);
        lcat_cuda_dev_free(d_x); lcat_cuda_dev_free(d_q);
        lcat_cuda_dev_free(d_xs); lcat_cuda_dev_free(d_ws);
        lcat_cuda_dev_free(d_out);
    }
    ok = 1;

done:
    if (!ok) printf("FAIL: %s\n", lcat_cuda_last_error());
    lcat_cuda_dev_free(d_a); lcat_cuda_dev_free(d_b); lcat_cuda_dev_free(d_bt);
    lcat_cuda_dev_free(d_c1); lcat_cuda_dev_free(d_c2);
    free(a); free(b); free(bt);
    return ok;
}

/* P1-2: fused epilogue must be bit-identical to gemm_i8_mma + scale_i32.
 * Run with `lcat_i8mm_test fusedcheck` -- no timing, one small shape, so it
 * is safe to use while the GPU is shared. */
static int check_fused(void) {
    const int m = 256, k = 4096, n = 4096;
    const size_t nx = (size_t)m * k, nn = (size_t)m * n;
    float *hx = (float *)malloc(nx * sizeof(float));
    int8_t *hw = (int8_t *)malloc((size_t)n * k);
    float *hws = (float *)malloc((size_t)n * sizeof(float));
    float *hb = (float *)malloc((size_t)n * sizeof(float));
    float *h1 = (float *)malloc(nn * sizeof(float));
    float *h2 = (float *)malloc(nn * sizeof(float));
    int ok = 0;
    if (!hx || !hw || !hws || !hb || !h1 || !h2) goto done;
    for (size_t i = 0; i < (size_t)n * k; ++i) hw[i] = rint8();
    for (size_t i = 0; i < nx; ++i) hx[i] = 0.01f * (float)((int)(i % 17) - 8);
    for (size_t i = 0; i < (size_t)n; ++i) {
        hws[i] = 0.001f * (float)((int)(i % 13) + 1);
        hb[i] = 0.002f * (float)((int)(i % 7) - 3);
    }
    float *dx = lcat_cuda_dev_alloc(nx);
    int8_t *dw = (int8_t *)lcat_cuda_dev_alloc_bytes((size_t)n * k);
    float *dws = lcat_cuda_dev_alloc(n), *db = lcat_cuda_dev_alloc(n);
    float *o1 = lcat_cuda_dev_alloc(nn), *o2 = lcat_cuda_dev_alloc(nn);
    float *xs1 = lcat_cuda_dev_alloc(m), *xs2 = lcat_cuda_dev_alloc(m);
    int8_t *q1 = lcat_cuda_dev_alloc_bytes(nx), *q2 = lcat_cuda_dev_alloc_bytes(nx);
    int32_t *acc = lcat_cuda_dev_alloc_bytes(nn * sizeof(int32_t));
    if (!dx || !dw || !dws || !db || !o1 || !o2 || !xs1 || !xs2 ||
        !q1 || !q2 || !acc) {
        printf("fused check: device alloc failed (%s)\n", lcat_cuda_last_error());
        goto dev_done;
    }
    if (!lcat_cuda_dev_upload(dx, hx, nx) ||
        !lcat_cuda_dev_upload_bytes(dw, hw, (size_t)n * k) ||
        !lcat_cuda_dev_upload(dws, hws, n) ||
        !lcat_cuda_dev_upload(db, hb, n)) {
        printf("fused check: upload failed (%s)\n", lcat_cuda_last_error());
        goto dev_done;
    }
    if (!lcat_cuda_dev_linear_i8_mma(dx, m, k, dw, dws, n, db,
                                     q1, xs1, acc, o1)) {
        printf("FAIL unfused linear: %s\n", lcat_cuda_last_error()); goto dev_done;
    }
    if (!lcat_cuda_dev_linear_i8_mma_fused(dx, m, k, dw, dws, n, db,
                                           q2, xs2, o2)) {
        printf("FAIL fused linear: %s\n", lcat_cuda_last_error()); goto dev_done;
    }
    lcat_cuda_dev_sync();
    if (!lcat_cuda_dev_download(h1, o1, nn) ||
        !lcat_cuda_dev_download(h2, o2, nn)) {
        printf("fused check: download failed (%s)\n", lcat_cuda_last_error());
        goto dev_done;
    }
    {
        size_t ndiff = 0;
        double maxd = 0.0;
        for (size_t i = 0; i < nn; ++i) {
            double d = fabs((double)h1[i] - (double)h2[i]);
            if (d > 0.0) ndiff++;
            if (d > maxd) maxd = d;
        }
        printf("fused vs unfused: %zu/%zu differ, max |d|=%.9g -> %s\n",
               ndiff, nn, maxd, ndiff == 0 ? "IDENTICAL" : "MISMATCH");
        ok = (ndiff == 0);
    }
dev_done:
    lcat_cuda_dev_free(dx); lcat_cuda_dev_free((float *)dw);
    lcat_cuda_dev_free(dws); lcat_cuda_dev_free(db);
    lcat_cuda_dev_free(o1); lcat_cuda_dev_free(o2);
    lcat_cuda_dev_free(xs1); lcat_cuda_dev_free(xs2);
    lcat_cuda_dev_free((float *)q1); lcat_cuda_dev_free((float *)q2);
    lcat_cuda_dev_free((float *)acc);
done:
    free(hx); free(hw); free(hws); free(hb); free(h1); free(h2);
    return ok;
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "fusedcheck")) {
        if (!lcat_cuda_build_enabled()) { printf("SKIP: needs a CUDA build.\n"); return 0; }
        printf("lcatrt P1-2 fused epilogue check\n");
        return check_fused() ? 0 : 1;
    }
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
