/* M11a: validate and time the ConvRot int8 W8A8 linear.
 *
 * Three questions, in order:
 *   1. does the fused rotate+quantise kernel agree with the host butterfly
 *      (lcat_convrot_hadamard_256) the rest of the engine uses?
 *   2. how far does the int8 result drift from the bf16 result it replaces?
 *      ComfyUI's own reference is int8, so bf16 is the "accurate" side here
 *      and this number is the price of aligning with Python.
 *   3. is int8 tensor-core GEMM actually faster than bf16 at DiT shapes?
 *      The B0 probe said no for plain cublasGemmEx with the default
 *      heuristic; ComfyUI reaches it through CUTLASS, so the achievable
 *      ceiling has to be measured before any kernel work starts.
 *
 *   build-cuda/bin/lcat_w8a8_test.exe verify   # correctness + timing
 *   build-cuda/bin/lcat_w8a8_test.exe          # timing only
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
#include "lcat_tensor.h"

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

static int env_int(const char *k, int d) {
    const char *v = getenv(k);
    return v && *v ? atoi(v) : d;
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static float frand(void) {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((double)((g_rng >> 11) & ((1ull << 53) - 1)) /
                   (double)(1ull << 53)) * 2.0f - 1.0f;
}

/* Rotate one row's 256-groups with the engine's butterfly, normalised by
 * 1/16 so it matches H_norm = H / sqrt(256) exactly like the GPU kernel. */
static void host_rotate_row(float *row, int k) {
    for (int g = 0; g < k; g += 256) {
        float *blk = row + g;
        lcat_convrot_hadamard_256(blk);
        for (int i = 0; i < 256; ++i) blk[i] *= 0.0625f;
    }
}

/* Reference quantiser, transcribed from comfy_kitchen
 * backends/eager/quantization.py:quantize_int8_rowwise. */
static void host_quant_row(const float *row, int k, int8_t *q, float *scale) {
    float mx = 0.0f;
    for (int i = 0; i < k; ++i) {
        float a = fabsf(row[i]);
        if (a > mx) mx = a;
    }
    float s = mx / 127.0f;
    if (s < 1e-30f) s = 1e-30f;
    *scale = s;
    for (int i = 0; i < k; ++i) {
        float v = rintf(row[i] / s);
        if (v > 127.0f) v = 127.0f;
        if (v < -128.0f) v = -128.0f;
        q[i] = (int8_t)(int)v;
    }
}

static double cos_sim(const float *a, const float *b, size_t n) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; ++i) {
        ab += (double)a[i] * b[i];
        aa += (double)a[i] * a[i];
        bb += (double)b[i] * b[i];
    }
    if (aa <= 0 || bb <= 0) return 0.0;
    return ab / sqrt(aa * bb);
}

static void diff_of(const float *a, const float *b, size_t n,
                    double *mean, double *mx, double *peak) {
    double acc = 0, m = 0, p = 0;
    for (size_t i = 0; i < n; ++i) {
        double e = fabs((double)a[i] - b[i]);
        acc += e;
        if (e > m) m = e;
        double aa = fabs((double)a[i]);
        if (aa > p) p = aa;
    }
    *mean = n ? acc / (double)n : 0.0;
    *mx = m;
    *peak = p;
}

static int run_shape(int m, int k, int n, int verify, int reps) {
    printf("\n=== m=%d k=%d n=%d  (%.2f TFLOP/call) ===\n", m, k, n,
           2.0 * m * k * n / 1e12);

    float *x = (float *)malloc((size_t)m * k * sizeof(float));
    float *w = (float *)malloc((size_t)n * k * sizeof(float));
    int8_t *wq = (int8_t *)malloc((size_t)n * k);
    float *ws = (float *)malloc((size_t)n * sizeof(float));
    if (!x || !w || !wq || !ws) { printf("host OOM\n"); return 0; }
    for (size_t i = 0; i < (size_t)m * k; ++i) x[i] = frand();
    for (size_t i = 0; i < (size_t)n * k; ++i) w[i] = frand() * 0.05f;

    /* offline weight rotation + per-row quantisation, i.e. what a ConvRot
     * checkpoint already stores */
    for (int r = 0; r < n; ++r) {
        host_rotate_row(w + (size_t)r * k, k);
        host_quant_row(w + (size_t)r * k, k, wq + (size_t)r * k, ws + r);
    }

    int8_t *d_wq = NULL, *d_wt = NULL, *d_xq = NULL;
    float *d_ws = NULL, *d_x = NULL, *d_xs = NULL, *d_out = NULL, *d_bf = NULL;
    int32_t *d_acc = NULL;
    int ok = 0;

    d_wq = (int8_t *)lcat_cuda_dev_alloc_bytes((size_t)n * k);
    d_wt = (int8_t *)lcat_cuda_dev_alloc_bytes((size_t)n * k);
    d_xq = (int8_t *)lcat_cuda_dev_alloc_bytes((size_t)m * k);
    if (!d_wq || !d_wt || !d_xq) goto done;
    if (!lcat_cuda_dev_upload_bytes(d_wq, wq, (size_t)n * k)) goto done;
    d_ws = lcat_cuda_dev_alloc((size_t)n);
    d_x = lcat_cuda_dev_alloc((size_t)m * k);
    d_xs = lcat_cuda_dev_alloc((size_t)m);
    d_out = lcat_cuda_dev_alloc((size_t)m * n);
    d_bf = lcat_cuda_dev_alloc((size_t)m * n);
    if (!d_ws || !d_x || !d_xs || !d_out || !d_bf) goto done;
    if (!lcat_cuda_dev_upload(d_ws, ws, (size_t)n)) goto done;
    if (!lcat_cuda_dev_upload(d_x, x, (size_t)m * k)) goto done;
    if (!lcat_cuda_i8_transpose_into(d_wq, n, k, d_wt)) goto done;
    d_acc = (int32_t *)lcat_cuda_dev_alloc_bytes((size_t)m * n * 4);
    if (!d_acc) goto done;

    if (verify) {
        /* (1) rotation + quantisation against the host reference.  Both sides
         * run the same butterfly, so the int8 codes should match except where
         * a value sits on a rounding boundary. */
        if (!lcat_cuda_dev_rotquant(d_x, m, k, d_xq, d_xs)) goto done;
        const int rows = m < 64 ? m : 64;
        int8_t *hq = (int8_t *)malloc((size_t)rows * k);
        int8_t *gq = (int8_t *)malloc((size_t)rows * k);
        float *hs = (float *)malloc((size_t)rows * sizeof(float));
        float *gs = (float *)malloc((size_t)rows * sizeof(float));
        float *hx = (float *)malloc((size_t)k * sizeof(float));
        if (!hq || !gq || !hs || !gs || !hx) {
            free(hq); free(gq); free(hs); free(gs); free(hx); goto done;
        }
        for (int r = 0; r < rows; ++r) {
            memcpy(hx, x + (size_t)r * k, (size_t)k * sizeof(float));
            host_rotate_row(hx, k);
            host_quant_row(hx, k, hq + (size_t)r * k, &hs[r]);
        }
        if (!lcat_cuda_dev_download_bytes(gq, d_xq, (size_t)rows * k) ||
            !lcat_cuda_dev_download(gs, d_xs, (size_t)rows)) {
            free(hq); free(gq); free(hs); free(gs); free(hx); goto done;
        }
        {
            long diff = 0, maxd = 0;
            double srel = 0;
            int worst = 0;
            for (int r = 0; r < rows; ++r) {
                double d = fabs((double)gs[r] - hs[r]) /
                           (fabs((double)hs[r]) + 1e-30);
                if (d > srel) { srel = d; worst = r; }
                for (int i = 0; i < k; ++i) {
                    int e = (int)gq[(size_t)r * k + i] - (int)hq[(size_t)r * k + i];
                    if (e) { diff++; if (abs(e) > maxd) maxd = abs(e); }
                }
            }
            printf("rotquant: %ld/%ld codes differ (max delta %ld), "
                   "scale max rel err %.2e (row %d: dev %.8e host %.8e)\n",
                   diff, (long)rows * k, maxd, srel, worst,
                   (double)gs[worst], (double)hs[worst]);
        }
        free(hq); free(gq); free(hs); free(gs); free(hx);

        /* (2) int8 against a full-precision f32 GEMM on the same weight.
         * The bf16 path dequantises and un-rotates the payload first, so the
         * f32 product against that dequantised weight is the mathematically
         * intended answer; the gap to it is what int8 costs. */
        if (m <= 8192) {
            /* dequantise + un-rotate (H is its own inverse), transposed into
             * the [k,n] layout the device linear consumes */
            float *wt = (float *)malloc((size_t)n * k * sizeof(float));
            float *ref = (float *)malloc((size_t)m * n * sizeof(float));
            float *got = (float *)malloc((size_t)m * n * sizeof(float));
            if (!wt || !ref || !got) {
                free(wt); free(ref); free(got); goto done;
            }
            for (int r = 0; r < n; ++r) {
                float *row = (float *)malloc((size_t)k * sizeof(float));
                if (!row) { free(wt); free(ref); free(got); goto done; }
                for (int i = 0; i < k; ++i)
                    row[i] = (float)wq[(size_t)r * k + i] * ws[r];
                host_rotate_row(row, k);
                for (int i = 0; i < k; ++i) wt[(size_t)i * n + r] = row[i];
                free(row);
            }
            float *d_wt32 = lcat_cuda_dev_alloc((size_t)n * k);
            int okr = d_wt32 && lcat_cuda_dev_upload(d_wt32, wt, (size_t)n * k) &&
                      lcat_cuda_dev_linear(d_x, m, k, d_wt32, n, NULL, d_bf) &&
                      lcat_cuda_dev_linear_w8a8(d_x, m, k, d_wt, d_ws, n, NULL,
                                                d_xq, d_xs, d_acc, d_out) &&
                      lcat_cuda_dev_download(ref, d_bf, (size_t)m * n) &&
                      lcat_cuda_dev_download(got, d_out, (size_t)m * n);
            lcat_cuda_dev_free(d_wt32);
            if (okr) {
                double mean, mx, peak;
                diff_of(ref, got, (size_t)m * n, &mean, &mx, &peak);
                printf("w8a8 vs f32: cos %.9f  mean|e| %.3e  max|e| %.3e  "
                       "peak %.3e\n", cos_sim(ref, got, (size_t)m * n), mean, mx,
                       peak);
            } else {
                printf("numeric check failed: %s\n", lcat_cuda_last_error());
            }
            free(wt); free(ref); free(got);
        }
    }

    /* (3) timing */
    {
        double t_rot = 0, t_gemm = 0, t_sc = 0, t_all = 0, t_bf = 0, t_tr = 0;
        const double fl = 2.0 * m * k * n;
        int r;
        for (r = 0; r < reps; ++r) {
            double a = now_ms();
            if (!lcat_cuda_dev_linear_w8a8(d_x, m, k, d_wt, d_ws, n, NULL, d_xq,
                                           d_xs, d_acc, d_out)) {
                printf("w8a8 failed: %s\n", lcat_cuda_last_error());
                goto done;
            }
            lcat_cuda_dev_sync();
            t_all += now_ms() - a;
        }
        for (r = 0; r < reps; ++r) {
            double a = now_ms();
            if (!lcat_cuda_dev_rotquant(d_x, m, k, d_xq, d_xs)) goto done;
            lcat_cuda_dev_sync();
            t_rot += now_ms() - a;
        }
        for (r = 0; r < reps; ++r) {
            double a = now_ms();
            if (!lcat_cuda_dev_gemm_i8(d_xq, m, k, d_wt, n, d_acc)) goto done;
            lcat_cuda_dev_sync();
            t_gemm += now_ms() - a;
        }
        for (r = 0; r < reps; ++r) {
            double a = now_ms();
            if (!lcat_cuda_dev_scale_i32(d_acc, d_xs, d_ws, NULL, m, n, d_out))
                goto done;
            lcat_cuda_dev_sync();
            t_sc += now_ms() - a;
        }
        void *d_wbf = lcat_cuda_dev_weight_bf16(w, k, n);
        void *scratch = lcat_cuda_dev_alloc_bytes((size_t)m * k * 2);
        if (!d_wbf || !scratch) goto done;
        for (r = 0; r < reps; ++r) {
            double a = now_ms();
            if (!lcat_cuda_dev_linear_wbf16(d_x, m, k, d_wbf, n, NULL, d_bf,
                                            scratch)) goto done;
            lcat_cuda_dev_sync();
            t_bf += now_ms() - a;
        }
        for (r = 0; r < reps; ++r) {
            double a = now_ms();
            if (!lcat_cuda_i8_transpose_into(d_wq, n, k, d_wt)) goto done;
            lcat_cuda_dev_sync();
            t_tr += now_ms() - a;
        }
        lcat_cuda_dev_free((float *)d_wbf);
        lcat_cuda_dev_free((float *)scratch);
        printf("  rotquant   %7.2f ms\n", t_rot / reps);
        printf("  int8 gemm  %7.2f ms  (%6.1f TOPS)\n", t_gemm / reps,
               fl / (t_gemm / reps) / 1e9);
        printf("  i32 scale  %7.2f ms\n", t_sc / reps);
        printf("  w8a8 total %7.2f ms  (%6.1f TOPS)\n", t_all / reps,
               fl / (t_all / reps) / 1e9);
        printf("  bf16 gemm  %7.2f ms  (%6.1f TFLOPS)\n", t_bf / reps,
               fl / (t_bf / reps) / 1e9);
        printf("  i8 trans   %7.2f ms  (one-off per weight)\n", t_tr / reps);
        printf("  => %.3fx of the bf16 path\n", t_bf / t_all);
    }
    ok = 1;
done:
    if (!ok) printf("FAILED: %s\n", lcat_cuda_last_error());
    free(x); free(w); free(wq); free(ws);
    return ok;
}

int main(int argc, char **argv) {
    int verify = argc > 1 && !strcmp(argv[1], "verify");
    int reps = env_int("LCAT_W8A8_REPS", 5);
    printf("lcat_w8a8_test: ConvRot int8 W8A8 "
           "(parity with comfy_kitchen.int8_linear)\n");
    printf("mode=%s reps=%d\n", verify ? "verify" : "timing", reps);

    /* DiT production geometry: DIT_DIM=4096, DIT_FFN=11008, 35880 tokens. */
    const int M = env_int("LCAT_W8A8_M", verify ? 4096 : 35880);
    int ok = 1;
    ok &= run_shape(M, 4096, 4096, verify, reps);      /* self q/k/v/o  */
    ok &= run_shape(M, 4096, 11008, verify, reps);     /* ffn w1/w3     */
    ok &= run_shape(M, 11008, 4096, verify, reps);     /* ffn w2        */
    if (verify) ok &= run_shape(1560, 4096, 4096, 1, reps);
    printf("\n%s\n", ok ? "ALL OK" : "FAILURES PRESENT");
    return ok ? 0 : 1;
}
