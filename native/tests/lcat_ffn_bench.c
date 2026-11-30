/* M2-1 diagnostic: where does the FFN's 146 ms/layer actually go?
 *
 * The plan (§10.5) says the FFN moves 10.1 TFLOP/layer, so at the measured
 * 174 TFLOPS GEMM peak it should cost ~58 ms -- yet the profiler reports
 * 146 ms.  This benchmark replays the exact device chain of
 * ffn_dev_run_normed() at real sampling geometry and splits it into variants:
 *
 *   V0 gemm      cast + w1/w3 GEMM + silu_mul + w2 GEMM  (no LoRA, no norm)
 *   V1 nolora    norm + affine + V0 + gated_residual
 *   V2 current   V1 + the three LoRA bypass deltas  (== ffn_dev_run_normed)
 *
 * Each variant is timed with one sync around the whole rep loop, so the number
 * is real wall time and not launch time.  A final pass syncs after every single
 * op; those per-op figures are upper bounds (a sync costs ~10-20 us) but they
 * localise the cost, which is what this is for.
 *
 * Usage:
 *   lcat_ffn_bench.exe [model] [reps] [rows] [chunk] [layer]
 * Defaults: int8 ConvRot DiT, 3 reps, 37440 rows, 8192 chunk, layer 0.
 * Set LCAT_LORA=0 to skip LoRA (and the adapter load) entirely.
 */
#include "lcat_cuda.h"
#include "lcat_lora.h"
#include "lcat_tensor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DIM 4096
#define FFN 11008

static double now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static const char *const g_wnames[3] = {
    "ffn.w1.weight", "ffn.w2.weight", "ffn.w3.weight"
};

/* Upload one ConvRot I8 matrix and dequantise it into a caller-owned bf16
 * buffer, exactly the way the M8k per-forward pool does it. */
static int load_bf16(const lcat_st_header *h, const char *name, void *out,
                     int64_t *rows, int64_t *cols, char *err, size_t errsz) {
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t || t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2) {
        snprintf(err, errsz, "%s: not a 2-D I8 weight", name);
        return 0;
    }
    *rows = (int64_t)t->shape[0];
    *cols = (int64_t)t->shape[1];
    char sn[256];
    size_t nl = strlen(name);
    if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
    snprintf(sn, sizeof(sn), "%.*s.weight_scale", (int)nl, name);

    const void *qp = NULL, *sp = NULL;
    size_t qn = 0, snb = 0;
    if (!lcat_st_tensor_ptr(h, name, &qp, &qn) ||
        !lcat_st_tensor_ptr(h, sn, &sp, &snb)) {
        snprintf(err, errsz, "%s: tensor_ptr failed", name);
        return 0;
    }
    void *d_q = lcat_cuda_dev_alloc_bytes(qn);
    float *d_sc = lcat_cuda_dev_alloc((size_t)(*rows));
    int ok = d_q && d_sc &&
             lcat_cuda_dev_upload_bytes(d_q, qp, qn) &&
             lcat_cuda_dev_upload(d_sc, (const float *)sp, (size_t)(*rows)) &&
             lcat_cuda_convrot_dequantize_bf16_into((const int8_t *)d_q, d_sc,
                     (uint64_t)*rows, (uint64_t)*cols, 1, out);
    if (!ok) snprintf(err, errsz, "%s: %s", name, lcat_cuda_last_error());
    lcat_cuda_dev_free((float *)d_q);
    lcat_cuda_dev_free(d_sc);
    return ok;
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1]
        : "C:/AI_Models/LongCat/diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors";
    int reps = argc > 2 ? atoi(argv[2]) : 3;
    int64_t rows = argc > 3 ? atoll(argv[3]) : 37440;
    int chunk = argc > 4 ? atoi(argv[4]) : 8192;
    int layer = argc > 5 ? atoi(argv[5]) : 0;
    if (reps < 1) reps = 1;
    if (chunk <= 0) chunk = (int)rows;

    const char *le = getenv("LCAT_LORA");
    int use_lora = !(le && (!strcmp(le, "0") || !strcmp(le, "off")));

    printf("lcatrt FFN chain benchmark\n"
           "  model: %s\n  layer: %d  rows: %lld  chunk: %d  reps: %d  lora: %d\n",
           model, layer, (long long)rows, chunk, reps, use_lora);
    if (!lcat_cuda_build_enabled()) { printf("SKIP: requires a CUDA build.\n"); return 0; }

    char err[512] = {0};
    lcat_st_header h;
    if (!lcat_st_open(model, &h, err, sizeof(err))) {
        printf("FAIL open model: %s\n", err); return 1;
    }

    /* --- weights ------------------------------------------------------- */
    void *w[3] = {0};
    int64_t wr[3] = {0}, wc[3] = {0};
    for (int i = 0; i < 3; ++i) {
        char name[128];
        snprintf(name, sizeof(name), "blocks.%d.%s", layer, g_wnames[i]);
        w[i] = lcat_cuda_dev_alloc_bytes((size_t)(DIM) * FFN * 2);
        if (!w[i] || !load_bf16(&h, name, w[i], &wr[i], &wc[i], err, sizeof(err))) {
            printf("FAIL %s: %s\n", name, err); return 1;
        }
    }
    printf("  weights: w1 %lldx%lld  w2 %lldx%lld  w3 %lldx%lld\n",
           (long long)wr[0], (long long)wc[0], (long long)wr[1],
           (long long)wc[1], (long long)wr[2], (long long)wc[2]);

    /* --- lora ---------------------------------------------------------- */
    lcat_lora_ctx lora;
    memset(&lora, 0, sizeof(lora));
    lora.active = -1;
    if (use_lora) {
        const char *dmd = getenv("LCAT_LORA_DMD");
        const char *opsd = getenv("LCAT_LORA_OPSD");
        if (!dmd) dmd = "C:/AI_Models/LongCat/loras/longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors";
        if (!opsd) opsd = "C:/AI_Models/LongCat/loras/longcat-avatar-1.6_opsd_lora_rank128_bf16.safetensors";
        if (!lcat_lora_init(&lora, dmd, opsd, err, sizeof(err)) ||
            !lcat_lora_set_active(&lora, LCAT_LORA_DMD, 1.0f, err, sizeof(err))) {
            printf("FAIL lora: %s\n", err); return 1;
        }
    }

    /* --- activations --------------------------------------------------- */
    const size_t n_x = (size_t)rows * DIM;
    const size_t n_h = (size_t)chunk * FFN;
    float *d_x = lcat_cuda_dev_alloc(n_x);
    float *d_nm = lcat_cuda_dev_alloc(n_x);
    float *d_h1 = lcat_cuda_dev_alloc(n_h);
    float *d_h3 = lcat_cuda_dev_alloc(n_h);
    float *d_g = lcat_cuda_dev_alloc(n_h);
    float *d_f = lcat_cuda_dev_alloc((size_t)chunk * DIM);
    void *d_scr = lcat_cuda_dev_alloc_bytes(n_h * 2);
    float *d_gate = lcat_cuda_dev_alloc(DIM);
    float *d_scale = lcat_cuda_dev_alloc(DIM);
    float *d_shift = lcat_cuda_dev_alloc(DIM);
    if (!d_x || !d_nm || !d_h1 || !d_h3 || !d_g || !d_f || !d_scr ||
        !d_gate || !d_scale || !d_shift) { printf("FAIL alloc\n"); return 1; }

    float *hx = (float *)malloc(n_x * sizeof(float));
    for (size_t i = 0; i < n_x; ++i) hx[i] = (float)((int)(i % 17) - 8) * 0.05f;
    float *hm = (float *)malloc(DIM * sizeof(float) * 3);
    for (int i = 0; i < DIM * 3; ++i) hm[i] = (float)((i % 7) - 3) * 0.02f;
    if (!lcat_cuda_dev_upload(d_x, hx, n_x) ||
        !lcat_cuda_dev_upload(d_gate, hm, DIM) ||
        !lcat_cuda_dev_upload(d_scale, hm + DIM, DIM) ||
        !lcat_cuda_dev_upload(d_shift, hm + 2 * DIM, DIM)) {
        printf("FAIL upload\n"); return 1;
    }
    printf("  activations: x %.0f MB  h1/h3/g %.0f MB each  scratch %.0f MB\n",
           n_x * 4 / 1e6, n_h * 4 / 1e6, n_h * 2 / 1e6);

    /* --- variants ------------------------------------------------------ */
    enum { V_GEMM = 0, V_NOLORA, V_CURRENT, V_COUNT };
    static const char *const vname[V_COUNT] = { "V0 gemm", "V1 nolora", "V2 current" };

    double ms[V_COUNT] = {0};
    for (int v = 0; v < V_COUNT; ++v) {
        if (v != V_CURRENT && use_lora && v == V_CURRENT) { /* no-op */ }
        /* warm-up (also fills the LoRA weight cache for layer) */
        for (int pass = 0; pass < reps + 1; ++pass) {
            double t0 = now_ms();
            if (!lcat_cuda_dev_sync()) { printf("FAIL sync\n"); return 1; }
            if (v >= V_NOLORA) {
                if (!lcat_cuda_dev_layernorm(d_x, NULL, NULL, rows, DIM, d_nm) ||
                    !lcat_cuda_dev_affine(d_nm, d_scale, d_shift, rows * DIM, DIM, d_nm)) {
                    printf("FAIL norm: %s\n", lcat_cuda_last_error()); return 1;
                }
            } else {
                if (!lcat_cuda_dev_copy(d_nm, d_x, n_x)) return 1;
            }
            for (int64_t s = 0; s < rows; s += chunk) {
                const int64_t cnt = rows - s < chunk ? rows - s : chunk;
                const float *xs = d_nm + s * DIM;
                float *ys = d_x + s * DIM;
                int ok = lcat_cuda_dev_linear_wbf16(xs, cnt, DIM, w[0], FFN, NULL, d_h1, d_scr) &&
                         lcat_cuda_dev_linear_wbf16(xs, cnt, DIM, w[2], FFN, NULL, d_h3, d_scr);
                if (ok && v == V_CURRENT && lora.active >= 0)
                    ok = lcat_lora_delta_dev(&lora, layer, LCAT_LORA_FFN_W1, xs, cnt, d_h1, err, sizeof(err)) &&
                         lcat_lora_delta_dev(&lora, layer, LCAT_LORA_FFN_W3, xs, cnt, d_h3, err, sizeof(err));
                ok = ok && lcat_cuda_dev_silu_mul(d_h1, d_h3, cnt * FFN, d_g) &&
                     lcat_cuda_dev_linear_wbf16(d_g, cnt, FFN, w[1], DIM, NULL, d_f, d_scr);
                if (ok && v == V_CURRENT && lora.active >= 0)
                    ok = lcat_lora_delta_dev(&lora, layer, LCAT_LORA_FFN_W2, d_g, cnt, d_f, err, sizeof(err));
                if (ok && v >= V_NOLORA)
                    ok = lcat_cuda_dev_gated_residual(ys, d_f, d_gate, cnt * DIM, DIM);
                if (!ok) { printf("FAIL chain: %s\n", lcat_cuda_last_error()); return 1; }
            }
            if (!lcat_cuda_dev_sync()) { printf("FAIL sync\n"); return 1; }
            if (pass > 0) ms[v] += now_ms() - t0;
        }
        ms[v] /= reps;
    }

    /* --- per-op pass (sync after each op: upper bounds) ----------------- */
    static const char *const oname[] = {
        "linear w1", "linear w1 (again)", "linear w3", "lora w1", "lora w3",
        "silu_mul", "gemm w2", "lora w2", "residual", "norm+affine"
    };
    double op[10] = {0};
    const int OPREP = 2;
    for (int pass = 0; pass < OPREP + 1; ++pass) {
        int64_t cnt = rows < chunk ? rows : chunk;
        const float *xs = d_nm;
        float *ys = d_x;
        struct { int idx; double t0; } cur;
        #define OP_BEGIN(i) cur.idx = (i); cur.t0 = now_ms()
        #define OP_END() do { lcat_cuda_dev_sync(); if (pass > 0) op[cur.idx] += now_ms() - cur.t0; } while (0)
        OP_BEGIN(9);
        lcat_cuda_dev_layernorm(d_x, NULL, NULL, rows, DIM, d_nm);
        lcat_cuda_dev_affine(d_nm, d_scale, d_shift, rows * DIM, DIM, d_nm);
        OP_END();
        OP_BEGIN(0); lcat_cuda_dev_linear_wbf16(xs, cnt, DIM, w[0], FFN, NULL, d_h1, d_scr); OP_END();
        OP_BEGIN(1); lcat_cuda_dev_linear_wbf16(xs, cnt, DIM, w[0], FFN, NULL, d_h1, d_scr); OP_END();
        OP_BEGIN(2); lcat_cuda_dev_linear_wbf16(xs, cnt, DIM, w[2], FFN, NULL, d_h3, d_scr); OP_END();
        OP_BEGIN(3); lcat_lora_delta_dev(&lora, layer, LCAT_LORA_FFN_W1, xs, cnt, d_h1, err, sizeof(err)); OP_END();
        OP_BEGIN(4); lcat_lora_delta_dev(&lora, layer, LCAT_LORA_FFN_W3, xs, cnt, d_h3, err, sizeof(err)); OP_END();
        OP_BEGIN(5); lcat_cuda_dev_silu_mul(d_h1, d_h3, cnt * FFN, d_g); OP_END();
        OP_BEGIN(6); lcat_cuda_dev_linear_wbf16(d_g, cnt, FFN, w[1], DIM, NULL, d_f, d_scr); OP_END();
        OP_BEGIN(7); lcat_lora_delta_dev(&lora, layer, LCAT_LORA_FFN_W2, d_g, cnt, d_f, err, sizeof(err)); OP_END();
        OP_BEGIN(8); lcat_cuda_dev_gated_residual(ys, d_f, d_gate, cnt * DIM, DIM); OP_END();
        OP_BEGIN(10); lcat_cuda_dev_cast_bf16(d_scr, xs, (size_t)cnt * DIM); OP_END();
        #undef OP_BEGIN
        #undef OP_END
    }
    for (int i = 0; i < 11; ++i) op[i] /= OPREP;

    /* --- report -------------------------------------------------------- */
    const double tflop = 3.0 * 2.0 * (double)rows * DIM * FFN / 1e12;
    printf("\n  per-layer totals (real wall clock, %d reps):\n", reps);
    for (int v = 0; v < V_COUNT; ++v)
        printf("    %-12s %8.1f ms   %6.1f TFLOPS(eff)\n",
               vname[v], ms[v], tflop / (ms[v] / 1000.0));
    printf("    %-12s %8.1f ms  (= V2 - V1)\n", "lora cost", ms[V_CURRENT] - ms[V_NOLORA]);
    printf("    %-12s %8.1f ms  (= V1 - V0)\n", "norm+resid", ms[V_NOLORA] - ms[V_GEMM]);

    const double chunk_f = (double)rows / chunk;
    printf("\n  per-op, one chunk of %d rows, synced after each op (upper bounds):\n", chunk);
    for (int i = 0; i < 10; ++i)
        printf("    %-12s %7.2f ms  x%.2f chunks = %6.1f ms/layer\n",
               oname[i], op[i], chunk_f, op[i] * chunk_f);

    for (int i = 0; i < 3; ++i) lcat_cuda_dev_free((float *)w[i]);
    lcat_cuda_dev_free(d_x); lcat_cuda_dev_free(d_nm);
    lcat_cuda_dev_free(d_h1); lcat_cuda_dev_free(d_h3);
    lcat_cuda_dev_free(d_g); lcat_cuda_dev_free(d_f);
    lcat_cuda_dev_free((float *)d_scr);
    lcat_cuda_dev_free(d_gate); lcat_cuda_dev_free(d_scale);
    lcat_cuda_dev_free(d_shift);
    if (use_lora) lcat_lora_free(&lora);
    free(hx); free(hm);
    lcat_st_close(&h);
    printf("\nALL PASS\n");
    return 0;
}
