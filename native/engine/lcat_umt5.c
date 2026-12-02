/* UMT5-XXL forward pass matching ComfyUI's comfy/text_encoders/t5.py:
 * - 24 blocks, d_model 4096, 64 heads x 64, gated GELU FFN 10240
 * - T5 RMSNorm (eps 1e-6), no biases, unscaled SDPA scores
 * - block-0 relative position bias reused by every block
 * - right-padded attention mask, output rows zeroed for padding
 * Weights are INT8 ConvRot and are dequantised one layer at a time so the
 * 5.7 GB checkpoint never has to be resident in host or GPU memory at once.
 */
#include "lcat_umt5.h"
#include "lcat_cuda.h"
#include "lcat_spiece.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LCAT_UMT5_HEADS   64
#define LCAT_UMT5_DIM     64
#define LCAT_UMT5_DMODEL  4096
#define LCAT_UMT5_FF      10240
#define LCAT_UMT5_LAYERS  24
#define LCAT_UMT5_BUCKETS 32

/* Optional G8 profiling: LCAT_UMT5_TIMING=1 prints a phase breakdown to stderr.
 * The counters are process-global but the encoder is not re-entrant anyway. */
static clock_t g_umt5_clock0;
static double g_umt5_read = 0.0, g_umt5_linear = 0.0, g_umt5_call = 0.0;
static int g_umt5_timing = -1;

static double umt5_seconds(clock_t t0) {
    return (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
}

static void umt5_timing_report(void) {
    if (g_umt5_timing != 1) return;
    fprintf(stderr,
        "[UMT5 timing] total=%.3fs weight_read=%.3fs linear_read+transpose=%.3fs "
        "cuda_calls=%.3fs other=%.3fs\n",
        umt5_seconds(g_umt5_clock0), g_umt5_read, g_umt5_linear, g_umt5_call,
        umt5_seconds(g_umt5_clock0) - g_umt5_read - g_umt5_linear - g_umt5_call);
}

static void failf(char *error, size_t size, const char *fmt, ...) {
    if (!error || !size) return;
    va_list args; va_start(args, fmt);
    vsnprintf(error, size, fmt, args);
    va_end(args);
}

static int load_f32(const lcat_st_header *h, const char *name,
                    lcat_f32_tensor *out, char *error, size_t size) {
    char local[512];
    if (!lcat_st_read_f32(h, name, out, local, sizeof(local))) {
        failf(error, size, "%s: %s", name, local);
        return 0;
    }
    return 1;
}

/* PyTorch Linear stores [out_features, in_features] and computes x @ W^T,
 * while our matmul takes row-major [k, n]. Transpose on load. */
static int load_linear(const lcat_st_header *h, const char *name,
                       lcat_f32_tensor *out, char *error, size_t size) {
    lcat_f32_tensor raw = {0};
    if (!load_f32(h, name, &raw, error, size)) return 0;
    int ok = lcat_f32_transpose(&raw, out);
    lcat_f32_free(&raw);
    if (!ok) failf(error, size, "%s: transpose failed", name);
    return ok;
}

/* G8: when CUDA is present, dequantise the ConvRot weight straight into
 * device memory (already transposed to row-major [in,out]) and feed it to
 * cuBLAS.  This removes the 21 GB host round-trip and the host transpose that
 * dominated UMT5 encoding.  The host path stays bit-identical for CPU builds
 * and for LCAT_UMT5_NO_DEVICE_WEIGHTS=1 A/B comparisons. */
static int umt5_linear_forward(const lcat_st_header *h, const char *name,
                               const lcat_f32_tensor *in, lcat_f32_tensor *out,
                               int device_weights, char *error, size_t size) {
    if (device_weights && lcat_cuda_runtime_available()) {
        const lcat_st_tensor *t = lcat_st_find(h, name);
        if (!t || t->ndim != 2 || t->dtype != LCAT_T_DTYPE_I8) {
            failf(error, size, "%s: not a 2-D I8 ConvRot weight", name);
            return 0;
        }
        uint64_t rows = t->shape[0], cols = t->shape[1];
        char sname[512];
        size_t nl = strlen(name);
        if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
        snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);
        uint8_t *q = NULL, *sc = NULL;
        size_t qbytes = 0, sbytes = 0;
        if (!lcat_st_read_bytes(h, name, &q, &qbytes, error, size) ||
            !lcat_st_read_bytes(h, sname, &sc, &sbytes, error, size)) {
            free(q); free(sc);
            return 0;
        }
        float *d_b = NULL;
        int ok = lcat_cuda_convrot_dequantize_device(
            (const int8_t *)q, (const float *)sc, rows, cols, 1, &d_b);
        free(q); free(sc);
        if (!ok) {
            failf(error, size, "%s: device dequant: %s", name,
                  lcat_cuda_last_error());
            return 0;
        }
        ok = lcat_cuda_matmul_f32_device_b(in, d_b, (int)cols, (int)rows, out);
        lcat_cuda_free_device(d_b);
        if (!ok) failf(error, size, "%s: device matmul: %s", name,
                       lcat_cuda_last_error());
        return ok;
    }

    lcat_f32_tensor w = {0};
    if (!load_linear(h, name, &w, error, size)) return 0;
    int ok = lcat_cuda_matmul_f32(in, &w, out);
    lcat_f32_free(&w);
    if (!ok) failf(error, size, "%s: matmul: %s", name, lcat_cuda_last_error());
    return ok;
}

/* C-5: reusable device weight/activation staging for UMT5-XXL.
 * Eliminates 504 cudaMalloc/cudaFree pairs and 4.6 GB of host malloc+memcpy
 * copies per cold encode(), using zero-copy safetensors mmap pointers. */
typedef struct {
    void *d_q;      /* [FF, D] raw int8 ConvRot payload (40 MB) */
    float *d_sc;    /* [FF] per-row ConvRot scales (40 KB) */
    void *d_w;      /* [FF, D] reusable BF16 (80 MB) or F32 (160 MB) weight */
    void *d_xstage; /* [rows, FF] BF16 cast or INT8 rotquant activation */
    float *d_xs;    /* [rows] per-row activation scales for W8A8 */
    int mode;       /* 0 = bf16 (default), 1 = i8mma (opt-in), 2 = f32 (strict) */
} umt5_dev_stage;

static int umt5_gemm_mode(void) {
    const char *e = getenv("LCAT_UMT5_MODE");
    if (e && !strcmp(e, "i8")) return 1;
    if (e && (!strcmp(e, "f32") || !strcmp(e, "fp32"))) return 2;
    return 0; /* bf16 default: fast Tensor Core, ~0.999999 cosine */
}

static int umt5_linear_dev(const lcat_st_header *h, const char *name,
                           const float *d_in, int64_t rows, int64_t k,
                           int64_t n, float *d_out, umt5_dev_stage *st,
                           int *x_prepped, char *error, size_t size) {
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t || t->ndim != 2 || t->dtype != LCAT_T_DTYPE_I8) {
        failf(error, size, "%s: not a 2-D I8 ConvRot weight", name);
        return 0;
    }
    if ((int64_t)t->shape[0] != n || (int64_t)t->shape[1] != k) {
        failf(error, size, "%s: weight is [%llu,%llu], expected [%lld,%lld]",
              name, (unsigned long long)t->shape[0],
              (unsigned long long)t->shape[1], (long long)n, (long long)k);
        return 0;
    }
    char sname[512];
    size_t nl = strlen(name);
    if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
    snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);

    const void *qp = NULL, *scp = NULL;
    uint8_t *q_alloc = NULL, *sc_alloc = NULL;
    size_t qbytes = 0, sbytes = 0;
    int ptr_ok = lcat_st_tensor_ptr(h, name, &qp, &qbytes) &&
                 lcat_st_tensor_ptr(h, sname, &scp, &sbytes);
    if (!ptr_ok) {
        if (!lcat_st_read_bytes(h, name, &q_alloc, &qbytes, error, size) ||
            !lcat_st_read_bytes(h, sname, &sc_alloc, &sbytes, error, size)) {
            free(q_alloc); free(sc_alloc);
            return 0;
        }
        qp = q_alloc; scp = sc_alloc;
    }
    int ok = lcat_cuda_dev_upload_bytes(st->d_q, qp, qbytes) &&
             lcat_cuda_dev_upload_bytes(st->d_sc, scp, sbytes);
    free(q_alloc); free(sc_alloc);
    if (!ok) {
        failf(error, size, "%s: weight upload: %s", name, lcat_cuda_last_error());
        return 0;
    }

    if (st->mode == 1) {
        if (!*x_prepped) {
            if (!lcat_cuda_dev_rotquant(d_in, rows, k, st->d_xstage, st->d_xs)) {
                failf(error, size, "%s: rotquant: %s", name, lcat_cuda_last_error());
                return 0;
            }
            *x_prepped = 1;
        }
        ok = lcat_cuda_dev_gemm_i8_mma_fused(st->d_xstage, rows, k, st->d_q,
                                             n, st->d_xs, st->d_sc, NULL, d_out);
    } else if (st->mode == 2) {
        ok = lcat_cuda_convrot_dequantize_f32_into((const int8_t *)st->d_q,
                                                   st->d_sc, (uint64_t)n,
                                                   (uint64_t)k, 1,
                                                   (float *)st->d_w) &&
             lcat_cuda_dev_linear(d_in, rows, k, (const float *)st->d_w,
                                  n, NULL, d_out);
    } else {
        if (!*x_prepped) {
            if (!lcat_cuda_dev_cast_bf16(st->d_xstage, d_in, (size_t)rows * (size_t)k)) {
                failf(error, size, "%s: cast bf16: %s", name, lcat_cuda_last_error());
                return 0;
            }
            *x_prepped = 1;
        }
        ok = lcat_cuda_convrot_dequantize_bf16_into((const int8_t *)st->d_q,
                                                    st->d_sc, (uint64_t)n,
                                                    (uint64_t)k, 1, st->d_w) &&
             lcat_cuda_dev_gemm_bf16(st->d_xstage, rows, k, st->d_w,
                                     n, NULL, d_out);
    }
    if (!ok) failf(error, size, "%s: device matmul: %s", name, lcat_cuda_last_error());
    return ok;
}

/* LCAT_UMT5_CPU=1 pins the host loop for A/B and for the per-op dumps. */
static int umt5_cpu_env(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_UMT5_CPU");
        v = (e && *e && strcmp(e, "0") && strcmp(e, "off")) ? 1 : 0;
    }
    return v;
}

/* Dump a device tensor under LCAT_UMT5_DUMP (the dev chain has no host copy). */
static void dump_dev(const char *name, const float *d, size_t n) {
    const char *dir = getenv("LCAT_UMT5_DUMP");
    if (!dir || !d || !n) return;
    float *host = (float *)malloc(n * sizeof(float));
    if (!host) return;
    if (lcat_cuda_dev_download(host, d, n)) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
        FILE *f = fopen(path, "wb");
        if (f) { fwrite(host, sizeof(float), n, f); fclose(f); }
    }
    free(host);
}

/* Mirrors T5Attention._relative_position_bucket(bidirectional=True). */
static int relative_bucket(int relative_position) {
    /* T5Attention._relative_position_bucket: bidirectional=True first halves
     * num_buckets (32 -> 16), then all logarithmic bucket arithmetic uses the
     * halved value. Using 32 here silently shifts every long-distance bucket. */
    const int max_distance = 128;
    const int num_buckets = LCAT_UMT5_BUCKETS / 2;   /* 16 */
    int bucket = relative_position > 0 ? num_buckets : 0;
    int r = relative_position < 0 ? -relative_position : relative_position;
    int max_exact = num_buckets / 2;                 /* 8 */
    if (r < max_exact) return bucket + r;
    float large = max_exact +
        (logf((float)r / (float)max_exact) / logf((float)max_distance / (float)max_exact)) *
        (float)(num_buckets - max_exact);
    if (large > num_buckets - 1) large = (float)(num_buckets - 1);
    return bucket + (int)large;
}

static uint8_t *build_bucket_table(int seq) {
    uint8_t *tbl = (uint8_t *)malloc((size_t)seq * (size_t)seq);
    if (!tbl) return NULL;
    for (int i = 0; i < seq; ++i) {
        for (int j = 0; j < seq; ++j) {
            int bucket = relative_bucket(j - i);
            if (bucket < 0) bucket = 0;
            if (bucket >= LCAT_UMT5_BUCKETS) bucket = LCAT_UMT5_BUCKETS - 1;
            tbl[(size_t)i * (size_t)seq + (size_t)j] = (uint8_t)bucket;
        }
    }
    return tbl;
}

static int fill_relative_bias_from_table(const lcat_f32_tensor *weights,
                                         const uint8_t *tbl, int seq,
                                         float *bias) {
    if (!weights || !weights->data || !tbl || !bias) return 0;
    const size_t n2 = (size_t)seq * (size_t)seq;
    for (int h = 0; h < LCAT_UMT5_HEADS; ++h) {
        float *dst = bias + (size_t)h * n2;
        for (size_t p = 0; p < n2; ++p)
            dst[p] = weights->data[(size_t)tbl[p] * LCAT_UMT5_HEADS + (size_t)h];
    }
    return 1;
}

static int build_relative_bias(const lcat_f32_tensor *weights, int seq,
                               float **out_bias, char *error, size_t size) {
    if (!weights || weights->data == NULL) return 0;
    size_t n = (size_t)LCAT_UMT5_HEADS * (size_t)seq * (size_t)seq;
    float *bias = (float *)malloc(n * sizeof(float));
    if (!bias) { failf(error, size, "out of memory for relative bias"); return 0; }
    uint8_t *tbl = build_bucket_table(seq);
    if (!tbl) { free(bias); failf(error, size, "out of memory for bucket table"); return 0; }
    fill_relative_bias_from_table(weights, tbl, seq, bias);
    free(tbl);
    *out_bias = bias;
    return 1;
}

/* Optional numeric debugging: set LCAT_UMT5_DUMP to a directory to write
 * layer-0 intermediates as raw F32 so they can be diffed against ComfyUI. */
static void dump_tensor(const char *name, const lcat_f32_tensor *t) {
    const char *dir = getenv("LCAT_UMT5_DUMP");
    if (!dir || !t || !t->data) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    size_t n = 1;
    for (int i = 0; i < t->ndim && i < 4; ++i) n *= (size_t)t->shape[i];
    fwrite(t->data, sizeof(float), n, f);
    fclose(f);
}

static void add_residual(lcat_f32_tensor *x, const lcat_f32_tensor *delta) {
    if (!x || !delta || !x->data || !delta->data) return;
    size_t n = (size_t)x->shape[0] * (size_t)x->shape[1];
    if ((size_t)delta->shape[0] * (size_t)delta->shape[1] != n) return;
    for (size_t i = 0; i < n; ++i) x->data[i] += delta->data[i];
}

/* M12: the 24 blocks with the whole activation chain resident on the device.
 * The host loop uploads and downloads every intermediate (24 layers x 7
 * linears x 2 transfers), which is what made a cold encode cost 6-10 s.  Here
 * the embedding goes up once and the final norm comes down once; the only
 * per-layer H2D left is the 64 x seq x seq relative bias.  Under
 * LCAT_UMT5_DUMP this writes x_in (from the caller) and block_NN; the per-op
 * dumps (norm/q/k/v/attn/ffn_out) still need LCAT_UMT5_CPU=1. */
static int umt5_layers_dev(const lcat_st_header *h, const lcat_f32_tensor *x_in,
                           int seq, const uint8_t *mask, lcat_f32_tensor *bias,
                           lcat_f32_tensor *final_out,
                           char *error, size_t error_size) {
    const int64_t rows = seq, D = LCAT_UMT5_DMODEL, FF = LCAT_UMT5_FF;
    const size_t bias_elems = (size_t)LCAT_UMT5_HEADS * (size_t)rows * (size_t)rows;
    float *d_x = NULL, *d_norm = NULL, *d_q = NULL, *d_k = NULL, *d_v = NULL;
    float *d_attn = NULL, *d_ao = NULL, *d_norm2 = NULL;
    float *d_h0 = NULL, *d_h1 = NULL, *d_gated = NULL, *d_ffn = NULL;
    float *d_gain = NULL, *d_bias = NULL;
    uint8_t *d_mask = NULL;
    uint8_t *bucket_tbl = NULL;
    umt5_dev_stage stage = {0};
    lcat_f32_tensor ln = {0}, relw = {0};
    char name[256];
    int ok = 0;

    stage.mode = umt5_gemm_mode();
    stage.d_q = lcat_cuda_dev_alloc_bytes((size_t)FF * (size_t)D);
    stage.d_sc = lcat_cuda_dev_alloc((size_t)FF);
    if (stage.mode == 0)
        stage.d_w = lcat_cuda_dev_alloc_bytes((size_t)FF * (size_t)D * sizeof(uint16_t));
    else if (stage.mode == 2)
        stage.d_w = lcat_cuda_dev_alloc_bytes((size_t)FF * (size_t)D * sizeof(float));
    if (stage.mode != 2)
        stage.d_xstage = lcat_cuda_dev_alloc_bytes((size_t)rows * (size_t)FF * sizeof(uint16_t));
    if (stage.mode == 1)
        stage.d_xs = lcat_cuda_dev_alloc((size_t)rows);
    bucket_tbl = build_bucket_table(seq);
    if (!bias->data)
        bias->data = (float *)malloc(bias_elems * sizeof(float));

    d_x = lcat_cuda_dev_alloc((size_t)rows * D);
    d_norm = lcat_cuda_dev_alloc((size_t)rows * D);
    d_q = lcat_cuda_dev_alloc((size_t)rows * D);
    d_k = lcat_cuda_dev_alloc((size_t)rows * D);
    d_v = lcat_cuda_dev_alloc((size_t)rows * D);
    d_attn = lcat_cuda_dev_alloc((size_t)rows * D);
    d_ao = lcat_cuda_dev_alloc((size_t)rows * D);
    d_norm2 = lcat_cuda_dev_alloc((size_t)rows * D);
    d_h0 = lcat_cuda_dev_alloc((size_t)rows * FF);
    d_h1 = lcat_cuda_dev_alloc((size_t)rows * FF);
    d_gated = lcat_cuda_dev_alloc((size_t)rows * FF);
    d_ffn = lcat_cuda_dev_alloc((size_t)rows * D);
    d_gain = lcat_cuda_dev_alloc((size_t)D);
    d_bias = lcat_cuda_dev_alloc(bias_elems);
    d_mask = (uint8_t *)lcat_cuda_dev_alloc_bytes((size_t)rows);
    if (!stage.d_q || !stage.d_sc || (stage.mode != 1 && !stage.d_w) ||
        (stage.mode != 2 && !stage.d_xstage) || (stage.mode == 1 && !stage.d_xs) ||
        !bucket_tbl || !bias->data ||
        !d_x || !d_norm || !d_q || !d_k || !d_v || !d_attn || !d_ao ||
        !d_norm2 || !d_h0 || !d_h1 || !d_gated || !d_ffn || !d_gain ||
        !d_bias || !d_mask) {
        failf(error, error_size, "umt5 dev: device OOM");
        goto done;
    }
    if (!lcat_cuda_dev_upload(d_x, x_in->data, (size_t)rows * D) ||
        !lcat_cuda_dev_upload_bytes(d_mask, mask, (size_t)rows)) {
        failf(error, error_size, "umt5 dev: upload: %s", lcat_cuda_last_error());
        goto done;
    }

    for (int layer = 0; layer < LCAT_UMT5_LAYERS; ++layer) {
        int qkv_prep = 0, o_prep = 0, wi_prep = 0, wo_prep = 0;
        /* ---- attention half ---- */
        snprintf(name, sizeof(name),
                 "encoder.block.%d.layer.0.layer_norm.weight", layer);
        if (!load_f32(h, name, &ln, error, error_size) ||
            !lcat_cuda_dev_upload(d_gain, ln.data, (size_t)D) ||
            !lcat_cuda_dev_rmsnorm(d_x, d_gain, rows, D, d_norm)) {
            failf(error, error_size, "L%d attn norm: %s", layer,
                  lcat_cuda_last_error());
            goto done;
        }
        lcat_f32_free(&ln);

        snprintf(name, sizeof(name),
                 "encoder.block.%d.layer.0.SelfAttention.q.weight", layer);
        if (!umt5_linear_dev(h, name, d_norm, rows, D, D, d_q, &stage, &qkv_prep,
                             error, error_size))
            goto done;
        snprintf(name, sizeof(name),
                 "encoder.block.%d.layer.0.SelfAttention.k.weight", layer);
        if (!umt5_linear_dev(h, name, d_norm, rows, D, D, d_k, &stage, &qkv_prep,
                             error, error_size))
            goto done;
        snprintf(name, sizeof(name),
                 "encoder.block.%d.layer.0.SelfAttention.v.weight", layer);
        if (!umt5_linear_dev(h, name, d_norm, rows, D, D, d_v, &stage, &qkv_prep,
                             error, error_size))
            goto done;

        /* ComfyUI gives every block its own relative-attention-bias table. */
        snprintf(name, sizeof(name),
                 "encoder.block.%d.layer.0.SelfAttention."
                 "relative_attention_bias.weight", layer);
        lcat_f32_free(&relw);
        if (!load_f32(h, name, &relw, error, error_size)) goto done;
        if (!fill_relative_bias_from_table(&relw, bucket_tbl, seq, bias->data)) {
            lcat_f32_free(&relw);
            goto done;
        }
        lcat_f32_free(&relw);
        if (!lcat_cuda_dev_upload(d_bias, bias->data, bias_elems) ||
            !lcat_cuda_dev_attention_bias(d_q, d_k, d_v, d_bias, d_mask, rows,
                                          LCAT_UMT5_HEADS, LCAT_UMT5_DIM,
                                          d_attn)) {
            failf(error, error_size, "L%d attn: %s", layer,
                  lcat_cuda_last_error());
            goto done;
        }
        snprintf(name, sizeof(name),
                 "encoder.block.%d.layer.0.SelfAttention.o.weight", layer);
        if (!umt5_linear_dev(h, name, d_attn, rows, D, D, d_ao, &stage, &o_prep,
                             error, error_size) ||
            !lcat_cuda_dev_add(d_x, d_ao, rows * D)) {
            failf(error, error_size, "L%d attn out: %s", layer,
                  lcat_cuda_last_error());
            goto done;
        }

        /* ---- FFN half ---- */
        snprintf(name, sizeof(name),
                 "encoder.block.%d.layer.1.layer_norm.weight", layer);
        if (!load_f32(h, name, &ln, error, error_size) ||
            !lcat_cuda_dev_upload(d_gain, ln.data, (size_t)D) ||
            !lcat_cuda_dev_rmsnorm(d_x, d_gain, rows, D, d_norm2)) {
            failf(error, error_size, "L%d ffn norm: %s", layer,
                  lcat_cuda_last_error());
            goto done;
        }
        lcat_f32_free(&ln);
        snprintf(name, sizeof(name),
                 "encoder.block.%d.layer.1.DenseReluDense.wi_0.weight", layer);
        if (!umt5_linear_dev(h, name, d_norm2, rows, D, FF, d_h0, &stage,
                             &wi_prep, error, error_size))
            goto done;
        snprintf(name, sizeof(name),
                 "encoder.block.%d.layer.1.DenseReluDense.wi_1.weight", layer);
        if (!umt5_linear_dev(h, name, d_norm2, rows, D, FF, d_h1, &stage,
                             &wi_prep, error, error_size))
            goto done;
        if (!lcat_cuda_dev_gelu_mul(d_h0, d_h1, rows * FF, d_gated)) {
            failf(error, error_size, "L%d gelu_mul: %s", layer,
                  lcat_cuda_last_error());
            goto done;
        }
        snprintf(name, sizeof(name),
                 "encoder.block.%d.layer.1.DenseReluDense.wo.weight", layer);
        if (!umt5_linear_dev(h, name, d_gated, rows, FF, D, d_ffn, &stage,
                             &wo_prep, error, error_size) ||
            !lcat_cuda_dev_add(d_x, d_ffn, rows * D)) {
            failf(error, error_size, "L%d ffn out: %s", layer,
                  lcat_cuda_last_error());
            goto done;
        }
        {
            char dn[32];
            snprintf(dn, sizeof(dn), "block_%02d", layer);
            dump_dev(dn, d_x, (size_t)rows * D);
        }
    }

    if (!load_f32(h, "encoder.final_layer_norm.weight", &ln, error, error_size) ||
        !lcat_cuda_dev_upload(d_gain, ln.data, (size_t)D) ||
        !lcat_cuda_dev_rmsnorm(d_x, d_gain, rows, D, d_x)) {
        failf(error, error_size, "final norm: %s", lcat_cuda_last_error());
        goto done;
    }
    lcat_f32_free(&ln);

    final_out->data = (float *)malloc((size_t)rows * D * sizeof(float));
    if (!final_out->data) {
        failf(error, error_size, "out of memory for final embedding");
        goto done;
    }
    if (!lcat_cuda_dev_download(final_out->data, d_x, (size_t)rows * D)) {
        failf(error, error_size, "final download: %s", lcat_cuda_last_error());
        lcat_f32_free(final_out);
        goto done;
    }
    final_out->ndim = 2;
    final_out->shape[0] = rows;
    final_out->shape[1] = D;
    ok = 1;

done:
    lcat_cuda_dev_free((float *)stage.d_q);
    lcat_cuda_dev_free(stage.d_sc);
    lcat_cuda_dev_free((float *)stage.d_w);
    lcat_cuda_dev_free((float *)stage.d_xstage);
    lcat_cuda_dev_free(stage.d_xs);
    free(bucket_tbl);
    lcat_cuda_dev_free(d_x); lcat_cuda_dev_free(d_norm);
    lcat_cuda_dev_free(d_q); lcat_cuda_dev_free(d_k); lcat_cuda_dev_free(d_v);
    lcat_cuda_dev_free(d_attn); lcat_cuda_dev_free(d_ao);
    lcat_cuda_dev_free(d_norm2);
    lcat_cuda_dev_free(d_h0); lcat_cuda_dev_free(d_h1);
    lcat_cuda_dev_free(d_gated); lcat_cuda_dev_free(d_ffn);
    lcat_cuda_dev_free(d_gain); lcat_cuda_dev_free(d_bias);
    lcat_cuda_dev_free((float *)d_mask);
    lcat_f32_free(&ln); lcat_f32_free(&relw);
    return ok;
}

int lcat_umt5_encode_text(const char *model_path, const char *text,
                          int32_t *ids, uint8_t *mask, int max_len,
                          lcat_f32_tensor *out_emb,
                          char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!model_path || !text || !ids || !mask || !out_emb || max_len < 2) {
        failf(error, error_size, "umt5_encode_text: bad arguments");
        return 0;
    }
    memset(out_emb, 0, sizeof(*out_emb));
    if (g_umt5_timing < 0) {
        const char *t = getenv("LCAT_UMT5_TIMING");
        g_umt5_timing = (t && *t && strcmp(t, "0") != 0) ? 1 : 0;
    }
    g_umt5_clock0 = clock();
    g_umt5_read = g_umt5_linear = g_umt5_call = 0.0;
    if (!lcat_cuda_runtime_available()) {
        failf(error, error_size, "%s", lcat_cuda_last_error());
        return 0;
    }

    lcat_st_header h;
    if (!lcat_st_open(model_path, &h, error, error_size)) return 0;

    uint8_t *proto = NULL; size_t proto_bytes = 0;
    lcat_spiece *tok = NULL;
    lcat_f32_tensor x = {0}, relw = {0}, *bias = NULL;
    lcat_f32_tensor ln0 = {0}, ln1 = {0}, final_ln = {0};
    lcat_f32_tensor wq = {0}, wk = {0}, wv = {0}, wo = {0};
    lcat_f32_tensor wi0 = {0}, wi1 = {0}, wff = {0};
    lcat_f32_tensor norm = {0}, q = {0}, k = {0}, v = {0}, attn = {0};
    lcat_f32_tensor ao = {0}, norm2 = {0}, h0 = {0}, h1 = {0};
    lcat_f32_tensor gated = {0}, ffn = {0}, final = {0};
    int ok = 0, seq = max_len;
    int device_weights = lcat_cuda_runtime_available() &&
                         !getenv("LCAT_UMT5_NO_DEVICE_WEIGHTS");
    char local[512];

#define LCAT_LOAD(name, var)                                                   \
    do {                                                                       \
        clock_t lcat_t0 = clock();                                             \
        int lcat_ok = load_f32(&h, (name), &(var), error, error_size);         \
        if (g_umt5_timing == 1) g_umt5_read += umt5_seconds(lcat_t0);          \
        if (!lcat_ok) goto cleanup;                                            \
    } while (0)
#define LCAT_LOAD_LINEAR(name, var)                                            \
    do {                                                                       \
        clock_t lcat_t0 = clock();                                             \
        int lcat_ok = load_linear(&h, (name), &(var), error, error_size);      \
        if (g_umt5_timing == 1) g_umt5_linear += umt5_seconds(lcat_t0);        \
        if (!lcat_ok) goto cleanup;                                            \
    } while (0)
#define LCAT_CALL(call)                                                        \
    do {                                                                       \
        clock_t lcat_t0 = clock();                                             \
        int lcat_ok = !!(call);                                                \
        if (g_umt5_timing == 1) g_umt5_call += umt5_seconds(lcat_t0);          \
        if (!lcat_ok) {                                                        \
            if (!error || !error[0])                                           \
                failf(error, error_size, "%s: %s", #call, lcat_cuda_last_error()); \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

    if (!lcat_st_read_bytes(&h, "spiece_model", &proto, &proto_bytes,
                            error, error_size)) goto cleanup;
    if (!lcat_spiece_load(proto, proto_bytes, &tok, error, error_size)) goto cleanup;
    if (lcat_spiece_encode(tok, text, ids, mask, max_len, error, error_size) < 0) goto cleanup;

    /* G8: right-padded rows are masked out of every attention score and are
     * zeroed in the returned embedding, so they never influence active rows.
     * Running the 24 blocks over the active prefix instead of a 512-row padded
     * table removes most of the GEMM/attention work for short prompts.  The
     * full-width path stays available via LCAT_UMT5_FULL_PAD=1 for A/B. */
    {
        int active = 0;
        for (int i = 0; i < max_len; ++i) if (mask[i]) active = i + 1;
        const char *full = getenv("LCAT_UMT5_FULL_PAD");
        if ((!full || !*full || strcmp(full, "0") == 0) && active > 0) seq = active;
    }

    /* Token embedding: read only the rows we need from the 1 GB ConvRot table. */
    x.ndim = 2; x.shape[0] = seq; x.shape[1] = LCAT_UMT5_DMODEL;
    x.data = (float *)malloc((size_t)seq * LCAT_UMT5_DMODEL * sizeof(float));
    if (!x.data) { failf(error, error_size, "out of memory for embeddings"); goto cleanup; }
    for (int i = 0; i < seq; ++i) {
        lcat_f32_tensor row = {0};
        if (!lcat_st_read_convrot_rows(&h, "shared.weight", (uint64_t)ids[i], 1,
                                       &row, local, sizeof(local))) {
            failf(error, error_size, "embedding row %d: %s", ids[i], local);
            lcat_f32_free(&row); goto cleanup;
        }
        memcpy(x.data + (size_t)i * LCAT_UMT5_DMODEL, row.data,
               LCAT_UMT5_DMODEL * sizeof(float));
        lcat_f32_free(&row);
    }

    /* G6d: ComfyUI gives EVERY block its own relative-attention-bias table.
     * T5Stack builds the blocks with
     *     relative_attention_bias = ((not relative_attention) or (i == 0))
     * where relative_attention = (model_type != "umt5"), so for UMT5 that
     * expression is True for all 24 blocks; T5Attention.forward then calls
     * compute_bias() whenever self.relative_attention_bias is not None,
     * overwriting the past_bias handed down from the previous block.
     * Reusing encoder.block.0's table for every layer was the residual G6b gap. */
    bias = (lcat_f32_tensor *)calloc(1, sizeof(lcat_f32_tensor));
    if (!bias) { failf(error, error_size, "out of memory for relative bias"); goto cleanup; }
    bias->ndim = 3; bias->shape[0] = LCAT_UMT5_HEADS;
    bias->shape[1] = seq; bias->shape[2] = seq;
    dump_tensor("x_in", &x);

    /* M12: the device chain is the default.  The host loop below is kept
     * verbatim (and unindented) as the LCAT_UMT5_CPU=1 reference path and as
     * the only way to get the per-op LCAT_UMT5_DUMP tensors. */
    if (!umt5_cpu_env()) {
        if (!umt5_layers_dev(&h, &x, seq, mask, bias, &final, error, error_size))
            goto cleanup;
        goto layers_done;
    }
    for (int layer = 0; layer < LCAT_UMT5_LAYERS; ++layer) {
        char name[256];
        snprintf(name, sizeof(name), "encoder.block.%d.layer.0.layer_norm.weight", layer);
        LCAT_LOAD(name, ln0);
        LCAT_CALL(lcat_cuda_rmsnorm_f32(&x, ln0.data, &norm));

        snprintf(name, sizeof(name), "encoder.block.%d.layer.0.SelfAttention.q.weight", layer);
        LCAT_CALL(umt5_linear_forward(&h, name, &norm, &q, device_weights,
                                      error, error_size));
        snprintf(name, sizeof(name), "encoder.block.%d.layer.0.SelfAttention.k.weight", layer);
        LCAT_CALL(umt5_linear_forward(&h, name, &norm, &k, device_weights,
                                      error, error_size));
        snprintf(name, sizeof(name), "encoder.block.%d.layer.0.SelfAttention.v.weight", layer);
        LCAT_CALL(umt5_linear_forward(&h, name, &norm, &v, device_weights,
                                      error, error_size));
        if (layer <= 1) {
            char dn[32];
            snprintf(dn, sizeof(dn), "norm%d", layer); dump_tensor(dn, &norm);
            snprintf(dn, sizeof(dn), "q%d", layer); dump_tensor(dn, &q);
            snprintf(dn, sizeof(dn), "k%d", layer); dump_tensor(dn, &k);
            snprintf(dn, sizeof(dn), "v%d", layer); dump_tensor(dn, &v);
        }

        /* [seq, d_model] -> [seq, heads, dim] without copying. */
        lcat_f32_tensor qv = q, kv = k, vv = v;
        qv.ndim = kv.ndim = vv.ndim = 3;
        qv.shape[0] = kv.shape[0] = vv.shape[0] = seq;
        qv.shape[1] = kv.shape[1] = vv.shape[1] = LCAT_UMT5_HEADS;
        qv.shape[2] = kv.shape[2] = vv.shape[2] = LCAT_UMT5_DIM;
        snprintf(name, sizeof(name),
                 "encoder.block.%d.layer.0.SelfAttention.relative_attention_bias.weight", layer);
        LCAT_LOAD(name, relw);
        free(bias->data);
        bias->data = NULL;
        if (!build_relative_bias(&relw, seq, &bias->data, error, error_size)) {
            lcat_f32_free(&relw); goto cleanup;
        }
        lcat_f32_free(&relw);
        {
            char dn[32];
            snprintf(dn, sizeof(dn), "past_bias%02d", layer);
            dump_tensor(dn, bias);
        }
        LCAT_CALL(lcat_cuda_attention_bias_f32(&qv, &kv, &vv,
                                               bias->data, mask, &attn));
        if (layer <= 1) {
            char dn[32];
            snprintf(dn, sizeof(dn), "attn%d", layer); dump_tensor(dn, &attn);
        }

        attn.ndim = 2; attn.shape[0] = seq; attn.shape[1] = LCAT_UMT5_DMODEL;
        snprintf(name, sizeof(name), "encoder.block.%d.layer.0.SelfAttention.o.weight", layer);
        LCAT_CALL(umt5_linear_forward(&h, name, &attn, &ao, device_weights,
                                      error, error_size));
        if (layer <= 1) {
            char dn[32];
            snprintf(dn, sizeof(dn), "attn_out%d", layer); dump_tensor(dn, &ao);
        }
        add_residual(&x, &ao);
        if (layer == 0) dump_tensor("layer0_after_attn", &x);

        lcat_f32_free(&ln0); lcat_f32_free(&norm);
        lcat_f32_free(&wq); lcat_f32_free(&wk); lcat_f32_free(&wv);
        lcat_f32_free(&q); lcat_f32_free(&k); lcat_f32_free(&v);
        lcat_f32_free(&attn); lcat_f32_free(&ao);

        snprintf(name, sizeof(name), "encoder.block.%d.layer.1.layer_norm.weight", layer);
        LCAT_LOAD(name, ln1);
        LCAT_CALL(lcat_cuda_rmsnorm_f32(&x, ln1.data, &norm2));
        snprintf(name, sizeof(name), "encoder.block.%d.layer.1.DenseReluDense.wi_0.weight", layer);
        LCAT_CALL(umt5_linear_forward(&h, name, &norm2, &h0, device_weights,
                                      error, error_size));
        snprintf(name, sizeof(name), "encoder.block.%d.layer.1.DenseReluDense.wi_1.weight", layer);
        LCAT_CALL(umt5_linear_forward(&h, name, &norm2, &h1, device_weights,
                                      error, error_size));
        LCAT_CALL(lcat_cuda_gelu_mul_f32(&h0, &h1, &gated));
        snprintf(name, sizeof(name), "encoder.block.%d.layer.1.DenseReluDense.wo.weight", layer);
        LCAT_CALL(umt5_linear_forward(&h, name, &gated, &ffn, device_weights,
                                      error, error_size));
        if (layer <= 1) {
            char dn[32];
            snprintf(dn, sizeof(dn), "ffn_out%d", layer); dump_tensor(dn, &ffn);
        }
        add_residual(&x, &ffn);
        {
            char dump_name[64];
            snprintf(dump_name, sizeof(dump_name), "block_%02d", layer);
            dump_tensor(dump_name, &x);
        }

        lcat_f32_free(&ln1); lcat_f32_free(&norm2);
        lcat_f32_free(&wi0); lcat_f32_free(&wi1);
        lcat_f32_free(&h0); lcat_f32_free(&h1);
        lcat_f32_free(&gated); lcat_f32_free(&wff); lcat_f32_free(&ffn);
    }

    LCAT_LOAD("encoder.final_layer_norm.weight", final_ln);
    LCAT_CALL(lcat_cuda_rmsnorm_f32(&x, final_ln.data, &final));
layers_done:
    /* The ABI still returns the full padded [1,max_len,4096] tensor. */
    out_emb->data = (float *)calloc((size_t)max_len * LCAT_UMT5_DMODEL, sizeof(float));
    if (!out_emb->data) {
        failf(error, error_size, "out of memory for output embedding");
        lcat_f32_free(&final); goto cleanup;
    }
    memcpy(out_emb->data, final.data,
           (size_t)seq * LCAT_UMT5_DMODEL * sizeof(float));
    lcat_f32_free(&final);
    out_emb->ndim = 3;
    out_emb->shape[0] = 1; out_emb->shape[1] = max_len; out_emb->shape[2] = LCAT_UMT5_DMODEL;
    /* ComfyUI UMT5 uses zero_out_masked=True. */
    for (int i = 0; i < max_len; ++i) {
        if (!mask[i]) memset(out_emb->data + (size_t)i * LCAT_UMT5_DMODEL, 0,
                             LCAT_UMT5_DMODEL * sizeof(float));
    }
    ok = 1;
    umt5_timing_report();

#undef LCAT_CALL
#undef LCAT_LOAD
cleanup:
    lcat_f32_free(&x); lcat_f32_free(&relw);
    if (bias) { free(bias->data); free(bias); }
    lcat_f32_free(&ln0); lcat_f32_free(&ln1); lcat_f32_free(&final_ln);
    lcat_f32_free(&wq); lcat_f32_free(&wk); lcat_f32_free(&wv); lcat_f32_free(&wo);
    lcat_f32_free(&wi0); lcat_f32_free(&wi1); lcat_f32_free(&wff);
    lcat_f32_free(&norm); lcat_f32_free(&q); lcat_f32_free(&k); lcat_f32_free(&v);
    lcat_f32_free(&attn); lcat_f32_free(&ao); lcat_f32_free(&norm2);
    lcat_f32_free(&h0); lcat_f32_free(&h1); lcat_f32_free(&gated); lcat_f32_free(&ffn);
    lcat_f32_free(&final);
    lcat_spiece_free(tok); free(proto); lcat_st_close(&h);
    if (!ok) lcat_f32_free(out_emb);
    return ok;
}
