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

#define LCAT_UMT5_HEADS   64
#define LCAT_UMT5_DIM     64
#define LCAT_UMT5_DMODEL  4096
#define LCAT_UMT5_FF      10240
#define LCAT_UMT5_LAYERS  24
#define LCAT_UMT5_BUCKETS 32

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

static int build_relative_bias(const lcat_f32_tensor *weights, int seq,
                               float **out_bias, char *error, size_t size) {
    if (!weights || weights->data == NULL) return 0;
    size_t n = (size_t)LCAT_UMT5_HEADS * (size_t)seq * (size_t)seq;
    float *bias = (float *)malloc(n * sizeof(float));
    if (!bias) { failf(error, size, "out of memory for relative bias"); return 0; }
    for (int i = 0; i < seq; ++i) {
        for (int j = 0; j < seq; ++j) {
            int bucket = relative_bucket(j - i);
            if (bucket < 0) bucket = 0;
            if (bucket >= LCAT_UMT5_BUCKETS) bucket = LCAT_UMT5_BUCKETS - 1;
            const float *row = weights->data + (size_t)bucket * LCAT_UMT5_HEADS;
            for (int h = 0; h < LCAT_UMT5_HEADS; ++h)
                bias[((size_t)h * seq + i) * seq + j] = row[h];
        }
    }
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
    lcat_f32_tensor gated = {0}, ffn = {0};
    int ok = 0;
    char local[512];

#define LCAT_LOAD(name, var)                                                   \
    do {                                                                       \
        if (!load_f32(&h, (name), &(var), error, error_size)) goto cleanup;    \
    } while (0)
#define LCAT_LOAD_LINEAR(name, var)                                            \
    do {                                                                       \
        if (!load_linear(&h, (name), &(var), error, error_size)) goto cleanup; \
    } while (0)
#define LCAT_CALL(call)                                                        \
    do {                                                                       \
        if (!(call)) {                                                         \
            failf(error, error_size, "%s: %s", #call, lcat_cuda_last_error()); \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

    if (!lcat_st_read_bytes(&h, "spiece_model", &proto, &proto_bytes,
                            error, error_size)) goto cleanup;
    if (!lcat_spiece_load(proto, proto_bytes, &tok, error, error_size)) goto cleanup;
    if (lcat_spiece_encode(tok, text, ids, mask, max_len, error, error_size) < 0) goto cleanup;

    /* Token embedding: read only the rows we need from the 1 GB ConvRot table. */
    x.ndim = 2; x.shape[0] = max_len; x.shape[1] = LCAT_UMT5_DMODEL;
    x.data = (float *)malloc((size_t)max_len * LCAT_UMT5_DMODEL * sizeof(float));
    if (!x.data) { failf(error, error_size, "out of memory for embeddings"); goto cleanup; }
    for (int i = 0; i < max_len; ++i) {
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

    LCAT_LOAD("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", relw);
    bias = (lcat_f32_tensor *)calloc(1, sizeof(lcat_f32_tensor));
    if (!bias || !build_relative_bias(&relw, max_len, &bias->data,
                                      error, error_size)) goto cleanup;
    bias->ndim = 3; bias->shape[0] = LCAT_UMT5_HEADS;
    bias->shape[1] = max_len; bias->shape[2] = max_len;
    dump_tensor("x_in", &x);
    dump_tensor("past_bias", bias);

    for (int layer = 0; layer < LCAT_UMT5_LAYERS; ++layer) {
        char name[256];
        snprintf(name, sizeof(name), "encoder.block.%d.layer.0.layer_norm.weight", layer);
        LCAT_LOAD(name, ln0);
        LCAT_CALL(lcat_cuda_rmsnorm_f32(&x, ln0.data, &norm));

        snprintf(name, sizeof(name), "encoder.block.%d.layer.0.SelfAttention.q.weight", layer);
        LCAT_LOAD_LINEAR(name, wq);
        snprintf(name, sizeof(name), "encoder.block.%d.layer.0.SelfAttention.k.weight", layer);
        LCAT_LOAD_LINEAR(name, wk);
        snprintf(name, sizeof(name), "encoder.block.%d.layer.0.SelfAttention.v.weight", layer);
        LCAT_LOAD_LINEAR(name, wv);
        LCAT_CALL(lcat_cuda_matmul_f32(&norm, &wq, &q));
        LCAT_CALL(lcat_cuda_matmul_f32(&norm, &wk, &k));
        LCAT_CALL(lcat_cuda_matmul_f32(&norm, &wv, &v));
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
        qv.shape[0] = kv.shape[0] = vv.shape[0] = max_len;
        qv.shape[1] = kv.shape[1] = vv.shape[1] = LCAT_UMT5_HEADS;
        qv.shape[2] = kv.shape[2] = vv.shape[2] = LCAT_UMT5_DIM;
        LCAT_CALL(lcat_cuda_attention_bias_f32(&qv, &kv, &vv,
                                               bias->data, mask, &attn));
        if (layer <= 1) {
            char dn[32];
            snprintf(dn, sizeof(dn), "attn%d", layer); dump_tensor(dn, &attn);
        }

        attn.ndim = 2; attn.shape[0] = max_len; attn.shape[1] = LCAT_UMT5_DMODEL;
        snprintf(name, sizeof(name), "encoder.block.%d.layer.0.SelfAttention.o.weight", layer);
        LCAT_LOAD_LINEAR(name, wo);
        LCAT_CALL(lcat_cuda_matmul_f32(&attn, &wo, &ao));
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
        LCAT_LOAD_LINEAR(name, wi0);
        snprintf(name, sizeof(name), "encoder.block.%d.layer.1.DenseReluDense.wi_1.weight", layer);
        LCAT_LOAD_LINEAR(name, wi1);
        LCAT_CALL(lcat_cuda_matmul_f32(&norm2, &wi0, &h0));
        LCAT_CALL(lcat_cuda_matmul_f32(&norm2, &wi1, &h1));
        LCAT_CALL(lcat_cuda_gelu_mul_f32(&h0, &h1, &gated));
        snprintf(name, sizeof(name), "encoder.block.%d.layer.1.DenseReluDense.wo.weight", layer);
        LCAT_LOAD_LINEAR(name, wff);
        LCAT_CALL(lcat_cuda_matmul_f32(&gated, &wff, &ffn));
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
    LCAT_CALL(lcat_cuda_rmsnorm_f32(&x, final_ln.data, out_emb));
    out_emb->ndim = 3;
    out_emb->shape[0] = 1; out_emb->shape[1] = max_len; out_emb->shape[2] = LCAT_UMT5_DMODEL;
    /* ComfyUI UMT5 uses zero_out_masked=True. */
    for (int i = 0; i < max_len; ++i) {
        if (!mask[i]) memset(out_emb->data + (size_t)i * LCAT_UMT5_DMODEL, 0,
                             LCAT_UMT5_DMODEL * sizeof(float));
    }
    ok = 1;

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
    lcat_spiece_free(tok); free(proto); lcat_st_close(&h);
    if (!ok) lcat_f32_free(out_emb);
    return ok;
}
