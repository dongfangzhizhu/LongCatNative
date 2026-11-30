/* H2: single LongCat DiT block, native C/CUDA implementation.
 * Weight layout is documented in docs/DIT_AUDIT.md. */
#include "lcat_dit.h"
#include "lcat_cuda.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LCAT_DIT_EPS 1e-6f

static void failf(char *error, size_t size, const char *fmt, ...) {
    if (!error || !size) return;
    va_list args; va_start(args, fmt);
    vsnprintf(error, size, fmt, args);
    va_end(args);
}

/* Optional numeric debugging: set LCAT_DIT_DUMP to a directory to write
 * intermediate tensors as raw F32 so they can be diffed against ComfyUI. */
static void dump_dit(const char *name, const lcat_f32_tensor *t) {
    const char *dir = getenv("LCAT_DIT_DUMP");
    if (!dir || !t || !t->data) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    size_t n = 1;
    for (int i = 0; i < t->ndim; ++i) n *= (size_t)t->shape[i];
    fwrite(t->data, sizeof(float), n, f);
    fclose(f);
}

static int load_f32(const lcat_st_header *h, const char *name,
                    lcat_f32_tensor *out, char *error, size_t size,
                    int transpose) {
    char local[512];
    lcat_f32_tensor raw = {0};
    if (!lcat_st_read_f32(h, name, &raw, local, sizeof(local))) {
        failf(error, size, "%s: %s", name, local);
        return 0;
    }
    if (!transpose) { *out = raw; return 1; }
    int ok = lcat_f32_transpose(&raw, out);
    lcat_f32_free(&raw);
    if (!ok) failf(error, size, "%s: transpose failed", name);
    return ok;
}

/* PyTorch Linear: y = x @ W^T + b. We store W^T as a row-major F32 matrix. */
static int load_linear(const lcat_st_header *h, const char *name,
                       lcat_f32_tensor *w, lcat_f32_tensor *b,
                       char *error, size_t size) {
    if (!load_f32(h, name, w, error, size, 1)) return 0;
    char bname[512];
    size_t len = strlen(name);
    if (len > 7 && !strcmp(name + len - 7, ".weight"))
        snprintf(bname, sizeof(bname), "%.*s.bias", (int)(len - 7), name);
    else
        snprintf(bname, sizeof(bname), "%s.bias", name);
    if (!lcat_st_find(h, bname)) return 1;  /* DiT FFN linears have no bias */
    return load_f32(h, bname, b, error, size, 0);
}

static int linear_fwd(const lcat_f32_tensor *x, const lcat_f32_tensor *w,
                      const lcat_f32_tensor *b, lcat_f32_tensor *out,
                      char *error, size_t size, const char *tag) {
    lcat_f32_tensor mm = {0};
    if (!lcat_cuda_matmul_f32(x, w, &mm)) {
        failf(error, size, "%s: matmul: %s", tag, lcat_cuda_last_error());
        return 0;
    }
    if (!b || !b->data) { *out = mm; return 1; }  /* bias-free linear (FFN) */
    int ok = lcat_cuda_add_bias_f32(&mm, b->data, out);
    lcat_f32_free(&mm);
    if (!ok) failf(error, size, "%s: bias: %s", tag, lcat_cuda_last_error());
    return ok;
}

static int chunk6(const lcat_f32_tensor *t, float out[6][LCAT_DIT_DIM]) {
    if (!t || !t->data || t->shape[0] != 1 || t->shape[1] != 6 * LCAT_DIT_DIM) return 0;
    memcpy(out, t->data, sizeof(float) * 6 * LCAT_DIT_DIM);
    return 1;
}

/* M8w: the four time-embedding matrices never change, but every forward used
 * to re-open the safetensors file (fopen + full header JSON parse of ~1.5k
 * tensors) and re-read + re-transpose them, twice per forward.  Cache them;
 * 8.5 MB of host RAM total, so no release hook is needed. */
typedef struct {
    int valid;
    char path[1400];
    lcat_f32_tensor w0, b0, w2, b2;
} lcat_time_emb_cache;
static lcat_time_emb_cache g_time_emb;

static void time_emb_cache_free(void) {
    lcat_f32_free(&g_time_emb.w0); lcat_f32_free(&g_time_emb.b0);
    lcat_f32_free(&g_time_emb.w2); lcat_f32_free(&g_time_emb.b2);
    memset(&g_time_emb, 0, sizeof(g_time_emb));
}

static int time_emb_cache_enabled(void) {
    const char *e = getenv("LCAT_DIT_TIMECACHE");
    return !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
}

int lcat_dit_time_embedding(const char *model_path, float t,
                            float *out512, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!model_path || !out512) {
        failf(error, error_size, "time_embedding: bad arguments"); return 0;
    }
    lcat_st_header h;
    memset(&h, 0, sizeof(h));
    const int hit = time_emb_cache_enabled() && g_time_emb.valid &&
                    !strcmp(g_time_emb.path, model_path);
    lcat_f32_tensor *pw0, *pb0, *pw2, *pb2;
    if (hit) {
        pw0 = &g_time_emb.w0; pb0 = &g_time_emb.b0;
        pw2 = &g_time_emb.w2; pb2 = &g_time_emb.b2;
    } else {
        time_emb_cache_free();
        if (!lcat_st_open(model_path, &h, error, error_size)) return 0;
        pw0 = &g_time_emb.w0; pb0 = &g_time_emb.b0;
        pw2 = &g_time_emb.w2; pb2 = &g_time_emb.b2;
    }
    float freq[256];
    for (int i = 0; i < 128; ++i) {
        float angle = t / powf(10000.0f, (float)i / 128.0f);  /* 10000^(-i/128), ref: arange(128)/128 */
        freq[i] = cosf(angle); freq[128 + i] = sinf(angle);
    }
    lcat_f32_tensor emb = {0};
    lcat_f32_tensor a = {0}, g = {0}, z = {0};
    int ok = 0;
    emb.ndim = 2; emb.shape[0] = 1; emb.shape[1] = 256;
    emb.data = (float *)malloc(sizeof(freq));
    if (!emb.data) { failf(error, error_size, "time embedding OOM"); goto cleanup; }
    memcpy(emb.data, freq, sizeof(freq));
#define LOAD(name, var, tr) \
    do { if (!load_f32(&h, (name), &(var), error, error_size, (tr))) goto cleanup; } while (0)
    if (!hit) {
        LOAD("time_embedding.mlp.0.weight", *pw0, 1);
        LOAD("time_embedding.mlp.0.bias", *pb0, 0);
        LOAD("time_embedding.mlp.2.weight", *pw2, 1);
        LOAD("time_embedding.mlp.2.bias", *pb2, 0);
        if (time_emb_cache_enabled()) {
            snprintf(g_time_emb.path, sizeof(g_time_emb.path), "%s", model_path);
            g_time_emb.valid = 1;
        }
    }
    if (!linear_fwd(&emb, pw0, pb0, &a, error, error_size, "time.mlp.0") ||
        !lcat_cuda_silu_f32(&a, &g) ||
        !linear_fwd(&g, pw2, pb2, &z, error, error_size, "time.mlp.2")) goto cleanup;
    memcpy(out512, z.data, sizeof(float) * LCAT_DIT_ADALN);
    dump_dit("time_emb", &z);
    dump_dit("time_a", &a);
    ok = 1;
#undef LOAD
cleanup:
    lcat_f32_free(&emb);
    lcat_f32_free(&a); lcat_f32_free(&g); lcat_f32_free(&z);
    if (!hit) {
        /* With the cache on, ownership moved to g_time_emb; with it off the
         * tensors are still local and must be released here. */
        if (!g_time_emb.valid) {
            lcat_f32_free(pw0); lcat_f32_free(pb0);
            lcat_f32_free(pw2); lcat_f32_free(pb2);
        }
        lcat_st_close(&h);
    }
    return ok;
}

/* Build per-token RoPE cos/sin expanded over heads, matching LongCat's
 * 3-axis decomposition (44, 42, 42) for head_dim=128. */
static void build_rope(const int32_t *positions, int n, int heads,
                       float **cos_out, float **sin_out) {
    const int axes[3] = {44, 42, 42};
    size_t count = (size_t)n * (size_t)heads * LCAT_DIT_HEAD_DIM;
    float *cos = (float *)malloc(count * sizeof(float));
    float *sin = (float *)malloc(count * sizeof(float));
    if (!cos || !sin) { free(cos); free(sin); *cos_out = *sin_out = NULL; return; }
    for (int tok = 0; tok < n; ++tok) {
        float values[LCAT_DIT_HEAD_DIM];
        int off = 0;
        for (int a = 0; a < 3; ++a) {
            int pairs = axes[a] / 2;
            for (int j = 0; j < pairs; ++j) {
                double omega = 1.0 / pow(10000.0, (double)(2 * j) / (double)axes[a]);
                double angle = (double)positions[tok * 3 + a] * omega;
                values[off++] = cosf((float)angle);
                values[off++] = sinf((float)angle);
            }
        }
        for (int h = 0; h < heads; ++h) {
            size_t off_row = ((size_t)tok * heads + h) * LCAT_DIT_HEAD_DIM;
            memcpy(cos + off_row, values, sizeof(values));
            memcpy(sin + off_row, values, sizeof(values));
        }
    }
    *cos_out = cos; *sin_out = sin;
}

int lcat_dit_block_forward(const char *model_path, int layer,
                           const lcat_f32_tensor *x,
                           const lcat_f32_tensor *context,
                           const float *e, const int32_t *positions,
                           lcat_f32_tensor *out,
                           char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!model_path || !x || !x->data || !context || !context->data || !e ||
        !positions || !out || layer < 0 || layer >= 48) {
        failf(error, error_size, "dit_block: bad arguments"); return 0;
    }
    memset(out, 0, sizeof(*out));
    if (!lcat_cuda_runtime_available()) {
        failf(error, error_size, "%s", lcat_cuda_last_error()); return 0;
    }
    int64_t n = x->shape[0];
    if (x->ndim != 2 || x->shape[1] != LCAT_DIT_DIM || context->ndim != 2 ||
        context->shape[1] != LCAT_DIT_DIM || n <= 0 || context->shape[0] <= 0) {
        failf(error, error_size, "dit_block: unexpected input shape"); return 0;
    }
    /* Seed the residual stream with x: both gated residuals mutate out in place. */
    size_t xbytes = sizeof(float) * (size_t)n * LCAT_DIT_DIM;
    out->ndim = 2; out->shape[0] = n; out->shape[1] = LCAT_DIT_DIM;
    out->data = (float *)malloc(xbytes);
    if (!out->data) { failf(error, error_size, "dit_block: OOM"); return 0; }
    memcpy(out->data, x->data, xbytes);
    lcat_st_header h;
    if (!lcat_st_open(model_path, &h, error, error_size)) {
        lcat_f32_free(out); return 0;
    }

    char prefix[64];
    snprintf(prefix, sizeof(prefix), "blocks.%d.", layer);
    lcat_f32_tensor modw = {0}, modb = {0}, mod = {0};
    lcat_f32_tensor qw = {0}, qb = {0}, kw = {0}, kb = {0}, vw = {0}, vb = {0}, ow = {0}, ob = {0};
    lcat_f32_tensor cqw = {0}, cqb = {0}, ckw = {0}, ckb = {0}, cvw = {0}, cvb = {0}, cow = {0}, cob = {0};
    lcat_f32_tensor w1 = {0}, b1 = {0}, w2 = {0}, b2 = {0}, w3 = {0}, b3 = {0};
    lcat_f32_tensor n3g = {0}, n3b = {0}, qn = {0}, kn = {0}, cqn = {0}, ckn = {0};
    lcat_f32_tensor *tensors[] = {
        &modw, &modb, &mod, &qw, &qb, &kw, &kb, &vw, &vb, &ow, &ob,
        &cqw, &cqb, &ckw, &ckb, &cvw, &cvb, &cow, &cob,
        &w1, &b1, &w2, &b2, &w3, &b3,
        &n3g, &n3b, &qn, &kn, &cqn, &ckn
    };
    lcat_f32_tensor normed = {0}, ada = {0}, q = {0}, k = {0}, v = {0};
    lcat_f32_tensor qh = {0}, kh = {0}, qn_out = {0}, kn_out = {0}, att = {0};
    lcat_f32_tensor self_out = {0}, n3 = {0}, cq = {0}, ck = {0}, cv = {0};
    lcat_f32_tensor cqh = {0}, ckh = {0}, cqn_out = {0}, ckn_out = {0}, catt = {0};
    lcat_f32_tensor cross_out = {0}, fn = {0}, fada = {0}, h1 = {0}, h3 = {0}, gate = {0}, ff = {0};
    float *rope_cos = NULL, *rope_sin = NULL;
    int ok = 0;
    char name[256];

#define LCAT_LOAD(name_suffix, var, tr)                                        \
    do {                                                                       \
        snprintf(name, sizeof(name), "%s%s", prefix, (name_suffix));           \
        if (!load_f32(&h, name, &(var), error, error_size, (tr))) goto cleanup; \
    } while (0)
#define LCAT_CALL(call, tag)                                                   \
    do {                                                                       \
        if (!(call)) {                                                         \
            failf(error, error_size, "%s: %s", (tag), lcat_cuda_last_error()); \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

    LCAT_LOAD("modulation.1.weight", modw, 1);
    LCAT_LOAD("modulation.1.bias", modb, 0);
    {
        lcat_f32_tensor ev = {0};
        ev.ndim = 2; ev.shape[0] = 1; ev.shape[1] = LCAT_DIT_ADALN;
        ev.data = (float *)malloc(sizeof(float) * LCAT_DIT_ADALN);
        if (!ev.data) { failf(error, error_size, "dit_block: OOM"); lcat_f32_free(&ev); goto cleanup; }
        memcpy(ev.data, e, sizeof(float) * LCAT_DIT_ADALN);
        if (!linear_fwd(&ev, &modw, &modb, &mod, error, error_size, "modulation")) {
            lcat_f32_free(&ev); goto cleanup;
        }
        lcat_f32_free(&ev);
    }
    float mod6[6][LCAT_DIT_DIM];
    if (!chunk6(&mod, mod6)) { failf(error, error_size, "modulation shape"); goto cleanup; }
    dump_dit("mod", &mod);
    float *shift1 = mod6[0], *scale1 = mod6[1], *gate1 = mod6[2];
    float *shift2 = mod6[3], *scale2 = mod6[4], *gate2 = mod6[5];

    LCAT_CALL(lcat_cuda_layernorm_f32(x, NULL, NULL, LCAT_DIT_EPS, &normed), "layernorm1");
    dump_dit("normed1", &normed);
    LCAT_CALL(lcat_cuda_affine_f32(&normed, scale1, shift1, &ada), "adaLN1");
    dump_dit("ada1", &ada);

    LCAT_LOAD("self_attn.q.weight", qw, 1);  LCAT_LOAD("self_attn.q.bias", qb, 0);
    LCAT_LOAD("self_attn.k.weight", kw, 1);  LCAT_LOAD("self_attn.k.bias", kb, 0);
    LCAT_LOAD("self_attn.v.weight", vw, 1);  LCAT_LOAD("self_attn.v.bias", vb, 0);
    LCAT_LOAD("self_attn.o.weight", ow, 1);  LCAT_LOAD("self_attn.o.bias", ob, 0);
    LCAT_LOAD("self_attn.norm_q.weight", qn, 0);
    LCAT_LOAD("self_attn.norm_k.weight", kn, 0);
    if (!linear_fwd(&ada, &qw, &qb, &q, error, error_size, "self.q") ||
        !linear_fwd(&ada, &kw, &kb, &k, error, error_size, "self.k") ||
        !linear_fwd(&ada, &vw, &vb, &v, error, error_size, "self.v")) goto cleanup;

    qh = q; kh = k;
    qh.ndim = kh.ndim = v.ndim = 3;
    qh.shape[0] = kh.shape[0] = v.shape[0] = n;
    qh.shape[1] = kh.shape[1] = v.shape[1] = LCAT_DIT_HEADS;
    qh.shape[2] = kh.shape[2] = v.shape[2] = LCAT_DIT_HEAD_DIM;
    {
        int64_t flat[2] = {n * LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM};
        qh.ndim = kh.ndim = 2;
        qh.shape[0] = kh.shape[0] = flat[0];
        qh.shape[1] = kh.shape[1] = flat[1];
        LCAT_CALL(lcat_cuda_rmsnorm_f32(&qh, qn.data, &qn_out), "q norm");
        LCAT_CALL(lcat_cuda_rmsnorm_f32(&kh, kn.data, &kn_out), "k norm");
        qh.ndim = kh.ndim = 3;
        qh.shape[0] = kh.shape[0] = n;
        qh.shape[1] = kh.shape[1] = LCAT_DIT_HEADS;
        qh.shape[2] = kh.shape[2] = LCAT_DIT_HEAD_DIM;
        qn_out.ndim = kn_out.ndim = 3;
        qn_out.shape[0] = kn_out.shape[0] = n;
        qn_out.shape[1] = kn_out.shape[1] = LCAT_DIT_HEADS;
        qn_out.shape[2] = kn_out.shape[2] = LCAT_DIT_HEAD_DIM;
    }
    build_rope(positions, (int)n, LCAT_DIT_HEADS, &rope_cos, &rope_sin);
    if (!rope_cos || !rope_sin) { failf(error, error_size, "dit_block: RoPE OOM"); goto cleanup; }
    LCAT_CALL(lcat_cuda_apply_rope_f32(&qn_out, &kn_out, rope_cos, rope_sin), "rope");
    LCAT_CALL(lcat_cuda_attention_f32(&qn_out, &kn_out, &v, 0, &att), "self attention");
    att.ndim = 2; att.shape[0] = n; att.shape[1] = LCAT_DIT_DIM;
    dump_dit("self_att", &att);
    if (!linear_fwd(&att, &ow, &ob, &self_out, error, error_size, "self.o")) goto cleanup;
    dump_dit("self_out", &self_out);
    LCAT_CALL(lcat_cuda_gated_residual_f32(out, &self_out, gate1), "gate residual 1");
    dump_dit("after_attn", out);

    LCAT_LOAD("norm3.weight", n3g, 0);  LCAT_LOAD("norm3.bias", n3b, 0);
    LCAT_CALL(lcat_cuda_layernorm_f32(out, n3g.data, n3b.data, LCAT_DIT_EPS, &n3), "norm3");
    LCAT_LOAD("cross_attn.q.weight", cqw, 1);  LCAT_LOAD("cross_attn.q.bias", cqb, 0);
    LCAT_LOAD("cross_attn.k.weight", ckw, 1);  LCAT_LOAD("cross_attn.k.bias", ckb, 0);
    LCAT_LOAD("cross_attn.v.weight", cvw, 1);  LCAT_LOAD("cross_attn.v.bias", cvb, 0);
    LCAT_LOAD("cross_attn.o.weight", cow, 1);  LCAT_LOAD("cross_attn.o.bias", cob, 0);
    LCAT_LOAD("cross_attn.norm_q.weight", cqn, 0);
    LCAT_LOAD("cross_attn.norm_k.weight", ckn, 0);
    if (!linear_fwd(&n3, &cqw, &cqb, &cq, error, error_size, "cross.q") ||
        !linear_fwd(context, &ckw, &ckb, &ck, error, error_size, "cross.k") ||
        !linear_fwd(context, &cvw, &cvb, &cv, error, error_size, "cross.v")) goto cleanup;
    cqh = cq; ckh = ck;
    cqh.ndim = ckh.ndim = cv.ndim = 3;
    cqh.shape[0] = cq.shape[0];
    ckh.shape[0] = cv.shape[0] = ck.shape[0];  /* v follows k (context), not q */
    cqh.shape[1] = ckh.shape[1] = cv.shape[1] = LCAT_DIT_HEADS;
    cqh.shape[2] = ckh.shape[2] = cv.shape[2] = LCAT_DIT_HEAD_DIM;
    {
        int64_t qflat[2] = {cq.shape[0] * LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM};
        int64_t kflat[2] = {ck.shape[0] * LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM};
        cqh.ndim = 2; cqh.shape[0] = qflat[0]; cqh.shape[1] = qflat[1];
        ckh.ndim = 2; ckh.shape[0] = kflat[0]; ckh.shape[1] = kflat[1];
        LCAT_CALL(lcat_cuda_rmsnorm_f32(&cqh, cqn.data, &cqn_out), "cross q norm");
        LCAT_CALL(lcat_cuda_rmsnorm_f32(&ckh, ckn.data, &ckn_out), "cross k norm");
        cqn_out.ndim = 3; cqn_out.shape[0] = cq.shape[0]; cqn_out.shape[1] = LCAT_DIT_HEADS; cqn_out.shape[2] = LCAT_DIT_HEAD_DIM;
        ckn_out.ndim = 3; ckn_out.shape[0] = ck.shape[0]; ckn_out.shape[1] = LCAT_DIT_HEADS; ckn_out.shape[2] = LCAT_DIT_HEAD_DIM;
    }
    LCAT_CALL(lcat_cuda_attention_f32(&cqn_out, &ckn_out, &cv, 0, &catt), "cross attention");
    catt.ndim = 2; catt.shape[0] = n; catt.shape[1] = LCAT_DIT_DIM;
    if (!linear_fwd(&catt, &cow, &cob, &cross_out, error, error_size, "cross.o")) goto cleanup;
    /* x += cross_out (plain residual in ComfyUI). */
    for (int64_t i = 0; i < n * LCAT_DIT_DIM; ++i) out->data[i] += cross_out.data[i];

    LCAT_CALL(lcat_cuda_layernorm_f32(out, NULL, NULL, LCAT_DIT_EPS, &fn), "layernorm2");
    LCAT_CALL(lcat_cuda_affine_f32(&fn, scale2, shift2, &fada), "adaLN2");
    {
        char wn[256];
        snprintf(wn, sizeof(wn), "%sffn.w1.weight", prefix);
        if (!load_linear(&h, wn, &w1, &b1, error, error_size)) goto cleanup;
        snprintf(wn, sizeof(wn), "%sffn.w2.weight", prefix);
        if (!load_linear(&h, wn, &w2, &b2, error, error_size)) goto cleanup;
        snprintf(wn, sizeof(wn), "%sffn.w3.weight", prefix);
        if (!load_linear(&h, wn, &w3, &b3, error, error_size)) goto cleanup;
    }
    if (!linear_fwd(&fada, &w1, &b1, &h1, error, error_size, "ffn.w1") ||
        !linear_fwd(&fada, &w3, &b3, &h3, error, error_size, "ffn.w3") ||
        !lcat_cuda_silu_mul_f32(&h1, &h3, &gate)) goto cleanup;
    dump_dit("fada", &fada);
    dump_dit("h1", &h1);
    dump_dit("h3", &h3);
    dump_dit("ffn_gate", &gate);
    if (!linear_fwd(&gate, &w2, &b2, &ff, error, error_size, "ffn.w2")) goto cleanup;
    dump_dit("ffn_out", &ff);
    LCAT_CALL(lcat_cuda_gated_residual_f32(out, &ff, gate2), "gate residual 2");
    dump_dit("final", out);
    ok = 1;

cleanup:
    free(rope_cos); free(rope_sin);
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); ++i) lcat_f32_free(tensors[i]);
    lcat_f32_free(&normed); lcat_f32_free(&ada); lcat_f32_free(&q); lcat_f32_free(&k);
    lcat_f32_free(&v); lcat_f32_free(&qn_out); lcat_f32_free(&kn_out); lcat_f32_free(&att);
    lcat_f32_free(&self_out); lcat_f32_free(&n3); lcat_f32_free(&cq); lcat_f32_free(&ck);
    lcat_f32_free(&cv); lcat_f32_free(&cqn_out); lcat_f32_free(&ckn_out); lcat_f32_free(&catt);
    lcat_f32_free(&cross_out); lcat_f32_free(&fn); lcat_f32_free(&fada);
    lcat_f32_free(&h1); lcat_f32_free(&h3); lcat_f32_free(&gate); lcat_f32_free(&ff);
    lcat_st_close(&h);
    if (!ok) lcat_f32_free(out);
    return ok;
}
