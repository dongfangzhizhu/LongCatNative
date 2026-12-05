/* L3: MuseTalk 1.5 UNet2DConditionModel, transcribed from diffusers 0.43.0.
 * Weight keys are loaded from the exported safetensors.  2-D Linear and 4-D
 * Conv2d weights are pre-transposed to row-major [K,N], so every matmul is
 * A[M,K] * Wt[K,N], matching lcat_cuda_matmul_f32 / lcat_op_matmul_f32.
 */
#include "lcat_musetalk.h"
#include "lcat_cuda.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MT_MAX_WEIGHTS 768
#define MT_HEADS 8

static int mt_debug_enabled(void) {
    static int cached = -1;
    if (cached < 0) cached = getenv("LCAT_MT_DEBUG") ? 1 : 0;
    return cached;
}
#define MT_LOG(...) do { if (mt_debug_enabled()) fprintf(stderr, __VA_ARGS__); } while (0)

typedef struct {
    float   *data;
    int      b, c, h, w;
} mt_tensor;

typedef struct {
    char     name[192];
    int      ndim;
    int64_t  orig[4];
    int64_t  shape[4];
    float   *data;
    float   *d_data;   /* GPU-resident weight/bias uploaded once at load */
} mt_weight;

struct lcat_musetalk_model {
    mt_weight *w;
    int n;
};

static int mt_fail(char *error, size_t size, const char *fmt, ...) {
    if (error && size) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(error, size, fmt, ap);
        va_end(ap);
    }
    return 0;
}

static size_t mt_n(const mt_tensor *t) {
    return (size_t)t->b * t->c * t->h * t->w;
}

static int mt_dump_timestep = 0;
static void mt_dump_raw(const float *data, size_t n, const char *tag) {
    const char *dir = getenv("LCAT_MT_DUMP");
    if (!dir || !*dir || !data) return;
    char path[600];
    snprintf(path, sizeof(path), "%s/%s_t%d.bin", dir, tag, mt_dump_timestep);
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    if (fwrite(data, sizeof(float), n, fp) != n) fprintf(stderr, "short dump %s\n", path);
    fclose(fp);
}
static void mt_dump(const mt_tensor *t, const char *tag) {
    const char *dir = getenv("LCAT_MT_DUMP");
    if (!dir || !*dir || !t || !t->data) return;
    char path[600];
    snprintf(path, sizeof(path), "%s/%s_t%d.bin", dir, tag, mt_dump_timestep);
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    size_t n = mt_n(t);
    if (fwrite(t->data, sizeof(float), n, fp) != n) fprintf(stderr, "short dump %s\n", path);
    fclose(fp);
}

static mt_tensor mt_new(int b, int c, int h, int w) {
    mt_tensor t = {0};
    t.b = b; t.c = c; t.h = h; t.w = w;
    t.data = (float *)calloc((size_t)b * c * h * w, sizeof(float));
    return t;
}

static void mt_free(mt_tensor *t) {
    if (!t) return;
    free(t->data);
    memset(t, 0, sizeof(*t));
}

static int mt_clone(const mt_tensor *src, mt_tensor *dst) {
    *dst = mt_new(src->b, src->c, src->h, src->w);
    if (!dst->data) return 0;
    memcpy(dst->data, src->data, mt_n(src) * sizeof(float));
    return 1;
}

static void mt_bias_name(const char *wn, char *out, size_t size) {
    snprintf(out, size, "%s", wn);
    char *p = strstr(out, ".weight");
    if (p) memcpy(p, ".bias", 6);
}

static const mt_weight *mt_get(const lcat_musetalk_model *m, const char *name) {
    if (!m || !name) return NULL;
    for (int i = 0; i < m->n; ++i)
        if (strcmp(m->w[i].name, name) == 0) return &m->w[i];
    return NULL;
}

static int mt_store(const lcat_f32_tensor *src, const char *name,
                    lcat_musetalk_model *m, char *error, size_t error_size) {
    if (m->n >= MT_MAX_WEIGHTS) return mt_fail(error, error_size, "too many UNet tensors");
    mt_weight *e = &m->w[m->n];
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->ndim = src->ndim;
    for (int i = 0; i < 4 && i < src->ndim; ++i) e->orig[i] = src->shape[i];

    if (src->ndim == 2) {
        int64_t o = src->shape[0], in = src->shape[1];
        e->ndim = 2;
        e->shape[0] = in; e->shape[1] = o;
        e->data = (float *)malloc((size_t)in * o * sizeof(float));
        if (!e->data) return mt_fail(error, error_size, "OOM transposing %s", name);
        for (int64_t i = 0; i < in; ++i)
            for (int64_t j = 0; j < o; ++j)
                e->data[i * o + j] = src->data[j * in + i];
        m->n++;
        return 1;
    }
    if (src->ndim == 4) {
        int64_t o = src->shape[0], in = src->shape[1];
        int64_t kh = src->shape[2], kw = src->shape[3];
        int64_t k = in * kh * kw;
        e->ndim = 2;
        e->shape[0] = k; e->shape[1] = o;
        e->data = (float *)malloc((size_t)k * o * sizeof(float));
        if (!e->data) return mt_fail(error, error_size, "OOM transposing %s", name);
        for (int64_t i = 0; i < in; ++i)
            for (int64_t y = 0; y < kh; ++y)
                for (int64_t x = 0; x < kw; ++x) {
                    int64_t row = (i * kh + y) * kw + x;
                    for (int64_t j = 0; j < o; ++j) {
                        int64_t src_idx = ((j * in + i) * kh + y) * kw + x;
                        e->data[row * o + j] = src->data[src_idx];
                    }
                }
        m->n++;
        return 1;
    }
    size_t count = 1;
    for (int i = 0; i < src->ndim; ++i) count *= (size_t)src->shape[i];
    e->data = (float *)malloc(count * sizeof(float));
    if (!e->data) return mt_fail(error, error_size, "OOM loading %s", name);
    memcpy(e->data, src->data, count * sizeof(float));
    for (int i = 0; i < src->ndim; ++i) e->shape[i] = src->shape[i];
    m->n++;
    return 1;
}

lcat_musetalk_model *lcat_musetalk_load(const char *path,
                                        char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!path || !*path) { mt_fail(error, error_size, "null UNet model path"); return NULL; }
    lcat_st_header h;
    memset(&h, 0, sizeof(h));
    if (!lcat_st_open(path, &h, error, error_size)) return NULL;
    lcat_musetalk_model *m = (lcat_musetalk_model *)calloc(1, sizeof(*m));
    if (!m) { lcat_st_close(&h); mt_fail(error, error_size, "model OOM"); return NULL; }
    m->w = (mt_weight *)calloc(MT_MAX_WEIGHTS, sizeof(mt_weight));
    if (!m->w) { lcat_st_close(&h); free(m); mt_fail(error, error_size, "weight table OOM"); return NULL; }
    for (size_t i = 0; i < h.tensor_count; ++i) {
        lcat_f32_tensor t = {0};
        char local[256];
        const char *name = h.tensors[i].name;
        if (!lcat_st_read_f32(&h, name, &t, local, sizeof(local))) {
            mt_fail(error, error_size, "%s: %s", name, local);
            goto fail;
        }
        int ok = mt_store(&t, name, m, error, error_size);
        lcat_f32_free(&t);
        if (!ok) goto fail;
    }
    lcat_st_close(&h);
    if (!mt_get(m, "conv_in.weight") || !mt_get(m, "time_embedding.linear_1.weight")) {
        mt_fail(error, error_size, "UNet weight keys missing");
        lcat_musetalk_free(m);
        return NULL;
    }
    if (lcat_cuda_runtime_available()) {
        for (int i = 0; i < m->n; ++i) {
            mt_weight *e = &m->w[i];
            size_t cnt = 1;
            for (int d = 0; d < e->ndim; ++d) cnt *= (size_t)e->shape[d];
            if (!cnt) continue;
            e->d_data = (float *)lcat_cuda_vae_dev_alloc(cnt * sizeof(float));
            if (e->d_data && !lcat_cuda_vae_upload(e->data, cnt * sizeof(float), e->d_data)) {
                lcat_cuda_vae_dev_free(e->d_data);
                e->d_data = NULL;
            }
        }
    }
    return m;
fail:
    lcat_st_close(&h);
    lcat_musetalk_free(m);
    return NULL;
}

void lcat_musetalk_free(lcat_musetalk_model *m) {
    if (!m) return;
    if (m->w) {
        for (int i = 0; i < m->n; ++i) {
            free(m->w[i].data);
            if (m->w[i].d_data) lcat_cuda_vae_dev_free(m->w[i].d_data);
        }
    }
    lcat_cuda_release_scratch();
    free(m->w);
    free(m);
}

static int mt_matmul(const float *a, int m, int k, const float *wt,
                     const float *bias, int n, float *out,
                     char *error, size_t error_size) {
    lcat_f32_tensor ta = {0}, tb = {0};
    ta.ndim = 2; ta.shape[0] = m;  ta.shape[1] = k; ta.data = (float *)a;
    tb.ndim = 2; tb.shape[0] = k;  tb.shape[1] = n; tb.data = (float *)wt;
    MT_LOG("matmul %d x %d x %d cuda=%d\n", m, k, n, lcat_cuda_runtime_available());
    if (lcat_cuda_runtime_available()) {
        /* lcat_cuda_matmul_f32 owns and replaces to.data; copy back to the
         * caller-owned buffer instead of trusting the pointer we passed in. */
        lcat_f32_tensor result = {0};
        if (!lcat_cuda_matmul_f32(&ta, &tb, &result))
            return mt_fail(error, error_size, "UNet matmul: %s", lcat_cuda_last_error());
        if (!result.data || result.shape[0] != m || result.shape[1] != n) {
            lcat_f32_free(&result);
            return mt_fail(error, error_size, "UNet matmul bad result shape");
        }
        memcpy(out, result.data, (size_t)m * n * sizeof(float));
        lcat_f32_free(&result);
    } else {
        lcat_f32_tensor tmp = {0};
        if (!lcat_op_matmul_f32(&ta, &tb, &tmp))
            return mt_fail(error, error_size, "UNet CPU matmul failed");
        memcpy(out, tmp.data, (size_t)m * n * sizeof(float));
        lcat_f32_free(&tmp);
    }
    if (bias) for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) out[(size_t)i * n + j] += bias[j];
    return 1;
}

static int mt_linear(const lcat_musetalk_model *model, const char *wn,
                     const char *bn, const mt_tensor *x, mt_tensor *out,
                     char *error, size_t error_size) {
    const mt_weight *w = mt_get(model, wn);
    if (!w || w->ndim != 2) return mt_fail(error, error_size, "missing linear %s", wn);
    int rows = (int)mt_n(x) / (x->c ? x->c : 1);
    int k = x->c, n = (int)w->shape[1];
    if (k != (int)w->shape[0]) return mt_fail(error, error_size, "linear shape %s", wn);
    *out = mt_new(x->b, n, x->h, x->w);
    if (!out->data) return mt_fail(error, error_size, "linear OOM %s", wn);
    const mt_weight *b = bn && *bn ? mt_get(model, bn) : NULL;
    if (w->d_data && (!b || b->d_data)) {
        if (!lcat_cuda_matmul_host_a_dev_b(x->data, rows, k, w->d_data,
                                           b ? b->d_data : NULL, n, out->data)) {
            mt_free(out);
            return mt_fail(error, error_size, "UNet linear %s: %s", wn,
                           lcat_cuda_last_error());
        }
        return 1;
    }
    if (!mt_matmul(x->data, rows, k, w->data, b ? b->data : NULL, n,
                   out->data, error, error_size)) { mt_free(out); return 0; }
    return 1;
}

static int mt_conv(const lcat_musetalk_model *model, const char *wn,
                   const mt_tensor *x, int pad, int stride, mt_tensor *out,
                   char *error, size_t error_size) {
    const mt_weight *w = mt_get(model, wn);
    if (!w || w->ndim != 2) return mt_fail(error, error_size, "missing conv %s", wn);
    int O = (int)w->orig[0], I = (int)w->orig[1];
    int kh = (int)w->orig[2], kw = (int)w->orig[3];
    if (I != x->c || (kh != 1 && kh != 3) || kw != kh)
        return mt_fail(error, error_size,
                       "conv shape %s: weight %dx%dx%dx%d vs input c=%d",
                       wn, O, I, kh, kw, x->c);
    int oh = (x->h + 2 * pad - kh) / stride + 1;
    int ow = (x->w + 2 * pad - kw) / stride + 1;
    if (oh <= 0 || ow <= 0) return mt_fail(error, error_size, "conv output shape %s", wn);
    char bn[256];
    mt_bias_name(wn, bn, sizeof(bn));
    const mt_weight *bias = mt_get(model, bn);
    *out = mt_new(x->b, O, oh, ow);
    if (!out->data) return mt_fail(error, error_size, "conv OOM %s", wn);
    if (w->d_data && (!bias || bias->d_data)) {
        if (!lcat_cuda_conv2d_nchw_host_dev_w(x->data, x->b, I, x->h, x->w,
                                              w->d_data, bias ? bias->d_data : NULL,
                                              O, kh, kw, pad, stride, out->data)) {
            mt_free(out);
            return mt_fail(error, error_size, "UNet conv %s: %s", wn,
                           lcat_cuda_last_error());
        }
        return 1;
    }
    int K = I * kh * kw;
    size_t m = (size_t)x->b * oh * ow;
    float *col = (float *)malloc(m * K * sizeof(float));
    if (!col) { mt_free(out); return mt_fail(error, error_size, "im2col OOM"); }
    for (int b = 0; b < x->b; ++b)
        for (int y = 0; y < oh; ++y)
            for (int px = 0; px < ow; ++px) {
                float *dst = col + (((size_t)b * oh + y) * ow + px) * K;
                for (int c = 0; c < I; ++c)
                    for (int ky = 0; ky < kh; ++ky)
                        for (int kx = 0; kx < kw; ++kx) {
                            int iy = y * stride + ky - pad;
                            int ix = px * stride + kx - pad;
                            float v = 0.0f;
                            if (iy >= 0 && iy < x->h && ix >= 0 && ix < x->w)
                                v = x->data[(((size_t)b * I + c) * x->h + iy) * x->w + ix];
                            dst[(c * kh + ky) * kw + kx] = v;
                        }
            }
    float *mm = (float *)malloc(m * (size_t)O * sizeof(float));
    if (!mm) { free(col); mt_free(out); return mt_fail(error, error_size, "conv matmul OOM"); }
    int ok = mt_matmul(col, (int)m, K, w->data, bias ? bias->data : NULL,
                       O, mm, error, error_size);
    free(col);
    if (ok)
        for (int bi = 0; bi < x->b; ++bi)
            for (int oy = 0; oy < oh; ++oy)
                for (int ox = 0; ox < ow; ++ox) {
                    const float *src = mm + (((size_t)bi * oh + oy) * ow + ox) * (size_t)O;
                    float *dst = out->data + (((size_t)bi * O) * oh + oy) * ow + ox;
                    for (int o = 0; o < O; ++o)
                        dst[(size_t)o * oh * ow] = src[o];
                }
    free(mm);
    if (!ok) mt_free(out);
    return ok;
}

static void mt_silu_inplace(mt_tensor *x) {
    for (size_t i = 0; i < mt_n(x); ++i) x->data[i] = x->data[i] / (1.0f + expf(-x->data[i]));
}

static void mt_add_inplace(mt_tensor *dst, const mt_tensor *src) {
    for (size_t i = 0; i < mt_n(src); ++i) dst->data[i] += src->data[i];
}

static int mt_groupnorm(const mt_tensor *x, const char *gn, const char *gb,
                        const lcat_musetalk_model *model, float eps,
                        mt_tensor *out, char *error, size_t error_size) {
    const mt_weight *gamma = mt_get(model, gn), *beta = mt_get(model, gb);
    if (!gamma || !beta || gamma->shape[0] != x->c)
        return mt_fail(error, error_size, "bad groupnorm %s", gn);
    *out = mt_new(x->b, x->c, x->h, x->w);
    if (!out->data) return mt_fail(error, error_size, "groupnorm OOM");
    int groups = 32, cg = x->c / groups, sp = x->h * x->w;
    for (int b = 0; b < x->b; ++b)
        for (int g = 0; g < groups; ++g) {
            const size_t base = ((size_t)b * x->c + g * cg) * sp;
            double sum = 0.0, sq = 0.0;
            for (int c = 0; c < cg; ++c)
                for (int p = 0; p < sp; ++p) {
                    double v = x->data[base + (size_t)c * sp + p];
                    sum += v; sq += v * v;
                }
            double cnt = (double)cg * sp, mean = sum / cnt;
            double var = sq / cnt - mean * mean;
            double inv = 1.0 / sqrt(var + eps);
            for (int c = 0; c < cg; ++c) {
                int ch = g * cg + c;
                for (int p = 0; p < sp; ++p) {
                    size_t idx = base + (size_t)c * sp + p;
                    out->data[idx] = (float)((x->data[idx] - mean) * inv) * gamma->data[ch] + beta->data[ch];
                }
            }
        }
    return 1;
}

static int mt_layernorm(const mt_tensor *x, const char *ln, const char *lb,
                        const lcat_musetalk_model *model, float eps,
                        mt_tensor *out, char *error, size_t error_size) {
    const mt_weight *gamma = mt_get(model, ln), *beta = mt_get(model, lb);
    if (!gamma || !beta || gamma->shape[0] != x->c)
        return mt_fail(error, error_size, "bad layernorm %s", ln);
    *out = mt_new(x->b, x->c, x->h, x->w);
    if (!out->data) return mt_fail(error, error_size, "layernorm OOM");
    for (int n = 0; n < x->b * x->h * x->w; ++n) {
        const float *src = x->data + (size_t)n * x->c;
        float *dst = out->data + (size_t)n * x->c;
        double sum = 0.0, sq = 0.0;
        for (int c = 0; c < x->c; ++c) { sum += src[c]; sq += (double)src[c] * src[c]; }
        double mean = sum / x->c;
        double var = sq / x->c - mean * mean;
        double inv = 1.0 / sqrt(var + eps);
        for (int c = 0; c < x->c; ++c)
            dst[c] = (float)((src[c] - mean) * inv) * gamma->data[c] + beta->data[c];
    }
    return 1;
}

static int mt_attention_core(const mt_tensor *q, const mt_tensor *k,
                             const mt_tensor *v, mt_tensor *out,
                             char *error, size_t error_size) {
    int heads = MT_HEADS, dim = q->c / heads;
    if (dim * heads != q->c || k->c != q->c || v->c != q->c)
        return mt_fail(error, error_size, "attention channel mismatch");
    *out = mt_new(q->b, q->c, q->h, q->w);
    if (!out->data) return mt_fail(error, error_size, "attention OOM");
    int sq = q->h * q->w, sk = k->h * k->w;
    if (lcat_cuda_runtime_available()) {
        for (int b = 0; b < q->b; ++b) {
            lcat_f32_tensor tq = {0}, tk = {0}, tv = {0}, to = {0};
            tq.ndim = tk.ndim = tv.ndim = to.ndim = 3;
            tq.shape[0] = to.shape[0] = sq;
            /* Cross-attention has 50 audio keys; using sq here makes the CUDA
             * wrapper upload sq*heads*dim floats from a sk-sized buffer. */
            tk.shape[0] = tv.shape[0] = sk;
            tq.shape[1] = tk.shape[1] = tv.shape[1] = to.shape[1] = heads;
            tq.shape[2] = tk.shape[2] = tv.shape[2] = to.shape[2] = dim;
            float *qh = (float *)malloc((size_t)sq * q->c * sizeof(float));
            float *kh = (float *)malloc((size_t)sk * q->c * sizeof(float));
            float *vh = (float *)malloc((size_t)sk * q->c * sizeof(float));
            if (!qh || !kh || !vh) { free(qh); free(kh); free(vh); mt_free(out); return mt_fail(error, error_size, "attention layout OOM"); }
            /* q/k/v are token-major [B,S,C] inside Transformer2DModel. */
            for (int i = 0; i < sq; ++i)
                for (int h = 0; h < heads; ++h)
                    for (int d = 0; d < dim; ++d)
                        qh[(i * heads + h) * dim + d] = q->data[((size_t)b * sq + i) * q->c + h * dim + d];
            for (int i = 0; i < sk; ++i)
                for (int h = 0; h < heads; ++h)
                    for (int d = 0; d < dim; ++d) {
                        kh[(i * heads + h) * dim + d] = k->data[((size_t)b * sk + i) * k->c + h * dim + d];
                        vh[(i * heads + h) * dim + d] = v->data[((size_t)b * sk + i) * v->c + h * dim + d];
                    }
            tq.data = qh; tk.data = kh; tv.data = vh;
            if (!lcat_cuda_attention_f32(&tq, &tk, &tv, 0, &to)) {
                free(qh); free(kh); free(vh); lcat_f32_free(&to); mt_free(out);
                return mt_fail(error, error_size, "attention: %s", lcat_cuda_last_error());
            }
            for (int i = 0; i < sq; ++i)
                for (int h = 0; h < heads; ++h)
                    for (int d = 0; d < dim; ++d)
                        out->data[((size_t)b * sq + i) * q->c + h * dim + d] =
                            to.data[(i * heads + h) * dim + d];
            free(qh); free(kh); free(vh); free(to.data);
        }
        return 1;
    }
    float scale = 1.0f / sqrtf((float)dim);
    for (int b = 0; b < q->b; ++b)
        for (int h = 0; h < heads; ++h) {
            for (int i = 0; i < sq; ++i) {
                float maxv = -INFINITY;
                for (int j = 0; j < sk; ++j) {
                    float dot = 0.0f;
                    for (int d = 0; d < dim; ++d)
                        dot += q->data[((size_t)b * sq + i) * q->c + h * dim + d] *
                               k->data[((size_t)b * sk + j) * k->c + h * dim + d];
                    dot *= scale;
                    if (dot > maxv) maxv = dot;
                }
                float den = 0.0f;
                for (int j = 0; j < sk; ++j) {
                    float dot = 0.0f;
                    for (int d = 0; d < dim; ++d)
                        dot += q->data[((size_t)b * sq + i) * q->c + h * dim + d] *
                               k->data[((size_t)b * sk + j) * k->c + h * dim + d];
                    den += expf(dot * scale - maxv);
                }
                for (int d = 0; d < dim; ++d) {
                    float acc = 0.0f;
                    for (int j = 0; j < sk; ++j) {
                        float dot = 0.0f;
                        for (int p = 0; p < dim; ++p)
                            dot += q->data[((size_t)b * sq + i) * q->c + h * dim + p] *
                                   k->data[((size_t)b * sk + j) * k->c + h * dim + p];
                        acc += expf(dot * scale - maxv) *
                               v->data[((size_t)b * sk + j) * v->c + h * dim + d];
                    }
                    out->data[((size_t)b * sq + i) * q->c + h * dim + d] = acc / den;
                }
            }
        }
    return 1;
}

static int mt_transformer2d(const lcat_musetalk_model *model, const char *prefix,
                            const mt_tensor *x, const mt_tensor *enc,
                            mt_tensor *out, char *error, size_t error_size) {
    char key[256], bn[256];
    mt_tensor nx = {0}, proj = {0}, seq = {0}, q = {0}, k = {0}, v = {0};
    mt_tensor att = {0}, attout = {0}, n2 = {0}, q2 = {0}, k2 = {0}, v2 = {0};
    mt_tensor att2 = {0}, att2out = {0}, n3 = {0}, ff = {0}, ff_act = {0}, ff2 = {0}, projout = {0};
    int ok = 0;
    snprintf(key, sizeof(key), "%s.norm.weight", prefix);
    snprintf(bn, sizeof(bn), "%s.norm.bias", prefix);
    if (!mt_groupnorm(x, key, bn, model, 1e-6f, &nx, error, error_size)) goto done;
    snprintf(key, sizeof(key), "%s.proj_in.weight", prefix);
    if (!mt_conv(model, key, &nx, 0, 1, &proj, error, error_size)) goto done;
    int S = proj.h * proj.w;
    seq = mt_new(proj.b, proj.c, S, 1);
    if (!seq.data) { mt_fail(error, error_size, "transformer seq OOM"); goto done; }
    for (int b = 0; b < proj.b; ++b)
        for (int s = 0; s < S; ++s)
            for (int c = 0; c < proj.c; ++c)
                seq.data[((size_t)b * S + s) * proj.c + c] = proj.data[((size_t)b * proj.c + c) * S + s];

    const char *tb = "transformer_blocks.0";
    snprintf(key, sizeof(key), "%s.%s.norm1.weight", prefix, tb);
    snprintf(bn, sizeof(bn), "%s.%s.norm1.bias", prefix, tb);
    if (!mt_layernorm(&seq, key, bn, model, 1e-5f, &n2, error, error_size)) goto done;
    snprintf(key, sizeof(key), "%s.%s.attn1.to_q.weight", prefix, tb);
    if (!mt_linear(model, key, "", &n2, &q, error, error_size)) goto done;
    snprintf(key, sizeof(key), "%s.%s.attn1.to_k.weight", prefix, tb);
    if (!mt_linear(model, key, "", &n2, &k, error, error_size)) goto done;
    snprintf(key, sizeof(key), "%s.%s.attn1.to_v.weight", prefix, tb);
    if (!mt_linear(model, key, "", &n2, &v, error, error_size)) goto done;
    MT_LOG("stage: self attention core (%dx%d, c=%d)\n", q.h * q.w, k.h * k.w, q.c);
    if (!mt_attention_core(&q, &k, &v, &att, error, error_size)) goto done;
    MT_LOG("stage: self attention core ok\n");
    snprintf(key, sizeof(key), "%s.%s.attn1.to_out.0.weight", prefix, tb);
    snprintf(bn, sizeof(bn), "%s.%s.attn1.to_out.0.bias", prefix, tb);
    if (!mt_linear(model, key, bn, &att, &attout, error, error_size)) goto done;
    mt_add_inplace(&seq, &attout);

    snprintf(key, sizeof(key), "%s.%s.norm2.weight", prefix, tb);
    snprintf(bn, sizeof(bn), "%s.%s.norm2.bias", prefix, tb);
    if (!mt_layernorm(&seq, key, bn, model, 1e-5f, &n2, error, error_size)) goto done;
    snprintf(key, sizeof(key), "%s.%s.attn2.to_q.weight", prefix, tb);
    if (!mt_linear(model, key, "", &n2, &q2, error, error_size)) goto done;
    snprintf(key, sizeof(key), "%s.%s.attn2.to_k.weight", prefix, tb);
    if (!mt_linear(model, key, "", enc, &k2, error, error_size)) goto done;
    snprintf(key, sizeof(key), "%s.%s.attn2.to_v.weight", prefix, tb);
    if (!mt_linear(model, key, "", enc, &v2, error, error_size)) goto done;
    MT_LOG("stage: cross attention core (%dx%d, c=%d)\n", q2.h * q2.w, k2.h * k2.w, q2.c);
    if (!mt_attention_core(&q2, &k2, &v2, &att2, error, error_size)) goto done;
    MT_LOG("stage: cross attention core ok\n");
    snprintf(key, sizeof(key), "%s.%s.attn2.to_out.0.weight", prefix, tb);
    snprintf(bn, sizeof(bn), "%s.%s.attn2.to_out.0.bias", prefix, tb);
    if (!mt_linear(model, key, bn, &att2, &att2out, error, error_size)) goto done;
    mt_add_inplace(&seq, &att2out);

    snprintf(key, sizeof(key), "%s.%s.norm3.weight", prefix, tb);
    snprintf(bn, sizeof(bn), "%s.%s.norm3.bias", prefix, tb);
    if (!mt_layernorm(&seq, key, bn, model, 1e-5f, &n3, error, error_size)) goto done;
    snprintf(key, sizeof(key), "%s.%s.ff.net.0.proj.weight", prefix, tb);
    snprintf(bn, sizeof(bn), "%s.%s.ff.net.0.proj.bias", prefix, tb);
    if (!mt_linear(model, key, bn, &n3, &ff, error, error_size)) goto done;
    {
        /* GEGLU splits the feature dimension of every token, not the flat
         * tensor: for [tokens, 2*inner], out[i,c] = a[i,c] * gelu(b[i,c]). */
        size_t tokens = (size_t)ff.b * ff.h * ff.w;
        size_t inner = (size_t)ff.c / 2;
        ff_act = mt_new(ff.b, (int)inner, ff.h, ff.w);
        if (!ff_act.data) { mt_fail(error, error_size, "GEGLU OOM"); goto done; }
        for (size_t t = 0; t < tokens; ++t) {
            const float *row = ff.data + t * (size_t)ff.c;
            float *dst = ff_act.data + t * inner;
            for (size_t c = 0; c < inner; ++c)
                dst[c] = row[c] * (0.5f * row[inner + c] *
                    (1.0f + erff(row[inner + c] * 0.7071067811865475244f)));
        }
    }
    snprintf(key, sizeof(key), "%s.%s.ff.net.2.weight", prefix, tb);
    snprintf(bn, sizeof(bn), "%s.%s.ff.net.2.bias", prefix, tb);
    if (!mt_linear(model, key, bn, &ff_act, &ff2, error, error_size)) goto done;
    mt_add_inplace(&seq, &ff2);

    *out = mt_new(seq.b, seq.c, proj.h, proj.w);
    if (!out->data) { mt_fail(error, error_size, "transformer out OOM"); goto done; }
    for (int b = 0; b < out->b; ++b)
        for (int s = 0; s < S; ++s)
            for (int c = 0; c < seq.c; ++c)
                out->data[((size_t)b * seq.c + c) * S + s] =
                    seq.data[((size_t)b * S + s) * seq.c + c];
    projout = *out;
    memset(out, 0, sizeof(*out));
    {
        mt_tensor res = {0};
        snprintf(key, sizeof(key), "%s.proj_out.weight", prefix);
        if (!mt_conv(model, key, &projout, 0, 1, &res, error, error_size)) {
            mt_free(&projout); goto done;
        }
        mt_add_inplace(&res, x);
        *out = res;
    }
    mt_free(&projout);
    ok = 1;
done:
    mt_free(&nx); mt_free(&proj); mt_free(&seq); mt_free(&q); mt_free(&k); mt_free(&v);
    mt_free(&att); mt_free(&attout); mt_free(&n2); mt_free(&q2); mt_free(&k2); mt_free(&v2);
    mt_free(&att2); mt_free(&att2out); mt_free(&n3); mt_free(&ff); mt_free(&ff_act); mt_free(&ff2);
    if (!ok) mt_free(out);
    return ok;
}

static int mt_resnet(const lcat_musetalk_model *model, const char *prefix,
                     const mt_tensor *x, const mt_tensor *temb,
                     mt_tensor *out, char *error, size_t error_size) {
    char key[256], bn[256];
    mt_tensor n1 = {0}, c1 = {0}, te = {0}, n2 = {0}, c2 = {0}, shortcut = {0};
    int ok = 0;
    snprintf(key, sizeof(key), "%s.norm1.weight", prefix);
    snprintf(bn, sizeof(bn), "%s.norm1.bias", prefix);
    if (!mt_groupnorm(x, key, bn, model, 1e-5f, &n1, error, error_size)) goto done;
    mt_silu_inplace(&n1);
    snprintf(key, sizeof(key), "%s.conv1.weight", prefix);
    if (!mt_conv(model, key, &n1, 1, 1, &c1, error, error_size)) goto done;
    snprintf(key, sizeof(key), "%s.time_emb_proj.weight", prefix);
    snprintf(bn, sizeof(bn), "%s.time_emb_proj.bias", prefix);
    if (!mt_linear(model, key, bn, temb, &te, error, error_size)) goto done;
    /* diffusers broadcasts temb, which is [1, C] for the whole batch:
     * `self.time_emb_proj(temb)[:, :, None, None]` added to h of [B, C, H, W].
     * Indexing te by the batch index of the feature map reads past the end of
     * a 1-element temb for every frame but the first (that used to inject heap
     * garbage and NaN the entire UNet output). */
    if (te.b != 1 && te.b != c1.b) {
        mt_fail(error, error_size, "resnet %s temb batch %d vs %d",
                prefix, te.b, c1.b);
        goto done;
    }
    for (int b = 0; b < c1.b; ++b) {
        const int tb = te.b == 1 ? 0 : b;
        for (int c = 0; c < c1.c; ++c)
            for (int p = 0; p < c1.h * c1.w; ++p)
                c1.data[((size_t)b * c1.c + c) * c1.h * c1.w + p] += te.data[(size_t)tb * c1.c + c];
    }
    snprintf(key, sizeof(key), "%s.norm2.weight", prefix);
    snprintf(bn, sizeof(bn), "%s.norm2.bias", prefix);
    if (!mt_groupnorm(&c1, key, bn, model, 1e-5f, &n2, error, error_size)) goto done;
    mt_silu_inplace(&n2);
    snprintf(key, sizeof(key), "%s.conv2.weight", prefix);
    if (!mt_conv(model, key, &n2, 1, 1, &c2, error, error_size)) goto done;
    snprintf(key, sizeof(key), "%s.conv_shortcut.weight", prefix);
    if (mt_get(model, key)) {
        if (!mt_conv(model, key, x, 0, 1, &shortcut, error, error_size)) goto done;
    } else if (!mt_clone(x, &shortcut)) {
        mt_fail(error, error_size, "resnet shortcut OOM"); goto done;
    }
    mt_add_inplace(&shortcut, &c2);
    *out = shortcut;
    memset(&shortcut, 0, sizeof(shortcut));
    ok = 1;
done:
    mt_free(&n1); mt_free(&c1); mt_free(&te); mt_free(&n2); mt_free(&c2); mt_free(&shortcut);
    if (!ok) mt_free(out);
    return ok;
}

static int mt_downsample(const lcat_musetalk_model *model, const char *prefix,
                         const mt_tensor *x, mt_tensor *out,
                         char *error, size_t error_size) {
    char key[256];
    snprintf(key, sizeof(key), "%s.downsamplers.0.conv.weight", prefix);
    if (!mt_get(model, key)) return mt_clone(x, out);
    return mt_conv(model, key, x, 1, 2, out, error, error_size);
}

static int mt_upsample(const lcat_musetalk_model *model, const char *prefix,
                       const mt_tensor *x, mt_tensor *out,
                       char *error, size_t error_size) {
    char key[256];
    snprintf(key, sizeof(key), "%s.upsamplers.0.conv.weight", prefix);
    if (!mt_get(model, key)) return mt_clone(x, out);
    mt_tensor up = mt_new(x->b, x->c, x->h * 2, x->w * 2);
    if (!up.data) return mt_fail(error, error_size, "upsample OOM");
    for (int b = 0; b < x->b; ++b)
        for (int c = 0; c < x->c; ++c)
            for (int y = 0; y < x->h; ++y)
                for (int px = 0; px < x->w; ++px) {
                    float v = x->data[(((size_t)b * x->c + c) * x->h + y) * x->w + px];
                    for (int dy = 0; dy < 2; ++dy)
                        for (int dx = 0; dx < 2; ++dx)
                            up.data[(((size_t)b * x->c + c) * up.h + y * 2 + dy) * up.w + px * 2 + dx] = v;
                }
    int ok = mt_conv(model, key, &up, 1, 1, out, error, error_size);
    mt_free(&up);
    return ok;
}

static void mt_timestep_embedding(int timestep, float *out) {
    const int dim = 320, half = dim / 2;
    const float max_period = 10000.0f;
    for (int i = 0; i < half; ++i) {
        float exponent = -logf(max_period) * (float)i / (float)(half - 0);
        float v = (float)timestep * expf(exponent);
        out[i] = cosf(v);
        out[half + i] = sinf(v);
    }
}

static int mt_time_embed(const lcat_musetalk_model *model, int timestep,
                         mt_tensor *emb, char *error, size_t error_size) {
    mt_tensor t0 = mt_new(1, 320, 1, 1), t1 = {0};
    if (!t0.data) return mt_fail(error, error_size, "time embedding OOM");
    {
        const mt_weight *dw = mt_get(model, "time_embedding.linear_1.weight");
        const mt_weight *db = mt_get(model, "time_embedding.linear_1.bias");
        if (dw) mt_dump_raw(dw->data, (size_t)dw->shape[0] * dw->shape[1], "time_l1_weight");
        if (db) mt_dump_raw(db->data, (size_t)db->shape[0], "time_l1_bias");
    }
    mt_timestep_embedding(timestep, t0.data);
    mt_dump(&t0, "time_sin");
    /* diffusers: time_embedding = Sequential(Linear, SiLU, Linear).
     * The raw sinusoidal vector goes straight into linear_1. */
    if (!mt_linear(model, "time_embedding.linear_1.weight",
                   "time_embedding.linear_1.bias", &t0, &t1, error, error_size)) {
        mt_free(&t0); return 0;
    }
    mt_dump(&t1, "time_l1_raw_native");
    mt_silu_inplace(&t1);
    mt_dump(&t1, "time_l1");
    int ok = mt_linear(model, "time_embedding.linear_2.weight",
                       "time_embedding.linear_2.bias", &t1, emb, error, error_size);
    mt_free(&t0); mt_free(&t1);
    return ok;
}

/* Silu(temb) is applied at the start of every ResnetBlock2D. */
static void mt_silu_copy(const mt_tensor *src, mt_tensor *dst) {
    if (!mt_clone(src, dst)) return;
    mt_silu_inplace(dst);
}

int lcat_musetalk_unet_forward(lcat_musetalk_model *model,
                               const float *sample, const float *audio,
                               int frames, int height, int width,
                               int timestep, lcat_f32_tensor *out,
                               char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!model || !sample || !audio || !out || frames <= 0 || height <= 0 || width <= 0)
        return mt_fail(error, error_size, "bad UNet arguments");
    memset(out, 0, sizeof(*out));
    mt_dump_timestep = timestep;

    mt_tensor emb = {0}, temb = {0}, x = {0}, nx = {0}, y = {0}, tmp = {0};
    mt_tensor res[16] = {0};
    int nres = 0, ok = 0;
    char key[256], probe[256];

    MT_LOG("stage: time_embed\n");
    if (!mt_time_embed(model, timestep, &emb, error, error_size)) goto done;
    mt_dump(&emb, "time_emb");
    mt_silu_copy(&emb, &temb);
    MT_LOG("stage: time_embed ok\n");

    x = mt_new(frames, LCAT_MT_IN_CHANNELS, height, width);
    if (!x.data) { mt_fail(error, error_size, "sample OOM"); goto done; }
    memcpy(x.data, sample, mt_n(&x) * sizeof(float));

    {
        mt_tensor enc = mt_new(frames, LCAT_MT_AUDIO_DIM, LCAT_MT_AUDIO_TOKENS, 1);
        if (!enc.data) { mt_fail(error, error_size, "audio OOM"); goto done; }
        for (int b = 0; b < frames; ++b)
            for (int t = 0; t < LCAT_MT_AUDIO_TOKENS; ++t)
                for (int c = 0; c < LCAT_MT_AUDIO_DIM; ++c)
                    enc.data[((size_t)b * LCAT_MT_AUDIO_TOKENS + t) * LCAT_MT_AUDIO_DIM + c] =
                        audio[((size_t)b * LCAT_MT_AUDIO_TOKENS + t) * LCAT_MT_AUDIO_DIM + c];

        MT_LOG("stage: conv_in\n");
        if (!mt_conv(model, "conv_in.weight", &x, 1, 1, &nx, error, error_size)) { mt_free(&enc); goto done; }
        if (!mt_clone(&nx, &res[nres++])) { mt_free(&enc); goto done; }
        mt_dump(&nx, "conv_in");
        MT_LOG("stage: conv_in ok\n");

        for (int d = 0; d < 4; ++d) {
            for (int r = 0; r < 2; ++r) {
                snprintf(key, sizeof(key), "down_blocks.%d.resnets.%d", d, r);
                MT_LOG("stage: %s\n", key);
                if (!mt_resnet(model, key, &nx, &temb, &y, error, error_size)) { mt_free(&enc); goto done; }
                mt_free(&nx); nx = y; memset(&y, 0, sizeof(y));
                if (d == 0) { char rtag[64]; snprintf(rtag, sizeof(rtag), "d0r%d", r); mt_dump(&nx, rtag); }
                snprintf(key, sizeof(key), "down_blocks.%d.attentions.%d", d, r);
                snprintf(probe, sizeof(probe), "%s.norm.weight", key);
                if (mt_get(model, probe)) {
                    MT_LOG("stage: %s attention\n", key);
                    if (!mt_transformer2d(model, key, &nx, &enc, &y, error, error_size)) { mt_free(&enc); goto done; }
                    mt_free(&nx); nx = y; memset(&y, 0, sizeof(y));
                    if (d == 0) { char atag[64]; snprintf(atag, sizeof(atag), "d0a%d", r); mt_dump(&nx, atag); }
                }
                if (!mt_clone(&nx, &res[nres++])) { mt_free(&enc); goto done; }
            }
            snprintf(key, sizeof(key), "down_blocks.%d", d);
            MT_LOG("stage: %s downsample\n", key);
            if (!mt_downsample(model, key, &nx, &y, error, error_size)) { mt_free(&enc); goto done; }
            if (y.h != nx.h || y.w != nx.w) {
                mt_free(&nx); nx = y; memset(&y, 0, sizeof(y));
                if (!mt_clone(&nx, &res[nres++])) { mt_free(&enc); goto done; }
            } else mt_free(&y);
            {
                char dtag[64];
                snprintf(dtag, sizeof(dtag), "down%d", d);
                mt_dump(&nx, dtag);
            }
        }

        MT_LOG("stage: mid_block.resnets.0\n");
        if (!mt_resnet(model, "mid_block.resnets.0", &nx, &temb, &y, error, error_size)) { mt_free(&enc); goto done; }
        mt_free(&nx); nx = y; memset(&y, 0, sizeof(y));
        MT_LOG("stage: mid_block.attentions.0\n");
        if (!mt_transformer2d(model, "mid_block.attentions.0", &nx, &enc, &y, error, error_size)) { mt_free(&enc); goto done; }
        mt_free(&nx); nx = y; memset(&y, 0, sizeof(y));
        MT_LOG("stage: mid_block.resnets.1\n");
        if (!mt_resnet(model, "mid_block.resnets.1", &nx, &temb, &y, error, error_size)) { mt_free(&enc); goto done; }
        mt_free(&nx); nx = y; memset(&y, 0, sizeof(y));
        mt_dump(&nx, "mid");

        for (int u = 0; u < 4; ++u) {
            for (int r = 0; r < 3; ++r) {
                MT_LOG("stage: up_blocks.%d.resnets.%d\n", u, r);
                mt_tensor skip = res[--nres];
                y = mt_new(nx.b, nx.c + skip.c, nx.h, nx.w);
                if (!y.data) { mt_free(&enc); goto done; }
                for (int b = 0; b < nx.b; ++b)
                    for (int c = 0; c < nx.c; ++c)
                        memcpy(y.data + (((size_t)b * y.c + c) * y.h * y.w),
                               nx.data + (((size_t)b * nx.c + c) * nx.h * nx.w),
                               (size_t)nx.h * nx.w * sizeof(float));
                for (int b = 0; b < skip.b; ++b)
                    for (int c = 0; c < skip.c; ++c)
                        memcpy(y.data + (((size_t)b * y.c + nx.c + c) * y.h * y.w),
                               skip.data + (((size_t)b * skip.c + c) * skip.h * skip.w),
                               (size_t)skip.h * skip.w * sizeof(float));
                /* res[] still owns skip; the final cleanup frees it once. */
                memset(&skip, 0, sizeof(skip));
                snprintf(key, sizeof(key), "up_blocks.%d.resnets.%d", u, r);
                if (!mt_resnet(model, key, &y, &temb, &tmp, error, error_size)) { mt_free(&enc); goto done; }
                mt_free(&y); memset(&y, 0, sizeof(y));
                mt_free(&nx); nx = tmp; memset(&tmp, 0, sizeof(tmp));
                snprintf(key, sizeof(key), "up_blocks.%d.attentions.%d", u, r);
                snprintf(probe, sizeof(probe), "%s.norm.weight", key);
                if (mt_get(model, probe)) {
                    MT_LOG("stage: %s attention\n", key);
                    if (!mt_transformer2d(model, key, &nx, &enc, &y, error, error_size)) { mt_free(&enc); goto done; }
                    mt_free(&nx); nx = y; memset(&y, 0, sizeof(y));
                }
            }
        snprintf(key, sizeof(key), "up_blocks.%d", u);
        MT_LOG("stage: %d upsample\n", u);
        if (!mt_upsample(model, key, &nx, &y, error, error_size)) { mt_free(&enc); goto done; }
        if (y.h != nx.h || y.w != nx.w) { mt_free(&nx); nx = y; memset(&y, 0, sizeof(y)); }
        else mt_free(&y);
        {
            char utag[64];
            snprintf(utag, sizeof(utag), "up%d", u);
            mt_dump(&nx, utag);
        }
        }
        mt_free(&enc);
    }

    MT_LOG("stage: conv_norm_out\n");
    if (!mt_groupnorm(&nx, "conv_norm_out.weight", "conv_norm_out.bias",
                      model, 1e-5f, &tmp, error, error_size)) goto done;
    mt_free(&nx); nx = tmp; memset(&tmp, 0, sizeof(tmp));
    mt_dump(&nx, "conv_norm_out");
    mt_silu_inplace(&nx);
    MT_LOG("stage: conv_out\n");
    if (!mt_conv(model, "conv_out.weight", &nx, 1, 1, &y, error, error_size)) goto done;
    mt_dump(&y, "conv_out");

    out->ndim = 4;
    out->shape[0] = frames; out->shape[1] = LCAT_MT_OUT_CHANNELS;
    out->shape[2] = height; out->shape[3] = width;
    out->data = y.data;
    memset(&y, 0, sizeof(y));
    ok = 1;

done:
    mt_free(&emb); mt_free(&temb); mt_free(&x); mt_free(&nx); mt_free(&y); mt_free(&tmp);
    for (int i = 0; i < 16; ++i) mt_free(&res[i]);
    if (!ok) lcat_f32_free(out);
    return ok;
}
