/* L5a: SD-VAE (AutoencoderKL) decoder, transcribed from diffusers 0.43.
 *
 * Only the decoder half is needed by MuseTalk: its UNet predicts a 4-channel
 * latent which is decoded to a 256x256 face crop. All weights are F32 in the
 * MuseTalk sd-vae safetensors; no dequantisation is involved. Convolutions use
 * im2col + the shared F32 matmul (cuBLAS SGEMM when CUDA is available), the
 * same aligned path already validated by L3's UNet.
 *
 * AutoencoderKL.decode() is `post_quant_conv(z)` *then* `decoder(z)`.  The
 * post_quant_conv 1x1 conv is a full 4x4 mix with a bias of up to 0.24 (it is
 * nothing like an identity), so decoding without it shifts the latent DC and
 * the colours of the whole crop: the face came out as a dark-blue false-colour
 * image, which the blender then pasted over the mouth.
 */
#include "lcat_sd_vae.h"
#include "lcat_cuda.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SD_MAX_WEIGHTS 320

typedef struct {
    float *data;
    int b, c, h, w;
} sd_tensor;

typedef struct {
    char name[192];
    int ndim;
    int64_t orig[4];  /* checkpoint shape: [O,I,kh,kw] conv or [O,I] linear */
    int64_t shape[4]; /* matmul shape: [K,N] (2-D) or [N] (bias/norm) */
    float *data;
    float *d_data;    /* GPU-resident weight/bias uploaded once at load */
} sd_weight;

struct lcat_sd_vae_model {
    sd_weight *w;
    int n;
};

static int sd_fail(char *error, size_t size, const char *fmt, ...) {
    if (error && size) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(error, size, fmt, ap);
        va_end(ap);
    }
    return 0;
}

static int sd_debug_enabled(void) {
    static int cached = -1;
    if (cached < 0) cached = getenv("LCAT_SD_DEBUG") ? 1 : 0;
    return cached;
}
#define SD_LOG(...) do { if (sd_debug_enabled()) fprintf(stderr, __VA_ARGS__); } while (0)

static void sd_bias_name(const char *wn, char *out, size_t size) {
    snprintf(out, size, "%s", wn);
    char *p = strstr(out, ".weight");
    if (p) memcpy(p, ".bias", 6);  /* include the terminating NUL */
}

static size_t sd_n(const sd_tensor *t) {
    return (size_t)t->b * t->c * t->h * t->w;
}

static void sd_dump(const sd_tensor *t, const char *tag) {
    const char *dir = getenv("LCAT_SD_DUMP");
    if (!dir || !*dir || !t || !t->data) return;
    char path[600];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, tag);
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    size_t n = sd_n(t);
    if (fwrite(t->data, sizeof(float), n, fp) != n)
        fprintf(stderr, "short dump %s\n", path);
    fclose(fp);
}

static sd_tensor sd_new(int b, int c, int h, int w) {
    sd_tensor t = {0};
    t.b = b; t.c = c; t.h = h; t.w = w;
    t.data = (float *)calloc((size_t)b * c * h * w, sizeof(float));
    return t;
}

static void sd_free(sd_tensor *t) {
    if (!t) return;
    free(t->data);
    memset(t, 0, sizeof(*t));
}

static const sd_weight *sd_get(const lcat_sd_vae_model *m, const char *name) {
    if (!m || !name) return NULL;
    for (int i = 0; i < m->n; ++i)
        if (!strcmp(m->w[i].name, name)) return &m->w[i];
    return NULL;
}

/* Store every 2-D/4-D weight already transposed to [K,N], so both CUDA and
 * CPU paths can use the shared A[M,K] * W[K,N] matmul unchanged. */
static int sd_store(const lcat_f32_tensor *src, const char *name,
                    lcat_sd_vae_model *m, char *error, size_t error_size) {
    if (m->n >= SD_MAX_WEIGHTS)
        return sd_fail(error, error_size, "too many SD-VAE tensors");
    sd_weight *e = &m->w[m->n];
    snprintf(e->name, sizeof(e->name), "%s", name);
    for (int i = 0; i < 4 && i < src->ndim; ++i) e->orig[i] = src->shape[i];

    if (src->ndim == 4) {
        int64_t o = src->shape[0], in = src->shape[1];
        int64_t kh = src->shape[2], kw = src->shape[3];
        int64_t k = in * kh * kw;
        e->ndim = 2; e->shape[0] = k; e->shape[1] = o;
        e->data = (float *)malloc((size_t)k * (size_t)o * sizeof(float));
        if (!e->data) return sd_fail(error, error_size, "OOM transposing %s", name);
        for (int64_t i = 0; i < in; ++i)
            for (int64_t y = 0; y < kh; ++y)
                for (int64_t x = 0; x < kw; ++x) {
                    int64_t row = (i * kh + y) * kw + x;
                    for (int64_t j = 0; j < o; ++j) {
                        int64_t si = ((j * in + i) * kh + y) * kw + x;
                        e->data[(size_t)row * (size_t)o + (size_t)j] = src->data[si];
                    }
                }
        m->n++;
        return 1;
    }
    if (src->ndim == 2) {
        int64_t o = src->shape[0], in = src->shape[1];
        e->ndim = 2; e->shape[0] = in; e->shape[1] = o;
        e->data = (float *)malloc((size_t)in * (size_t)o * sizeof(float));
        if (!e->data) return sd_fail(error, error_size, "OOM transposing %s", name);
        for (int64_t i = 0; i < in; ++i)
            for (int64_t j = 0; j < o; ++j)
                e->data[(size_t)i * (size_t)o + (size_t)j] = src->data[(size_t)j * (size_t)in + (size_t)i];
        m->n++;
        return 1;
    }
    e->ndim = src->ndim;
    for (int i = 0; i < 4 && i < src->ndim; ++i) e->shape[i] = src->shape[i];
    size_t n = 1;
    for (int i = 0; i < src->ndim; ++i) n *= (size_t)src->shape[i];
    e->data = (float *)malloc(n * sizeof(float));
    if (!e->data) return sd_fail(error, error_size, "SD-VAE weight OOM");
    memcpy(e->data, src->data, n * sizeof(float));
    m->n++;
    return 1;
}

lcat_sd_vae_model *lcat_sd_vae_load(const char *path,
                                    char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    lcat_st_header h;
    if (!path || !lcat_st_open(path, &h, error, error_size)) return NULL;
    lcat_sd_vae_model *m = (lcat_sd_vae_model *)calloc(1, sizeof(*m));
    if (!m) { lcat_st_close(&h); return NULL; }
    m->w = (sd_weight *)calloc(SD_MAX_WEIGHTS, sizeof(sd_weight));
    if (!m->w) { free(m); lcat_st_close(&h); return NULL; }

    for (size_t i = 0; i < h.tensor_count; ++i) {
        const lcat_st_tensor *t = &h.tensors[i];
        if (strncmp(t->name, "decoder.", 8) != 0 &&
            strncmp(t->name, "post_quant_conv.", 16) != 0) continue;
        lcat_f32_tensor f = {0};
        if (!lcat_st_read_f32(&h, t->name, &f, error, error_size)) goto fail;
        if (!sd_store(&f, t->name, m, error, error_size)) { lcat_f32_free(&f); goto fail; }
        lcat_f32_free(&f);
    }
    lcat_st_close(&h);
    if (m->n < 100) { sd_fail(error, error_size, "too few decoder tensors: %d", m->n); goto fail_model; }
    if (lcat_cuda_runtime_available()) {
        for (int i = 0; i < m->n; ++i) {
            sd_weight *e = &m->w[i];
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
fail_model:
    lcat_sd_vae_free(m);
    return NULL;
}

void lcat_sd_vae_free(lcat_sd_vae_model *m) {
    if (!m) return;
    for (int i = 0; i < m->n; ++i) {
        free(m->w[i].data);
        if (m->w[i].d_data) lcat_cuda_vae_dev_free(m->w[i].d_data);
    }
    lcat_cuda_release_scratch();
    free(m->w);
    free(m);
}

static int sd_matmul(const float *a, int rows, int cols, const float *wt,
                     int n, float *out, char *error, size_t error_size) {
    lcat_f32_tensor ta = {0}, tb = {0}, result = {0};
    ta.ndim = 2; ta.shape[0] = rows; ta.shape[1] = cols; ta.data = (float *)a;
    tb.ndim = 2; tb.shape[0] = cols; tb.shape[1] = n;   tb.data = (float *)wt;
    if (lcat_cuda_runtime_available()) {
        if (!lcat_cuda_matmul_f32(&ta, &tb, &result))
            return sd_fail(error, error_size, "SD-VAE matmul: %s", lcat_cuda_last_error());
    } else {
        if (!lcat_op_matmul_f32(&ta, &tb, &result))
            return sd_fail(error, error_size, "SD-VAE CPU matmul failed");
    }
    if (!result.data || result.shape[0] != rows || result.shape[1] != n) {
        lcat_f32_free(&result);
        return sd_fail(error, error_size, "SD-VAE matmul shape");
    }
    memcpy(out, result.data, (size_t)rows * n * sizeof(float));
    lcat_f32_free(&result);
    return 1;
}

/* x: [b,C,H,W] planar; weight stored as matmul-ready [C*k*k,O];
 * out: [b,O,H,W] planar. */
static int sd_conv(const lcat_sd_vae_model *m, const char *wn,
                   const sd_tensor *x, int pad, int stride, sd_tensor *out,
                   char *error, size_t error_size) {
    int k = 0;
    float *wt = NULL;
    const sd_weight *bw = sd_get(m, wn);
    if (!bw || bw->ndim != 2 || bw->orig[1] != (int64_t)x->c ||
        (bw->orig[2] != 1 && bw->orig[2] != 3) ||
        bw->orig[2] != bw->orig[3] ||
        bw->shape[0] != (int64_t)x->c * bw->orig[2] * bw->orig[3])
        return sd_fail(error, error_size, "bad conv %s", wn);
    k = (int)bw->orig[2];
    wt = bw->data;
    int O = (int)bw->shape[1], I = x->c;
    int oh = (x->h + 2 * pad - k) / stride + 1;
    int ow = (x->w + 2 * pad - k) / stride + 1;
    if (oh <= 0 || ow <= 0 || x->b != 1)
        return sd_fail(error, error_size, "conv shape %s", wn);
    char bn[256];
    sd_bias_name(wn, bn, sizeof(bn));
    const sd_weight *bias = sd_get(m, bn);
    if (bw->d_data && (!bias || bias->d_data)) {
        *out = sd_new(1, O, oh, ow);
        if (!out->data) return sd_fail(error, error_size, "conv out OOM");
        if (!lcat_cuda_conv2d_nchw_host_dev_w(x->data, 1, I, x->h, x->w,
                                              bw->d_data, bias ? bias->d_data : NULL,
                                              O, k, k, pad, stride, out->data)) {
            sd_free(out);
            return sd_fail(error, error_size, "SD-VAE conv %s: %s", wn,
                           lcat_cuda_last_error());
        }
        return 1;
    }
    int K = I * k * k;
    size_t rows = (size_t)oh * ow;
    float *col = (float *)malloc(rows * K * sizeof(float));
    float *mm = (float *)malloc(rows * O * sizeof(float));
    if (!col || !mm) { free(col); free(mm); return sd_fail(error, error_size, "conv OOM"); }
    for (int y = 0; y < oh; ++y)
        for (int px = 0; px < ow; ++px) {
            float *dst = col + ((size_t)y * ow + px) * K;
            for (int c = 0; c < I; ++c)
                for (int ky = 0; ky < k; ++ky)
                    for (int kx = 0; kx < k; ++kx) {
                        int iy = y * stride + ky - pad;
                        int ix = px * stride + kx - pad;
                        dst[(c * k + ky) * k + kx] =
                            (iy >= 0 && iy < x->h && ix >= 0 && ix < x->w)
                                ? x->data[((size_t)c * x->h + iy) * x->w + ix] : 0.0f;
                    }
        }
    int ok = sd_matmul(col, (int)rows, K, wt, O, mm, error, error_size);
    free(col);
    if (ok && bias) {
        for (size_t r = 0; r < rows; ++r)
            for (int o = 0; o < O; ++o) mm[r * O + o] += bias->data[o];
    }
    if (ok) {
        *out = sd_new(1, O, oh, ow);
        if (!out->data) { free(mm); return sd_fail(error, error_size, "conv out OOM"); }
        for (int o = 0; o < O; ++o)
            for (int y = 0; y < oh; ++y)
                for (int px = 0; px < ow; ++px)
                    out->data[((size_t)o * oh + y) * ow + px] =
                        mm[((size_t)y * ow + px) * O + o];
    }
    free(mm);
    return ok;
}

/* VAE AttnBlock q/k/v/proj are nn.Linear layers stored as [out,in].
 * Compute x[N,C] @ W^T -> [N,out], then restore planar [1,out,H,W]. */
static int sd_linear(const lcat_sd_vae_model *m, const char *wn,
                     const sd_tensor *in, sd_tensor *out,
                     char *error, size_t error_size) {
    const sd_weight *w = sd_get(m, wn);
    if (!w || w->ndim != 2 || w->shape[0] != (int64_t)in->c || in->b != 1)
        return sd_fail(error, error_size, "bad linear %s", wn);
    int C = in->c, O = (int)w->shape[1], n = in->h * in->w;
    float *col = (float *)malloc((size_t)n * (size_t)C * sizeof(float));
    float *mm = (float *)malloc((size_t)n * (size_t)O * sizeof(float));
    if (!col || !mm) { free(col); free(mm); return sd_fail(error, error_size, "linear OOM"); }
    for (int y = 0; y < in->h; ++y)
        for (int x = 0; x < in->w; ++x)
            for (int c = 0; c < C; ++c)
                col[((size_t)y * in->w + x) * C + c] =
                    in->data[((size_t)c * in->h + y) * in->w + x];
    char bn[256];
    sd_bias_name(wn, bn, sizeof(bn));
    const sd_weight *bias = sd_get(m, bn);
    if (bias && (bias->ndim != 1 || bias->shape[0] != (int64_t)O)) {
        free(col); free(mm);
        return sd_fail(error, error_size, "bad linear bias %s", bn);
    }
    int ok = 0;
    if (w->d_data && (!bias || bias->d_data)) {
        ok = lcat_cuda_matmul_host_a_dev_b(col, n, C, w->d_data,
                                           bias ? bias->d_data : NULL, O, mm);
        if (!ok) sd_fail(error, error_size, "SD-VAE linear %s: %s", wn,
                         lcat_cuda_last_error());
    } else {
        ok = sd_matmul(col, n, C, w->data, O, mm, error, error_size);
        if (ok && bias) {
            for (size_t r = 0; r < (size_t)n; ++r)
                for (int o = 0; o < O; ++o) mm[r * O + o] += bias->data[o];
        }
    }
    free(col);
    if (!ok) { free(mm); return 0; }
    *out = sd_new(1, O, in->h, in->w);
    if (!out->data) { free(mm); return sd_fail(error, error_size, "linear out OOM"); }
    for (int o = 0; o < O; ++o)
        for (int y = 0; y < in->h; ++y)
            for (int x = 0; x < in->w; ++x)
                out->data[((size_t)o * in->h + y) * in->w + x] =
                    mm[((size_t)y * in->w + x) * O + o];
    free(mm);
    return 1;
}

static void sd_silu(sd_tensor *x) {
    for (size_t i = 0; i < sd_n(x); ++i) x->data[i] = x->data[i] / (1.0f + expf(-x->data[i]));
}

static int sd_groupnorm(const sd_tensor *x, const char *gn, const char *gb,
                        const lcat_sd_vae_model *m, float eps, sd_tensor *out,
                        char *error, size_t error_size) {
    const sd_weight *gamma = sd_get(m, gn), *beta = sd_get(m, gb);
    if (!gamma || !beta || gamma->shape[0] != (int64_t)x->c)
        return sd_fail(error, error_size, "bad groupnorm %s", gn);
    *out = sd_new(x->b, x->c, x->h, x->w);
    if (!out->data) return sd_fail(error, error_size, "groupnorm OOM");
    int groups = 32, cg = x->c / groups, sp = x->h * x->w;
    for (int b = 0; b < x->b; ++b)
        for (int g = 0; g < groups; ++g) {
            size_t base = ((size_t)b * x->c + g * cg) * sp;
            double sum = 0, sq = 0;
            for (int c = 0; c < cg; ++c)
                for (int p = 0; p < sp; ++p) {
                    double v = x->data[base + (size_t)c * sp + p];
                    sum += v; sq += v * v;
                }
            double cnt = (double)cg * sp, mean = sum / cnt;
            double var = sq / cnt - mean * mean;
            double inv = 1.0 / sqrt(var + (double)eps);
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

/* diffusers ResnetBlock2D: norm1->silu->conv1->norm2->silu->conv2, plus
 * optional 1x1 conv_shortcut applied to the original input. */
static int sd_resnet(const lcat_sd_vae_model *m, const char *prefix,
                     const sd_tensor *in, sd_tensor *out,
                     char *error, size_t error_size) {
    char name[256], bias_name[256];
    sd_tensor n1 = {0}, a1 = {0}, c1 = {0}, n2 = {0}, a2 = {0}, c2 = {0}, sc = {0};
    snprintf(name, sizeof(name), "%s.norm1.weight", prefix);
    snprintf(bias_name, sizeof(bias_name), "%s.norm1.bias", prefix);
    if (!sd_groupnorm(in, name, bias_name, m, 1e-6f, &n1, error, error_size)) goto fail;
    snprintf(name, sizeof(name), "%s.norm1", prefix); sd_dump(&n1, name);
    a1 = n1; n1.data = NULL; sd_silu(&a1);
    snprintf(name, sizeof(name), "%s.silu1", prefix); sd_dump(&a1, name);
    snprintf(name, sizeof(name), "%s.conv1.weight", prefix);
    if (!sd_conv(m, name, &a1, 1, 1, &c1, error, error_size)) goto fail;
    snprintf(name, sizeof(name), "%s.conv1", prefix); sd_dump(&c1, name);
    snprintf(name, sizeof(name), "%s.norm2.weight", prefix);
    snprintf(bias_name, sizeof(bias_name), "%s.norm2.bias", prefix);
    if (!sd_groupnorm(&c1, name, bias_name, m, 1e-6f, &n2, error, error_size)) goto fail;
    snprintf(name, sizeof(name), "%s.norm2", prefix); sd_dump(&n2, name);
    a2 = n2; n2.data = NULL; sd_silu(&a2);
    snprintf(name, sizeof(name), "%s.silu2", prefix); sd_dump(&a2, name);
    snprintf(name, sizeof(name), "%s.conv2.weight", prefix);
    if (!sd_conv(m, name, &a2, 1, 1, &c2, error, error_size)) goto fail;
    snprintf(name, sizeof(name), "%s.conv2", prefix); sd_dump(&c2, name);

    const sd_weight *shortcut = NULL;
    snprintf(name, sizeof(name), "%s.conv_shortcut.weight", prefix);
    shortcut = sd_get(m, name);
    if (shortcut) {
        if (!sd_conv(m, name, in, 0, 1, &sc, error, error_size)) goto fail;
        for (size_t i = 0; i < sd_n(&sc); ++i) sc.data[i] += c2.data[i];
        sd_free(&c1); sd_free(&c2);
        *out = sc;
    } else {
        if (in->c != c2.c || in->h != c2.h || in->w != c2.w) {
            sd_free(&n1); sd_free(&a1); sd_free(&c1);
            sd_free(&n2); sd_free(&a2); sd_free(&c2);
            return sd_fail(error, error_size, "resnet residual shape %s", prefix);
        }
        for (size_t i = 0; i < sd_n(&c2); ++i) c2.data[i] += in->data[i];
        sd_free(&c1);
        *out = c2;
    }
    sd_free(&n1); sd_free(&n2);
    return 1;
fail:
    sd_free(&n1); sd_free(&a1); sd_free(&c1);
    sd_free(&n2); sd_free(&a2); sd_free(&c2); sd_free(&sc);
    return 0;
}

/* diffusers 0.43 AttnBlock (deprecated block remapped to Attention):
 * GroupNorm(32) inside Attention, q/k/v/proj nn.Linear, one head,
 * softmax(qk^T/sqrt(C)), residual add. */
static int sd_attn(const lcat_sd_vae_model *m, const char *prefix,
                   const sd_tensor *in, sd_tensor *out,
                   char *error, size_t error_size) {
    char name[256], bias_name[256];
    sd_tensor norm = {0}, qp = {0}, kp = {0}, vp = {0}, feat = {0}, proj = {0};
    float *q = NULL, *k = NULL, *v = NULL, *ctx = NULL, *logs = NULL;
    int ok = 0;

    snprintf(name, sizeof(name), "%s.group_norm.weight", prefix);
    snprintf(bias_name, sizeof(bias_name), "%s.group_norm.bias", prefix);
    if (!sd_groupnorm(in, name, bias_name, m, 1e-6f, &norm, error, error_size)) goto fail;
    snprintf(name, sizeof(name), "%s.query.weight", prefix);
    if (!sd_linear(m, name, &norm, &qp, error, error_size)) goto fail;
    snprintf(name, sizeof(name), "%s.key.weight", prefix);
    if (!sd_linear(m, name, &norm, &kp, error, error_size)) goto fail;
    snprintf(name, sizeof(name), "%s.value.weight", prefix);
    if (!sd_linear(m, name, &norm, &vp, error, error_size)) goto fail;
    SD_LOG("attn %s qkv ok\n", prefix);

    int n = qp.h * qp.w, c = qp.c;
    size_t nc = (size_t)n * (size_t)c;
    q = (float *)malloc(nc * sizeof(float));
    k = (float *)malloc(nc * sizeof(float));
    v = (float *)malloc(nc * sizeof(float));
    ctx = (float *)malloc(nc * sizeof(float));
    logs = (float *)malloc((size_t)n * n * sizeof(float));
    if (!q || !k || !v || !ctx || !logs) goto fail;
    /* planar [C,N] -> row-major [N,C] for attention. */
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < c; ++d) {
            q[(size_t)i * c + d] = qp.data[(size_t)d * n + i];
            k[(size_t)i * c + d] = kp.data[(size_t)d * n + i];
            v[(size_t)i * c + d] = vp.data[(size_t)d * n + i];
        }

    float scale = 1.0f / sqrtf((float)c);
    for (int i = 0; i < n; ++i) {
        const float *qi = q + (size_t)i * c;
        float *row = logs + (size_t)i * n;
        float mx = -INFINITY;
        for (int j = 0; j < n; ++j) {
            const float *kj = k + (size_t)j * c;
            double dot = 0;
            for (int d = 0; d < c; ++d) dot += (double)qi[d] * kj[d];
            row[j] = (float)(dot * scale);
            if (row[j] > mx) mx = row[j];
        }
        double sum = 0;
        for (int j = 0; j < n; ++j) { row[j] = expf(row[j] - mx); sum += row[j]; }
        for (int j = 0; j < n; ++j) row[j] = (float)(row[j] / sum);
        float *oi = ctx + (size_t)i * c;
        memset(oi, 0, (size_t)c * sizeof(float));
        for (int j = 0; j < n; ++j) {
            const float *vj = v + (size_t)j * c;
            float a = row[j];
            for (int d = 0; d < c; ++d) oi[d] += a * vj[d];
        }
    }
    free(logs); logs = NULL;
    SD_LOG("attn %s scores ok n=%d c=%d\n", prefix, n, c);

    feat = sd_new(1, c, qp.h, qp.w);
    if (!feat.data) goto fail;
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < c; ++d)
            feat.data[(size_t)d * n + i] = ctx[(size_t)i * c + d];
    snprintf(name, sizeof(name), "%s.proj_attn.weight", prefix);
    if (!sd_linear(m, name, &feat, &proj, error, error_size)) goto fail;
    SD_LOG("attn %s proj ok\n", prefix);
    for (size_t i = 0; i < sd_n(&proj); ++i) proj.data[i] += in->data[i];
    *out = proj; proj.data = NULL;
    ok = 1;
fail:
    free(logs); free(q); free(k); free(v); free(ctx);
    sd_free(&norm); sd_free(&qp); sd_free(&kp); sd_free(&vp);
    sd_free(&feat); sd_free(&proj);
    return ok;
}

/* nearest 2x upsample followed by a 3x3 conv */
static int sd_upsample(const lcat_sd_vae_model *m, const char *up_prefix,
                       const sd_tensor *in, sd_tensor *out,
                       char *error, size_t error_size) {
    sd_tensor big = sd_new(1, in->c, in->h * 2, in->w * 2);
    if (!big.data) return sd_fail(error, error_size, "upsample OOM");
    for (int c = 0; c < in->c; ++c)
        for (int y = 0; y < in->h; ++y)
            for (int x = 0; x < in->w; ++x) {
                float val = in->data[((size_t)c * in->h + y) * in->w + x];
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        big.data[((size_t)c * big.h + y * 2 + dy) * big.w + x * 2 + dx] = val;
            }
    char name[256];
    snprintf(name, sizeof(name), "%s.upsamplers.0.conv.weight", up_prefix);
    int ok = sd_conv(m, name, &big, 1, 1, out, error, error_size);
    sd_free(&big);
    return ok;
}

int lcat_sd_vae_decode(lcat_sd_vae_model *m, const float *latent, int batch,
                       lcat_f32_tensor *out, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!m || !latent || !out || batch != 1)
        return sd_fail(error, error_size, "SD-VAE decode: bad arguments");

    sd_tensor x = sd_new(1, 4, 32, 32);
    if (!x.data) return sd_fail(error, error_size, "SD-VAE latent OOM");
    memcpy(x.data, latent, 4 * 32 * 32 * sizeof(float));
    sd_tensor pq = {0};
    sd_tensor c1 = {0}, r0 = {0}, att = {0}, r1 = {0};
    sd_tensor up0 = {0}, up1 = {0}, up2 = {0}, up3 = {0};
    sd_tensor norm = {0}, act = {0}, conv = {0};
    int ok = 0;

    do {
        SD_LOG("decode: post_quant_conv\n");
        if (!sd_conv(m, "post_quant_conv.weight", &x, 0, 1, &pq, error, error_size)) break;
        sd_dump(&pq, "post_quant_conv");
        SD_LOG("decode: conv_in\n");
        if (!sd_conv(m, "decoder.conv_in.weight", &pq, 1, 1, &c1, error, error_size)) break;
        sd_free(&pq);
        sd_dump(&c1, "conv_in");
        SD_LOG("decode: mid res0\n");
        if (!sd_resnet(m, "decoder.mid_block.resnets.0", &c1, &r0, error, error_size)) break;
        sd_dump(&r0, "mid_res0");
        SD_LOG("decode: mid attn\n");
        if (!sd_attn(m, "decoder.mid_block.attentions.0", &r0, &att, error, error_size)) break;
        sd_dump(&att, "mid_attn");
        SD_LOG("decode: mid res1\n");
        if (!sd_resnet(m, "decoder.mid_block.resnets.1", &att, &r1, error, error_size)) break;
        sd_dump(&r1, "mid_res1");
        sd_free(&c1); sd_free(&r0); sd_free(&att);

        /* up_blocks.0/1: 3x resnet(512->512) + upsample(512->512) */
        sd_tensor a = r1; r1.data = NULL;
        sd_tensor b = {0}, c = {0};
        if (!sd_resnet(m, "decoder.up_blocks.0.resnets.0", &a, &b, error, error_size)) { sd_free(&a); break; }
        sd_free(&a);
        if (!sd_resnet(m, "decoder.up_blocks.0.resnets.1", &b, &c, error, error_size)) { sd_free(&b); break; }
        sd_free(&b);
        if (!sd_resnet(m, "decoder.up_blocks.0.resnets.2", &c, &b, error, error_size)) { sd_free(&c); break; }
        sd_free(&c);
        if (!sd_upsample(m, "decoder.up_blocks.0", &b, &up0, error, error_size)) { sd_free(&b); break; }
        sd_free(&b);
        sd_dump(&up0, "up0");
        SD_LOG("decode: up0 %dx%dx%d\n", up0.c, up0.h, up0.w);

        if (!sd_resnet(m, "decoder.up_blocks.1.resnets.0", &up0, &a, error, error_size)) break;
        if (!sd_resnet(m, "decoder.up_blocks.1.resnets.1", &a, &b, error, error_size)) { sd_free(&a); break; }
        sd_free(&a);
        if (!sd_resnet(m, "decoder.up_blocks.1.resnets.2", &b, &c, error, error_size)) { sd_free(&b); break; }
        sd_free(&b);
        if (!sd_upsample(m, "decoder.up_blocks.1", &c, &up1, error, error_size)) { sd_free(&c); break; }
        sd_free(&c);
        sd_dump(&up1, "up1");
        SD_LOG("decode: up1 %dx%dx%d\n", up1.c, up1.h, up1.w);

        /* up_blocks.2: resnet 512->256 (shortcut), then 2x 256, upsample */
        if (!sd_resnet(m, "decoder.up_blocks.2.resnets.0", &up1, &a, error, error_size)) break;
        if (!sd_resnet(m, "decoder.up_blocks.2.resnets.1", &a, &b, error, error_size)) { sd_free(&a); break; }
        sd_free(&a);
        if (!sd_resnet(m, "decoder.up_blocks.2.resnets.2", &b, &c, error, error_size)) { sd_free(&b); break; }
        sd_free(&b);
        if (!sd_upsample(m, "decoder.up_blocks.2", &c, &up2, error, error_size)) { sd_free(&c); break; }
        sd_free(&c);
        sd_dump(&up2, "up2");
        SD_LOG("decode: up2 %dx%dx%d\n", up2.c, up2.h, up2.w);

        /* up_blocks.3: resnet 256->128 (shortcut), then 2x 128, no upsample */
        if (!sd_resnet(m, "decoder.up_blocks.3.resnets.0", &up2, &a, error, error_size)) break;
        if (!sd_resnet(m, "decoder.up_blocks.3.resnets.1", &a, &b, error, error_size)) { sd_free(&a); break; }
        sd_free(&a);
        if (!sd_resnet(m, "decoder.up_blocks.3.resnets.2", &b, &up3, error, error_size)) { sd_free(&b); break; }
        sd_free(&b);
        sd_dump(&up3, "up3");
        SD_LOG("decode: up3 %dx%dx%d\n", up3.c, up3.h, up3.w);

        if (!sd_groupnorm(&up3, "decoder.conv_norm_out.weight",
                          "decoder.conv_norm_out.bias", m, 1e-6f,
                          &norm, error, error_size)) break;
        sd_dump(&norm, "conv_norm_out");
        act = norm; norm.data = NULL; sd_silu(&act);
        if (!sd_conv(m, "decoder.conv_out.weight", &act, 1, 1, &conv, error, error_size)) break;
        sd_dump(&conv, "conv_out");

        int64_t shape[4] = {1, 3, 256, 256};
        out->ndim = 4;
        for (int i = 0; i < 4; ++i) out->shape[i] = shape[i];
        out->data = conv.data;
        conv.data = NULL;
        ok = 1;
    } while (0);

    sd_free(&x); sd_free(&pq); sd_free(&c1); sd_free(&r0); sd_free(&att); sd_free(&r1);
    sd_free(&up0); sd_free(&up1); sd_free(&up2); sd_free(&up3);
    sd_free(&norm); sd_free(&act); sd_free(&conv);
    return ok;
}

int lcat_sd_vae_to_rgb24(const lcat_f32_tensor *decoded, uint8_t *rgb24,
                         size_t rgb24_size) {
    if (!decoded || !rgb24 || decoded->ndim != 4 || decoded->shape[0] <= 0 ||
        decoded->shape[1] != 3) return 0;
    int frames = (int)decoded->shape[0], h = (int)decoded->shape[2], w = (int)decoded->shape[3];
    size_t plane = (size_t)h * w, need = (size_t)frames * plane * 3;
    if (rgb24_size < need) return 0;
    for (int f = 0; f < frames; ++f)
        for (int p = 0; p < (int)plane; ++p) {
            for (int c = 0; c < 3; ++c) {
                float v = decoded->data[((size_t)f * 3 + c) * plane + p];
                v = v / 2.0f + 0.5f;
                if (v < 0.0f) v = 0.0f;
                if (v > 1.0f) v = 1.0f;
                rgb24[((size_t)f * plane + p) * 3 + c] = (uint8_t)lroundf(v * 255.0f);
            }
        }
    return 1;
}
