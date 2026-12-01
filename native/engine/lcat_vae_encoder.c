/* M9: Wan2.1 VAE encoder.
 *
 * Structure (dim=96, z_dim=16, dim_mult=[1,2,4,4], num_res_blocks=2,
 * temperal_downsample=[False,True,True]) read straight off the checkpoint:
 *
 *   encoder.conv1                 3  -> 96   causal k3
 *   downsamples.0,1               residual 96 -> 96   (x2)
 *   downsamples.2                 resample downsample2d
 *   downsamples.3                 residual 96 -> 192  (+1x1 shortcut)
 *   downsamples.4                 residual 192 -> 192
 *   downsamples.5                 resample downsample3d
 *   downsamples.6                 residual 192 -> 384 (+1x1 shortcut)
 *   downsamples.7                 residual 384 -> 384
 *   downsamples.8                 resample downsample3d
 *   downsamples.9,10              residual 384 -> 384 (x2)
 *   middle.0 / .1 / .2            residual, attention, residual
 *   head                          RMS_norm, SiLU, causal k3 384 -> 32
 *   conv1                         causal k1 32 -> 32, chunk(2) -> mu
 *
 * feat_cache slots are numbered in traversal order.  Only CausalConv3d layers
 * that are reached through the cached path consume a slot; the 1x1 shortcuts
 * are called as `self.shortcut(old_x)` without a cache and therefore take none.
 * A downsample3d consumes two consecutive slots (its time_conv cache and the
 * output it defers to the next chunk).
 *
 *   0        conv1
 *   1,2      downsamples.0.residual.2/.6
 *   3,4      downsamples.1.residual.2/.6
 *   -        downsamples.2 (2d resample, no slot)
 *   5,6      downsamples.3.residual.2/.6      (shortcut: no slot)
 *   7,8      downsamples.4.residual.2/.6
 *   9,10     downsamples.5 (3d resample)
 *   11,12    downsamples.6.residual.2/.6      (shortcut: no slot)
 *   13,14    downsamples.7.residual.2/.6
 *   15,16    downsamples.8 (3d resample)
 *   17,18    downsamples.9.residual.2/.6
 *   19,20    downsamples.10.residual.2/.6
 *   21,22    middle.0.residual.2/.6
 *   -        middle.1 (attention, no slot)
 *   23,24    middle.2.residual.2/.6
 *   25       head.2
 *
 * That is 26 slots, which is what a full pass advances feat_idx to (verified
 * against the reference: an abort at downsamples.5 leaves it at 11 and an
 * abort at downsamples.8 at 17). */
#include "lcat_vae_encoder.h"

#include "lcat_cuda.h"
#include "lcat_tensor.h"
#include "lcat_vae_ops.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ENC_Z_DIM 16
#define ENC_IN_CHANNELS 3
#define ENC_CACHE_SLOTS 26
#define ENC_STAGE_DIM 96

typedef struct {
    lcat_conv3d_desc desc;
    float *weight;
    float *bias;
} enc_conv;

typedef struct {
    int in, out;
    float *g0, *g1;
    enc_conv a, b, sc;
    int has_sc;
} enc_resblock;

typedef struct {
    int dim;
    float *gamma;
    enc_conv qkv, proj;
} enc_attn;

/* One feat_cache entry.  A cached convolution keeps the last two frames of its
 * input ([C,2,H,W], front-zero-filled when only one frame has been seen, which
 * is what CausalConv3d's max(0, 2 - cache_frames) front pad produces).  A
 * downsample3d keeps the last spatially downsampled frame it fed to time_conv
 * plus the output it deferred to the next chunk. */
typedef struct {
    float *frames;      /* [C,2,H,W] */
    float *tlast;       /* [C,1,H,W] */
    float *deferred;    /* [C,1,H,W] or NULL */
    int c, h, w;
} enc_slot;

struct lcat_wan21_vae_encoder {
    enc_conv conv1;             /* 3 -> 96, causal k3 */
    enc_resblock res[8];        /* downsamples 0,1,3,4,6,7,9,10 */
    enc_conv down2d;            /* downsamples.2 resample.1 */
    enc_conv down3d_a;          /* downsamples.5 resample.1 */
    enc_conv down3d_a_time;     /* downsamples.5 time_conv */
    enc_conv down3d_b;          /* downsamples.8 resample.1 */
    enc_conv down3d_b_time;     /* downsamples.8 time_conv */
    enc_resblock middle[2];     /* middle.0, middle.2 */
    enc_attn attn;              /* middle.1 */
    float *head_gamma;          /* 384 */
    enc_conv head;              /* 384 -> 32, causal k3 */
    enc_conv mu_conv;           /* VAE-level conv1: 32 -> 32, causal k1 */
    float mean[ENC_Z_DIM];
    float std[ENC_Z_DIM];
};

/* M8c/M9: the K2 kernels have device implementations; the host ones stay the
 * reference path so the alignment tests can pin them with LCAT_VAE_CPU=1. */
static int g_enc_gpu = 0;
/* M9j: LCAT_ENC_PROF=1 splits the encoder's wall time into the three things it
 * actually does -- convs (which round-trip through CUDA one call at a time),
 * norms, and host elementwise passes over the activation -- so the 41 s it
 * costs on a real job can be attributed instead of guessed at. */
static int g_enc_prof = 0;
static double g_enc_conv_ms = 0.0, g_enc_norm_ms = 0.0, g_enc_ew_ms = 0.0;
static long g_enc_conv_calls = 0;

static double enc_now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static const float ENC_MEAN[ENC_Z_DIM] = {
    -0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f,
    -0.1517f, 1.5508f, 0.4134f, -0.0715f, 0.5517f, -0.3632f,
    -0.1922f, -0.9497f, 0.2503f, -0.2921f};
static const float ENC_STD[ENC_Z_DIM] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f,
    2.6052f, 2.0743f, 3.2687f, 2.1526f, 2.8652f, 1.5579f,
    1.6382f, 1.1253f, 2.8251f, 1.9160f};

/* Residual block order inside a stage: downsamples.{0,1,3,4,6,7,9,10}. */
static const int RES_IDX[8] = {0, 1, 3, 4, 6, 7, 9, 10};
static const int RES_IN[8] = {96, 96, 96, 192, 192, 384, 384, 384};
static const int RES_OUT[8] = {96, 96, 192, 192, 384, 384, 384, 384};

static int enc_fail(char *error, size_t error_size, const char *fmt, ...) {
    va_list ap;
    if (error && error_size) {
        va_start(ap, fmt);
        vsnprintf(error, error_size, fmt, ap);
        va_end(ap);
    }
    return 0;
}

/* ------------------------------------------------------------------------ */
/* weight loading                                                           */
/* ------------------------------------------------------------------------ */

static float *read_f32(const lcat_st_header *h, const char *name,
                       uint64_t want, char *error, size_t error_size) {
    const lcat_st_tensor *st = lcat_st_find(h, name);
    lcat_f32_tensor t = {0};
    uint64_t have = st ? lcat_st_elements(st) : 0;
    if (!lcat_st_read_f32(h, name, &t, error, error_size)) {
        fprintf(stderr, "M9 read failed: %s (%s)\n", name,
                error && error_size ? error : "");
        return NULL;
    }
    if (have != want) {
        enc_fail(error, error_size, "VAE tensor %s has %llu elements, want %llu",
                 name, (unsigned long long)have, (unsigned long long)want);
        lcat_f32_free(&t);
        return NULL;
    }
    return t.data;
}

static int read_conv(const lcat_st_header *h, const char *name,
                     int in, int out, int kt, int kh, int kw,
                     enc_conv *conv, char *error, size_t error_size) {
    char tensor_name[192];
    memset(conv, 0, sizeof(*conv));
    conv->desc.in_channels = in;
    conv->desc.out_channels = out;
    conv->desc.kernel_t = kt;
    conv->desc.kernel_h = kh;
    conv->desc.kernel_w = kw;
    conv->desc.stride_t = conv->desc.stride_h = conv->desc.stride_w = 1;
    conv->desc.pad_front = kt > 1 ? 2 : 0;
    conv->desc.pad_spatial = kh > 1 ? 1 : 0;
    snprintf(tensor_name, sizeof(tensor_name), "%s.weight", name);
    conv->weight = read_f32(h, tensor_name,
                            (uint64_t)out * in * kt * kh * kw,
                            error, error_size);
    if (!conv->weight) return 0;
    snprintf(tensor_name, sizeof(tensor_name), "%s.bias", name);
    conv->bias = read_f32(h, tensor_name, (uint64_t)out, error, error_size);
    return conv->bias != NULL;
}

static int read_resblock(const lcat_st_header *h, const char *prefix,
                         int in, int out, enc_resblock *rb,
                         char *error, size_t error_size) {
    char name[224];
    memset(rb, 0, sizeof(*rb));
    rb->in = in;
    rb->out = out;
    snprintf(name, sizeof(name), "%s.residual.0.gamma", prefix);
    rb->g0 = read_f32(h, name, (uint64_t)in, error, error_size);
    if (!rb->g0) return 0;
    snprintf(name, sizeof(name), "%s.residual.2", prefix);
    if (!read_conv(h, name, in, out, 3, 3, 3, &rb->a, error, error_size)) return 0;
    snprintf(name, sizeof(name), "%s.residual.3.gamma", prefix);
    rb->g1 = read_f32(h, name, (uint64_t)out, error, error_size);
    if (!rb->g1) return 0;
    snprintf(name, sizeof(name), "%s.residual.6", prefix);
    if (!read_conv(h, name, out, out, 3, 3, 3, &rb->b, error, error_size)) return 0;
    rb->has_sc = in != out;
    if (rb->has_sc) {
        snprintf(name, sizeof(name), "%s.shortcut", prefix);
        if (!read_conv(h, name, in, out, 1, 1, 1, &rb->sc,
                       error, error_size)) return 0;
    }
    return 1;
}

static void conv_free(enc_conv *c) {
    free(c->weight);
    free(c->bias);
    memset(c, 0, sizeof(*c));
}

static void resblock_free(enc_resblock *rb) {
    free(rb->g0);
    free(rb->g1);
    conv_free(&rb->a);
    conv_free(&rb->b);
    conv_free(&rb->sc);
    memset(rb, 0, sizeof(*rb));
}

void lcat_wan21_vae_encoder_free(lcat_wan21_vae_encoder *e) {
    if (!e) return;
    conv_free(&e->conv1);
    for (int i = 0; i < 8; ++i) resblock_free(&e->res[i]);
    conv_free(&e->down2d);
    conv_free(&e->down3d_a);
    conv_free(&e->down3d_a_time);
    conv_free(&e->down3d_b);
    conv_free(&e->down3d_b_time);
    for (int i = 0; i < 2; ++i) resblock_free(&e->middle[i]);
    free(e->attn.gamma);
    conv_free(&e->attn.qkv);
    conv_free(&e->attn.proj);
    free(e->head_gamma);
    conv_free(&e->head);
    conv_free(&e->mu_conv);
    free(e);
}

lcat_wan21_vae_encoder *lcat_wan21_vae_encoder_load(const char *path,
                                                    char *error,
                                                    size_t error_size) {
    lcat_st_header h;
    lcat_wan21_vae_encoder *e = NULL;
    char name[224];
    int ok = 1;

    if (error && error_size) error[0] = 0;
    if (!path || !lcat_st_open(path, &h, error, error_size)) return NULL;
    {
        const char *force_cpu = getenv("LCAT_VAE_CPU");
        int pin_cpu = force_cpu && *force_cpu && *force_cpu != '0';
        g_enc_gpu = !pin_cpu && lcat_cuda_runtime_available();
        g_enc_prof = getenv("LCAT_ENC_PROF") != NULL;
    }
    e = (lcat_wan21_vae_encoder *)calloc(1, sizeof(*e));
    if (!e) {
        lcat_st_close(&h);
        enc_fail(error, error_size, "out of host memory (Wan2.1 VAE encoder)");
        return NULL;
    }
    for (int c = 0; c < ENC_Z_DIM; ++c) {
        e->mean[c] = ENC_MEAN[c];
        e->std[c] = ENC_STD[c];
    }

    ok = ok && read_conv(&h, "encoder.conv1", ENC_IN_CHANNELS, ENC_STAGE_DIM,
                         3, 3, 3, &e->conv1, error, error_size);
    for (int i = 0; ok && i < 8; ++i) {
        snprintf(name, sizeof(name), "encoder.downsamples.%d", RES_IDX[i]);
        ok = read_resblock(&h, name, RES_IN[i], RES_OUT[i], &e->res[i],
                           error, error_size);
    }
    /* nn.ZeroPad2d((0,1,0,1)) + Conv2d(3, stride=2) is an asymmetric pad, so
     * the descriptor keeps pad_spatial=0 and the caller materialises the pad. */
    ok = ok && read_conv(&h, "encoder.downsamples.2.resample.1", 96, 96,
                         1, 3, 3, &e->down2d, error, error_size);
    ok = ok && read_conv(&h, "encoder.downsamples.5.resample.1", 192, 192,
                         1, 3, 3, &e->down3d_a, error, error_size);
    ok = ok && read_conv(&h, "encoder.downsamples.5.time_conv", 192, 192,
                         3, 1, 1, &e->down3d_a_time, error, error_size);
    ok = ok && read_conv(&h, "encoder.downsamples.8.resample.1", 384, 384,
                         1, 3, 3, &e->down3d_b, error, error_size);
    ok = ok && read_conv(&h, "encoder.downsamples.8.time_conv", 384, 384,
                         3, 1, 1, &e->down3d_b_time, error, error_size);
    for (int i = 0; ok && i < 2; ++i) {
        snprintf(name, sizeof(name), "encoder.middle.%d", i * 2);
        ok = read_resblock(&h, name, 384, 384, &e->middle[i], error, error_size);
    }
    e->attn.dim = 384;
    e->attn.gamma = read_f32(&h, "encoder.middle.1.norm.gamma", 384,
                             error, error_size);
    ok = ok && e->attn.gamma != NULL;
    ok = ok && read_conv(&h, "encoder.middle.1.to_qkv", 384, 1152, 1, 1, 1,
                         &e->attn.qkv, error, error_size);
    ok = ok && read_conv(&h, "encoder.middle.1.proj", 384, 384, 1, 1, 1,
                         &e->attn.proj, error, error_size);
    e->head_gamma = read_f32(&h, "encoder.head.0.gamma", 384, error, error_size);
    ok = ok && e->head_gamma != NULL;
    ok = ok && read_conv(&h, "encoder.head.2", 384, 32, 3, 3, 3,
                         &e->head, error, error_size);
    ok = ok && read_conv(&h, "conv1", 32, 32, 1, 1, 1,
                         &e->mu_conv, error, error_size);
    lcat_st_close(&h);
    if (!ok) {
        lcat_wan21_vae_encoder_free(e);
        return NULL;
    }

    /* Descriptor fixups the reference makes through its own constructors. */
    e->down2d.desc.pad_spatial = 0;
    e->down2d.desc.stride_h = e->down2d.desc.stride_w = 2;
    e->down3d_a.desc.pad_spatial = 0;
    e->down3d_a.desc.stride_h = e->down3d_a.desc.stride_w = 2;
    e->down3d_b.desc.pad_spatial = 0;
    e->down3d_b.desc.stride_h = e->down3d_b.desc.stride_w = 2;
    /* CausalConv3d(..., stride=(2,1,1), padding=(0,0,0)): no front pad at all;
     * the two context frames come from the feat_cache slot instead. */
    e->down3d_a_time.desc.pad_front = 0;
    e->down3d_a_time.desc.pad_spatial = 0;
    e->down3d_a_time.desc.stride_t = 2;
    e->down3d_b_time.desc.pad_front = 0;
    e->down3d_b_time.desc.pad_spatial = 0;
    e->down3d_b_time.desc.stride_t = 2;
    return e;
}

/* ------------------------------------------------------------------------ */
/* primitives                                                               */
/* ------------------------------------------------------------------------ */

static int enc_conv3d(const lcat_conv3d_desc *d, int t, int h, int w,
                      const float *x, const float *weight, const float *bias,
                      float *out, char *error, size_t error_size) {
    if (g_enc_prof) {
        double t0 = enc_now_ms();
        int rc = g_enc_gpu
            ? (lcat_cuda_vae_conv3d_f32(d, t, h, w, x, weight, bias, out) ? 1 : 0)
            : lcat_vae_conv3d_f32(d, t, h, w, x, weight, bias, out, error, error_size);
        g_enc_conv_ms += enc_now_ms() - t0;
        g_enc_conv_calls++;
        if (!rc && g_enc_gpu)
            enc_fail(error, error_size, "vae encode conv3d (cuda): %s",
                     lcat_cuda_last_error());
        return rc;
    }
    if (g_enc_gpu) {
        if (lcat_cuda_vae_conv3d_f32(d, t, h, w, x, weight, bias, out)) return 1;
        return enc_fail(error, error_size, "vae encode conv3d (cuda): %s",
                        lcat_cuda_last_error());
    }
    return lcat_vae_conv3d_f32(d, t, h, w, x, weight, bias, out,
                               error, error_size);
}

static int enc_norm_run(const float *x, const float *gamma, int channels,
                        int t, int h, int w, float *out,
                        char *error, size_t error_size) {
    if (g_enc_prof) {
        double t0 = enc_now_ms();
        int rc = g_enc_gpu
            ? (lcat_cuda_vae_rms_norm_f32(x, gamma, channels, t, h, w, 1e-12f, out) ? 1 : 0)
            : lcat_vae_rms_norm_f32(x, gamma, channels, t, h, w, 1e-12f, out,
                                    error, error_size);
        g_enc_norm_ms += enc_now_ms() - t0;
        if (!rc && g_enc_gpu)
            enc_fail(error, error_size, "vae encode rms_norm (cuda): %s",
                     lcat_cuda_last_error());
        return rc;
    }
    if (g_enc_gpu) {
        if (lcat_cuda_vae_rms_norm_f32(x, gamma, channels, t, h, w, 1e-12f, out))
            return 1;
        return enc_fail(error, error_size, "vae encode rms_norm (cuda): %s",
                        lcat_cuda_last_error());
    }
    return lcat_vae_rms_norm_f32(x, gamma, channels, t, h, w, 1e-12f, out,
                                 error, error_size);
}

/* M9k: these two ran single-threaded over multi-GB activations and together
 * measured 11.2 s of vae_encode_prev's 30.5 s.  Both are pure per-element
 * passes, so splitting them across cores is bit-exact. */
typedef struct {
    float *x;
    const float *y;
} enc_ew_bin;

static void enc_silu_range(void *ctx, size_t begin, size_t end) {
    float *x = ((const enc_ew_bin *)ctx)->x;
    for (size_t i = begin; i < end; ++i) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

static void enc_add_range(void *ctx, size_t begin, size_t end) {
    const enc_ew_bin *b = (const enc_ew_bin *)ctx;
    for (size_t i = begin; i < end; ++i) b->x[i] += b->y[i];
}

static void silu_inplace(float *x, size_t n) {
    double t0 = g_enc_prof ? enc_now_ms() : 0.0;
    enc_ew_bin b = { x, NULL };
    lcat_vae_parallel_ew(n, enc_silu_range, &b);
    if (g_enc_prof) g_enc_ew_ms += enc_now_ms() - t0;
}

static void add_inplace(float *x, const float *y, size_t n) {
    double t0 = g_enc_prof ? enc_now_ms() : 0.0;
    enc_ew_bin b = { x, y };
    lcat_vae_parallel_ew(n, enc_add_range, &b);
    if (g_enc_prof) g_enc_ew_ms += enc_now_ms() - t0;
}

typedef struct {
    float *data;
    int c, t, h, w;
} enc_act;

static int act_alloc(enc_act *a, int c, int t, int h, int w) {
    size_t n = (size_t)c * (size_t)t * (size_t)h * (size_t)w;
    a->data = (float *)malloc(n * sizeof(float));
    a->c = c; a->t = t; a->h = h; a->w = w;
    return a->data != NULL;
}

static void act_free(enc_act *a) {
    free(a->data);
    memset(a, 0, sizeof(*a));
}

/* Grow-only slot buffer; new memory is zero-filled so an unused slot behaves
 * like the reference's None entry (two zero context frames). */
static int slot_ensure_frames(enc_slot *s, int c, int h, int w,
                              char *error, size_t error_size) {
    size_t n = (size_t)c * 2 * (size_t)h * (size_t)w;
    if (s->frames && s->c == c && s->h == h && s->w == w) return 1;
    free(s->frames);
    s->frames = (float *)calloc(n, sizeof(float));
    s->c = c; s->h = h; s->w = w;
    if (!s->frames)
        return enc_fail(error, error_size, "VAE encoder feat_cache OOM");
    return 1;
}

static int slot_ensure_plane(float **buf, size_t n, char *error,
                             size_t error_size) {
    if (*buf) return 1;
    *buf = (float *)calloc(n, sizeof(float));
    if (!*buf) return enc_fail(error, error_size, "VAE encoder feat_cache OOM");
    return 1;
}

/* Causal k3 conv whose two leading input frames come from `slot`.
 *
 * The reference builds [zeros(max(0,2-cache_frames)), cache, x] and runs the
 * convolution with no further temporal padding.  Because the zero fill always
 * lands in front, keeping the cache at a fixed two frames with front zeros is
 * bit-identical, so that is what the slot stores. */
static int conv_cached(const enc_conv *c, const float *x, int t, int h, int w,
                       enc_slot *slot, float *out,
                       char *error, size_t error_size) {
    const int ci = c->desc.in_channels;
    const size_t plane = (size_t)h * (size_t)w;
    const int te = t + 2;
    lcat_conv3d_desc d;
    float *ext;
    if (c->desc.kernel_t != 3 || c->desc.stride_t != 1) {
        return enc_fail(error, error_size,
                        "VAE encoder: cached conv must be kt=3 st=1");
    }
    if (!slot_ensure_frames(slot, ci, h, w, error, error_size)) return 0;
    ext = (float *)malloc((size_t)ci * (size_t)te * plane * sizeof(float));
    if (!ext) return enc_fail(error, error_size, "VAE encoder conv OOM");
    for (int ch = 0; ch < ci; ++ch) {
        float *dst = ext + (size_t)ch * (size_t)te * plane;
        memcpy(dst, slot->frames + (size_t)ch * 2 * plane,
               2 * plane * sizeof(float));
        memcpy(dst + 2 * plane, x + (size_t)ch * (size_t)t * plane,
               (size_t)t * plane * sizeof(float));
    }
    d = c->desc;
    d.pad_front = 0;   /* the cache supplies the padding */
    {
        int ok = enc_conv3d(&d, te, h, w, ext, c->weight, c->bias, out,
                            error, error_size);
        free(ext);
        if (!ok) return 0;
    }
    for (int ch = 0; ch < ci; ++ch) {
        float *dst = slot->frames + (size_t)ch * 2 * plane;
        if (t >= 2) {
            memcpy(dst, x + (size_t)ch * (size_t)t * plane +
                        (size_t)(t - 2) * plane,
                   2 * plane * sizeof(float));
        } else {
            memset(dst, 0, plane * sizeof(float));
            memcpy(dst + plane, x + (size_t)ch * (size_t)t * plane,
                   plane * sizeof(float));
        }
    }
    return 1;
}

/* nn.ZeroPad2d((0,1,0,1)) then Conv2d(k=3, stride=2): pad one zero column and
 * row on the right/bottom only, then a 3x3 stride-2 convolution. */
static int conv_down2d(const enc_conv *c, const float *x, int t, int h, int w,
                       float *out, char *error, size_t error_size) {
    const int ci = c->desc.in_channels;
    const int hp = h + 1, wp = w + 1;
    const size_t plane = (size_t)hp * (size_t)wp;
    float *pad = (float *)calloc((size_t)ci * (size_t)t * plane, sizeof(float));
    lcat_conv3d_desc d;
    int ok;
    if (!pad) return enc_fail(error, error_size, "VAE encoder downsample OOM");
    for (int ch = 0; ch < ci; ++ch) {
        for (int f = 0; f < t; ++f) {
            const float *src = x + ((size_t)ch * (size_t)t + (size_t)f) *
                                   (size_t)h * (size_t)w;
            float *dst = pad + ((size_t)ch * (size_t)t + (size_t)f) * plane;
            for (int y = 0; y < h; ++y)
                memcpy(dst + (size_t)y * (size_t)wp, src + (size_t)y * (size_t)w,
                       (size_t)w * sizeof(float));
        }
    }
    d = c->desc;
    d.pad_front = 0;
    d.pad_spatial = 0;
    ok = enc_conv3d(&d, t, hp, wp, pad, c->weight, c->bias, out,
                    error, error_size);
    free(pad);
    return ok;
}

static int attn_run(const enc_attn *attn, enc_act *x,
                    char *error, size_t error_size) {
    const int c = attn->dim;
    const int t = x->t, h = x->h, w = x->w;
    const size_t tokens = (size_t)h * (size_t)w;
    const size_t elems = (size_t)c * (size_t)t * tokens;
    float *normed = (float *)malloc(elems * sizeof(float));
    float *qkv = (float *)malloc(3 * elems * sizeof(float));
    float *proj_in = (float *)malloc(elems * sizeof(float));
    float *proj_out = (float *)malloc(elems * sizeof(float));
    int ok = 0;
    if (!normed || !qkv || !proj_in || !proj_out) {
        enc_fail(error, error_size, "VAE encoder attention OOM");
        goto done;
    }
    if (!enc_norm_run(x->data, attn->gamma, c, t, h, w, normed,
                      error, error_size))
        goto done;
    if (!enc_conv3d(&attn->qkv.desc, t, h, w, normed, attn->qkv.weight,
                    attn->qkv.bias, qkv, error, error_size))
        goto done;
    if (g_enc_gpu) {
        if (!lcat_cuda_vae_attention_f32(qkv, c, t, (int)tokens, proj_in)) {
            enc_fail(error, error_size, "vae encode attention (cuda): %s",
                     lcat_cuda_last_error());
            goto done;
        }
    } else {
        const float scale = 1.0f / sqrtf((float)c);
        float *q = (float *)malloc(tokens * (size_t)c * sizeof(float));
        float *k = (float *)malloc(tokens * (size_t)c * sizeof(float));
        float *v = (float *)malloc(tokens * (size_t)c * sizeof(float));
        float *probs = (float *)malloc(tokens * tokens * sizeof(float));
        if (!q || !k || !v || !probs) {
            free(q); free(k); free(v); free(probs);
            enc_fail(error, error_size, "VAE encoder attention frame OOM");
            goto done;
        }
        for (int f = 0; f < t; ++f) {
            for (int ch = 0; ch < c; ++ch) {
                const float *sq = qkv + (size_t)ch * (size_t)t * tokens +
                                  (size_t)f * tokens;
                const float *sk = qkv + ((size_t)c + (size_t)ch) *
                                        (size_t)t * tokens + (size_t)f * tokens;
                const float *sv = qkv + ((size_t)2 * c + (size_t)ch) *
                                        (size_t)t * tokens + (size_t)f * tokens;
                for (size_t i = 0; i < tokens; ++i) {
                    q[i * (size_t)c + (size_t)ch] = sq[i];
                    k[i * (size_t)c + (size_t)ch] = sk[i];
                    v[i * (size_t)c + (size_t)ch] = sv[i];
                }
            }
            for (size_t i = 0; i < tokens; ++i) {
                const float *qrow = q + i * (size_t)c;
                double max_score = -1e30;
                for (size_t j = 0; j < tokens; ++j) {
                    double dot = 0.0;
                    const float *krow = k + j * (size_t)c;
                    for (int ch = 0; ch < c; ++ch)
                        dot += (double)qrow[ch] * (double)krow[ch];
                    double score = dot * (double)scale;
                    probs[i * tokens + j] = (float)score;
                    if (score > max_score) max_score = score;
                }
                double sum = 0.0;
                for (size_t j = 0; j < tokens; ++j) {
                    double e = exp((double)probs[i * tokens + j] - max_score);
                    probs[i * tokens + j] = (float)e;
                    sum += e;
                }
                const float inv = (float)(1.0 / sum);
                float *dst = proj_in + (size_t)f * tokens + i;
                for (int ch = 0; ch < c; ++ch)
                    dst[(size_t)ch * (size_t)t * tokens] = 0.0f;
                for (size_t j = 0; j < tokens; ++j) {
                    const float weight = probs[i * tokens + j] * inv;
                    const float *vrow = v + j * (size_t)c;
                    for (int ch = 0; ch < c; ++ch)
                        dst[(size_t)ch * (size_t)t * tokens] += weight * vrow[ch];
                }
            }
        }
        free(q); free(k); free(v); free(probs);
    }
    if (!enc_conv3d(&attn->proj.desc, t, h, w, proj_in, attn->proj.weight,
                    attn->proj.bias, proj_out, error, error_size))
        goto done;
    add_inplace(x->data, proj_out, elems);
    ok = 1;
done:
    free(normed); free(qkv); free(proj_in); free(proj_out);
    return ok;
}

/* ResidualBlock.forward with the cache threaded through its two causal convs.
 * The 1x1 shortcut is called without a cache in the reference, so it takes no
 * feat_idx slot. */
static int resblock_run(const enc_resblock *rb, const enc_act *x,
                        enc_slot *slots, int *idx, enc_act *out,
                        char *error, size_t error_size) {
    const int t = x->t, h = x->h, w = x->w;
    const size_t in_elems = (size_t)rb->in * (size_t)t * (size_t)h * (size_t)w;
    const size_t out_elems = (size_t)rb->out * (size_t)t * (size_t)h * (size_t)w;
    enc_act hidden = {0}, main = {0}, shortcut = {0};
    int ok = 0;
    if (!act_alloc(&hidden, rb->in, t, h, w) ||
        !act_alloc(&main, rb->out, t, h, w) ||
        !act_alloc(&shortcut, rb->out, t, h, w)) {
        enc_fail(error, error_size, "VAE encoder resblock OOM");
        goto done;
    }
    if (rb->has_sc) {
        if (!enc_conv3d(&rb->sc.desc, t, h, w, x->data, rb->sc.weight,
                        rb->sc.bias, shortcut.data, error, error_size))
            goto done;
    } else {
        memcpy(shortcut.data, x->data, out_elems * sizeof(float));
    }
    if (!enc_norm_run(x->data, rb->g0, rb->in, t, h, w, hidden.data,
                      error, error_size))
        goto done;
    silu_inplace(hidden.data, in_elems);
    if (!conv_cached(&rb->a, hidden.data, t, h, w, &slots[(*idx)++],
                     main.data, error, error_size))
        goto done;
    if (!enc_norm_run(main.data, rb->g1, rb->out, t, h, w, main.data,
                      error, error_size))
        goto done;
    silu_inplace(main.data, out_elems);
    if (!conv_cached(&rb->b, main.data, t, h, w, &slots[(*idx)++],
                     out->data, error, error_size))
        goto done;
    add_inplace(out->data, shortcut.data, out_elems);
    ok = 1;
done:
    act_free(&hidden); act_free(&main); act_free(&shortcut);
    return ok;
}

/* Resample(mode='downsample3d').  Returns 1 when the chunk produced frames
 * (*deferred == 0) and 1 with *deferred == 1 when the reference would have
 * returned None, which aborts the whole pass for that chunk. */
static int down3d_run(const enc_conv *spatial, const enc_conv *time_conv,
                      const enc_act *x, enc_slot *slot, int final,
                      enc_act *out, int *deferred,
                      char *error, size_t error_size) {
    const int c = x->c;
    const int t = x->t;
    const int h2 = x->h / 2, w2 = x->w / 2;
    const size_t plane = (size_t)h2 * (size_t)w2;
    enc_act sp = {0};
    float *ext = NULL;
    int ok = 0;
    *deferred = 0;
    if (!act_alloc(&sp, c, t, h2, w2)) {
        enc_fail(error, error_size, "VAE encoder downsample OOM");
        return 0;
    }
    if (!conv_down2d(spatial, x->data, t, x->h, x->w, sp.data,
                     error, error_size))
        goto done;
    if (!slot->tlast) {
        if (!slot_ensure_plane(&slot->tlast, (size_t)c * plane,
                               error, error_size))
            goto done;
        /* First chunk: store and pass the spatially downsampled frames
         * through unchanged, exactly like the reference's feat_cache[idx]=x. */
        for (int ch = 0; ch < c; ++ch)
            memcpy(slot->tlast + (size_t)ch * plane,
                   sp.data + (size_t)ch * (size_t)t * plane +
                       (size_t)(t - 1) * plane,
                   plane * sizeof(float));
        *out = sp;
        memset(&sp, 0, sizeof(sp));
        return 1;
    }
    {
        const int te = t + 1;
        ext = (float *)malloc((size_t)c * (size_t)te * plane * sizeof(float));
        if (!ext) {
            enc_fail(error, error_size, "VAE encoder time_conv OOM");
            goto done;
        }
        for (int ch = 0; ch < c; ++ch) {
            float *dst = ext + (size_t)ch * (size_t)te * plane;
            memcpy(dst, slot->tlast + (size_t)ch * plane, plane * sizeof(float));
            memcpy(dst + plane, sp.data + (size_t)ch * (size_t)t * plane,
                   (size_t)t * plane * sizeof(float));
        }
    }
    {
        int ot = 0, oh = 0, ow = 0;
        lcat_vae_conv3d_shape(&time_conv->desc, t + 1, h2, w2, &ot, &oh, &ow);
        if (ot < 1) {
            enc_fail(error, error_size, "VAE encoder time_conv degenerate");
            goto done;
        }
        if (!act_alloc(out, c, ot, oh, ow)) {
            enc_fail(error, error_size, "VAE encoder time_conv OOM");
            goto done;
        }
        if (!enc_conv3d(&time_conv->desc, t + 1, h2, w2, ext, time_conv->weight,
                        time_conv->bias, out->data, error, error_size))
            goto done;
    }
    /* cache_x = x[:, :, -1:] of the spatially downsampled frames */
    for (int ch = 0; ch < c; ++ch)
        memcpy(slot->tlast + (size_t)ch * plane,
               sp.data + (size_t)ch * (size_t)t * plane +
                   (size_t)(t - 1) * plane,
               plane * sizeof(float));
    if (slot->deferred) {
        enc_act joined = {0};
        if (!act_alloc(&joined, c, out->t + 1, out->h, out->w)) {
            enc_fail(error, error_size, "VAE encoder deferred OOM");
            goto done;
        }
        for (int ch = 0; ch < c; ++ch) {
            float *dst = joined.data + (size_t)ch * (size_t)joined.t * plane;
            memcpy(dst, slot->deferred + (size_t)ch * plane,
                   plane * sizeof(float));
            memcpy(dst + plane, out->data + (size_t)ch * (size_t)out->t * plane,
                   (size_t)out->t * plane * sizeof(float));
        }
        free(slot->deferred);
        slot->deferred = NULL;
        act_free(out);
        *out = joined;
    }
    if (out->t == 1 && !final) {
        if (!slot_ensure_plane(&slot->deferred, (size_t)c * plane,
                               error, error_size))
            goto done;
        for (int ch = 0; ch < c; ++ch)
            memcpy(slot->deferred + (size_t)ch * plane,
                   out->data + (size_t)ch * (size_t)out->t * plane,
                   plane * sizeof(float));
        act_free(out);
        *deferred = 1;
        ok = 1;
        goto done;
    }
    ok = 1;
done:
    free(ext);
    act_free(&sp);
    return ok;
}

/* One chunk of Encoder3d.forward.  Returns 1 with *out filled, 0 with *deferred
 * set when a downsample3d swallowed the chunk, and -1 on error. */
static int enc_pass(lcat_wan21_vae_encoder *e, const float *x, int t,
                    int h, int w, int final, enc_slot *slots,
                    enc_act *out, int *deferred,
                    char *error, size_t error_size) {
    int idx = 0;
    int h2, w2;
    enc_act cur = {0};
    *deferred = 0;
    if (!act_alloc(&cur, ENC_STAGE_DIM, t, h, w)) {
        enc_fail(error, error_size, "VAE encoder OOM");
        return -1;
    }
    if (!conv_cached(&e->conv1, x, t, h, w, &slots[idx++], cur.data,
                     error, error_size))
        goto fail;
    for (int i = 0; i < 2; ++i) {
        enc_act next = {0};
        if (!act_alloc(&next, e->res[i].out, t, h, w)) goto oom;
        if (!resblock_run(&e->res[i], &cur, slots, &idx, &next,
                          error, error_size)) {
            act_free(&next);
            goto fail;
        }
        act_free(&cur);
        cur = next;
    }
    /* downsamples.2: spatial only */
    h2 = h / 2;
    w2 = w / 2;
    {
        enc_act next = {0};
        if (!act_alloc(&next, e->down2d.desc.out_channels, t, h2, w2))
            goto oom;
        if (!conv_down2d(&e->down2d, cur.data, t, h, w, next.data,
                         error, error_size)) {
            act_free(&next);
            goto fail;
        }
        act_free(&cur);
        cur = next;
        h = h2; w = w2;
    }
    for (int i = 2; i < 4; ++i) {
        enc_act next = {0};
        if (!act_alloc(&next, e->res[i].out, t, h, w)) goto oom;
        if (!resblock_run(&e->res[i], &cur, slots, &idx, &next,
                          error, error_size)) {
            act_free(&next);
            goto fail;
        }
        act_free(&cur);
        cur = next;
    }
    {
        enc_act next = {0};
        int def = 0;
        if (!down3d_run(&e->down3d_a, &e->down3d_a_time, &cur, &slots[idx],
                        final, &next, &def, error, error_size)) {
            act_free(&next);
            goto fail;
        }
        idx += 2;
        act_free(&cur);
        if (def) { act_free(&next); *deferred = 1; return 0; }
        cur = next;
        t = cur.t; h = cur.h; w = cur.w;
    }
    for (int i = 4; i < 6; ++i) {
        enc_act next = {0};
        if (!act_alloc(&next, e->res[i].out, t, h, w)) goto oom;
        if (!resblock_run(&e->res[i], &cur, slots, &idx, &next,
                          error, error_size)) {
            act_free(&next);
            goto fail;
        }
        act_free(&cur);
        cur = next;
    }
    {
        enc_act next = {0};
        int def = 0;
        if (!down3d_run(&e->down3d_b, &e->down3d_b_time, &cur, &slots[idx],
                        final, &next, &def, error, error_size)) {
            act_free(&next);
            goto fail;
        }
        idx += 2;
        act_free(&cur);
        if (def) { act_free(&next); *deferred = 1; return 0; }
        cur = next;
        t = cur.t; h = cur.h; w = cur.w;
    }
    for (int i = 6; i < 8; ++i) {
        enc_act next = {0};
        if (!act_alloc(&next, e->res[i].out, t, h, w)) goto oom;
        if (!resblock_run(&e->res[i], &cur, slots, &idx, &next,
                          error, error_size)) {
            act_free(&next);
            goto fail;
        }
        act_free(&cur);
        cur = next;
    }
    for (int i = 0; i < 2; ++i) {
        enc_act next = {0};
        if (!act_alloc(&next, 384, t, h, w)) goto oom;
        if (!resblock_run(&e->middle[i], &cur, slots, &idx, &next,
                          error, error_size)) {
            act_free(&next);
            goto fail;
        }
        act_free(&cur);
        cur = next;
        if (i == 0) {
            if (!attn_run(&e->attn, &cur, error, error_size)) goto fail;
        }
    }
    {
        /* head: RMS_norm(images=False) over 384 channels, SiLU, causal k3 */
        const size_t elems = (size_t)384 * (size_t)t * (size_t)h * (size_t)w;
        enc_act normed = {0}, out32 = {0};
        if (!act_alloc(&normed, 384, t, h, w)) goto oom;
        if (!enc_norm_run(cur.data, e->head_gamma, 384, t, h, w, normed.data,
                          error, error_size)) {
            act_free(&normed);
            goto fail;
        }
        silu_inplace(normed.data, elems);
        if (!act_alloc(&out32, 32, t, h, w)) {
            act_free(&normed);
            goto oom;
        }
        if (!conv_cached(&e->head, normed.data, t, h, w, &slots[idx++],
                         out32.data, error, error_size)) {
            act_free(&normed);
            act_free(&out32);
            goto fail;
        }
        act_free(&normed);
        act_free(&cur);
        cur = out32;
    }
    *out = cur;
    return 1;
oom:
    enc_fail(error, error_size, "VAE encoder OOM");
fail:
    act_free(&cur);
    return -1;
}

/* ------------------------------------------------------------------------ */
/* public entry points                                                      */
/* ------------------------------------------------------------------------ */

void lcat_wan21_vae_encode_shape(int t, int h, int w,
                                 int *out_t, int *out_h, int *out_w) {
    int used = 1 + ((t - 1) / 4) * 4;
    if (out_t) *out_t = 1 + (used - 1) / 4;
    if (out_h) *out_h = h / 8;
    if (out_w) *out_w = w / 8;
}

static void slot_free(enc_slot *s) {
    free(s->frames);
    free(s->tlast);
    free(s->deferred);
    memset(s, 0, sizeof(*s));
}

int lcat_wan21_vae_encode(lcat_wan21_vae_encoder *e,
                          const float *x, int t, int h, int w,
                          float *out, char *error, size_t error_size) {
    enc_slot slots[ENC_CACHE_SLOTS];
    float *acc = NULL;
    int acc_t = 0, acc_c = 0, acc_h = 0, acc_w = 0;
    float *chunk = NULL;
    int used, iter, ok = 0;

    if (error && error_size) error[0] = 0;
    if (!e || !x || !out || t < 1 || h < 8 || w < 8) {
        return enc_fail(error, error_size, "vae_encode: bad arguments");
    }
    memset(slots, 0, sizeof(slots));
    used = 1 + ((t - 1) / 4) * 4;
    iter = 1 + (used - 1) / 2;
    if (g_enc_prof) {
        g_enc_conv_ms = g_enc_norm_ms = g_enc_ew_ms = 0.0;
        g_enc_conv_calls = 0;
        lcat_cuda_xfer_stat_reset();
        fprintf(stderr, "enc-prof t=%d h=%d w=%d passes=%d\n", t, h, w, iter);
        fflush(stderr);
    }

    for (int i = 0; i < iter; ++i) {
        const int n = i == 0 ? 1 : 2;
        const int off = i == 0 ? 0 : 1 + 2 * (i - 1);
        enc_act produced = {0};
        int deferred = 0;
        int rc;
        chunk = (float *)malloc((size_t)ENC_IN_CHANNELS * (size_t)n *
                                (size_t)h * (size_t)w * sizeof(float));
        if (!chunk) {
            enc_fail(error, error_size, "VAE encoder chunk OOM");
            goto cleanup;
        }
        /* x is channel-major, so a temporal slice has to be gathered. */
        for (int c = 0; c < ENC_IN_CHANNELS; ++c) {
            memcpy(chunk + (size_t)c * (size_t)n * (size_t)h * (size_t)w,
                   x + ((size_t)c * (size_t)t + (size_t)off) *
                           (size_t)h * (size_t)w,
                   (size_t)n * (size_t)h * (size_t)w * sizeof(float));
        }
        rc = enc_pass(e, chunk, n, h, w, i == iter - 1, slots, &produced,
                      &deferred, error, error_size);
        free(chunk);
        chunk = NULL;
        if (rc < 0) goto cleanup;
        if (rc == 0 || deferred) {
            if (produced.data) act_free(&produced);
            continue;
        }
        if (acc_t == 0) {
            acc = produced.data;
            acc_t = produced.t;
            acc_c = produced.c;
            acc_h = produced.h;
            acc_w = produced.w;
        } else {
            float *grown = (float *)malloc(
                (size_t)acc_c * (size_t)(acc_t + produced.t) *
                (size_t)acc_h * (size_t)acc_w * sizeof(float));
            const size_t plane = (size_t)acc_h * (size_t)acc_w;
            if (!grown) {
                act_free(&produced);
                enc_fail(error, error_size, "VAE encoder accumulate OOM");
                goto cleanup;
            }
            for (int c = 0; c < acc_c; ++c) {
                float *dst = grown + (size_t)c * (size_t)(acc_t + produced.t) * plane;
                memcpy(dst, acc + (size_t)c * (size_t)acc_t * plane,
                       (size_t)acc_t * plane * sizeof(float));
                memcpy(dst + (size_t)acc_t * plane,
                       produced.data + (size_t)c * (size_t)produced.t * plane,
                       (size_t)produced.t * plane * sizeof(float));
            }
            free(acc);
            acc = grown;
            acc_t += produced.t;
            act_free(&produced);
        }
    }
    if (!acc || acc_t < 1) {
        enc_fail(error, error_size, "VAE encoder produced no frames");
        goto cleanup;
    }

    /* VAE-level conv1 (causal k1 32 -> 32) then chunk(2, dim=1) -> mu. */
    {
        const size_t plane = (size_t)acc_h * (size_t)acc_w;
        float *mu = (float *)malloc((size_t)32 * (size_t)acc_t * plane *
                                    sizeof(float));
        if (!mu) {
            enc_fail(error, error_size, "VAE encoder mu OOM");
            goto cleanup;
        }
        if (!enc_conv3d(&e->mu_conv.desc, acc_t, acc_h, acc_w, acc,
                        e->mu_conv.weight, e->mu_conv.bias, mu,
                        error, error_size)) {
            free(mu);
            goto cleanup;
        }
        for (int c = 0; c < ENC_Z_DIM; ++c) {
            const float inv = 1.0f / e->std[c];
            const float shift = e->mean[c];
            const float *src = mu + (size_t)c * (size_t)acc_t * plane;
            float *dst = out + (size_t)c * (size_t)acc_t * plane;
            for (size_t i = 0; i < (size_t)acc_t * plane; ++i)
                dst[i] = (src[i] - shift) * inv;
        }
        free(mu);
    }
    ok = 1;
cleanup:
    if (g_enc_prof) {
        fprintf(stderr,
                "enc-prof conv %8.1f ms (%ld calls, %5.1f ms each)  "
                "norm %7.1f ms  host-ew %7.1f ms\n",
                g_enc_conv_ms, g_enc_conv_calls,
                g_enc_conv_calls ? g_enc_conv_ms / (double)g_enc_conv_calls : 0.0,
                g_enc_norm_ms, g_enc_ew_ms);
        lcat_cuda_xfer_stat_dump("vae-encode");
        fflush(stderr);
    }
    for (int i = 0; i < ENC_CACHE_SLOTS; ++i) slot_free(&slots[i]);
    free(acc);
    free(chunk);
    return ok;
}
