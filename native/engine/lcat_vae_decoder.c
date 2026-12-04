/* K3: Wan2.1 VAE decoder transcribed from comfy/ldm/wan/vae.py.
 *
 * The reference decodes one chunk then a stream of 2-frame chunks with
 * feat_cache. This whole-clip F32 path is equivalent because every causal
 * CausalConv3d keeps the last two input frames, and an upsample3d's time
 * convolution skips chunk 0. The formulas below mirror that streaming
 * behaviour without Python or a cache graph. */
#include "lcat_vae_decoder.h"

#include "lcat_cuda.h"
#include "lcat_tensor.h"
#include "lcat_vae_ops.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#  include <immintrin.h>
#  define LCAT_X86_INTRIN 1
#endif

#define VAE_RES_BLOCKS 3
#define VAE_UP_BLOCKS 4

typedef struct {
    lcat_conv3d_desc desc;
    float *weight;
    float *bias;
    /* M8m device chain: one-time device copies of the F32 weights.  The VAE
     * checkpoint is only ~484 MB, so keeping all of it resident is cheap. */
    float *d_weight;
    float *d_bias;
    /* C-2: pre-converted KDHWC FP16 filter for native NDHWC cuDNN 9 streaming
     * (~242 MB total, eliminates ~700 per-chunk weight transposes per decode). */
    void *d_weight_f16;
} vae_conv;

/* M8c: the K2 kernels have had device implementations since K2, but the
 * decoder only ever called the host ones.  Set at load time; LCAT_VAE_CPU=1
 * pins the reference path so the K2/K3 alignment tests can still compare
 * against it. */
static int g_vae_gpu = 0;

/* LCAT_VAE_PROF=1 prints per-stage wall time.  The 480x832 decode is a
 * multi-minute job, so guessing which stage dominates wastes more time than
 * the instrumentation costs. */
static int g_vae_prof = 0;

/* Frames per temporal chunk in the tail stages.  0 (default) runs the whole
 * clip, which measured fastest on this machine.  LCAT_VAE_CHUNK=n forces a
 * chunk, which bounds host memory for long segments.
 *
 * Chunking is a memory knob, not a speed knob: a stage chains 3 resblocks x 2
 * causal convs, so each chunk must recompute 12 frames of context.  Measured
 * at 480x832/49 frames: whole-clip 344 s, chunk=8 446 s, auto-chunk 481 s.
 * It only pays off where the whole-clip form no longer fits (a 93-frame
 * segment needs ~64 GB of host RAM, well past this machine's 32 GB). */
static int g_vae_chunk = 0;

/* M8d: reference-style 2-frame streaming with per-convolution feat_cache.
 * Only the non-temporal-upsample stages (up2/up3) and the head use it; up0/up1
 * rewrite the frame grid and are a few percent of the decode.  LCAT_VAE_STREAM=0
 * pins the original whole-clip/chunked path for A/B. */
static int g_vae_stream_up = 1;
static int g_vae_stream_head = 1;
static int g_vae_stream_up_stage = -1;  /* -1 = all non-t_up stages */
static int g_vae_stream_step = 8;       /* cache makes the chunk size free */
static int g_vae_stream_dev = 1;        /* M8m: whole streaming resblock on device */
/* M9o: hand up2's device output straight into up3 instead of materialising a
 * 14.3 GB [96,93,480,832] activation in pageable host RAM.  Set to 0 to keep
 * the old download/re-upload path for A/B and as an OOM fallback. */
static int g_vae_chain_up23 = 1;
/* C-2: keep the entire device streaming chain (up0..up3 + head) in native
 * NDHWC FP16 layout with valid-frame pad_t=0 causal convolutions. */
static int g_vae_nhwc_f16 = 0;

static double vae_now_ms(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
#endif
}

static void vae_prof_mark(const char *label, double *since) {
    if (!g_vae_prof) return;
    double now = vae_now_ms();
    fprintf(stderr, "vae-prof %-14s %9.1f ms\n", label, now - *since);
    fflush(stderr);
    *since = now;
}

typedef struct {
    int in, out;
    float *g0, *g1;
    float *d_g0, *d_g1;
    vae_conv a, b, sc;
    int has_sc;
} vae_resblock;

typedef struct {
    int dim;
    float *gamma;
    float *d_g0;
    vae_conv qkv, proj;
} vae_attn;

typedef struct {
    int in, res_out, out;
    int t_up, up_flag;
    vae_resblock res[VAE_RES_BLOCKS];
    vae_conv spatial, time_conv;
} vae_up;

struct lcat_wan21_vae_decoder {
    vae_conv conv1;            /* 16 -> 384, 3x3x3 causal */
    vae_conv conv2;            /* 16 -> 16, 1x1x1 */
    vae_resblock middle[2];    /* 384 -> 384 */
    vae_attn attn;             /* 384 channels, single head */
    vae_up ups[VAE_UP_BLOCKS];
    float *head_gamma;         /* 96 */
    float *d_head_gamma;
    vae_conv head;             /* 96 -> 3, 3x3x3 causal */
    float mean[LCAT_VAE_Z_DIM];
    float std[LCAT_VAE_Z_DIM];
};

static int vae_fail(char *error, size_t error_size, const char *fmt, ...) {
    va_list ap;
    if (error && error_size) {
        va_start(ap, fmt);
        vsnprintf(error, error_size, fmt, ap);
        va_end(ap);
    }
    return 0;
}

static float *read_f32(const lcat_st_header *h, const char *name,
                       uint64_t want, char *error, size_t error_size) {
    const lcat_st_tensor *st = lcat_st_find(h, name);
    lcat_f32_tensor t = {0};
    uint64_t have = st ? lcat_st_elements(st) : 0;
    if (!lcat_st_read_f32(h, name, &t, error, error_size)) {
        fprintf(stderr, "K3 read failed: %s (%s)\n", name,
                error && error_size ? error : "");
        return NULL;
    }
    if (have != want) {
        vae_fail(error, error_size, "VAE tensor %s has %llu elements, want %llu",
                 name, (unsigned long long)have, (unsigned long long)want);
        fprintf(stderr, "K3 shape failed: %s got=%llu want=%llu\n", name,
                (unsigned long long)have, (unsigned long long)want);
        lcat_f32_free(&t);
        return NULL;
    }
    return t.data;
}

static int read_conv(const lcat_st_header *h, const char *name,
                     int in, int out, int kt, int kh, int kw,
                     vae_conv *conv, char *error, size_t error_size) {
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
    conv->bias = read_f32(h, tensor_name, (uint64_t)out,
                          error, error_size);
    return conv->bias != NULL;
}

static int read_resblock(const lcat_st_header *h, const char *prefix,
                         int in, int out, vae_resblock *rb,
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

static void conv_free(vae_conv *c) {
    free(c->weight);
    free(c->bias);
    if (c->d_weight) lcat_cuda_vae_dev_free(c->d_weight);
    if (c->d_bias) lcat_cuda_vae_dev_free(c->d_bias);
    if (c->d_weight_f16) lcat_cuda_vae_dev_free(c->d_weight_f16);
    memset(c, 0, sizeof(*c));
}

static void resblock_free(vae_resblock *rb) {
    free(rb->g0); free(rb->g1);
    if (rb->d_g0) lcat_cuda_vae_dev_free(rb->d_g0);
    if (rb->d_g1) lcat_cuda_vae_dev_free(rb->d_g1);
    conv_free(&rb->a); conv_free(&rb->b); conv_free(&rb->sc);
    memset(rb, 0, sizeof(*rb));
}

/* M8m: upload one conv's weights to device for the resident chain.
 * When `need_f16` is 1 and `keep_f32` is 0, drop the temporary F32 filter
 * immediately after KDHWC FP16 conversion (~410 MB VRAM saved for ups+head). */
static int conv_upload_ex(vae_conv *c, int need_f16, int keep_f32) {
    int kvol = c->desc.kernel_t * c->desc.kernel_h * c->desc.kernel_w;
    size_t wn = (size_t)c->desc.out_channels * (size_t)c->desc.in_channels *
                (size_t)kvol;
    c->d_weight = (float *)lcat_cuda_vae_dev_alloc(wn * sizeof(float));
    c->d_bias = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)c->desc.out_channels * sizeof(float));
    if (!c->d_weight || !c->d_bias) return 0;
    if (!lcat_cuda_vae_upload(c->weight, wn * sizeof(float), c->d_weight) ||
        !lcat_cuda_vae_upload(c->bias,
                              (size_t)c->desc.out_channels * sizeof(float),
                              c->d_bias))
        return 0;
    if (need_f16 && g_vae_nhwc_f16) {
        c->d_weight_f16 = lcat_cuda_vae_dev_alloc(wn * sizeof(uint16_t));
        if (!c->d_weight_f16 ||
            !lcat_cuda_vae_filter_to_kdhwc_f16(c->d_weight, c->d_weight_f16,
                                               c->desc.out_channels,
                                               c->desc.in_channels, kvol))
            return 0;
        if (!keep_f32) {
            lcat_cuda_vae_dev_free(c->d_weight);
            c->d_weight = NULL;
        }
    }
    return 1;
}

static int resblock_upload_ex(vae_resblock *rb, int need_f16, int keep_f32) {
    rb->d_g0 = (float *)lcat_cuda_vae_dev_alloc((size_t)rb->in * sizeof(float));
    rb->d_g1 = (float *)lcat_cuda_vae_dev_alloc((size_t)rb->out * sizeof(float));
    if (!rb->d_g0 || !rb->d_g1) return 0;
    if (!lcat_cuda_vae_upload(rb->g0, (size_t)rb->in * sizeof(float), rb->d_g0) ||
        !lcat_cuda_vae_upload(rb->g1, (size_t)rb->out * sizeof(float), rb->d_g1))
        return 0;
    return conv_upload_ex(&rb->a, need_f16, keep_f32) &&
           conv_upload_ex(&rb->b, need_f16, keep_f32) &&
           (!rb->has_sc || conv_upload_ex(&rb->sc, need_f16, keep_f32));
}

/* M8m: upload all decoder weights once after host load (~312 MB in NDHWC FP16). */
static int decoder_upload_weights(lcat_wan21_vae_decoder *d) {
    /* mid_stem_dev runs conv1/conv2/middle/attn in F32 NCDHW: keep F32 only. */
    if (!conv_upload_ex(&d->conv1, 0, 1) || !conv_upload_ex(&d->conv2, 0, 1)) return 0;
    for (int i = 0; i < 2; ++i)
        if (!resblock_upload_ex(&d->middle[i], 0, 1)) return 0;
    {
        size_t n = (size_t)d->attn.dim;
        d->attn.d_g0 = (float *)lcat_cuda_vae_dev_alloc(n * sizeof(float));
        if (!d->attn.d_g0 ||
            !lcat_cuda_vae_upload(d->attn.gamma, n * sizeof(float), d->attn.d_g0))
            return 0;
        if (!conv_upload_ex(&d->attn.qkv, 0, 1) || !conv_upload_ex(&d->attn.proj, 0, 1)) return 0;
    }
    /* ups[0..3] + head run native NDHWC FP16 when g_vae_nhwc_f16 is active. */
    for (int i = 0; i < VAE_UP_BLOCKS; ++i) {
        vae_up *up = &d->ups[i];
        for (int j = 0; j < VAE_RES_BLOCKS; ++j)
            if (!resblock_upload_ex(&up->res[j], 1, 0)) return 0;
        if (up->up_flag && !conv_upload_ex(&up->spatial, 1, 0)) return 0;
        if (up->t_up && !conv_upload_ex(&up->time_conv, 1, 0)) return 0;
    }
    {
        size_t n = 96;
        d->d_head_gamma = (float *)lcat_cuda_vae_dev_alloc(n * sizeof(float));
        if (!d->d_head_gamma ||
            !lcat_cuda_vae_upload(d->head_gamma, n * sizeof(float), d->d_head_gamma))
            return 0;
        if (!conv_upload_ex(&d->head, 1, 0)) return 0;
    }
    return 1;
}

void lcat_wan21_vae_decoder_free(lcat_wan21_vae_decoder *d) {
    if (!d) return;
    conv_free(&d->conv1);
    conv_free(&d->conv2);
    for (int i = 0; i < 2; ++i) resblock_free(&d->middle[i]);
    free(d->attn.gamma);
    if (d->attn.d_g0) lcat_cuda_vae_dev_free(d->attn.d_g0);
    conv_free(&d->attn.qkv);
    conv_free(&d->attn.proj);
    for (int i = 0; i < VAE_UP_BLOCKS; ++i) {
        for (int j = 0; j < VAE_RES_BLOCKS; ++j)
            resblock_free(&d->ups[i].res[j]);
        conv_free(&d->ups[i].spatial);
        conv_free(&d->ups[i].time_conv);
    }
    free(d->head_gamma);
    if (d->d_head_gamma) lcat_cuda_vae_dev_free(d->d_head_gamma);
    conv_free(&d->head);
    free(d);
}

static const int RES_IDX[VAE_UP_BLOCKS][VAE_RES_BLOCKS] = {
    {0, 1, 2}, {4, 5, 6}, {8, 9, 10}, {12, 13, 14}};
static const int RES_IN[VAE_UP_BLOCKS][VAE_RES_BLOCKS] = {
    {384, 384, 384}, {192, 384, 384}, {192, 192, 192}, {96, 96, 96}};
static const int RES_OUT[VAE_UP_BLOCKS] = {384, 384, 192, 96};
/* Block 1 consumes the 192-channel output of block 0; the first residual
 * inside it then expands 192 -> 384. Using 384 here would memcpy twice the
 * previous buffer length (harmless at 2x2 latents, fatal at 8x8). */
static const int BLOCK_IN[VAE_UP_BLOCKS] = {384, 192, 192, 96};
static const int BLOCK_OUT[VAE_UP_BLOCKS] = {192, 192, 96, 96};
static const int RESAMPLE_IDX[VAE_UP_BLOCKS] = {3, 7, 11, -1};
static const int T_UP[VAE_UP_BLOCKS] = {1, 1, 0, 0};
static const int UP_FLAG[VAE_UP_BLOCKS] = {1, 1, 1, 0};

static const float LATENT_MEAN[LCAT_VAE_Z_DIM] = {
    -0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f,
    -0.1517f, 1.5508f, 0.4134f, -0.0715f, 0.5517f, -0.3632f,
    -0.1922f, -0.9497f, 0.2503f, -0.2921f};
static const float LATENT_STD[LCAT_VAE_Z_DIM] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f,
    2.6052f, 2.0743f, 3.2687f, 2.1526f, 2.8652f, 1.5579f,
    1.6382f, 1.1253f, 2.8251f, 1.9160f};

lcat_wan21_vae_decoder *lcat_wan21_vae_decoder_load(const char *path,
                                                    char *error,
                                                    size_t error_size) {
    lcat_st_header h;
    lcat_wan21_vae_decoder *d = NULL;
    char name[224];
    int ok = 1;

    if (error && error_size) error[0] = 0;
    if (!path || !lcat_st_open(path, &h, error, error_size)) return NULL;
    {
        const char *force_cpu = getenv("LCAT_VAE_CPU");
        int pin_cpu = force_cpu && *force_cpu && *force_cpu != '0';
        const char *prof = getenv("LCAT_VAE_PROF");
        const char *chunk = getenv("LCAT_VAE_CHUNK");
        const char *stream = getenv("LCAT_VAE_STREAM");
        g_vae_gpu = !pin_cpu && lcat_cuda_runtime_available();
        g_vae_prof = prof && *prof && *prof != '0';
        int stream_off = stream && (!strcmp(stream, "0") || !strcmp(stream, "off"));
        g_vae_stream_up = !stream_off && !(stream && !strcmp(stream, "head"));
        g_vae_stream_head = !stream_off && !(stream && !strcmp(stream, "up"));
        {
            const char *chain = getenv("LCAT_VAE_CHAIN_UP23");
            if (chain && *chain)
                g_vae_chain_up23 = !(!strcmp(chain, "0") ||
                                     !strcmp(chain, "off"));
        }
        {
            const char *sdev = getenv("LCAT_VAE_STREAM_DEV");
            g_vae_stream_dev = 1;
            if (sdev && *sdev)
                g_vae_stream_dev = !(!strcmp(sdev, "0") ||
                                     !strcmp(sdev, "off"));
        }
        g_vae_nhwc_f16 = g_vae_gpu && g_vae_stream_dev &&
                         lcat_cuda_vae_nhwc_f16_available();
        {
            const char *upstage = getenv("LCAT_VAE_STREAM_UP_STAGE");
            const char *step = getenv("LCAT_VAE_STREAM_STEP");
            g_vae_stream_step = 8;
            if (upstage && *upstage) g_vae_stream_up_stage = atoi(upstage);
            if (step && *step) {
                g_vae_stream_step = atoi(step);
                if (g_vae_stream_step < 1) g_vae_stream_step = 1;
            } else if (g_vae_chain_up23 && g_vae_stream_step > 6) {
                /* M9o + C-2: size the up2+up3 chained chunk against actual free
                 * VRAM so a partially occupied 24 GB card (or 16 GB card) never
                 * crosses the WDDM paging cliff.
                 * Native NDHWC FP16 cuts up2+up3+head peak VRAM ~3.6x (~5.5 GB
                 * at step=6 vs ~20 GB in FP32 NCDHW), so step=6 fits comfortably
                 * whenever >= 12 GB is free. */
                uint64_t fb = 0, tb = 0;
                if (lcat_cuda_mem_info(&fb, &tb) && fb > 0) {
                    const uint64_t gb = 1024ULL * 1024ULL * 1024ULL;
                    if (g_vae_nhwc_f16) {
                        if (fb >= 12ULL * gb) g_vae_stream_step = 6;
                        else if (fb >= 8ULL * gb) g_vae_stream_step = 4;
                        else g_vae_stream_step = 2;
                    } else {
                        if (fb >= 22ULL * gb) g_vae_stream_step = 6;
                        else if (fb >= 19ULL * gb) g_vae_stream_step = 4;
                        else g_vae_stream_step = 2;
                    }
                } else {
                    g_vae_stream_step = 4;
                }
            }
        }
        if (chunk && *chunk) g_vae_chunk = atoi(chunk);
    }
    d = (lcat_wan21_vae_decoder *)calloc(1, sizeof(*d));
    if (!d) {
        lcat_st_close(&h);
        vae_fail(error, error_size, "out of host memory (Wan2.1 VAE decoder)");
        return NULL;
    }
    for (int c = 0; c < LCAT_VAE_Z_DIM; ++c) {
        d->mean[c] = LATENT_MEAN[c];
        d->std[c] = LATENT_STD[c];
    }

    ok = ok && read_conv(&h, "conv2", 16, 16, 1, 1, 1, &d->conv2,
                         error, error_size);
    ok = ok && read_conv(&h, "decoder.conv1", 16, 384, 3, 3, 3, &d->conv1,
                         error, error_size);
    ok = ok && read_resblock(&h, "decoder.middle.0", 384, 384,
                             &d->middle[0], error, error_size);
    ok = ok && read_resblock(&h, "decoder.middle.2", 384, 384,
                             &d->middle[1], error, error_size);
    d->attn.dim = 384;
    d->attn.gamma = read_f32(&h, "decoder.middle.1.norm.gamma", 384,
                             error, error_size);
    ok = ok && d->attn.gamma != NULL;
    ok = ok && read_conv(&h, "decoder.middle.1.to_qkv", 384, 1152, 1, 1, 1,
                         &d->attn.qkv, error, error_size);
    ok = ok && read_conv(&h, "decoder.middle.1.proj", 384, 384, 1, 1, 1,
                         &d->attn.proj, error, error_size);

    for (int i = 0; ok && i < VAE_UP_BLOCKS; ++i) {
        vae_up *up = &d->ups[i];
        up->in = BLOCK_IN[i];
        up->res_out = RES_OUT[i];
        up->out = BLOCK_OUT[i];
        up->t_up = T_UP[i];
        up->up_flag = UP_FLAG[i];
        for (int j = 0; ok && j < VAE_RES_BLOCKS; ++j) {
            snprintf(name, sizeof(name), "decoder.upsamples.%d", RES_IDX[i][j]);
            ok = read_resblock(&h, name, RES_IN[i][j], up->res_out,
                               &up->res[j], error, error_size);
        }
        if (ok && up->up_flag) {
            snprintf(name, sizeof(name), "decoder.upsamples.%d.resample.1",
                     RESAMPLE_IDX[i]);
            ok = read_conv(&h, name, up->res_out, up->out, 1, 3, 3,
                           &up->spatial, error, error_size);
        }
        if (ok && up->t_up) {
            snprintf(name, sizeof(name), "decoder.upsamples.%d.time_conv",
                     RESAMPLE_IDX[i]);
            ok = read_conv(&h, name, up->res_out, 2 * up->res_out, 3, 1, 1,
                           &up->time_conv, error, error_size);
        }
    }
    d->head_gamma = read_f32(&h, "decoder.head.0.gamma", 96,
                             error, error_size);
    ok = ok && d->head_gamma != NULL;
    ok = ok && read_conv(&h, "decoder.head.2", 96, 3, 3, 3, 3,
                         &d->head, error, error_size);

    lcat_st_close(&h);
    if (!ok) {
        lcat_wan21_vae_decoder_free(d);
        return NULL;
    }
    /* M8m: device-resident streaming chain uploads all weights once.  If the
     * upload fails, fall back to the existing host path (still correct): the
     * partially-uploaded device pointers are released by their owners. */
    if (g_vae_gpu && g_vae_stream_dev && !decoder_upload_weights(d)) {
        g_vae_stream_dev = 0;   /* host path ignores the d_* fields */
        g_vae_nhwc_f16 = 0;
    }
    return d;
}

static int conv_run(const vae_conv *c, const float *x, int t, int h, int w,
                    float *out, char *error, size_t error_size) {
    if (g_vae_gpu) {
        if (lcat_cuda_vae_conv3d_f32(&c->desc, t, h, w, x, c->weight, c->bias,
                                     out)) return 1;
        return vae_fail(error, error_size, "vae conv3d (cuda): %s",
                        lcat_cuda_last_error());
    }
    return lcat_vae_conv3d_f32(&c->desc, t, h, w, x, c->weight, c->bias,
                               out, error, error_size);
}

static int norm_run(const float *x, const float *gamma, int channels,
                    int t, int h, int w, float *out,
                    char *error, size_t error_size) {
    if (g_vae_gpu) {
        if (lcat_cuda_vae_rms_norm_f32(x, gamma, channels, t, h, w, 1e-12f,
                                       out)) return 1;
        return vae_fail(error, error_size, "vae rms_norm (cuda): %s",
                        lcat_cuda_last_error());
    }
    return lcat_vae_rms_norm_f32(x, gamma, channels, t, h, w, 1e-12f,
                                 out, error, error_size);
}

/* LCAT_VAE_DUMP sequence number: one decode per segment, and the old code wrote
 * the same 00_scaled.bin every time, so only the last segment survived.  Index
 * the files instead (00_scaled_0.bin, 00_scaled_1.bin, ...) so a multi-segment
 * run can be inspected per segment. */
static int g_dump_index = -1;

static void dump_stage(const char *dir, const char *name,
                       const float *data, size_t count) {
    if (!dir || !*dir) return;
    /* LCAT_VAE_DUMP_ONLY=<substring> writes just the matching stages.  A full
     * dump of a 33-frame segment is ~6 GB (06_up1 alone is 2.5 GB), and most
     * investigations only need the input latent, so filtering keeps the A/B
     * matrix from eating the disk. */
    const char *only = getenv("LCAT_VAE_DUMP_ONLY");
    if (only && *only && !strstr(name, only)) return;
    char path[512];
    if (g_dump_index >= 0)
        snprintf(path, sizeof(path), "%s/%s_%d.bin", dir, name, g_dump_index);
    else
        snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(data, sizeof(float), count, f);
    fclose(f);
}

/* M8l diag: cumulative host-side elementwise time (the streaming path runs
 * these on the CPU while conv/norm are on the GPU, forcing PCIe round trips). */
static double g_silu_ms = 0.0, g_add_ms = 0.0;

/* M8l diag: host silu/add measured 41 s / 6 s at 480x832 and are the largest
 * single host cost.  A 16-thread experiment cut silu to 4.9 s but total wall
 * got slightly WORSE (181 s vs 174 s): the host loops overlap with GPU work
 * in the pipeline, and spawning threads per chunk steals CPU/bandwidth from
 * the H2D upload path.  Keep the simple serial loops; the real fix is to run
 * the whole streaming resblock on device (M8l device chain). */
/* M9c: silu_inplace is 12 s of pure scalar expf on the up1 host path.  The
 * serial loop is not bandwidth bound, it is expf bound (~9 cycles/element), so
 * a 4-wide AVX2 polynomial exp removes the cost without touching PCIe
 * behaviour -- which is what made the earlier 16-thread experiment lose.  The
 * polynomial is the Cephes expf reduction with a degree-5 minimax tail; its
 * relative error is < 1e-6, three orders below the bf16 rounding the VAE
 * already carries, so the decoded image is unchanged to within float noise. */
#if defined(LCAT_X86_INTRIN)
static int vae_avx2_ok(void) {
    static int v = -1;
    if (v < 0) {
        int info[4] = {0, 0, 0, 0};
        __cpuid(info, 0);
        if (info[0] < 7) {
            v = 0;
        } else {
            __cpuidex(info, 1, 0);
            const int osxsave = (info[2] >> 27) & 1;
            const int avx = (info[2] >> 28) & 1;
            int ok = osxsave && avx;
            if (ok) ok = (_xgetbv(0) & 0x6) == 0x6;
            if (ok) {
                __cpuidex(info, 7, 0);
                ok = (info[1] >> 5) & 1;      /* AVX2 */
            }
            v = ok;
        }
    }
    return v;
}

static __m256 vae_exp256(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.0f), hi = _mm256_set1_ps(88.0f);
    x = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 z = _mm256_round_ps(_mm256_mul_ps(x, log2e),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(z, ln2hi, x);
    r = _mm256_fnmadd_ps(z, ln2lo, r);
    __m256 p = _mm256_set1_ps(1.0f / 120.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i e = _mm256_cvtps_epi32(z);
    e = _mm256_add_epi32(_mm256_slli_epi32(e, 23), _mm256_set1_epi32(127 << 23));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

static void silu_inplace_avx2(float *x, size_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 d = _mm256_add_ps(one, vae_exp256(_mm256_sub_ps(_mm256_setzero_ps(), v)));
        _mm256_storeu_ps(x + i, _mm256_div_ps(v, d));
    }
    for (; i < n; ++i) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}
#endif

static int vae_silu_avx_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_VAE_SILU_AVX");
        v = !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
#if defined(LCAT_X86_INTRIN)
        if (v) v = vae_avx2_ok();
#else
        v = 0;
#endif
    }
    return v;
}

static void silu_inplace(float *x, size_t n) {
    double t0 = g_vae_prof ? vae_now_ms() : 0.0;
#if defined(LCAT_X86_INTRIN)
    if (vae_silu_avx_enabled()) {
        static int selftest = -1;
        if (selftest < 0) {
            const char *e = getenv("LCAT_VAE_SILU_SELFTEST");
            selftest = e && *e && *e != '0';
            if (selftest) {
                /* Compare the vector path against the scalar reference over the
                 * range silu actually sees, so the numeric claim is measured
                 * on the shipped code rather than on a copy of the polynomial. */
                float v[4096], a[4096], b[4096];
                double max_abs = 0.0, max_rel = 0.0;
                for (int i = 0; i < 4096; ++i) v[i] = -24.0f + 48.0f * (float)i / 4095.0f;
                memcpy(a, v, sizeof(a));
                memcpy(b, v, sizeof(b));
                for (int i = 0; i < 4096; ++i) a[i] = v[i] / (1.0f + expf(-v[i]));
                silu_inplace_avx2(b, 4096);
                for (int i = 0; i < 4096; ++i) {
                    double d = fabs((double)a[i] - (double)b[i]);
                    if (d > max_abs) max_abs = d;
                    double den = fabs((double)a[i]);
                    if (den > 1e-3 && d / den > max_rel) max_rel = d / den;
                }
                fprintf(stderr, "vae silu selftest: max_abs %.3e  max_rel %.3e\n",
                        max_abs, max_rel);
                fflush(stderr);
            }
        }
        silu_inplace_avx2(x, n);
        if (g_vae_prof) g_silu_ms += vae_now_ms() - t0;
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
    if (g_vae_prof) g_silu_ms += vae_now_ms() - t0;
}

static void add_inplace(float *x, const float *y, size_t n) {
    double t0 = g_vae_prof ? vae_now_ms() : 0.0;
    for (size_t i = 0; i < n; ++i) x[i] += y[i];
    if (g_vae_prof) g_add_ms += vae_now_ms() - t0;
}

static int resblock_run(const vae_resblock *rb, const float *x,
                        int t, int h, int w, float *out,
                        char *error, size_t error_size) {
    size_t in_count = (size_t)rb->in * t * h * w;
    size_t out_count = (size_t)rb->out * t * h * w;
    float *shortcut = (float *)malloc(out_count * sizeof(float));
    float *hidden = (float *)malloc(in_count * sizeof(float));
    float *main = (float *)malloc(out_count * sizeof(float));
    if (!shortcut || !hidden || !main) {
        free(shortcut); free(hidden); free(main);
        return vae_fail(error, error_size,
                        "VAE resblock OOM (set LCAT_VAE_CHUNK=16 to bound host memory)");
    }
    int ok = 1;
    if (rb->has_sc) {
        ok = conv_run(&rb->sc, x, t, h, w, shortcut, error, error_size);
    } else {
        memcpy(shortcut, x, out_count * sizeof(float));
    }
    if (ok) ok = norm_run(x, rb->g0, rb->in, t, h, w, hidden,
                          error, error_size);
    if (ok) {
        silu_inplace(hidden, in_count);
        ok = conv_run(&rb->a, hidden, t, h, w, main, error, error_size);
    }
    if (ok) ok = norm_run(main, rb->g1, rb->out, t, h, w, main,
                          error, error_size);
    if (ok) {
        silu_inplace(main, out_count);
        ok = conv_run(&rb->b, main, t, h, w, out, error, error_size);
    }
    if (ok) add_inplace(out, shortcut, out_count);
    free(shortcut); free(hidden); free(main);
    return ok;
}

static int attn_run(const vae_attn *attn, float *x, int t, int h, int w,
                    char *error, size_t error_size) {
    const int c = attn->dim;
    const size_t tokens = (size_t)h * w;
    float *normed = (float *)malloc((size_t)c * t * tokens * sizeof(float));
    float *qkv = (float *)malloc((size_t)3 * c * t * tokens * sizeof(float));
    float *proj_in = (float *)malloc((size_t)c * t * tokens * sizeof(float));
    float *proj_out = (float *)malloc((size_t)c * t * tokens * sizeof(float));
    if (!normed || !qkv || !proj_in || !proj_out) {
        free(normed); free(qkv); free(proj_in); free(proj_out);
        return vae_fail(error, error_size, "VAE attention OOM");
    }
    int ok = 1;
    if (ok) ok = norm_run(x, attn->gamma, c, t, h, w, normed,
                          error, error_size);
    if (ok) ok = conv_run(&attn->qkv, normed, t, h, w, qkv, error, error_size);
    if (!ok) {
        free(normed); free(qkv); free(proj_in); free(proj_out);
        return 0;
    }

    const float scale = 1.0f / sqrtf((float)c);
    if (g_vae_gpu) {
        if (!lcat_cuda_vae_attention_f32(qkv, c, t, (int)tokens, proj_in)) {
            free(normed); free(qkv); free(proj_in); free(proj_out);
            return vae_fail(error, error_size, "vae attention (cuda): %s",
                            lcat_cuda_last_error());
        }
    }
    for (int f = 0; !g_vae_gpu && f < t; ++f) {
        float *q = (float *)malloc(tokens * c * sizeof(float));
        float *k = (float *)malloc(tokens * c * sizeof(float));
        float *v = (float *)malloc(tokens * c * sizeof(float));
        float *probs = (float *)malloc(tokens * tokens * sizeof(float));
        if (!q || !k || !v || !probs) {
            free(q); free(k); free(v); free(probs);
            free(normed); free(qkv); free(proj_in); free(proj_out);
            return vae_fail(error, error_size, "VAE attention frame OOM");
        }
        for (int ch = 0; ch < c; ++ch) {
            const float *sq = qkv + (size_t)ch * t * tokens + (size_t)f * tokens;
            const float *sk = qkv + ((size_t)c + ch) * t * tokens + (size_t)f * tokens;
            const float *sv = qkv + ((size_t)2 * c + ch) * t * tokens + (size_t)f * tokens;
            for (size_t i = 0; i < tokens; ++i) {
                q[i * c + ch] = sq[i];
                k[i * c + ch] = sk[i];
                v[i * c + ch] = sv[i];
            }
        }
        for (size_t i = 0; i < tokens; ++i) {
            const float *qrow = q + i * c;
            double max_score = -1e30;
            for (size_t j = 0; j < tokens; ++j) {
                double dot = 0.0;
                const float *krow = k + j * c;
                for (int ch = 0; ch < c; ++ch) dot += (double)qrow[ch] * krow[ch];
                double score = dot * scale;
                probs[i * tokens + j] = (float)score;
                if (score > max_score) max_score = score;
            }
            double sum = 0.0;
            for (size_t j = 0; j < tokens; ++j) {
                double e = exp((double)probs[i * tokens + j] - max_score);
                probs[i * tokens + j] = (float)e;
                sum += e;
            }
            float inv = (float)(1.0 / sum);
            float *dst = proj_in + (size_t)f * tokens + i;
            for (int ch = 0; ch < c; ++ch)
                dst[(size_t)ch * t * tokens] = 0.0f;
            for (size_t j = 0; j < tokens; ++j) {
                float weight = probs[i * tokens + j] * inv;
                const float *vrow = v + j * c;
                for (int ch = 0; ch < c; ++ch)
                    dst[(size_t)ch * t * tokens] += weight * vrow[ch];
            }
        }
        free(q); free(k); free(v); free(probs);
    }

    ok = conv_run(&attn->proj, proj_in, t, h, w, proj_out, error, error_size);
    if (ok) add_inplace(x, proj_out, (size_t)c * t * tokens);
    free(normed); free(qkv); free(proj_in); free(proj_out);
    return ok;
}

static void nearest2x(const float *src, size_t src_stride, float *out,
                      int c, int h, int w) {
    const int h2 = h * 2, w2 = w * 2;
    for (int ch = 0; ch < c; ++ch) {
        const float *channel = src + (size_t)ch * src_stride;
        float *dst = out + (size_t)ch * h2 * w2;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float value = channel[(size_t)y * w + x];
                float *block = dst + (size_t)y * 2 * w2 + (size_t)x * 2;
                block[0] = block[1] = block[w2] = block[w2 + 1] = value;
            }
        }
    }
}

static void scatter_frame(float *tensor, int c, int t_full,
                          const float *frame, int f, size_t plane) {
    for (int ch = 0; ch < c; ++ch)
        memcpy(tensor + (size_t)ch * t_full * plane + (size_t)f * plane,
               frame + (size_t)ch * plane, plane * sizeof(float));
}

/* M8d feat_cache: last two frames of a causal convolution's input, laid out
 * [C,2,H,W].  The first chunk sees zeros, exactly like pad_front=2. */
typedef struct {
    float *data;
    int channels, h, w;
} vae_cache2;

static int cache2_alloc(vae_cache2 *c, int channels, int h, int w) {
    c->channels = channels; c->h = h; c->w = w;
    c->data = (float *)calloc((size_t)channels * 2 * h * w, sizeof(float));
    return c->data != NULL;
}

static void cache2_free(vae_cache2 *c) {
    free(c->data);
    memset(c, 0, sizeof(*c));
}

/* ext = [cache(2) | frames(n)] in channel-major [C,2+n,H,W]. */
static void cache2_build(const vae_cache2 *c, const float *frames, int n,
                         float *ext) {
    const size_t plane = (size_t)c->h * c->w;
    const size_t fstride = (size_t)n * plane;
    for (int ch = 0; ch < c->channels; ++ch) {
        float *dst = ext + (size_t)ch * ((size_t)2 + n) * plane;
        memcpy(dst, c->data + (size_t)ch * 2 * plane, 2 * plane * sizeof(float));
        memcpy(dst + 2 * plane, frames + (size_t)ch * fstride,
               fstride * sizeof(float));
    }
}

static void cache2_update(vae_cache2 *c, const float *frames, int n) {
    const size_t plane = (size_t)c->h * c->w;
    const size_t fstride = (size_t)n * plane;
    int keep = n < 2 ? n : 2;
    int start = n - keep;
    for (int ch = 0; ch < c->channels; ++ch) {
        float *dst = c->data + (size_t)ch * 2 * plane;
        memcpy(dst, frames + (size_t)ch * fstride + (size_t)start * plane,
               (size_t)keep * plane * sizeof(float));
        if (keep < 2)
            memset(dst + (size_t)keep * plane, 0,
                   (size_t)(2 - keep) * plane * sizeof(float));
    }
}

static float *frame_slice(const float *tensor, int channels, int t_full,
                          int first, int n, size_t plane) {
    float *slice = (float *)malloc((size_t)channels * n * plane * sizeof(float));
    if (!slice) return NULL;
    for (int ch = 0; ch < channels; ++ch)
        memcpy(slice + (size_t)ch * n * plane,
               tensor + ((size_t)ch * t_full + first) * plane,
               n * plane * sizeof(float));
    return slice;
}

static float *frame_tail(const float *frames, int ext_t,
                         int c_out, int n, size_t plane) {
    float *tail = (float *)malloc((size_t)c_out * n * plane * sizeof(float));
    if (!tail) return NULL;
    for (int ch = 0; ch < c_out; ++ch)
        memcpy(tail + (size_t)ch * n * plane,
               frames + ((size_t)ch * ext_t + (ext_t - n)) * plane,
               n * plane * sizeof(float));
    return tail;
}

static float *upblock_run(const vae_up *up, const float *x, int t, int h, int w,
                          char *error, size_t error_size) {
    double prof = vae_now_ms();
    float *act = (float *)malloc((size_t)up->in * t * h * w * sizeof(float));
    if (!act) {
        vae_fail(error, error_size,
                 "VAE upblock OOM (set LCAT_VAE_CHUNK=16 to bound host memory)");
        return NULL;
    }
    memcpy(act, x, (size_t)up->in * t * h * w * sizeof(float));

    for (int j = 0; j < VAE_RES_BLOCKS; ++j) {
        float *next = (float *)malloc((size_t)up->res_out * t * h * w * sizeof(float));
        if (!next || !resblock_run(&up->res[j], act, t, h, w, next,
                                   error, error_size)) {
            free(next); free(act);
            return NULL;
        }
        free(act);
        act = next;
        {
            char label[32];
            snprintf(label, sizeof(label), "res[%d]", j);
            vae_prof_mark(label, &prof);
        }
    }
    if (!up->up_flag) return act;

    const int h2 = h * 2, w2 = w * 2;
    const int t_main = up->t_up ? 2 * t - 1 : t;
    const size_t out_plane = (size_t)h2 * w2;
    float *main = (float *)calloc((size_t)up->out * t_main * out_plane,
                                  sizeof(float));
    float *patch = (float *)malloc((size_t)up->res_out * out_plane * sizeof(float));
    float *patch2 = (float *)malloc((size_t)up->out * out_plane * sizeof(float));
    if (!main || !patch || !patch2) {
        free(act); free(main); free(patch); free(patch2);
        vae_fail(error, error_size, "VAE upsample OOM");
        return NULL;
    }
    int ok = 1;
    if (up->t_up) {
        float *y = NULL;
        if (t > 1) {
            const size_t frame = (size_t)h * w;
            float *slice = (float *)malloc((size_t)up->res_out * (t - 1) * frame * sizeof(float));
            y = (float *)malloc((size_t)2 * up->res_out * (t - 1) * frame * sizeof(float));
            if (!slice || !y) {
                free(slice); free(y); free(act); free(main); free(patch); free(patch2);
                vae_fail(error, error_size, "VAE time_conv OOM");
                return NULL;
            }
            for (int c = 0; c < up->res_out; ++c)
                memcpy(slice + (size_t)c * (t - 1) * frame,
                       act + (size_t)c * t * frame + frame,
                       (t - 1) * frame * sizeof(float));
            ok = conv_run(&up->time_conv, slice, t - 1, h, w, y,
                          error, error_size);
            free(slice);
            if (!ok) {
                free(y); free(act); free(main); free(patch); free(patch2);
                return NULL;
            }
            vae_prof_mark("tconv", &prof);
        }
        nearest2x(act, (size_t)t * h * w, patch, up->res_out, h, w);
        ok = conv_run(&up->spatial, patch, 1, h2, w2, patch2,
                      error, error_size);
        if (ok) scatter_frame(main, up->out, t_main, patch2, 0, out_plane);
        for (int j = 0; ok && t > 1 && j < 2 * (t - 1); ++j) {
            size_t half = (size_t)(j % 2) * up->res_out * (t - 1) * h * w;
            size_t index = (size_t)(j / 2) * h * w;
            nearest2x(y + half + index, (size_t)(t - 1) * h * w,
                      patch, up->res_out, h, w);
            ok = conv_run(&up->spatial, patch, 1, h2, w2, patch2,
                          error, error_size);
            if (ok) scatter_frame(main, up->out, t_main, patch2, j + 1, out_plane);
        }
        free(y);
        vae_prof_mark("spatial", &prof);
    } else {
        for (int f = 0; ok && f < t; ++f) {
            nearest2x(act + (size_t)f * h * w, (size_t)t * h * w,
                      patch, up->res_out, h, w);
            ok = conv_run(&up->spatial, patch, 1, h2, w2, patch2,
                          error, error_size);
            if (ok) scatter_frame(main, up->out, t_main, patch2, f, out_plane);
        }
    }
    /* Wan2.1 Resample has no DupUp shortcut; unlike h3's Wan2.2 port the
     * spatial Conv2d output is returned directly. */
    free(act); free(patch); free(patch2);
    if (!ok) { free(main); return NULL; }
    return main;
}

static float *upblock_run_chunked(const vae_up *up, const float *act,
                                  int t, int h, int w, int chunk,
                                  char *error, size_t error_size);

/* M8m: whole streaming resblock on device.  Activations, feat caches and all
 * elementwise ops stay in VRAM; only the input is uploaded once and the output
 * downloaded once.  This removes the per-chunk host<->device round trips that
 * dominated the 180 s decode (M8l measured silu 41 s + add 6 s on host plus
 * large frame-slice/cache memcpy traffic).  Layouts are byte-identical to the
 * host path below: channel-major [C, frames, H, W]. */
/* A device-resident stage hands its output frames straight to the next stage
 * instead of writing them back to the host.  d holds [C][n][h*w] for the
 * global frames [a, a+n) -- exactly the layout a chunk upload produces. */
typedef int (*vae_stage_sink)(void *ctx, const float *d, int n, int a,
                              int t, int h, int w);

/* One streaming up-stage, opened once per decode and then fed chunk by chunk.
 * Splitting open/chunk/close is what lets two stages be chained with no host
 * round trip in between: at 480x832/96ch one activation is 14.3 GB, and the
 * download+upload pair between two stages dominated the decode once host RAM
 * ran out (measured 6x slower than the same bytes at half the size). */
typedef struct {
    const vae_up *up;
    int h, w;                  /* input geometry */
    int step;
    int nhwc_f16;              /* C-2: native NDHWC FP16 device buffers */
    size_t in_plane, out_plane;
    float *cur, *nxt, *hidden, *main, *main2;
    float *hidden_ext, *main_ext, *main2_ext, *out_ext, *sc_buf;
    float *patch, *patch2, *out_chunk;
    float *f32_stage;          /* lazy NCDHW F32 staging for host I/O */
    size_t f32_stage_elems;
    /* M9g t_up only: the time conv sees frames [1, t) of the whole clip, so a
     * t_up stage accumulates its resblock result here instead of handing out
     * one chunk at a time. */
    float *d_whole, *d_tc_in, *d_tc_out, *d_n2x, *d_sp_out;
    int tup_nb;
    float *d_cache[VAE_RES_BLOCKS][2];
    float *dst;                /* host output; NULL when a sink consumes it */
    double t_conv, t_copy, t_ew, t_io, t_mark;   /* M8o diagnostics */
} vae_up_dev;

static void up_dev_close(vae_up_dev *s) {
    for (int j = 0; j < VAE_RES_BLOCKS; ++j)
        for (int k = 0; k < 2; ++k) lcat_cuda_vae_dev_free(s->d_cache[j][k]);
    lcat_cuda_vae_dev_free(s->cur); lcat_cuda_vae_dev_free(s->nxt);
    lcat_cuda_vae_dev_free(s->hidden); lcat_cuda_vae_dev_free(s->main);
    lcat_cuda_vae_dev_free(s->main2);
    lcat_cuda_vae_dev_free(s->hidden_ext); lcat_cuda_vae_dev_free(s->main_ext);
    lcat_cuda_vae_dev_free(s->main2_ext); lcat_cuda_vae_dev_free(s->out_ext);
    lcat_cuda_vae_dev_free(s->sc_buf);
    lcat_cuda_vae_dev_free(s->patch); lcat_cuda_vae_dev_free(s->patch2);
    lcat_cuda_vae_dev_free(s->out_chunk);
    lcat_cuda_vae_dev_free(s->f32_stage);
    lcat_cuda_vae_dev_free(s->d_whole); lcat_cuda_vae_dev_free(s->d_tc_in);
    lcat_cuda_vae_dev_free(s->d_tc_out); lcat_cuda_vae_dev_free(s->d_n2x);
    lcat_cuda_vae_dev_free(s->d_sp_out);
    free(s->dst);
    s->dst = NULL;
}

static int up_dev_ensure_f32_stage(vae_up_dev *s, size_t elems) {
    if (s->f32_stage && s->f32_stage_elems >= elems) return 1;
    lcat_cuda_vae_dev_free(s->f32_stage);
    s->f32_stage = (float *)lcat_cuda_vae_dev_alloc(elems * sizeof(float));
    s->f32_stage_elems = s->f32_stage ? elems : 0;
    return s->f32_stage != NULL;
}

static int up_dev_open(vae_up_dev *s, const vae_up *up, int t, int h, int w,
                       int step, int want_host_out, char *error,
                       size_t error_size) {
    memset(s, 0, sizeof(*s));
    s->up = up;
    s->h = h;
    s->w = w;
    s->step = step;
    s->nhwc_f16 = g_vae_nhwc_f16 && up->res[0].a.d_weight_f16 != NULL;
    s->in_plane = (size_t)h * w;
    s->out_plane = (size_t)(up->up_flag ? 2 * h : h) *
                   (size_t)(up->up_flag ? 2 * w : w);
    s->t_mark = g_vae_prof ? vae_now_ms() : 0.0;
    int in_max = up->in;
    int any_sc = 0;
    for (int j = 0; j < VAE_RES_BLOCKS; ++j) {
        if (up->res[j].in > in_max) in_max = up->res[j].in;
        if (up->res[j].has_sc) any_sc = 1;
    }
    if (want_host_out) {
        /* A t_up stage emits 2t-1 frames, not t. */
        size_t dst_elems = (size_t)up->out * (up->t_up ? 2 * t - 1 : t) *
                           s->out_plane;
        s->dst = (float *)malloc(dst_elems * sizeof(float));
        if (!s->dst) {
            vae_fail(error, error_size, "VAE stream dev OOM");
            return 0;
        }
    }
    const size_t ping_c = up->res_out > up->in ? (size_t)up->res_out
                                               : (size_t)up->in;
    if (s->nhwc_f16) {
        const size_t eb = sizeof(uint16_t);
        const size_t ext_c = (size_t)in_max > (size_t)up->res_out
                                 ? (size_t)in_max : (size_t)up->res_out;
        s->cur = (float *)lcat_cuda_vae_dev_alloc(
            ping_c * (size_t)step * s->in_plane * eb);
        s->nxt = (float *)lcat_cuda_vae_dev_alloc(
            ping_c * (size_t)step * s->in_plane * eb);
        s->main = (float *)lcat_cuda_vae_dev_alloc(
            (size_t)up->res_out * (size_t)step * s->in_plane * eb);
        /* Single extended [2+step, H, W, C] buffer reused for both conv a and b. */
        s->hidden_ext = (float *)lcat_cuda_vae_dev_alloc(
            ext_c * (size_t)(2 + step) * s->in_plane * eb);
        if (any_sc)
            s->sc_buf = (float *)lcat_cuda_vae_dev_alloc(
                (size_t)up->res_out * (size_t)step * s->in_plane * eb);
        if (up->up_flag && !up->t_up) {
            /* Batched n-frame spatial upsample in NDHWC FP16. */
            s->patch = (float *)lcat_cuda_vae_dev_alloc(
                (size_t)up->res_out * (size_t)step * s->out_plane * eb);
            s->out_chunk = (float *)lcat_cuda_vae_dev_alloc(
                (size_t)up->out * (size_t)step * s->out_plane * eb);
        }
        if (!s->cur || !s->nxt || !s->main || !s->hidden_ext ||
            (any_sc && !s->sc_buf) ||
            (up->up_flag && !up->t_up && (!s->patch || !s->out_chunk))) {
            vae_fail(error, error_size, "VAE stream dev nhwc scratch OOM");
            up_dev_close(s);
            return 0;
        }
        for (int j = 0; j < VAE_RES_BLOCKS; ++j) {
            for (int k = 0; k < 2; ++k) {
                size_t cn = (size_t)(k ? up->res[j].out : up->res[j].in);
                size_t bytes = cn * 2u * s->in_plane * eb;
                s->d_cache[j][k] = (float *)lcat_cuda_vae_dev_alloc(bytes);
                if (!s->d_cache[j][k] ||
                    !lcat_cuda_vae_memset_zero_dev(s->d_cache[j][k], bytes)) {
                    vae_fail(error, error_size, "VAE stream dev nhwc cache OOM");
                    up_dev_close(s);
                    return 0;
                }
            }
        }
        return 1;
    }
    /* Legacy FP32 NCDHW fallback path (when cuDNN is absent or LCAT_VAE_NHWC=0). */
    s->cur = (float *)lcat_cuda_vae_dev_alloc(
        ping_c * step * s->in_plane * sizeof(float));
    s->nxt = (float *)lcat_cuda_vae_dev_alloc(
        ping_c * step * s->in_plane * sizeof(float));
    s->hidden = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)in_max * step * s->in_plane * sizeof(float));
    s->main = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)up->res_out * step * s->in_plane * sizeof(float));
    s->main2 = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)up->res_out * step * s->in_plane * sizeof(float));
    s->hidden_ext = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)in_max * (2 + step) * s->in_plane * sizeof(float));
    s->main_ext = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)up->res_out * (2 + step) * s->in_plane * sizeof(float));
    s->main2_ext = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)up->res_out * (2 + step) * s->in_plane * sizeof(float));
    s->out_ext = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)up->res_out * (2 + step) * s->in_plane * sizeof(float));
    s->sc_buf = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)up->res_out * step * s->in_plane * sizeof(float));
    if (up->up_flag && !up->t_up) {
        s->patch = (float *)lcat_cuda_vae_dev_alloc(
            (size_t)up->res_out * s->out_plane * sizeof(float));
        s->patch2 = (float *)lcat_cuda_vae_dev_alloc(
            (size_t)up->out * s->out_plane * sizeof(float));
        s->out_chunk = (float *)lcat_cuda_vae_dev_alloc(
            (size_t)up->out * step * s->out_plane * sizeof(float));
    }
    if (!s->cur || !s->nxt || !s->hidden || !s->main || !s->main2 ||
        !s->hidden_ext || !s->main_ext || !s->main2_ext || !s->out_ext ||
        !s->sc_buf ||
        (up->up_flag && !up->t_up &&
         (!s->patch || !s->patch2 || !s->out_chunk))) {
        vae_fail(error, error_size, "VAE stream dev scratch OOM");
        up_dev_close(s);
        return 0;
    }
    for (int j = 0; j < VAE_RES_BLOCKS; ++j) {
        for (int k = 0; k < 2; ++k) {
            size_t cn = (size_t)(k ? up->res[j].out : up->res[j].in);
            s->d_cache[j][k] = (float *)lcat_cuda_vae_dev_alloc(
                cn * 2 * s->in_plane * sizeof(float));
            if (!s->d_cache[j][k] ||
                !lcat_cuda_vae_zero_dev(s->d_cache[j][k], cn * 2 * s->in_plane)) {
                vae_fail(error, error_size, "VAE stream dev feat_cache OOM");
                up_dev_close(s);
                return 0;
            }
        }
    }
    return 1;
}

/* M8o: per-class device timing.  The stage total alone cannot say whether the
 * conv, the frame shuffles or the elementwise ops dominate, so sync at each
 * class boundary (a handful per chunk). */
#define DEV_MARK(s, acc) do { if (g_vae_prof) { \
        lcat_cuda_dev_sync(); double n_ = vae_now_ms(); \
        (s)->acc += n_ - (s)->t_mark; (s)->t_mark = n_; } } while (0)

/* Resblocks for one chunk: d_in [up->in][n][h*w] on the device for frames
 * [a, a+n) -> *out_src = compact [up->res_out][n][h*w], also on the device.
 * Split out of up_dev_chunk so the t_up path (M9g) can reuse it: a t_up stage
 * accumulates these chunks into one whole-clip buffer before its Resample. */
static int up_dev_resblocks_nhwc(vae_up_dev *s, const void *d_in, int n,
                                 void **out_src, char *error,
                                 size_t error_size) {
    const vae_up *up = s->up;
    const int h = s->h, w = s->w;
    const size_t in_plane = s->in_plane;
    const size_t eb = sizeof(uint16_t);
    int ok = 1;

    if (d_in != (const void *)s->cur) {
        size_t bytes = (size_t)up->in * (size_t)n * in_plane * eb;
        if (!lcat_cuda_vae_memcpy_bytes_dev(s->cur, d_in, bytes))
            return vae_fail(error, error_size, "stream_dev nhwc: chain copy");
    }
    void *src = s->cur;
    void *dstc = s->nxt;
    uint8_t *ext = (uint8_t *)s->hidden_ext;
    for (int j = 0; j < VAE_RES_BLOCKS && ok; ++j) {
        const vae_resblock *rb = &up->res[j];
        const size_t fb_in = (size_t)rb->in * in_plane * eb;
        const size_t fb_out = (size_t)rb->out * in_plane * eb;
        /* Conv a: [cache(2) | silu(norm(src))] -> valid-frame pad_t=0 conv -> main[n]. */
        if (!lcat_cuda_vae_memcpy_bytes_dev(ext, s->d_cache[j][0], 2u * fb_in)) {
            vae_fail(error, error_size, "stream_dev nhwc: cache0 build"); ok = 0; break;
        }
        DEV_MARK(s, t_copy);
        if (!lcat_cuda_vae_rms_norm_silu_ndhwc_f16(src, rb->d_g0, rb->in,
                (size_t)n * in_plane, 1e-12f, ext + 2u * fb_in)) {
            vae_fail(error, error_size, "stream_dev nhwc: norm0+silu"); ok = 0; break;
        }
        DEV_MARK(s, t_ew);
        if (!lcat_cuda_vae_memcpy_bytes_dev(s->d_cache[j][0],
                ext + (size_t)n * fb_in, 2u * fb_in)) {
            vae_fail(error, error_size, "stream_dev nhwc: cache0 update"); ok = 0; break;
        }
        DEV_MARK(s, t_copy);
        if (!lcat_cuda_vae_conv3d_ndhwc_f16(&rb->a.desc, 2 + n, h, w, 0,
                ext, rb->a.d_weight_f16, rb->a.d_bias, NULL, s->main)) {
            vae_fail(error, error_size, "stream_dev nhwc: conv a"); ok = 0; break;
        }
        DEV_MARK(s, t_conv);
        /* Conv b: [cache(2) | silu(norm(main))] -> valid-frame pad_t=0 conv + bias + res -> dstc[n]. */
        if (!lcat_cuda_vae_memcpy_bytes_dev(ext, s->d_cache[j][1], 2u * fb_out)) {
            vae_fail(error, error_size, "stream_dev nhwc: cache1 build"); ok = 0; break;
        }
        DEV_MARK(s, t_copy);
        if (!lcat_cuda_vae_rms_norm_silu_ndhwc_f16(s->main, rb->d_g1, rb->out,
                (size_t)n * in_plane, 1e-12f, ext + 2u * fb_out)) {
            vae_fail(error, error_size, "stream_dev nhwc: norm1+silu"); ok = 0; break;
        }
        DEV_MARK(s, t_ew);
        if (!lcat_cuda_vae_memcpy_bytes_dev(s->d_cache[j][1],
                ext + (size_t)n * fb_out, 2u * fb_out)) {
            vae_fail(error, error_size, "stream_dev nhwc: cache1 update"); ok = 0; break;
        }
        DEV_MARK(s, t_copy);
        const void *res_ptr = src;
        if (rb->has_sc) {
            if (!lcat_cuda_vae_conv3d_ndhwc_f16(&rb->sc.desc, n, h, w, 0,
                    src, rb->sc.d_weight_f16, rb->sc.d_bias, NULL, s->sc_buf)) {
                vae_fail(error, error_size, "stream_dev nhwc: sc conv"); ok = 0; break;
            }
            res_ptr = s->sc_buf;
        }
        if (!lcat_cuda_vae_conv3d_ndhwc_f16(&rb->b.desc, 2 + n, h, w, 0,
                ext, rb->b.d_weight_f16, rb->b.d_bias, res_ptr, dstc)) {
            vae_fail(error, error_size, "stream_dev nhwc: conv b"); ok = 0; break;
        }
        DEV_MARK(s, t_conv);
        void *tmp = src; src = dstc; dstc = tmp;
    }
    if (!ok) return 0;
    *out_src = src;
    return 1;
}

static int up_dev_resblocks(vae_up_dev *s, const float *d_in, int n,
                            float **out_src, char *error, size_t error_size) {
    if (s->nhwc_f16) {
        void *src_v = NULL;
        if (!up_dev_resblocks_nhwc(s, d_in, n, &src_v, error, error_size))
            return 0;
        *out_src = (float *)src_v;
        return 1;
    }
    const vae_up *up = s->up;
    const int h = s->h, w = s->w;
    const size_t in_plane = s->in_plane;
    const int keep = n < 2 ? n : 2;
    const int skip = n - keep;
    int ok = 1;

    /* The resblock ping-pong swaps src/dstc, so the second resblock would
     * write into d_in if we used it directly.  A device-to-device copy of one
     * chunk costs ~1 ms; the host round trip it replaces cost ~500 ms. */
    if (d_in != s->cur &&
        !lcat_cuda_vae_frames_copy_dev(d_in, s->cur, up->in, n, n, 0, 0, n,
                                       in_plane)) {
        return vae_fail(error, error_size, "stream_dev: chain copy");
    }
    float *src = s->cur;    /* ping-pong source */
    float *dstc = s->nxt;   /* ping-pong destination */
    for (int j = 0; j < VAE_RES_BLOCKS && ok; ++j) {
        const vae_resblock *rb = &up->res[j];
        /* cache0 -> hidden_ext[0..2).  The extended buffer strides by
         * (2+n) frames/channel, exactly like host cache2_build(). */
        if (!lcat_cuda_vae_frames_copy_dev(s->d_cache[j][0], s->hidden_ext,
                rb->in, 2, 2 + n, 0, 0, 2, in_plane)) {
            vae_fail(error, error_size, "stream_dev: cache0 build"); ok = 0; break;
        }
        DEV_MARK(s, t_copy);
        /* norm/silu stay on compact [C,n,H,W] buffers; only the causal
         * conv input uses the extended [C,2+n,H,W] layout. */
        if (!lcat_cuda_vae_rms_norm_dev(src, rb->d_g0, rb->in, n, h, w,
                                        1e-12f, s->hidden) ||
            !lcat_cuda_vae_silu_dev(s->hidden,
                (size_t)rb->in * n * in_plane) ||
            !lcat_cuda_vae_frames_copy_dev(s->hidden, s->hidden_ext,
                rb->in, n, 2 + n, 0, 2, n, in_plane) ||
            !lcat_cuda_vae_frames_copy_dev(s->hidden, s->d_cache[j][0],
                rb->in, n, 2, skip, 0, keep, in_plane)) {
            vae_fail(error, error_size, "stream_dev: norm0/silu/cache0 update"); ok = 0; break;
        }
        DEV_MARK(s, t_ew);
        /* conv a: hidden_ext[2+n] -> main_ext */
        if (!lcat_cuda_vae_conv3d_dev(&rb->a.desc, 2 + n, h, w,
                s->hidden_ext, rb->a.d_weight, rb->a.d_bias, s->main_ext)) {
            vae_fail(error, error_size, "stream_dev: conv a"); ok = 0; break;
        }
        DEV_MARK(s, t_conv);
        /* main = frame_tail(main_ext, 2+n, rb->out, n); cache1 -> ext. */
        if (!lcat_cuda_vae_frames_copy_dev(s->main_ext, s->main,
                rb->out, 2 + n, n, 2, 0, n, in_plane) ||
            !lcat_cuda_vae_frames_copy_dev(s->d_cache[j][1], s->main2_ext,
                rb->out, 2, 2 + n, 0, 0, 2, in_plane)) {
            vae_fail(error, error_size, "stream_dev: frame_tail/cache1 build"); ok = 0; break;
        }
        DEV_MARK(s, t_copy);
        /* main2 = silu(norm(main, g1)), compact -> extended for conv b. */
        if (!lcat_cuda_vae_rms_norm_dev(s->main, rb->d_g1, rb->out, n, h, w,
                                        1e-12f, s->main2) ||
            !lcat_cuda_vae_silu_dev(s->main2,
                (size_t)rb->out * n * in_plane) ||
            !lcat_cuda_vae_frames_copy_dev(s->main2, s->main2_ext,
                rb->out, n, 2 + n, 0, 2, n, in_plane) ||
            !lcat_cuda_vae_frames_copy_dev(s->main2, s->d_cache[j][1],
                rb->out, n, 2, skip, 0, keep, in_plane)) {
            vae_fail(error, error_size, "stream_dev: norm1/silu/cache1 update"); ok = 0; break;
        }
        DEV_MARK(s, t_ew);
        /* conv b: main2_ext[2+n] -> out_ext */
        if (!lcat_cuda_vae_conv3d_dev(&rb->b.desc, 2 + n, h, w,
                s->main2_ext, rb->b.d_weight, rb->b.d_bias, s->out_ext)) {
            vae_fail(error, error_size, "stream_dev: conv b"); ok = 0; break;
        }
        DEV_MARK(s, t_conv);
        /* dstc = frame_tail(out_ext, 2+n, rb->out, n), compact. */
        if (!lcat_cuda_vae_frames_copy_dev(s->out_ext, dstc,
                rb->out, 2 + n, n, 2, 0, n, in_plane)) {
            vae_fail(error, error_size, "stream_dev: tail"); ok = 0; break;
        }
        DEV_MARK(s, t_copy);
        if (rb->has_sc) {
            if (!lcat_cuda_vae_conv3d_dev(&rb->sc.desc, n, h, w,
                    src, rb->sc.d_weight, rb->sc.d_bias, s->sc_buf)) {
                vae_fail(error, error_size, "stream_dev: sc conv"); ok = 0; break;
            }
            DEV_MARK(s, t_conv);
            if (!lcat_cuda_vae_add_dev(dstc, s->sc_buf,
                    (size_t)rb->out * n * in_plane)) {
                vae_fail(error, error_size, "stream_dev: sc add"); ok = 0; break;
            }
        } else {
            if (!lcat_cuda_vae_add_dev(dstc, src,
                    (size_t)rb->out * n * in_plane)) {
                vae_fail(error, error_size, "stream_dev: add residual"); ok = 0; break;
            }
        }
        DEV_MARK(s, t_ew);
        float *tmp = src; src = dstc; dstc = tmp;   /* ping-pong */
    }
    if (!ok) return 0;
    *out_src = src;
    return 1;
}

/* One chunk: d_in is [up->in][n][h*w] on the device for frames [a, a+n).
 * Writes the result to s->dst when opened for host output, otherwise hands
 * the device buffer to the sink. */
static int up_dev_chunk(vae_up_dev *s, const float *d_in, int n, int a, int t,
                        vae_stage_sink sink, void *sink_ctx,
                        char *error, size_t error_size) {
    const vae_up *up = s->up;
    const int h = s->h, w = s->w;
    const int h2 = up->up_flag ? 2 * h : h;
    const int w2 = up->up_flag ? 2 * w : w;
    const size_t in_plane = s->in_plane;
    const size_t out_plane = s->out_plane;
    int ok = 1;
    float *src = NULL;

    if (!up_dev_resblocks(s, d_in, n, &src, error, error_size)) return 0;

    /* Output: spatial upsample + spatial conv into a compact chunk, then
     * either one strided download into the host [C,t,H,W] destination or a
     * hand-off of the device buffer to the next stage. */
    if (up->up_flag) {
        if (s->nhwc_f16) {
            /* Batched n-frame nearest2x + spatial Conv3d in native NDHWC FP16. */
            if (!lcat_cuda_vae_nearest2x_ndhwc_f16(src, s->patch, n, h, w,
                                                   up->res_out) ||
                !lcat_cuda_vae_conv3d_ndhwc_f16(&up->spatial.desc, n, h2, w2, 0,
                    s->patch, up->spatial.d_weight_f16, up->spatial.d_bias,
                    NULL, s->out_chunk))
                return vae_fail(error, error_size,
                                "stream_dev nhwc: output upsample");
        } else {
            for (int k = 0; k < n && ok; ++k) {
                if (!lcat_cuda_vae_nearest2x_dev(
                        src + (size_t)k * in_plane, (size_t)n * in_plane,
                        s->patch, up->res_out, h, w) ||
                    !lcat_cuda_vae_conv3d_dev(&up->spatial.desc, 1, h2, w2,
                        s->patch, up->spatial.d_weight, up->spatial.d_bias,
                        s->patch2) ||
                    !lcat_cuda_vae_frames_copy_dev(s->patch2, s->out_chunk,
                        up->out, 1, n, 0, k, 1, out_plane)) {
                    vae_fail(error, error_size, "stream_dev: output upsample"); ok = 0; break;
                }
            }
            if (!ok) return 0;
        }
        /* The per-frame upsample is conv work, not transfer: keeping it in the
         * io bucket hid 96 single-frame 3x3 GEMMs behind the download time. */
        DEV_MARK(s, t_conv);
    }
    {
        const float *chunk = up->up_flag ? s->out_chunk : src;
        if (sink) {
            if (!sink(sink_ctx, chunk, n, a, t, h2, w2))
                return vae_fail(error, error_size, "stream_dev: sink");
        } else if (s->nhwc_f16) {
            size_t elems = (size_t)up->out * (size_t)n * out_plane;
            if (!up_dev_ensure_f32_stage(s, elems) ||
                !lcat_cuda_vae_ndhwc_f16_to_ncdhw(chunk, s->f32_stage,
                                                  up->out, n, out_plane) ||
                !lcat_cuda_vae_download_frames_strided(s->f32_stage, s->dst,
                    up->out, t, a, n, out_plane))
                return vae_fail(error, error_size,
                                "stream_dev nhwc: output download");
        } else if (!lcat_cuda_vae_download_frames_strided(chunk, s->dst,
                       up->out, t, a, n, out_plane)) {
            return vae_fail(error, error_size, "stream_dev: output download");
        }
    }
    DEV_MARK(s, t_io);
    return 1;
}

/* M9g: t_up stages on the device.
 *
 * up0 and up1 were the last two stages on the host path (2.3 s and 16.5 s of
 * a 46.7 s segment).  Their Resample is not the plain per-frame upsample the
 * chunk-local path handles: a Conv3d(3,1,1) runs over frames [1, t) of the
 * resblock result and produces two interleaved halves, scattered back as
 * out[2k+1] / out[2k+2], with out[0] taken straight from frame 0.  A chunk
 * cannot produce its own output frames because y[k] straddles the chunk
 * boundary, so the host fallback re-ran everything whole-clip with one
 * upload/download per conv call.
 *
 * Here the resblocks still stream chunk by chunk (they only look back two
 * frames, so chunking is exact) but accumulate into one whole-clip device
 * buffer.  The time conv then runs as a few batched GEMMs with a 2-frame
 * backward halo, and the spatial upsample as one batched conv per output
 * batch -- the spatial conv has kernel_t = 1, so batching over frames is
 * exact.
 *
 * Index identities, taken from upblock_run's host branch:
 *   slice[i] = act[i+1]
 *   y[i]     = w0*slice[i-2] + w1*slice[i-1] + w2*slice[i]   (pad_front = 2)
 *            = w0*whole[i-1] + w1*whole[i] + w2*whole[i+1]
 *   out[2k+1] = spatial(n2x(y[0*res_out + k]))
 *   out[2k+2] = spatial(n2x(y[1*res_out + k]))
 * A batch of y frames [c, c+nc) therefore needs whole frames [c-1, c+nc+1)
 * and lands at output frames [2c+1, 2c+2nc+1).
 */
static int tup_enabled(void) {
    const char *e = getenv("LCAT_VAE_TUP");
    return !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
}

/* Whole-clip resblock result plus the per-batch buffers.  Bounded so a long
 * clip falls back to the host path instead of exhausting the device pool. */
static size_t tup_budget_bytes(void) {
    const char *e = getenv("LCAT_VAE_TUP_MAX_MB");
    long mb = e ? atol(e) : 4096;
    if (mb <= 0) mb = 4096;
    return (size_t)mb * 1024u * 1024u;
}

static int tup_alloc(vae_up_dev *s, int t, int h, int w, int max_nb,
                     char *error, size_t error_size) {
    const vae_up *up = s->up;
    const size_t in_plane = (size_t)h * w;
    const size_t out_plane = s->out_plane;
    const size_t eb = s->nhwc_f16 ? sizeof(uint16_t) : sizeof(float);
    /* Output frames per batch, sized so the nearest2x staging buffer stays
     * near 1.2 GB (it holds 2*nb frames of res_out channels). */
    int nb = 8;
    const size_t per_frame = (size_t)up->res_out * out_plane * eb;
    if (per_frame) {
        size_t m = ((size_t)1200 * 1024u * 1024u) / (per_frame * 2);
        if (m < 1) m = 1;
        if (m > 16) m = 16;
        nb = (int)m;
    }
    if (max_nb > 0 && nb > max_nb) nb = max_nb;
    if (nb > t - 1) nb = t - 1;
    if (nb < 1) nb = 1;
    s->tup_nb = nb;
    s->d_whole = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)up->res_out * (size_t)t * in_plane * eb);
    s->d_tc_in = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)up->res_out * (size_t)(nb + 2) * in_plane * eb);
    /* Native NDHWC FP16 runs time_conv with pad_t=0 and produces nb valid frames. */
    s->d_tc_out = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)2 * (size_t)up->res_out * (size_t)(s->nhwc_f16 ? nb : nb + 2) *
        in_plane * eb);
    s->d_n2x = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)up->res_out * (size_t)(2 * nb) * out_plane * eb);
    s->d_sp_out = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)up->out * (size_t)(2 * nb) * out_plane * eb);
    if (!s->d_whole || !s->d_tc_in || !s->d_tc_out || !s->d_n2x ||
        !s->d_sp_out) {
        vae_fail(error, error_size, "VAE stream dev t_up scratch OOM");
        return 0;
    }
    return 1;
}

static int tup_emit(vae_up_dev *s, const float *d_frames, int nf, int a_out,
                    int t_main, int h2, int w2, vae_stage_sink sink,
                    void *sink_ctx, char *error, size_t error_size) {
    if (sink) {
        if (!sink(sink_ctx, d_frames, nf, a_out, t_main, h2, w2))
            return vae_fail(error, error_size, "stream_dev: t_up sink");
    } else if (s->nhwc_f16) {
        size_t elems = (size_t)s->up->out * (size_t)nf * s->out_plane;
        if (!up_dev_ensure_f32_stage(s, elems) ||
            !lcat_cuda_vae_ndhwc_f16_to_ncdhw(d_frames, s->f32_stage,
                                              s->up->out, nf, s->out_plane) ||
            !lcat_cuda_vae_download_frames_strided(s->f32_stage, s->dst,
                s->up->out, t_main, a_out, nf, s->out_plane))
            return vae_fail(error, error_size, "stream_dev nhwc: t_up download");
    } else if (!lcat_cuda_vae_download_frames_strided(d_frames, s->dst,
                   s->up->out, t_main, a_out, nf, s->out_plane)) {
        return vae_fail(error, error_size, "stream_dev: t_up download");
    }
    return 1;
}

static int upblock_run_stream_dev_tup(const vae_up *up, const float *act,
                                      int t, int h, int w, int step,
                                      vae_stage_sink sink, void *sink_ctx,
                                      float **out, char *error,
                                      size_t error_size) {
    if (out) *out = NULL;
    if (!tup_enabled() || t < 2) return 0;
    const size_t in_plane = (size_t)h * w;
    const size_t out_plane = (size_t)(up->up_flag ? 2 * h : h) *
                             (size_t)(up->up_flag ? 2 * w : w);
    const int h2 = up->up_flag ? 2 * h : h;
    const int w2 = up->up_flag ? 2 * w : w;
    const int t_main = 2 * t - 1;
    if ((size_t)up->res_out * (size_t)t * in_plane * sizeof(float) >
        tup_budget_bytes())
        return 0;   /* too long a clip for a whole-clip device buffer */

    vae_up_dev s;
    if (!up_dev_open(&s, up, t, h, w, step, sink == NULL, error, error_size))
        return 0;
    /* When feeding a downstream streaming sink, 2*nb frames must fit within the
     * sink's step budget (frame 0 emits 1 <= step; batches emit 2*nc <= step). */
    int max_nb = sink ? (step / 2) : 0;
    if (sink && max_nb < 1) {
        up_dev_close(&s);
        return 0;
    }
    if (!tup_alloc(&s, t, h, w, max_nb, error, error_size)) {
        up_dev_close(&s);
        return 0;
    }

    int ok = 1;
    /* Phase A: resblocks, chunk by chunk, accumulated into d_whole. */
    for (int a = 0; a < t && ok; a += step) {
        int n = a + step < t ? step : t - a;
        float *src = NULL;
        if (s.nhwc_f16) {
            size_t in_elems = (size_t)up->in * (size_t)n * s.in_plane;
            if (!up_dev_ensure_f32_stage(&s, in_elems) ||
                !lcat_cuda_vae_upload_frames_strided(act, s.f32_stage, up->in,
                                                     t, a, n, s.in_plane) ||
                !lcat_cuda_vae_ncdhw_to_ndhwc_f16(s.f32_stage, s.cur,
                                                  up->in, n, s.in_plane)) {
                vae_fail(error, error_size, "stream_dev nhwc: t_up chunk upload");
                ok = 0; break;
            }
        } else if (!lcat_cuda_vae_upload_frames_strided(act, s.cur, up->in,
                                                        t, a, n, s.in_plane)) {
            vae_fail(error, error_size, "stream_dev: t_up chunk upload");
            ok = 0; break;
        }
        DEV_MARK(&s, t_io);
        if (!up_dev_resblocks(&s, s.cur, n, &src, error, error_size)) {
            ok = 0; break;
        }
        if (s.nhwc_f16) {
            const size_t fb = (size_t)up->res_out * in_plane * sizeof(uint16_t);
            if (!lcat_cuda_vae_memcpy_bytes_dev(
                    (uint8_t *)s.d_whole + (size_t)a * fb, src,
                    (size_t)n * fb)) {
                vae_fail(error, error_size, "stream_dev nhwc: t_up accumulate");
                ok = 0; break;
            }
        } else if (!lcat_cuda_vae_frames_copy_dev(src, s.d_whole, up->res_out,
                                                  n, t, 0, a, n, in_plane)) {
            vae_fail(error, error_size, "stream_dev: t_up accumulate");
            ok = 0; break;
        }
        DEV_MARK(&s, t_copy);
    }

    /* Phase B, output frame 0: straight upsample of resblock frame 0. */
    if (ok) {
        if (s.nhwc_f16) {
            if (!lcat_cuda_vae_nearest2x_ndhwc_f16(s.d_whole, s.d_n2x,
                                                   1, h, w, up->res_out) ||
                !lcat_cuda_vae_conv3d_ndhwc_f16(&up->spatial.desc, 1, h2, w2, 0,
                    s.d_n2x, up->spatial.d_weight_f16, up->spatial.d_bias,
                    NULL, s.d_sp_out)) {
                vae_fail(error, error_size, "stream_dev nhwc: t_up frame0");
                ok = 0;
            }
        } else {
            if (!lcat_cuda_vae_nearest2x_dev(s.d_whole, (size_t)t * in_plane,
                                             s.d_n2x, up->res_out, h, w) ||
                !lcat_cuda_vae_conv3d_dev(&up->spatial.desc, 1, h2, w2,
                    s.d_n2x, up->spatial.d_weight, up->spatial.d_bias,
                    s.d_sp_out)) {
                vae_fail(error, error_size, "stream_dev: t_up frame0");
                ok = 0;
            }
        }
        DEV_MARK(&s, t_conv);
        if (ok) {
            ok = tup_emit(&s, s.d_sp_out, 1, 0, t_main, h2, w2, sink,
                          sink_ctx, error, error_size);
            DEV_MARK(&s, t_io);
        }
    }

    /* Phase B, the interleaved rest: y frames [c, c+nc) -> out [2c+1, 2c+2nc+1). */
    const int nb = s.tup_nb;
    for (int c = 0; ok && c < t - 1; c += nb) {
        const int nc = t - 1 - c < nb ? t - 1 - c : nb;
        const int need = nc + 2;
        const int src0 = c - 1;
        const int lo = src0 < 1 ? 1 : src0;
        const int hi = src0 + need > t ? t : src0 + need;
        if (s.nhwc_f16) {
            const size_t fb = (size_t)up->res_out * in_plane * sizeof(uint16_t);
            if (!lcat_cuda_vae_memset_zero_dev(s.d_tc_in, (size_t)need * fb)) {
                vae_fail(error, error_size, "stream_dev nhwc: t_up tconv clear");
                ok = 0; break;
            }
            if (hi > lo &&
                !lcat_cuda_vae_memcpy_bytes_dev(
                    (uint8_t *)s.d_tc_in + (size_t)(lo - src0) * fb,
                    (const uint8_t *)s.d_whole + (size_t)lo * fb,
                    (size_t)(hi - lo) * fb)) {
                vae_fail(error, error_size, "stream_dev nhwc: t_up tconv input");
                ok = 0; break;
            }
            DEV_MARK(&s, t_copy);
            if (!lcat_cuda_vae_conv3d_ndhwc_f16(&up->time_conv.desc, need, h, w,
                    0, s.d_tc_in, up->time_conv.d_weight_f16,
                    up->time_conv.d_bias, NULL, s.d_tc_out)) {
                vae_fail(error, error_size, "stream_dev nhwc: t_up tconv");
                ok = 0; break;
            }
            DEV_MARK(&s, t_conv);
            if (!lcat_cuda_vae_time_deinterleave_n2x_ndhwc_f16(
                    s.d_tc_out, s.d_n2x, nc, h, w, up->res_out)) {
                vae_fail(error, error_size, "stream_dev nhwc: t_up deinterleave");
                ok = 0; break;
            }
            DEV_MARK(&s, t_ew);
            if (!lcat_cuda_vae_conv3d_ndhwc_f16(&up->spatial.desc, 2 * nc,
                    h2, w2, 0, s.d_n2x, up->spatial.d_weight_f16,
                    up->spatial.d_bias, NULL, s.d_sp_out)) {
                vae_fail(error, error_size, "stream_dev nhwc: t_up spatial");
                ok = 0; break;
            }
            DEV_MARK(&s, t_conv);
        } else {
            if (!lcat_cuda_vae_zero_dev(s.d_tc_in,
                                        (size_t)up->res_out * need * in_plane)) {
                vae_fail(error, error_size, "stream_dev: t_up tconv clear");
                ok = 0; break;
            }
            if (hi > lo &&
                !lcat_cuda_vae_frames_copy_dev(s.d_whole, s.d_tc_in, up->res_out,
                    t, need, lo, lo - src0, hi - lo, in_plane)) {
                vae_fail(error, error_size, "stream_dev: t_up tconv input");
                ok = 0; break;
            }
            DEV_MARK(&s, t_copy);
            if (!lcat_cuda_vae_conv3d_dev(&up->time_conv.desc, need, h, w,
                    s.d_tc_in, up->time_conv.d_weight, up->time_conv.d_bias,
                    s.d_tc_out)) {
                vae_fail(error, error_size, "stream_dev: t_up tconv");
                ok = 0; break;
            }
            DEV_MARK(&s, t_conv);
            for (int jj = 0; jj < 2 * nc && ok; ++jj) {
                const int k = jj >> 1, b = jj & 1;
                if (!lcat_cuda_vae_nearest2x_dev_strided(
                        s.d_tc_out + ((size_t)b * up->res_out * need + 2 + k) *
                                     in_plane,
                        (size_t)need * in_plane,
                        s.d_n2x + (size_t)jj * out_plane,
                        (size_t)(2 * nc) * out_plane,
                        up->res_out, h, w)) {
                    vae_fail(error, error_size, "stream_dev: t_up nearest2x");
                    ok = 0;
                }
            }
            if (!ok) break;
            DEV_MARK(&s, t_ew);
            if (!lcat_cuda_vae_conv3d_dev(&up->spatial.desc, 2 * nc, h2, w2,
                    s.d_n2x, up->spatial.d_weight, up->spatial.d_bias,
                    s.d_sp_out)) {
                vae_fail(error, error_size, "stream_dev: t_up spatial");
                ok = 0; break;
            }
            DEV_MARK(&s, t_conv);
        }
        if (!tup_emit(&s, s.d_sp_out, 2 * nc, 2 * c + 1, t_main, h2, w2,
                      sink, sink_ctx, error, error_size)) {
            ok = 0; break;
        }
        DEV_MARK(&s, t_io);
    }

    if (g_vae_prof)
        fprintf(stderr, "vae-prof stream_dev_tup t=%d %dx%d step=%d nb=%d  "
                "conv %8.1f  copy %8.1f  ew %8.1f  io %8.1f ms\n",
                t, h, w, step, s.tup_nb, s.t_conv, s.t_copy, s.t_ew, s.t_io);
    if (!ok) {
        if (error && error_size && !error[0])
            snprintf(error, error_size, "stream_dev: t_up unknown failure");
        up_dev_close(&s);
        return 0;
    }
    if (out) { *out = s.dst; s.dst = NULL; }
    up_dev_close(&s);
    return 1;
}

/* Driver: opens the stage and feeds it every chunk from the host tensor.
 * With a sink the stage never allocates a host output, and *out stays NULL. */
static int upblock_run_stream_dev(const vae_up *up, const float *act,
                                  int t, int h, int w, int step,
                                  vae_stage_sink sink, void *sink_ctx,
                                  float **out, char *error, size_t error_size) {
    if (out) *out = NULL;
    if (step <= 0 || !g_vae_stream_up || !g_vae_gpu || !g_vae_stream_dev)
        return 0;   /* caller falls back to upblock_run_stream */
    if (up->t_up)
        return upblock_run_stream_dev_tup(up, act, t, h, w, step, sink,
                                          sink_ctx, out, error, error_size);
    vae_up_dev s;
    if (!up_dev_open(&s, up, t, h, w, step, sink == NULL, error, error_size))
        return 0;
    int ok = 1;
    for (int a = 0; a < t && ok; a += step) {
        int n = a + step < t ? step : t - a;
        /* cur = act[a .. a+n), gathered straight from the host tensor. */
        if (s.nhwc_f16) {
            size_t in_elems = (size_t)up->in * (size_t)n * s.in_plane;
            if (!up_dev_ensure_f32_stage(&s, in_elems) ||
                !lcat_cuda_vae_upload_frames_strided(act, s.f32_stage, up->in,
                                                     t, a, n, s.in_plane) ||
                !lcat_cuda_vae_ncdhw_to_ndhwc_f16(s.f32_stage, s.cur,
                                                  up->in, n, s.in_plane)) {
                vae_fail(error, error_size, "stream_dev nhwc: chunk upload");
                ok = 0;
                break;
            }
        } else if (!lcat_cuda_vae_upload_frames_strided(act, s.cur, up->in, t,
                                                        a, n, s.in_plane)) {
            vae_fail(error, error_size, "stream_dev: chunk upload");
            ok = 0;
            break;
        }
        DEV_MARK(&s, t_io);
        if (!up_dev_chunk(&s, s.cur, n, a, t, sink, sink_ctx, error,
                          error_size)) {
            ok = 0;
            break;
        }
    }
    if (g_vae_prof)
        fprintf(stderr, "vae-prof stream_dev t=%d %dx%d step=%d  conv %8.1f  "
                "copy %8.1f  ew %8.1f  io %8.1f ms\n", t, h, w, step,
                s.t_conv, s.t_copy, s.t_ew, s.t_io);
    if (!ok) {
        if (error && error_size && !error[0])
            snprintf(error, error_size, "stream_dev: unknown failure");
        up_dev_close(&s);
        return 0;
    }
    if (out) { *out = s.dst; s.dst = NULL; }
    up_dev_close(&s);
    return 1;
}
static float *upblock_run_stream(const vae_up *up, const float *act,
                                 int t, int h, int w, int step,
                                 char *error, size_t error_size) {
    if (up->t_up || step <= 0 || !g_vae_stream_up)
        return upblock_run_chunked(up, act, t, h, w, 0, error, error_size);

    const int h2 = up->up_flag ? 2 * h : h;
    const int w2 = up->up_flag ? 2 * w : w;
    const size_t in_plane = (size_t)h * w;
    const size_t out_plane = (size_t)h2 * w2;
    float *dst = (float *)calloc((size_t)up->out * t * out_plane, sizeof(float));
    if (!dst) {
        vae_fail(error, error_size, "VAE streaming upblock OOM");
        return NULL;
    }

    vae_cache2 cache[VAE_RES_BLOCKS][2];
    int cache_ok = 1;
    memset(cache, 0, sizeof(cache));
    for (int j = 0; j < VAE_RES_BLOCKS; ++j) {
        cache_ok = cache_ok &&
                   cache2_alloc(&cache[j][0], up->res[j].in, h, w) &&
                   cache2_alloc(&cache[j][1], up->res[j].out, h, w);
    }
    if (!cache_ok) {
        for (int j = 0; j < VAE_RES_BLOCKS; ++j) {
            cache2_free(&cache[j][0]); cache2_free(&cache[j][1]);
        }
        free(dst);
        vae_fail(error, error_size, "VAE feat_cache OOM");
        return NULL;
    }

    int ok = 1;
    for (int a = 0; a < t && ok; a += step) {
        int n = a + step < t ? step : t - a;
        float *cur = frame_slice(act, up->in, t, a, n, in_plane);
        if (!cur) { ok = vae_fail(error, error_size, "VAE stream frame OOM"); break; }

        for (int j = 0; j < VAE_RES_BLOCKS && ok; ++j) {
            const vae_resblock *rb = &up->res[j];
            float *hidden = NULL, *hidden_ext = NULL, *main_ext = NULL;
            float *main = NULL, *main2 = NULL, *main2_ext = NULL;
            float *out_ext = NULL, *step_out = NULL, *sc = NULL;

            hidden = (float *)malloc((size_t)rb->in * n * in_plane * sizeof(float));
            hidden_ext = (float *)malloc((size_t)rb->in * (2 + n) * in_plane * sizeof(float));
            main_ext = (float *)malloc((size_t)rb->out * (2 + n) * in_plane * sizeof(float));
            ok = hidden && hidden_ext && main_ext;
            if (!ok) { ok = vae_fail(error, error_size, "VAE stream resblock OOM"); goto next; }
            ok = norm_run(cur, rb->g0, rb->in, n, h, w, hidden, error, error_size);
            if (!ok) goto next;
            silu_inplace(hidden, (size_t)rb->in * n * in_plane);
            cache2_build(&cache[j][0], hidden, n, hidden_ext);
            ok = conv_run(&rb->a, hidden_ext, 2 + n, h, w, main_ext, error, error_size);
            if (!ok) goto next;
            main = frame_tail(main_ext, 2 + n, rb->out, n, in_plane);
            cache2_update(&cache[j][0], hidden, n);
            if (!main) { ok = vae_fail(error, error_size, "VAE stream frame OOM"); goto next; }

            main2 = (float *)malloc((size_t)rb->out * n * in_plane * sizeof(float));
            main2_ext = (float *)malloc((size_t)rb->out * (2 + n) * in_plane * sizeof(float));
            out_ext = (float *)malloc((size_t)rb->out * (2 + n) * in_plane * sizeof(float));
            ok = main2 && main2_ext && out_ext;
            if (!ok) { ok = vae_fail(error, error_size, "VAE stream resblock OOM"); goto next; }
            ok = norm_run(main, rb->g1, rb->out, n, h, w, main2, error, error_size);
            if (!ok) goto next;
            silu_inplace(main2, (size_t)rb->out * n * in_plane);
            cache2_build(&cache[j][1], main2, n, main2_ext);
            ok = conv_run(&rb->b, main2_ext, 2 + n, h, w, out_ext, error, error_size);
            if (!ok) goto next;
            step_out = frame_tail(out_ext, 2 + n, rb->out, n, in_plane);
            cache2_update(&cache[j][1], main2, n);
            if (!step_out) { ok = vae_fail(error, error_size, "VAE stream frame OOM"); goto next; }

            if (rb->has_sc) {
                sc = (float *)malloc((size_t)rb->out * n * in_plane * sizeof(float));
                if (!sc) { ok = vae_fail(error, error_size, "VAE stream shortcut OOM"); goto next; }
                ok = conv_run(&rb->sc, cur, n, h, w, sc, error, error_size);
                if (ok) add_inplace(step_out, sc, (size_t)rb->out * n * in_plane);
            } else {
                /* has_sc == 0 iff in == out in read_resblock(). */
                add_inplace(step_out, cur, (size_t)rb->out * n * in_plane);
            }
next:
            free(hidden); free(hidden_ext); free(main_ext);
            free(main); free(main2); free(main2_ext);
            free(out_ext); free(sc);
            if (ok) {
                float *old = cur;
                cur = step_out;          /* keep the new chunk alive */
                step_out = NULL;
                free(old);
            } else {
                free(step_out);
            }
        }
        if (!ok) { free(cur); break; }

        if (up->up_flag) {
            float *patch = (float *)malloc((size_t)up->res_out * out_plane * sizeof(float));
            float *patch2 = (float *)malloc((size_t)up->out * out_plane * sizeof(float));
            if (!patch || !patch2) {
                free(patch); free(patch2); free(cur);
                ok = vae_fail(error, error_size, "VAE stream spatial OOM");
                break;
            }
            for (int k = 0; k < n; ++k) {
                nearest2x(cur + (size_t)k * in_plane, (size_t)n * in_plane,
                          patch, up->res_out, h, w);
                ok = conv_run(&up->spatial, patch, 1, h2, w2, patch2, error, error_size);
                if (!ok) break;
                scatter_frame(dst, up->out, t, patch2, a + k, out_plane);
            }
            free(patch); free(patch2);
        } else {
            for (int c = 0; c < up->out; ++c)
                memcpy(dst + ((size_t)c * t + a) * out_plane,
                       cur + (size_t)c * n * out_plane,
                       n * out_plane * sizeof(float));
        }
        free(cur);
    }

    for (int j = 0; j < VAE_RES_BLOCKS; ++j) {
        cache2_free(&cache[j][0]); cache2_free(&cache[j][1]);
    }
    if (!ok) { free(dst); return NULL; }
    return dst;
}

/* M8n: same cached head, fully device-resident.  The input activation is
 * [C,t,H,W] on the host (~7.5 GB at 480x832/49 frames), so only one chunk is
 * uploaded; norm/silu/cache/conv/tail stay in VRAM and one compact RGB chunk
 * is downloaded per step. */
/* Device-resident 96 -> 3 head, split into open/chunk/close so the last
 * up-stage can hand its frames straight over (see vae_up_dev).  At 480x832
 * the activation it consumes is 14.3 GB, and the download+upload pair that
 * used to sit here was the single largest cost in the decode. */
typedef struct {
    const lcat_wan21_vae_decoder *d;
    int h, w;
    int nhwc_f16;
    size_t plane;
    float *normed, *ext, *rgb_ext, *rgb_tail, *cache;
    float *out;          /* host RGB [3][t][plane] */
    int t;
} vae_head_dev;

static void head_dev_close(vae_head_dev *s) {
    lcat_cuda_vae_dev_free(s->cache);
    lcat_cuda_vae_dev_free(s->rgb_tail);
    lcat_cuda_vae_dev_free(s->rgb_ext);
    lcat_cuda_vae_dev_free(s->ext);
    lcat_cuda_vae_dev_free(s->normed);
    memset(s, 0, sizeof(*s));
}

static int head_dev_open(vae_head_dev *s, const lcat_wan21_vae_decoder *d,
                         int t, int h, int w, float *out, char *error,
                         size_t error_size) {
    memset(s, 0, sizeof(*s));
    if (!g_vae_stream_head || !g_vae_gpu || !g_vae_stream_dev ||
        !d->d_head_gamma || !(d->head.d_weight || d->head.d_weight_f16))
        return 0;
    const int step = g_vae_stream_step;
    s->d = d;
    s->h = h;
    s->w = w;
    s->t = t;
    s->nhwc_f16 = g_vae_nhwc_f16 && d->head.d_weight_f16 != NULL;
    s->plane = (size_t)h * w;
    s->out = out;
    if (s->nhwc_f16) {
        const size_t eb = sizeof(uint16_t);
        const size_t cache_bytes = (size_t)96 * 2u * s->plane * eb;
        s->ext = (float *)lcat_cuda_vae_dev_alloc(
            (size_t)96 * (size_t)(2 + step) * s->plane * eb);
        s->rgb_ext = (float *)lcat_cuda_vae_dev_alloc(
            (size_t)3 * (size_t)step * s->plane * eb);
        s->rgb_tail = (float *)lcat_cuda_vae_dev_alloc(
            (size_t)3 * (size_t)step * s->plane * sizeof(float));
        s->cache = (float *)lcat_cuda_vae_dev_alloc(cache_bytes);
        if (!s->ext || !s->rgb_ext || !s->rgb_tail || !s->cache ||
            !lcat_cuda_vae_memset_zero_dev(s->cache, cache_bytes)) {
            vae_fail(error, error_size, "vae_decode head dev nhwc OOM");
            head_dev_close(s);
            return 0;
        }
        return 1;
    }
    const size_t cur_elems = (size_t)96 * step * s->plane;
    s->normed = (float *)lcat_cuda_vae_dev_alloc(cur_elems * sizeof(float));
    s->ext = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)96 * (2 + step) * s->plane * sizeof(float));
    s->rgb_ext = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)3 * (2 + step) * s->plane * sizeof(float));
    s->rgb_tail = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)3 * step * s->plane * sizeof(float));
    s->cache = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)96 * 2 * s->plane * sizeof(float));
    if (!s->normed || !s->ext || !s->rgb_ext || !s->rgb_tail || !s->cache ||
        !lcat_cuda_vae_zero_dev(s->cache, (size_t)96 * 2 * s->plane)) {
        vae_fail(error, error_size, "vae_decode head dev OOM");
        head_dev_close(s);
        return 0;
    }
    return 1;
}

/* d_in is [96][n][plane] (or [n][h][w][96] FP16 when nhwc_f16) on device. */
static int head_dev_chunk(vae_head_dev *s, const float *d_in, int n, int a,
                          int t, int h, int w) {
    const lcat_wan21_vae_decoder *d = s->d;
    const size_t plane = s->plane;
    if (h != s->h || w != s->w) return 0;
    if (s->nhwc_f16) {
        const size_t fb = (size_t)96 * plane * sizeof(uint16_t);
        uint8_t *ext = (uint8_t *)s->ext;
        return
            lcat_cuda_vae_memcpy_bytes_dev(ext, s->cache, 2u * fb) &&
            lcat_cuda_vae_rms_norm_silu_ndhwc_f16(d_in, d->d_head_gamma, 96,
                (size_t)n * plane, 1e-12f, ext + 2u * fb) &&
            lcat_cuda_vae_memcpy_bytes_dev(s->cache, ext + (size_t)n * fb,
                2u * fb) &&
            lcat_cuda_vae_conv3d_ndhwc_f16(&d->head.desc, 2 + n, h, w, 0,
                ext, d->head.d_weight_f16, d->head.d_bias, NULL, s->rgb_ext) &&
            lcat_cuda_vae_ndhwc_f16_to_ncdhw(s->rgb_ext, s->rgb_tail,
                3, n, plane) &&
            lcat_cuda_vae_download_frames_strided(s->rgb_tail, s->out,
                3, t, a, n, plane);
    }
    const int keep = n < 2 ? n : 2;
    const int skip = n - keep;
    return
        lcat_cuda_vae_rms_norm_dev(d_in, d->d_head_gamma, 96, n, h, w,
                                   1e-12f, s->normed) &&
        lcat_cuda_vae_silu_dev(s->normed, (size_t)96 * n * plane) &&
        lcat_cuda_vae_frames_copy_dev(s->cache, s->ext,
            96, 2, 2 + n, 0, 0, 2, plane) &&
        lcat_cuda_vae_frames_copy_dev(s->normed, s->ext,
            96, n, 2 + n, 0, 2, n, plane) &&
        lcat_cuda_vae_frames_copy_dev(s->normed, s->cache,
            96, n, 2, skip, 0, keep, plane) &&
        lcat_cuda_vae_conv3d_dev(&d->head.desc, 2 + n, h, w, s->ext,
            d->head.d_weight, d->head.d_bias, s->rgb_ext) &&
        lcat_cuda_vae_frames_copy_dev(s->rgb_ext, s->rgb_tail,
            3, 2 + n, n, 2, 0, n, plane) &&
        lcat_cuda_vae_download_frames_strided(s->rgb_tail, s->out,
            3, t, a, n, plane);
}

static int head_run_stream_dev(const lcat_wan21_vae_decoder *d,
                               const float *act, int t, int h, int w,
                               float *out, char *error, size_t error_size) {
    vae_head_dev s;
    if (!head_dev_open(&s, d, t, h, w, out, error, error_size)) return 0;
    const int step = g_vae_stream_step;
    float *cur = (float *)lcat_cuda_vae_dev_alloc(
        (size_t)96 * (size_t)step * s.plane * sizeof(float));
    void *cur_f16 = s.nhwc_f16 ? lcat_cuda_vae_dev_alloc(
        (size_t)96 * (size_t)step * s.plane * sizeof(uint16_t)) : NULL;
    int ok = cur != NULL && (!s.nhwc_f16 || cur_f16 != NULL);
    for (int a = 0; a < t && ok; a += step) {
        int n = a + step < t ? step : t - a;
        if (!lcat_cuda_vae_upload_frames_strided(act, cur, 96, t, a, n,
                                                 s.plane)) {
            vae_fail(error, error_size, "vae_decode head dev upload");
            ok = 0;
        } else if (s.nhwc_f16) {
            if (!lcat_cuda_vae_ncdhw_to_ndhwc_f16(cur, cur_f16, 96, n,
                                                  s.plane) ||
                !head_dev_chunk(&s, (const float *)cur_f16, n, a, t, h, w)) {
                vae_fail(error, error_size, "vae_decode head dev nhwc chunk");
                ok = 0;
            }
        } else if (!head_dev_chunk(&s, cur, n, a, t, h, w)) {
            vae_fail(error, error_size, "vae_decode head dev chunk");
            ok = 0;
        }
    }
    lcat_cuda_vae_dev_free(cur_f16);
    lcat_cuda_vae_dev_free(cur);
    head_dev_close(&s);
    return ok;
}

/* Sink adapter so the last up-stage can drive the head directly. */
typedef struct {
    vae_head_dev *head;
    char *error;
    size_t error_size;
} head_chain_ctx;

/* M9o: feed each chunk of up2's device output directly into the already-open
 * up3 device stage, which in turn feeds the fused head.  `up_dev_resblocks`
 * copies the foreign device pointer into its own ping-pong buffer, so this is
 * the same arithmetic as download + re-upload, with no pageable host staging. */
typedef struct {
    vae_up_dev *next;
    vae_stage_sink next_sink;
    void *next_ctx;
    char *error;
    size_t error_size;
    int ok;
} up23_chain_ctx;

static int up23_chain_sink(void *ctx, const float *d_in, int n, int a,
                           int t, int h, int w) {
    up23_chain_ctx *c = (up23_chain_ctx *)ctx;
    if (!up_dev_chunk(c->next, d_in, n, a, t, c->next_sink, c->next_ctx,
                      c->error, c->error_size)) {
        c->ok = 0;
        return 0;
    }
    return 1;
}

static int head_chain_sink(void *ctx, const float *d_in, int n, int a,
                           int t, int h, int w) {
    head_chain_ctx *c = (head_chain_ctx *)ctx;
    if (head_dev_chunk(c->head, d_in, n, a, t, h, w)) return 1;
    if (c->error && c->error_size && !c->error[0])
        snprintf(c->error, c->error_size, "vae_decode head dev chain");
    return 0;
}

/* M8d: one cached causal conv for the 96 -> 3 head. */
static int head_run_stream(const lcat_wan21_vae_decoder *d, const float *act,
                           int t, int h, int w, float *out,
                           char *error, size_t error_size) {
    const size_t plane = (size_t)h * w;
    const int step = g_vae_stream_step;
    vae_cache2 cache;
    if (!cache2_alloc(&cache, 96, h, w))
        return vae_fail(error, error_size, "vae_decode head cache OOM");
    int ok = 1;
    for (int a = 0; a < t && ok; a += step) {
        int n = a + step < t ? step : t - a;
        float *slice = frame_slice(act, 96, t, a, n, plane);
        float *normed = (float *)malloc((size_t)96 * n * plane * sizeof(float));
        float *ext = (float *)malloc((size_t)96 * (2 + n) * plane * sizeof(float));
        float *rgb_ext = (float *)malloc((size_t)3 * (2 + n) * plane * sizeof(float));
        if (!slice || !normed || !ext || !rgb_ext) {
            ok = vae_fail(error, error_size, "vae_decode head stream OOM");
        } else {
            ok = norm_run(slice, d->head_gamma, 96, n, h, w, normed, error, error_size);
            if (ok) {
                silu_inplace(normed, (size_t)96 * n * plane);
                cache2_build(&cache, normed, n, ext);
                ok = conv_run(&d->head, ext, 2 + n, h, w, rgb_ext, error, error_size);
            }
            if (ok) {
                for (int c = 0; c < 3; ++c)
                    memcpy(out + ((size_t)c * t + a) * plane,
                           rgb_ext + ((size_t)c * (2 + n) + 2) * plane,
                           n * plane * sizeof(float));
                cache2_update(&cache, normed, n);
            }
        }
        free(slice); free(normed); free(ext); free(rgb_ext);
    }
    cache2_free(&cache);
    return ok;
}

/* Frame-chunked execution of a temporal stage.
 *
 * Every convolution here is causal with pad_front = 2, so one conv needs two
 * frames of left context.  A stage chains 3 resblocks x 2 convs, so the slice
 * must reach 12 frames back for the output to match the whole-clip run --
 * with only 2 frames the tail of every chunk is visibly wrong (measured
 * cosine 0.99979 at 2 frames of context).  Running the stage on the slice
 * [a-12, b) and keeping the last (b-a) output frames is then exactly
 * equivalent, while the working set drops from the full clip to chunk+12
 * frames.  At 480x832 / 49 frames one activation is 7.5 GB, so the
 * whole-clip form needed ~37 GB of host RAM inside a single resblock and
 * spent most of its time paging (up3 measured 242 s for the same FLOPs that
 * up2 does in 68 s). */
#define VAE_STAGE_LEFT 12   /* 3 resblocks x 2 causal 3x3x3 convs */

static float *upblock_run_chunked(const vae_up *up, const float *act,
                                  int t, int h, int w, int chunk,
                                  char *error, size_t error_size) {
    /* A temporal upsample rewrites the frame grid, so those stages stay
     * whole-clip (up0/up1 are only ~5% of the decode). */
    if (up->t_up || chunk <= 0 || chunk >= t)
        return upblock_run(up, act, t, h, w, error, error_size);

    const int left = VAE_STAGE_LEFT;
    const int h2 = up->up_flag ? 2 * h : h;
    const int w2 = up->up_flag ? 2 * w : w;
    const size_t in_plane = (size_t)h * w;
    const size_t out_plane = (size_t)h2 * w2;
    float *dst = (float *)malloc((size_t)up->out * t * out_plane * sizeof(float));
    float *slice = (float *)malloc((size_t)up->in * (chunk + left) * in_plane *
                                   sizeof(float));
    if (!dst || !slice) {
        free(dst); free(slice);
        vae_fail(error, error_size, "VAE chunked upblock OOM");
        return NULL;
    }
    for (int a = 0; a < t; a += chunk) {
        int b = a + chunk < t ? a + chunk : t;
        int s = a - left > 0 ? a - left : 0;
        int ts = b - s;
        for (int c = 0; c < up->in; ++c)
            memcpy(slice + (size_t)c * ts * in_plane,
                   act + ((size_t)c * t + s) * in_plane,
                   (size_t)ts * in_plane * sizeof(float));
        float *tmp = upblock_run(up, slice, ts, h, w, error, error_size);
        if (!tmp) { free(dst); free(slice); return NULL; }
        int keep = b - a, off = a - s;
        for (int c = 0; c < up->out; ++c)
            memcpy(dst + ((size_t)c * t + a) * out_plane,
                   tmp + ((size_t)c * ts + off) * out_plane,
                   (size_t)keep * out_plane * sizeof(float));
        free(tmp);
    }
    free(slice);
    return dst;
}

/* Same trick for the 96 -> 3 head conv, which is another causal 3x3x3 layer
 * over the largest activation in the graph. */
static int head_run_chunked(const lcat_wan21_vae_decoder *d, const float *act,
                            int t, int h, int w, int chunk, float *out,
                            char *error, size_t error_size) {
    const size_t plane = (size_t)h * w;
    if (chunk <= 0 || chunk >= t) {
        float *head_in = (float *)malloc((size_t)96 * t * plane * sizeof(float));
        float *head_out = (float *)malloc((size_t)3 * t * plane * sizeof(float));
        int ok = head_in && head_out;
        if (!ok) {
            free(head_in); free(head_out);
            return vae_fail(error, error_size, "vae_decode head OOM");
        }
        ok = norm_run(act, d->head_gamma, 96, t, h, w, head_in, error, error_size);
        if (ok) {
            silu_inplace(head_in, (size_t)96 * t * plane);
            ok = conv_run(&d->head, head_in, t, h, w, head_out, error, error_size);
        }
        if (ok) memcpy(out, head_out, (size_t)3 * t * plane * sizeof(float));
        free(head_in); free(head_out);
        return ok;
    }

    float *slice = (float *)malloc((size_t)96 * (chunk + 2) * plane * sizeof(float));
    float *normed = (float *)malloc((size_t)96 * (chunk + 2) * plane * sizeof(float));
    float *rgb = (float *)malloc((size_t)3 * (chunk + 2) * plane * sizeof(float));
    if (!slice || !normed || !rgb) {
        free(slice); free(normed); free(rgb);
        return vae_fail(error, error_size, "vae_decode head OOM");
    }
    int ok = 1;
    for (int a = 0; ok && a < t; a += chunk) {
        int b = a + chunk < t ? a + chunk : t;
        /* One causal 3x3x3 conv: two frames of left context. */
        int s = a - 2 > 0 ? a - 2 : 0;
        int ts = b - s;
        for (int c = 0; c < 96; ++c)
            memcpy(slice + (size_t)c * ts * plane,
                   act + ((size_t)c * t + s) * plane,
                   (size_t)ts * plane * sizeof(float));
        ok = norm_run(slice, d->head_gamma, 96, ts, h, w, normed, error, error_size);
        if (ok) {
            silu_inplace(normed, (size_t)96 * ts * plane);
            ok = conv_run(&d->head, normed, ts, h, w, rgb, error, error_size);
        }
        if (ok) {
            int keep = b - a, off = a - s;
            for (int c = 0; c < 3; ++c)
                memcpy(out + ((size_t)c * t + a) * plane,
                       rgb + ((size_t)c * ts + off) * plane,
                       (size_t)keep * plane * sizeof(float));
        }
    }
    free(slice); free(normed); free(rgb);
    return ok;
}

/* C-2: run conv2 -> conv1 -> middle[0] -> attn -> middle[1] entirely on GPU
 * using the already-resident weights, avoiding ~10 host<->GPU bounces and CPU
 * silu/add (~2.0 s saved per 93-frame 480x832 decode). */
static float *mid_stem_dev(const lcat_wan21_vae_decoder *d,
                           const float *scaled_z, int frames, int height,
                           int width, double *prof) {
    if (!g_vae_gpu || !g_vae_stream_dev || !d->conv2.d_weight ||
        !d->conv1.d_weight || !d->middle[0].a.d_weight ||
        !d->attn.qkv.d_weight || !d->middle[1].a.d_weight)
        return NULL;
    const size_t plane = (size_t)frames * (size_t)height * (size_t)width;
    const size_t n16 = (size_t)LCAT_VAE_Z_DIM * plane;
    const size_t n384 = (size_t)384 * plane;
    const size_t nqkv = (size_t)1152 * plane;

    float *d_a = (float *)lcat_cuda_vae_dev_alloc(n16 * sizeof(float));
    float *d_b = (float *)lcat_cuda_vae_dev_alloc(n16 * sizeof(float));
    float *d_x = (float *)lcat_cuda_vae_dev_alloc(n384 * sizeof(float));
    float *d_y = (float *)lcat_cuda_vae_dev_alloc(n384 * sizeof(float));
    float *d_tmp = (float *)lcat_cuda_vae_dev_alloc(n384 * sizeof(float));
    float *d_qkv = (float *)lcat_cuda_vae_dev_alloc(nqkv * sizeof(float));
    float *host_out = (float *)malloc(n384 * sizeof(float));
    int ok = d_a && d_b && d_x && d_y && d_tmp && d_qkv && host_out;
    if (ok) ok = lcat_cuda_vae_upload(scaled_z, n16 * sizeof(float), d_a);
    if (ok) {
        ok = lcat_cuda_vae_conv3d_dev(&d->conv2.desc, frames, height, width,
                                      d_a, d->conv2.d_weight, d->conv2.d_bias, d_b);
        vae_prof_mark("conv2", prof);
    }
    if (ok) {
        ok = lcat_cuda_vae_conv3d_dev(&d->conv1.desc, frames, height, width,
                                      d_b, d->conv1.d_weight, d->conv1.d_bias, d_x);
        vae_prof_mark("conv1", prof);
    }
    for (int i = 0; ok && i < 2; ++i) {
        const vae_resblock *rb = &d->middle[i];
        ok = lcat_cuda_vae_rms_norm_dev(d_x, rb->d_g0, 384, frames, height,
                                        width, 1e-12f, d_tmp) &&
             lcat_cuda_vae_silu_dev(d_tmp, n384) &&
             lcat_cuda_vae_conv3d_dev(&rb->a.desc, frames, height, width,
                                      d_tmp, rb->a.d_weight, rb->a.d_bias, d_y) &&
             lcat_cuda_vae_rms_norm_dev(d_y, rb->d_g1, 384, frames, height,
                                        width, 1e-12f, d_tmp) &&
             lcat_cuda_vae_silu_dev(d_tmp, n384) &&
             lcat_cuda_vae_conv3d_dev(&rb->b.desc, frames, height, width,
                                      d_tmp, rb->b.d_weight, rb->b.d_bias, d_y) &&
             lcat_cuda_vae_add_dev(d_y, d_x, n384);
        { float *sw = d_x; d_x = d_y; d_y = sw; }
        vae_prof_mark(i == 0 ? "mid0" : "mid2", prof);
        if (ok && i == 0) {
            ok = lcat_cuda_vae_rms_norm_dev(d_x, d->attn.d_g0, 384, frames,
                                            height, width, 1e-12f, d_y) &&
                 lcat_cuda_vae_conv3d_dev(&d->attn.qkv.desc, frames, height,
                                          width, d_y, d->attn.qkv.d_weight,
                                          d->attn.qkv.d_bias, d_qkv) &&
                 lcat_cuda_vae_attention_dev(d_qkv, 384, frames,
                                             height * width, d_y) &&
                 lcat_cuda_vae_conv3d_dev(&d->attn.proj.desc, frames, height,
                                          width, d_y, d->attn.proj.d_weight,
                                          d->attn.proj.d_bias, d_tmp) &&
                 lcat_cuda_vae_add_dev(d_x, d_tmp, n384);
            vae_prof_mark("attn", prof);
        }
    }
    if (ok) ok = lcat_cuda_vae_download(d_x, host_out, n384 * sizeof(float));
    lcat_cuda_vae_dev_free(d_qkv);
    lcat_cuda_vae_dev_free(d_tmp);
    lcat_cuda_vae_dev_free(d_y);
    lcat_cuda_vae_dev_free(d_x);
    lcat_cuda_vae_dev_free(d_b);
    lcat_cuda_vae_dev_free(d_a);
    if (!ok) { free(host_out); return NULL; }
    return host_out;
}

int lcat_wan21_vae_decode(const lcat_wan21_vae_decoder *d,
                          const float *z, int frames, int height, int width,
                          float *out, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!d || !z || !out || frames < 1 || height < 1 || width < 1) {
        return vae_fail(error, error_size, "vae_decode: bad arguments");
    }
    const char *dump = getenv("LCAT_VAE_DUMP");
    if (dump && *dump) ++g_dump_index;
    double prof = vae_now_ms();
    const size_t plane = (size_t)frames * height * width;
    float *act = (float *)malloc(LCAT_VAE_Z_DIM * plane * sizeof(float));
    if (!act) return vae_fail(error, error_size, "vae_decode: OOM");
    for (int c = 0; c < LCAT_VAE_Z_DIM; ++c) {
        const float *src = z + (size_t)c * plane;
        float *dst = act + (size_t)c * plane;
        for (size_t i = 0; i < plane; ++i)
            dst[i] = src[i] * d->std[c] + d->mean[c];
    }

    dump_stage(dump, "00_scaled", act, LCAT_VAE_Z_DIM * plane);
    vae_prof_mark("scale", &prof);
    float *next = NULL;
    int ok = 1;
    if (!dump || !*dump) {
        float *mid_out = mid_stem_dev(d, act, frames, height, width, &prof);
        if (mid_out) {
            free(act);
            act = mid_out;
            goto after_middle;
        }
    }
    next = (float *)malloc(LCAT_VAE_Z_DIM * plane * sizeof(float));
    ok = next != NULL;
    if (ok) {
        ok = conv_run(&d->conv2, act, frames, height, width, next,
                      error, error_size);
        free(act); act = next;
        dump_stage(dump, "01_conv2", act, LCAT_VAE_Z_DIM * plane);
        vae_prof_mark("conv2", &prof);
    }
    if (ok) {
        next = (float *)malloc((size_t)384 * plane * sizeof(float));
        ok = next != NULL;
        if (ok) {
            ok = conv_run(&d->conv1, act, frames, height, width, next,
                          error, error_size);
            free(act); act = next;
            dump_stage(dump, "02_conv1", act, (size_t)384 * plane);
            vae_prof_mark("conv1", &prof);
        }
    }
    for (int i = 0; ok && i < 2; ++i) {
        next = (float *)malloc((size_t)384 * plane * sizeof(float));
        if (!next) { ok = 0; break; }
        ok = resblock_run(&d->middle[i], act, frames, height, width, next,
                          error, error_size);
        free(act); act = next;
        dump_stage(dump, i == 0 ? "03_mid0" : "05_mid2", act,
                   (size_t)384 * plane);
        vae_prof_mark(i == 0 ? "mid0" : "mid2", &prof);
        if (ok && i == 0) {
            ok = attn_run(&d->attn, act, frames, height, width,
                          error, error_size);
            dump_stage(dump, "04_attn", act, (size_t)384 * plane);
            vae_prof_mark("attn", &prof);
        }
    }
after_middle:

    int t = frames, h = height, w = width;
    int fused_head = 0;
    float *head_out = NULL;
    for (int i = 0; ok && i < VAE_UP_BLOCKS; ++i) {
        int stream_stage = g_vae_stream_up &&
                           (g_vae_stream_up_stage < 0 ||
                            g_vae_stream_up_stage == i);
        /* The host streaming path still excludes t_up stages (it has no
         * Resample handling for them), so a t_up stage that declines the
         * device path must land back on the chunked host path it always
         * used -- not on upblock_run_stream, which would silently switch it
         * to a whole-clip run and change the numerics. */
        int host_stream_stage = stream_stage && !d->ups[i].t_up;
        /* C-2: chain up1 -> up2 -> up3 -> head entirely in native NDHWC FP16
         * on device. Eliminates the 7.1 GB [192,93,240,416] host download +
         * re-upload between up1 and up2 (~5.8 s saved per 93-frame decode). */
        if (ok && stream_stage && g_vae_stream_dev && g_vae_gpu &&
            g_vae_nhwc_f16 && g_vae_chain_up23 && g_vae_stream_up_stage < 0 &&
            g_vae_stream_step >= 2 && (!dump || !*dump) && t >= 2 &&
            i == VAE_UP_BLOCKS - 3 && d->ups[i].t_up &&
            !d->ups[i + 1].t_up && !d->ups[i + 2].up_flag &&
            !d->ups[i + 2].t_up) {
            int t1 = 2 * t - 1;
            int h2 = d->ups[i].up_flag ? 2 * h : h;
            int w2 = d->ups[i].up_flag ? 2 * w : w;
            int h3 = d->ups[i + 1].up_flag ? 2 * h2 : h2;
            int w3 = d->ups[i + 1].up_flag ? 2 * w2 : w2;
            float *ho = (float *)malloc((size_t)3 * t1 * h3 * w3 * sizeof(float));
            vae_head_dev hs;
            vae_up_dev s2, s3;
            memset(&hs, 0, sizeof(hs));
            memset(&s2, 0, sizeof(s2));
            memset(&s3, 0, sizeof(s3));
            int head_open = 0, up2_open = 0, up3_open = 0, chained = 0;
            if (ho && head_dev_open(&hs, d, t1, h3, w3, ho, error, error_size)) {
                head_open = 1;
                if (up_dev_open(&s3, &d->ups[i + 2], t1, h3, w3,
                                g_vae_stream_step, 0, error, error_size)) {
                    up3_open = 1;
                    if (up_dev_open(&s2, &d->ups[i + 1], t1, h2, w2,
                                    g_vae_stream_step, 0, error, error_size)) {
                        up2_open = 1;
                        head_chain_ctx hc;
                        hc.head = &hs; hc.error = error; hc.error_size = error_size;
                        up23_chain_ctx c23;
                        c23.next = &s3; c23.next_sink = head_chain_sink;
                        c23.next_ctx = &hc; c23.error = error;
                        c23.error_size = error_size; c23.ok = 1;
                        up23_chain_ctx c12;
                        c12.next = &s2; c12.next_sink = up23_chain_sink;
                        c12.next_ctx = &c23; c12.error = error;
                        c12.error_size = error_size; c12.ok = 1;
                        if (upblock_run_stream_dev(&d->ups[i], act, t, h, w,
                                                   g_vae_stream_step,
                                                   up23_chain_sink, &c12, NULL,
                                                   error, error_size) &&
                            c12.ok && c23.ok) {
                            fused_head = 1;
                            head_out = ho; ho = NULL;
                            t = t1; h = h3; w = w3;
                            chained = 1;
                        }
                    }
                }
            }
            if (up2_open) up_dev_close(&s2);
            if (up3_open) up_dev_close(&s3);
            if (head_open) head_dev_close(&hs);
            free(ho);
            if (!chained && error && error_size) error[0] = 0;
        }
        /* M9o: chain up2 -> up3 -> head entirely on device.  up2 emits a
         * 14.3 GB [96,93,480,832] activation; materialising that in pageable
         * host RAM only to upload it again was 111 s of the two decodes. */
        if (ok && !fused_head && stream_stage && g_vae_stream_dev && g_vae_gpu &&
            g_vae_chain_up23 && i == VAE_UP_BLOCKS - 2 &&
            !d->ups[i + 1].up_flag && !d->ups[i + 1].t_up) {
            int h2 = d->ups[i].up_flag ? 2 * h : h;
            int w2 = d->ups[i].up_flag ? 2 * w : w;
            float *ho = (float *)malloc((size_t)3 * t * h2 * w2 * sizeof(float));
            vae_head_dev hs;
            vae_up_dev s3;
            memset(&hs, 0, sizeof(hs));
            memset(&s3, 0, sizeof(s3));
            int head_open = 0, up3_open = 0, chained = 0;
            if (ho && head_dev_open(&hs, d, t, h2, w2, ho, error, error_size)) {
                head_open = 1;
                if (up_dev_open(&s3, &d->ups[i + 1], t, h2, w2,
                                g_vae_stream_step, 0, error, error_size)) {
                    up3_open = 1;
                    head_chain_ctx hc;
                    hc.head = &hs; hc.error = error; hc.error_size = error_size;
                    up23_chain_ctx cc;
                    cc.next = &s3; cc.next_sink = head_chain_sink;
                    cc.next_ctx = &hc; cc.error = error;
                    cc.error_size = error_size; cc.ok = 1;
                    if (upblock_run_stream_dev(&d->ups[i], act, t, h, w,
                                               g_vae_stream_step,
                                               up23_chain_sink, &cc, NULL,
                                               error, error_size) && cc.ok) {
                        fused_head = 1;
                        head_out = ho; ho = NULL;
                        h = h2; w = w2;   /* up2 upsamples; up3 does not */
                        chained = 1;
                    }
                }
            }
            if (up3_open) up_dev_close(&s3);
            if (head_open) head_dev_close(&hs);
            free(ho);
            if (!chained && error && error_size) error[0] = 0;
        }
        /* The last up-stage feeds the head directly: at 480x832/96ch the
         * activation is 14.3 GB, and downloading then re-uploading it cost
         * more than the whole resblock chain. */
        if (ok && stream_stage && g_vae_stream_dev && g_vae_gpu &&
            !d->ups[i].up_flag && i == VAE_UP_BLOCKS - 1) {
            float *ho = (float *)malloc((size_t)3 * t * h * w * sizeof(float));
            if (ho) {
                vae_head_dev hs;
                if (head_dev_open(&hs, d, t, h, w, ho, error, error_size)) {
                    head_chain_ctx hc;
                    hc.head = &hs;
                    hc.error = error;
                    hc.error_size = error_size;
                    if (upblock_run_stream_dev(&d->ups[i], act, t, h, w,
                                               g_vae_stream_step,
                                               head_chain_sink, &hc, NULL,
                                               error, error_size)) {
                        fused_head = 1;
                        head_out = ho;
                        ho = NULL;
                    }
                    head_dev_close(&hs);
                }
                free(ho);
                if (!fused_head && error && error_size)
                    error[0] = 0;  /* declined; fall back silently */
            }
        }
        next = NULL;
        if (!fused_head && stream_stage && g_vae_stream_dev && g_vae_gpu) {
            (void)upblock_run_stream_dev(&d->ups[i], act, t, h, w,
                                         g_vae_stream_step, NULL, NULL, &next,
                                         error, error_size);
            if (!next && g_vae_prof && error && error_size && error[0])
                fprintf(stderr, "vae-prof up%d dev declined: %s (cuda: %s)\n",
                        i, error, lcat_cuda_last_error());
            if (!next && error && error_size)
                error[0] = 0;  /* device path declined; fall back silently */
        }
        if (!next && !fused_head && host_stream_stage)
            next = upblock_run_stream(&d->ups[i], act, t, h, w,
                                      g_vae_stream_step, error, error_size);
        if (!next && !fused_head)
            next = upblock_run_chunked(&d->ups[i], act, t, h, w, g_vae_chunk,
                                       error, error_size);
        free(act);
        if (fused_head) {
            char label[32];
            snprintf(label, sizeof(label), "up%d", i);
            vae_prof_mark(label, &prof);
            act = NULL;
            break;
        }
        if (!next) { ok = 0; break; }
        act = next;
        {
            char stage[32];
            int nt = d->ups[i].t_up ? 2 * t - 1 : t;
            int nh = d->ups[i].up_flag ? 2 * h : h;
            int nw = d->ups[i].up_flag ? 2 * w : w;
            snprintf(stage, sizeof(stage), "06_up%d", i);
            dump_stage(dump, stage, act,
                       (size_t)d->ups[i].out * nt * nh * nw);
        }
        if (d->ups[i].t_up) t = 2 * t - 1;
        if (d->ups[i].up_flag) { h *= 2; w *= 2; }
        {
            char label[32];
            snprintf(label, sizeof(label), "up%d", i);
            vae_prof_mark(label, &prof);
        }
    }
    if (ok && fused_head) {
        dump_stage(dump, "07_head", head_out, (size_t)3 * t * h * w);
        memcpy(out, head_out, (size_t)3 * t * h * w * sizeof(float));
        vae_prof_mark("head", &prof);
        free(head_out);
        head_out = NULL;
    }
    if (ok && !fused_head) {
        head_out = (float *)malloc((size_t)3 * t * h * w * sizeof(float));
        if (!head_out) {
            ok = vae_fail(error, error_size, "vae_decode head OOM");
        } else {
            ok = 0;   /* force one of the head paths to run */
            if (g_vae_stream_head && g_vae_stream_dev && g_vae_gpu) {
                ok = head_run_stream_dev(d, act, t, h, w, head_out,
                                         error, error_size);
                if (!ok && error && error_size)
                    error[0] = 0;  /* device path declined; fall back silently */
            }
            if (!ok && g_vae_stream_head)
                ok = head_run_stream(d, act, t, h, w, head_out,
                                     error, error_size);
            if (!ok)
                ok = head_run_chunked(d, act, t, h, w, g_vae_chunk, head_out,
                                      error, error_size);
            if (ok) {
                dump_stage(dump, "07_head", head_out, (size_t)3 * t * h * w);
                memcpy(out, head_out, (size_t)3 * t * h * w * sizeof(float));
                vae_prof_mark("head", &prof);
            }
        }
        free(head_out);
    }
    free(act);
    if (g_vae_prof)
        fprintf(stderr, "vae-prof HOST silu %8.1f ms  add %8.1f ms\n",
                g_silu_ms, g_add_ms);
    return ok;
}

int lcat_vae_stitch_frames(const float *const *segments,
                           const lcat_segment_schedule *schedule,
                           int channels, int height, int width,
                           float *out, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!segments || !schedule || !schedule->items || schedule->count < 1 ||
        channels < 1 || height < 1 || width < 1 || !out ||
        schedule->total_frames < 1) {
        return vae_fail(error, error_size, "vae_stitch: bad arguments");
    }
    const size_t frame_elems = (size_t)channels * height * width;
    size_t written = 0;
    for (int i = 0; i < schedule->count; ++i) {
        const lcat_segment *seg = &schedule->items[i];
        if (!segments[i] || seg->frames < 1 || seg->trim_frames < 0 ||
            seg->trim_frames >= seg->frames) {
            return vae_fail(error, error_size,
                            "vae_stitch: invalid segment %d", i);
        }
        int keep = seg->frames - seg->trim_frames;
        if (written + (size_t)keep > (size_t)schedule->total_frames) {
            return vae_fail(error, error_size,
                            "vae_stitch: segment %d overflows output", i);
        }
        memcpy(out + written * frame_elems,
               segments[i] + (size_t)seg->trim_frames * frame_elems,
               (size_t)keep * frame_elems * sizeof(float));
        written += (size_t)keep;
    }
    if (written != (size_t)schedule->total_frames) {
        return vae_fail(error, error_size,
                        "vae_stitch: wrote %llu frames, want %d",
                        (unsigned long long)written, schedule->total_frames);
    }
    return 1;
}
