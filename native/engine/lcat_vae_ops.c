/* K2: CPU F32 reference kernels transcribed from comfy.ldm.wan.vae. */
#include "lcat_vae_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#endif

static int ops_fail(char *error, size_t error_size, const char *msg) {
    if (error && error_size) snprintf(error, error_size, "%s", msg);
    return 0;
}

/* M9k: the VAE encoder's elementwise passes are the largest single CPU cost in
 * a job (host-ew 11.2 s + norm 5.4 s of vae_encode_prev's 30.5 s).  They are
 * plain per-element loops over multi-GB activations, so they split perfectly
 * across cores.  Ranges are disjoint and every element keeps its original
 * arithmetic, so the result is bit-identical to the single-threaded loop. */
#define LCAT_EW_MAX_THREADS 32
/* The encoder's per-chunk passes are only ~800K elements (2 frames at 480x832),
 * so a high cut-off would leave them single-threaded; 64K elements is still
 * ~0.5 ms of work against a ~50 us spawn, i.e. worth splitting. */
#define LCAT_EW_MIN_ELEMS (1u << 16)

static int ew_threads(size_t n) {
    static int cached = -1;
    if (cached < 0) {
        cached = 16;
        const char *e = getenv("LCAT_EW_THREADS");
        if (e && *e) { int w = atoi(e); if (w > 0) cached = w; }
        if (cached > LCAT_EW_MAX_THREADS) cached = LCAT_EW_MAX_THREADS;
    }
    int t = cached;
    if (n < LCAT_EW_MIN_ELEMS) return 1;
    if ((size_t)t > n) t = (int)n;
    return t;
}

typedef struct {
    lcat_ew_fn fn;
    void *ctx;
    size_t begin, end;
} ew_range;

#ifdef _WIN32
static DWORD WINAPI ew_worker(LPVOID arg) {
    const ew_range *r = (const ew_range *)arg;
    r->fn(r->ctx, r->begin, r->end);
    return 0;
}
#else
static void *ew_worker(void *arg) {
    const ew_range *r = (const ew_range *)arg;
    r->fn(r->ctx, r->begin, r->end);
    return NULL;
}
#endif

void lcat_vae_parallel_ew(size_t n, lcat_ew_fn fn, void *ctx) {
    const int threads = fn ? ew_threads(n) : 1;
    if (!fn || n == 0) return;
    if (threads <= 1) { fn(ctx, 0, n); return; }
    ew_range ranges[LCAT_EW_MAX_THREADS];
#ifdef _WIN32
    HANDLE handles[LCAT_EW_MAX_THREADS];
#else
    pthread_t handles[LCAT_EW_MAX_THREADS];
#endif
    const size_t step = n / (size_t)threads;
    const size_t extra = n % (size_t)threads;
    size_t at = 0;
    int started = 0, failed = -1;
    for (int i = 0; i < threads; ++i) {
        const size_t count = step + ((size_t)i < extra ? 1u : 0u);
        ranges[i].fn = fn;
        ranges[i].ctx = ctx;
        ranges[i].begin = at;
        ranges[i].end = at + count;
        at += count;
#ifdef _WIN32
        handles[i] = CreateThread(NULL, 0, ew_worker, &ranges[i], 0, NULL);
        if (!handles[i]) { failed = i; break; }
#else
        if (pthread_create(&handles[i], NULL, ew_worker, &ranges[i]) != 0) {
            failed = i;
            break;
        }
#endif
        ++started;
    }
    /* A failed spawn is not fatal: run whatever is left on this thread. */
    if (failed >= 0) fn(ctx, ranges[failed].begin, n);
    if (started > 0) {
#ifdef _WIN32
        WaitForMultipleObjects((DWORD)started, handles, TRUE, INFINITE);
        for (int i = 0; i < started; ++i) CloseHandle(handles[i]);
#else
        for (int i = 0; i < started; ++i) pthread_join(handles[i], NULL);
#endif
    }
}

void lcat_vae_conv3d_shape(const lcat_conv3d_desc *desc,
                           int t, int h, int w,
                           int *out_t, int *out_h, int *out_w) {
    *out_t = (t + desc->pad_front - desc->kernel_t) / desc->stride_t + 1;
    *out_h = (h + 2 * desc->pad_spatial - desc->kernel_h) / desc->stride_h + 1;
    *out_w = (w + 2 * desc->pad_spatial - desc->kernel_w) / desc->stride_w + 1;
}

int lcat_vae_conv3d_f32(const lcat_conv3d_desc *desc,
                        int in_t, int in_h, int in_w,
                        const float *x, const float *weight, const float *bias,
                        float *out, char *error, size_t error_size) {
    if (!desc || !x || !weight || !out || in_t < 1 || in_h < 1 || in_w < 1) {
        return ops_fail(error, error_size, "vae_conv3d: bad arguments");
    }
    if (desc->in_channels < 1 || desc->out_channels < 1 ||
        desc->kernel_t < 1 || desc->kernel_h < 1 || desc->kernel_w < 1 ||
        desc->stride_t < 1 || desc->stride_h < 1 || desc->stride_w < 1 ||
        desc->pad_front < 0 || desc->pad_spatial < 0) {
        return ops_fail(error, error_size, "vae_conv3d: invalid descriptor");
    }
    (void)bias; /* caller supplies a zero-filled bias when the layer has none */

    int out_t, out_h, out_w;
    lcat_vae_conv3d_shape(desc, in_t, in_h, in_w, &out_t, &out_h, &out_w);
    if (out_t < 1 || out_h < 1 || out_w < 1) {
        return ops_fail(error, error_size, "vae_conv3d: output shape invalid");
    }

    const size_t in_plane = (size_t)in_h * (size_t)in_w;
    const size_t in_frames = in_plane * (size_t)in_t;
    const size_t out_plane = (size_t)out_h * (size_t)out_w;
    const size_t filter_plane = (size_t)desc->kernel_h * (size_t)desc->kernel_w;
    const size_t filter = (size_t)desc->in_channels *
                          (size_t)desc->kernel_t * filter_plane;
    if (error && error_size) error[0] = 0;

    for (int o = 0; o < desc->out_channels; ++o) {
        const float *wo = weight + (size_t)o * filter;
        float b = bias ? bias[o] : 0.0f;
        for (int ot = 0; ot < out_t; ++ot) {
            for (int oy = 0; oy < out_h; ++oy) {
                for (int ox = 0; ox < out_w; ++ox) {
                    size_t oi = ((size_t)o * (size_t)out_t + (size_t)ot) *
                                out_plane + (size_t)oy * (size_t)out_w + (size_t)ox;
                    float acc = b;
                    for (int ic = 0; ic < desc->in_channels; ++ic) {
                        for (int kt = 0; kt < desc->kernel_t; ++kt) {
                            int it = ot * desc->stride_t + kt - desc->pad_front;
                            if (it < 0 || it >= in_t) continue;
                            for (int kh = 0; kh < desc->kernel_h; ++kh) {
                                int iy = oy * desc->stride_h + kh -
                                         desc->pad_spatial;
                                if (iy < 0 || iy >= in_h) continue;
                                for (int kw = 0; kw < desc->kernel_w; ++kw) {
                                    int ix = ox * desc->stride_w + kw -
                                             desc->pad_spatial;
                                    if (ix < 0 || ix >= in_w) continue;
                                    size_t wi = ((size_t)ic * (size_t)desc->kernel_t +
                                                 (size_t)kt) * filter_plane +
                                                (size_t)kh * (size_t)desc->kernel_w +
                                                (size_t)kw;
                                    size_t xi = (size_t)ic * in_frames +
                                                (size_t)it * in_plane +
                                                (size_t)iy * (size_t)in_w +
                                                (size_t)ix;
                                    acc += wo[wi] * x[xi];
                                }
                            }
                        }
                    }
                    out[oi] = acc;
                }
            }
        }
    }
    return 1;
}

typedef struct {
    const float *x;
    const float *gamma;
    float *out;
    size_t pixels;
    int channels;
    float channel_scale;
    float eps;
} rms_norm_ctx;

static void rms_norm_range(void *ctx, size_t begin, size_t end) {
    const rms_norm_ctx *n = (const rms_norm_ctx *)ctx;
    for (size_t p = begin; p < end; ++p) {
        float ss = 0.0f;
        for (int c = 0; c < n->channels; ++c) {
            float v = n->x[(size_t)c * n->pixels + p];
            ss += v * v;
        }
        float norm = sqrtf(ss);
        if (norm < n->eps) norm = n->eps;
        float scale = n->channel_scale / norm;
        for (int c = 0; c < n->channels; ++c) {
            size_t i = (size_t)c * n->pixels + p;
            n->out[i] = n->x[i] * scale * n->gamma[c];
        }
    }
}

int lcat_vae_rms_norm_f32(const float *x, const float *gamma, int channels,
                          int frames, int height, int width, float eps,
                          float *out, char *error, size_t error_size) {
    if (!x || !gamma || !out || channels < 1 || frames < 1 ||
        height < 1 || width < 1 || eps <= 0.0f) {
        return ops_fail(error, error_size, "vae_rms_norm: bad arguments");
    }
    const size_t plane = (size_t)height * (size_t)width;
    const size_t pixels = (size_t)frames * plane;
    rms_norm_ctx ctx;
    ctx.x = x;
    ctx.gamma = gamma;
    ctx.out = out;
    ctx.pixels = pixels;
    ctx.channels = channels;
    ctx.channel_scale = sqrtf((float)channels);
    ctx.eps = eps;
    /* Splitting on `p` keeps each pixel's channel reduction sequential, so the
     * floating-point result is unchanged. */
    lcat_vae_parallel_ew(pixels, rms_norm_range, &ctx);
    return 1;
}
