/* Whisper large-v3 encoder (I1). See lcat_whisper.h for the contract.
 *
 * The implementation deliberately keeps the reference graph simple:
 *  - log-mel front end is computed in F32 with a direct 400-point DFT. It is
 *    the same Slaney/HTK layout used by comfy.audio.MelSpectrogram.
 *  - Conv1d/Conv2d use im2col + the existing cuBLAS SGEMM primitive.
 *  - Each transformer layer loads its weights on demand, so a 32-layer pass
 *    never holds the full checkpoint in host memory.
 */
#include "lcat_whisper.h"
#include "lcat_cuda.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#  include <windows.h>
#else
#  include <pthread.h>
#endif

/* Defaults are Whisper large-v3.  lcat_whisper_tiny.c includes this file with
 * the same macros overridden for Whisper tiny; keep every geometry constant
 * overridable so both checkpoints share one audited implementation. */
#ifndef WH_DIM
#define WH_DIM       1280
#endif
#ifndef WH_HEADS
#define WH_HEADS     20
#endif
#ifndef WH_HEAD_DIM
#define WH_HEAD_DIM  64
#endif
#ifndef WH_FF
#define WH_FF        5120
#endif
#ifndef WH_LAYERS
#define WH_LAYERS    32
#endif
#ifndef WH_MELS
#define WH_MELS      128
#endif
#ifndef WH_FFT
#define WH_FFT       400
#endif
#ifndef WH_HOP
#define WH_HOP       160
#endif
#ifndef WH_SAMPLES
#define WH_SAMPLES   480000
#endif
#ifndef WH_FRAMES
#define WH_FRAMES    3000
#endif
#ifndef WH_TOKENS
#define WH_TOKENS    1500
#endif
#ifndef WH_EPS
#define WH_EPS       1e-5f
#endif
#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif

static void failf(char *error, size_t size, const char *fmt, ...) {
    if (!error || !size) return;
    va_list args; va_start(args, fmt);
    vsnprintf(error, size, fmt, args);
    va_end(args);
}

static void dump_whisper(const char *name, const lcat_f32_tensor *t) {
    const char *dir = getenv("LCAT_WHISPER_DUMP");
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

static int alloc_tensor(lcat_f32_tensor *t, int ndim, const int64_t *shape) {
    memset(t, 0, sizeof(*t));
    size_t n = 1;
    for (int i = 0; i < ndim && i < 4; ++i) { t->shape[i] = shape[i]; n *= (size_t)shape[i]; }
    t->ndim = ndim;
    t->data = (float *)malloc(n * sizeof(float));
    return t->data != NULL;
}

static void add_inplace(lcat_f32_tensor *x, const lcat_f32_tensor *y) {
    size_t n = 1;
    for (int i = 0; i < x->ndim; ++i) n *= (size_t)x->shape[i];
    for (size_t i = 0; i < n; ++i) x->data[i] += y->data[i];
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

/* PyTorch Linear: y = x @ W^T + b, W stored [out,in]. Transpose to [in,out]. */
static int load_linear(const lcat_st_header *h, const char *name,
                       lcat_f32_tensor *w, lcat_f32_tensor *b,
                       char *error, size_t size) {
    lcat_f32_tensor raw = {0};
    if (!load_f32(h, name, &raw, error, size)) return 0;
    if (!lcat_f32_transpose(&raw, w)) {
        lcat_f32_free(&raw);
        failf(error, size, "%s: transpose failed", name);
        return 0;
    }
    lcat_f32_free(&raw);
    char bname[512];
    size_t len = strlen(name);
    if (len > 7 && !strcmp(name + len - 7, ".weight"))
        snprintf(bname, sizeof(bname), "%.*s.bias", (int)(len - 7), name);
    else
        snprintf(bname, sizeof(bname), "%s.bias", name);
    memset(b, 0, sizeof(*b));
    if (!lcat_st_find(h, bname)) return 1;  /* k_proj is bias-free */
    return load_f32(h, bname, b, error, size);
}

static int linear_fwd(const lcat_f32_tensor *x, const lcat_f32_tensor *w,
                      const lcat_f32_tensor *b, lcat_f32_tensor *out,
                      char *error, size_t size, const char *tag) {
    lcat_f32_tensor mm = {0};
    if (!lcat_cuda_matmul_f32(x, w, &mm)) {
        failf(error, size, "%s: matmul: %s", tag, lcat_cuda_last_error());
        return 0;
    }
    if (!b || !b->data) { *out = mm; return 1; }
    int ok = lcat_cuda_add_bias_f32(&mm, b->data, out);
    lcat_f32_free(&mm);
    if (!ok) failf(error, size, "%s: bias: %s", tag, lcat_cuda_last_error());
    return ok;
}

/* ------------------------------------------------------------------------ */
/* Log-mel front end                                                         */
/* ------------------------------------------------------------------------ */

static double hz_to_mel(double f) {
    if (f >= 1000.0) return 15.0 + log(f / 1000.0) / (log(6.4) / 27.0);
    return f / (200.0 / 3.0);
}

static int build_mel_fb(float *fb) {
    /* ComfyUI's MelScale stores fb as [n_stft, n_mels]:
     *   slopes = freqs[None,:] - all_freqs[:,None]
     *   fb = min(-slopes[:,:-2]/diff[:-1], slopes[:,2:]/diff[1:]).clamp_min(0)
     *   fb *= 2 / (freqs[2:] - freqs[:-2])
     */
    double mels[WH_MELS + 2], freqs[WH_MELS + 2];
    double lo = hz_to_mel(0.0), hi = hz_to_mel(8000.0);
    for (int i = 0; i < WH_MELS + 2; ++i)
        mels[i] = lo + (hi - lo) * (double)i / (double)(WH_MELS + 1);
    for (int i = 0; i < WH_MELS + 2; ++i) {
        freqs[i] = (200.0 / 3.0) * mels[i];
        if (mels[i] >= 15.0)
            freqs[i] = 1000.0 * exp((log(6.4) / 27.0) * (mels[i] - 15.0));
    }
    for (int m = 0; m < WH_MELS; ++m) {
        double norm = 2.0 / (freqs[m + 2] - freqs[m]);
        for (int k = 0; k <= WH_FFT / 2; ++k) {
            double f = 8000.0 * (double)k / (double)(WH_FFT / 2);
            double a = -(freqs[m] - f) / (freqs[m + 1] - freqs[m]);
            double b = (freqs[m + 2] - f) / (freqs[m + 2] - freqs[m + 1]);
            double v = a < b ? a : b;
            if (v < 0.0) v = 0.0;
            fb[k * WH_MELS + m] = (float)(v * norm);
        }
    }
    return 1;
}

static int reflected(const float *mono, int64_t idx) {
    if (idx < 0) idx = -idx;
    if (idx >= WH_SAMPLES) idx = 2 * (int64_t)WH_SAMPLES - idx - 2;
    if (idx < 0) idx = 0;
    if (idx >= WH_SAMPLES) idx = WH_SAMPLES - 1;
    return mono[idx] != 0.0f;
}

static float reflected_sample(const float *mono, int64_t idx) {
    if (idx < 0) idx = -idx;
    if (idx >= WH_SAMPLES) idx = 2 * (int64_t)WH_SAMPLES - idx - 2;
    if (idx < 0) idx = 0;
    if (idx >= WH_SAMPLES) idx = WH_SAMPLES - 1;
    return mono[idx];
}

/* M9n: the log-mel front end is 2.41e8 double multiply-adds for the DFT plus
 * 7.7e7 for the filter bank, all single-threaded.  Both loops are independent
 * per frame and each frame writes only its own slice of `spec`/`mel`, so
 * splitting the frame range across threads is bit-exact: every frame keeps the
 * original accumulation order.  LCAT_WHISPER_MEL_THREADS=1 restores the serial
 * path; LCAT_WHISPER_PROF=1 prints the two phase times. */
typedef struct {
    const float *mono;
    const float *window;
    const float *cos_t;
    const float *sin_t;
    const float *fb;
    float *spec;
    lcat_f32_tensor *mel;
    int t0, t1;
} whisper_mel_range;

static void whisper_mel_dft_run(const whisper_mel_range *r) {
    for (int t = r->t0; t < r->t1; ++t) {
        int64_t center = (int64_t)t * WH_HOP;
        float frame[WH_FFT];
        for (int n = 0; n < WH_FFT; ++n)
            frame[n] = reflected_sample(r->mono, center - WH_FFT / 2 + n) * r->window[n];
        for (int k = 0; k <= WH_FFT / 2; ++k) {
            double re = 0.0, im = 0.0;
            for (int n = 0; n < WH_FFT; ++n) {
                re += frame[n] * r->cos_t[k * WH_FFT + n];
                im -= frame[n] * r->sin_t[k * WH_FFT + n];
            }
            r->spec[(size_t)t * (WH_FFT / 2 + 1) + k] = (float)(re * re + im * im);
        }
    }
}

static void whisper_mel_fb_run(const whisper_mel_range *r) {
    for (int t = r->t0; t < r->t1; ++t)
        for (int m = 0; m < WH_MELS; ++m) {
            double v = 0.0;
            for (int k = 0; k <= WH_FFT / 2; ++k)
                v += (double)r->spec[(size_t)t * (WH_FFT / 2 + 1) + k] * r->fb[k * WH_MELS + m];
            r->mel->data[(size_t)(m * WH_FRAMES + t)] = (float)v;
        }
}

#ifdef _WIN32
static DWORD WINAPI whisper_mel_dft_worker(LPVOID arg) {
    whisper_mel_dft_run((const whisper_mel_range *)arg); return 0;
}
static DWORD WINAPI whisper_mel_fb_worker(LPVOID arg) {
    whisper_mel_fb_run((const whisper_mel_range *)arg); return 0;
}
#else
static void *whisper_mel_dft_worker(void *arg) {
    whisper_mel_dft_run((const whisper_mel_range *)arg); return NULL;
}
static void *whisper_mel_fb_worker(void *arg) {
    whisper_mel_fb_run((const whisper_mel_range *)arg); return NULL;
}
#endif

static int whisper_mel_threads(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("LCAT_WHISPER_MEL_THREADS");
        cached = e && *e ? atoi(e) : 8;
        if (cached < 1) cached = 1;
        if (cached > 64) cached = 64;
        if (cached > WH_FRAMES) cached = WH_FRAMES;
    }
    return cached;
}

/* Run a per-frame phase over [0, WH_FRAMES) with the configured thread count.
 * Returns 0 if a worker could not be created (caller falls back to serial). */
static int whisper_mel_parallel(whisper_mel_range *r, int dft) {
    int threads = whisper_mel_threads();
    if (threads <= 1) {
        if (dft) whisper_mel_dft_run(r); else whisper_mel_fb_run(r);
        return 1;
    }
#ifdef _WIN32
    HANDLE handles[64];
#else
    pthread_t handles[64];
#endif
    whisper_mel_range ranges[64];
    int started = 0, base = WH_FRAMES / threads, extra = WH_FRAMES % threads, at = 0;
    for (int i = 0; i < threads; ++i) {
        int count = base + (i < extra ? 1 : 0);
        ranges[i] = *r;
        ranges[i].t0 = at;
        ranges[i].t1 = at + count;
        at += count;
        if (!count) continue;
#ifdef _WIN32
        HANDLE h = CreateThread(NULL, 0,
            dft ? whisper_mel_dft_worker : whisper_mel_fb_worker,
            &ranges[i], 0, NULL);
        if (h) { handles[started++] = h; continue; }
#else
        if (pthread_create(&handles[started], NULL,
                dft ? whisper_mel_dft_worker : whisper_mel_fb_worker,
                &ranges[i]) == 0) { ++started; continue; }
#endif
        /* Worker creation failed: finish what was not dispatched on this
         * thread.  Already-started workers own their disjoint frame ranges. */
        if (dft) whisper_mel_dft_run(&ranges[i]); else whisper_mel_fb_run(&ranges[i]);
    }
#ifdef _WIN32
    if (started) WaitForMultipleObjects((DWORD)started, handles, TRUE, INFINITE);
    for (int i = 0; i < started; ++i) CloseHandle(handles[i]);
#else
    for (int i = 0; i < started; ++i) pthread_join(handles[i], NULL);
#endif
    return 1;
}

static int compute_mel(const lcat_f32_tensor *audio, lcat_f32_tensor *mel,
                       char *error, size_t size) {
    if (!audio || !audio->data || !mel) {
        failf(error, size, "mel: bad arguments"); return 0;
    }
    int64_t channels = audio->ndim == 1 ? 1 : audio->shape[0];
    int64_t samples = audio->ndim == 1 ? audio->shape[0] : audio->shape[1];
    if (audio->ndim > 2 || channels < 1 || samples < 1) {
        failf(error, size, "mel: expected [channels,samples]"); return 0;
    }
    float *mono = (float *)malloc((size_t)WH_SAMPLES * sizeof(float));
    if (!mono) { failf(error, size, "mel: OOM"); return 0; }
    for (int64_t i = 0; i < WH_SAMPLES; ++i) {
        double v = 0.0;
        if (i < samples)
            for (int64_t c = 0; c < channels; ++c)
                v += audio->data[(size_t)(c * samples + i)];
        mono[i] = (float)(v / (double)channels);
    }

    float *window = (float *)malloc((size_t)WH_FFT * sizeof(float));
    float *cos_t = (float *)malloc((size_t)(WH_FFT / 2 + 1) * WH_FFT * sizeof(float));
    float *sin_t = (float *)malloc((size_t)(WH_FFT / 2 + 1) * WH_FFT * sizeof(float));
    float *fb = (float *)malloc((size_t)(WH_FFT / 2 + 1) * WH_MELS * sizeof(float));
    int64_t mshape[3] = {1, WH_MELS, WH_FRAMES};
    if (!window || !cos_t || !sin_t || !fb || !alloc_tensor(mel, 3, mshape)) {
        free(mono); free(window); free(cos_t); free(sin_t); free(fb);
        failf(error, size, "mel: OOM"); return 0;
    }
    for (int i = 0; i < WH_FFT; ++i)
        window[i] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)WH_FFT));
    for (int k = 0; k <= WH_FFT / 2; ++k)
        for (int n = 0; n < WH_FFT; ++n) {
            double angle = 2.0 * M_PI * (double)k * (double)n / (double)WH_FFT;
            cos_t[k * WH_FFT + n] = (float)cos(angle);
            sin_t[k * WH_FFT + n] = (float)sin(angle);
        }
    build_mel_fb(fb);

    float *spec = (float *)calloc((size_t)WH_FRAMES * (WH_FFT / 2 + 1), sizeof(float));
    if (!spec) { free(mono); free(window); free(cos_t); free(sin_t); free(fb); lcat_f32_free(mel); failf(error, size, "mel: OOM"); return 0; }
    const int mel_prof = getenv("LCAT_WHISPER_PROF") != NULL;
    struct timespec tp0 = {0}, tp1 = {0}, tp2 = {0};
    if (mel_prof) timespec_get(&tp0, TIME_UTC);
    whisper_mel_range mr;
    mr.mono = mono; mr.window = window; mr.cos_t = cos_t; mr.sin_t = sin_t;
    mr.fb = fb; mr.spec = spec; mr.mel = mel; mr.t0 = 0; mr.t1 = WH_FRAMES;
    whisper_mel_parallel(&mr, 1);
    if (mel_prof) timespec_get(&tp1, TIME_UTC);
    memset(mel->data, 0, (size_t)WH_MELS * WH_FRAMES * sizeof(float));
    whisper_mel_parallel(&mr, 0);
    if (mel_prof) {
        timespec_get(&tp2, TIME_UTC);
        double d1 = (double)(tp1.tv_sec - tp0.tv_sec) * 1e3 + (double)(tp1.tv_nsec - tp0.tv_nsec) / 1e6;
        double d2 = (double)(tp2.tv_sec - tp1.tv_sec) * 1e3 + (double)(tp2.tv_nsec - tp1.tv_nsec) / 1e6;
        fprintf(stderr, "whisper-mel dft %.1f ms  filterbank %.1f ms  threads %d\n",
                d1, d2, whisper_mel_threads());
    }
    float maxv = -1.0e30f;
    for (size_t i = 0; i < (size_t)WH_MELS * WH_FRAMES; ++i) {
        float v = mel->data[i];
        v = log10f(v > 1e-10f ? v : 1e-10f);
        if (v > maxv) maxv = v;
        mel->data[i] = v;
    }
    float floorv = maxv - 8.0f;
    for (size_t i = 0; i < (size_t)WH_MELS * WH_FRAMES; ++i) {
        float v = mel->data[i];
        if (v < floorv) v = floorv;
        mel->data[i] = (v + 4.0f) / 4.0f;
    }
    free(mono); free(window); free(cos_t); free(sin_t); free(fb); free(spec);
    dump_whisper("mel", mel);
    return 1;
}

/* ------------------------------------------------------------------------ */
/* Conv1d via im2col                                                         */
/* ------------------------------------------------------------------------ */

/* Build W in [in*kernel, out] order from a [out,in,kernel] checkpoint tensor. */
static int conv_weight_matrix(const lcat_f32_tensor *raw, lcat_f32_tensor *w) {
    if (!raw || raw->ndim != 3) return 0;
    int64_t out = raw->shape[0], in = raw->shape[1], k = raw->shape[2];
    int64_t shape[2] = {in * k, out};
    if (!alloc_tensor(w, 2, shape)) return 0;
    for (int64_t o = 0; o < out; ++o)
        for (int64_t c = 0; c < in; ++c)
            for (int64_t j = 0; j < k; ++j)
                w->data[(size_t)(c * k + j) * (size_t)out + (size_t)o] =
                    raw->data[((size_t)o * (size_t)in + (size_t)c) * (size_t)k + (size_t)j];
    return 1;
}

/* x is [tokens, channels]; output is [tokens, out_channels]. */
static int conv1d_fwd(const lcat_f32_tensor *x, const lcat_f32_tensor *w,
                      const lcat_f32_tensor *b, int stride,
                      lcat_f32_tensor *out, char *error, size_t size) {
    int64_t tokens = x->shape[0], in = x->shape[1], k = w->shape[0] / in;
    int64_t nout = (tokens + 2 * (k / 2) - k) / stride + 1;
    int64_t shape[2] = {nout, w->shape[1]};
    if (!alloc_tensor(out, 2, shape)) { failf(error, size, "conv: OOM"); return 0; }
    lcat_f32_tensor col = {0};
    int64_t cshape[2] = {nout, in * k};
    if (!alloc_tensor(&col, 2, cshape)) { lcat_f32_free(out); failf(error, size, "conv col OOM"); return 0; }
    for (int64_t t = 0; t < nout; ++t)
        for (int64_t c = 0; c < in; ++c)
            for (int64_t j = 0; j < k; ++j) {
                int64_t src = t * stride + j - k / 2;
                col.data[(size_t)(t * in + c) * (size_t)k + (size_t)j] =
                    (src >= 0 && src < tokens) ? x->data[(size_t)(src * in + c)] : 0.0f;
            }
    lcat_f32_tensor mm = {0};
    if (!lcat_cuda_matmul_f32(&col, w, &mm)) {
        failf(error, size, "conv matmul: %s", lcat_cuda_last_error());
        lcat_f32_free(&col); lcat_f32_free(out); return 0;
    }
    if (!lcat_cuda_add_bias_f32(&mm, b->data, out)) {
        failf(error, size, "conv bias: %s", lcat_cuda_last_error());
        lcat_f32_free(&col); lcat_f32_free(&mm); lcat_f32_free(out); return 0;
    }
    lcat_f32_free(&col); lcat_f32_free(&mm);
    if (!lcat_cuda_gelu_f32(out, &mm)) {
        failf(error, size, "conv gelu: %s", lcat_cuda_last_error());
        lcat_f32_free(out); return 0;
    }
    lcat_f32_free(out); *out = mm;
    return 1;
}

/* ------------------------------------------------------------------------ */
/* Device-resident transformer stack (M10a)                                  */
/*                                                                          */
/* The original loop below calls lcat_cuda_* on host tensors, and every one   */
/* of those helpers uploads its inputs from pageable memory, synchronises the */
/* whole device and downloads the result (76 such sites in lcat_cuda.cu).     */
/* Measured cost: 166 ms per layer, of which the GEMM itself is well under    */
/* 1 ms -- i.e. >99% is PCIe traffic and cudaDeviceSynchronize.               */
/*                                                                          */
/* This path keeps x / norm / q / k / v / att / proj / ffn on the device for  */
/* the whole stack, uploads each layer's weights once as bf16 (activations    */
/* stay F32, so accuracy is far closer to the reference than a full bf16      */
/* stack), and downloads only the final state plus the per-layer residual     */
/* stream. LCAT_WHISPER_DEV=0 pins the old path for A/B.                      */
/* ------------------------------------------------------------------------ */

static int whisper_dev_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("LCAT_WHISPER_DEV");
        cached = (v && (!strcmp(v, "0") || !strcmp(v, "off"))) ? 0 : 1;
    }
    return cached;
}

/* Upload a bias vector; k_proj has none, which load_linear reports as
 * b.data == NULL, so an absent bias stays absent here too. */
static float *whisper_dev_bias(const lcat_f32_tensor *b) {
    float *d = NULL;
    size_t n = 1;
    if (!b || !b->data) return NULL;
    for (int i = 0; i < b->ndim && i < 4; ++i) n *= (size_t)b->shape[i];
    if (n == 0) return NULL;
    d = lcat_cuda_dev_alloc(n);
    if (!d) return NULL;
    if (!lcat_cuda_dev_upload(d, b->data, n)) {
        lcat_cuda_dev_free(d);
        return NULL;
    }
    return d;
}

/* M11d: stage one Linear's weight (and bias) on the device.
 *
 * The shipped checkpoints are ConvRot int8.  The old path read the payload,
 * dequantised 19.66 M elements on the host, transposed them, and uploaded
 * 78.6 MB of F32 -- 67.6 ms per layer, which is the whole 2.1 s of the encode
 * (PERF_ALIGNMENT_PLAN §35.5).  Here the 19.66 MB payload goes up still
 * quantised and the GPU does the multiply + butterfly, writing the natural
 * [out, in] layout with coalesced stores.
 *
 * That layout is why the caller must use lcat_cuda_dev_linear_nt() for this
 * buffer: C = X * W^T needs no transpose pass at all when W arrives as
 * [n, k].  Any other dtype (the fp16 reference checkpoint) keeps the old F32
 * [in, out] route and reports *out_in = 0.
 *
 * The arithmetic is unchanged -- same multiply by scale*0.0625, same four
 * butterfly passes -- so the result is bit-identical to the host path. */
static double whisper_now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

/* LCAT_WHISPER_MEMPROF=1 samples device used-memory at layer boundaries and
 * immediately after each weight upload, so the peak includes the transient
 * per-layer F32/int8 weight.  It reports the delta from the first sample,
 * which remains meaningful when another process shares the GPU. */
static int whisper_memprof_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("LCAT_WHISPER_MEMPROF");
        cached = (v && (v[0] == '1' || !strcmp(v, "on"))) ? 1 : 0;
    }
    return cached;
}

static uint64_t g_whisper_mem_base = 0, g_whisper_mem_peak = 0;

static void whisper_mem_probe(int reset) {
    uint64_t free_bytes = 0, total_bytes = 0, used = 0;
    if (!whisper_memprof_enabled()) return;
    if (!lcat_cuda_mem_info(&free_bytes, &total_bytes)) return;
    used = total_bytes > free_bytes ? total_bytes - free_bytes : 0;
    if (reset || !g_whisper_mem_base) {
        g_whisper_mem_base = used;
        g_whisper_mem_peak = used;
        return;
    }
    if (used > g_whisper_mem_peak) g_whisper_mem_peak = used;
}

static void whisper_mem_report(void) {
    if (!whisper_memprof_enabled() || !g_whisper_mem_base) return;
    printf("WHISPER_MEM base=%llu MiB peak=%llu MiB peak_delta=%llu MiB\n",
           (unsigned long long)(g_whisper_mem_base >> 20),
           (unsigned long long)(g_whisper_mem_peak >> 20),
           (unsigned long long)((g_whisper_mem_peak - g_whisper_mem_base) >> 20));
}

static int whisper_wdeq_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("LCAT_WHISPER_WDEQ");
        cached = (v && (!strcmp(v, "0") || !strcmp(v, "off"))) ? 0 : 1;
    }
    return cached;
}

/* M11h + P1-2: the ConvRot int8 payload can be consumed directly by the
 * hand-written mma.sync kernel instead of being dequantised back to F32 and
 * run through a non-Tensor-Core cublasSgemm.  The activation takes the matching
 * Hadamard rotation via rotquant, and the fused epilogue applies row scale,
 * per-column weight scale and bias in the kernel's own writeback.  Dimensions
 * are Whisper's 1280 / 5120, both divisible by 256 (rotquant) and 64 (i8mm).
 * Default off; the fp16 reference checkpoint has no ConvRot payload and keeps
 * the ordinary F32 path. */
static int whisper_i8mma_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("LCAT_WHISPER_I8MMA");
        cached = (v && (v[0] == '1' || !strcmp(v, "on"))) ? 1 : 0;
    }
    return cached;
}

/* C-3: native FP16 Tensor Core GEMM (F32 accum) for the production FP16
 * checkpoint (`whisper_large_v3_encoder_fp16.safetensors`).  10-bit mantissa
 * (8x finer than BF16), zero CPU dequant/transpose, half the PCIe bytes. */
static int whisper_f16_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("LCAT_WHISPER_F16");
        cached = (v && (!strcmp(v, "0") || !strcmp(v, "off"))) ? 0 : 1;
    }
    return cached;
}

/* C-3: FlashAttention-2 FP16 Tensor Core (head_dim=64, F32 accum).
 * Replaces the 568.7 ms scalar F32 kernel (~17.8 ms/layer -> ~0.3 ms/layer). */
static int whisper_attn_tc_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("LCAT_WHISPER_ATTN");
        cached = (v && (!strcmp(v, "0") || !strcmp(v, "f32") || !strcmp(v, "off"))) ? 0 : 1;
    }
    return cached;
}

/* Stage a raw FP16 [nn, kk] weight zero-copy via mmap into a reusable device
 * staging buffer (no host malloc/transpose/dequant, no per-linear cudaMalloc). */
static int whisper_stage_f16_into(const lcat_st_header *h, const char *name,
                                  int64_t kk, int64_t nn, void *d_wstage) {
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t || t->dtype != LCAT_T_DTYPE_F16 || t->ndim != 2 ||
        (int64_t)t->shape[0] != nn || (int64_t)t->shape[1] != kk)
        return 0;
    const void *ptr = NULL;
    size_t nbytes = 0;
    if (lcat_st_tensor_ptr(h, name, &ptr, &nbytes) &&
        nbytes == (size_t)nn * (size_t)kk * sizeof(uint16_t)) {
        return lcat_cuda_dev_upload_bytes(d_wstage, ptr, nbytes);
    }
    uint8_t *buf = NULL;
    char local[256] = {0};
    if (!lcat_st_read_bytes(h, name, &buf, &nbytes, local, sizeof(local)) ||
        nbytes != (size_t)nn * (size_t)kk * sizeof(uint16_t)) {
        free(buf);
        return 0;
    }
    int ok = lcat_cuda_dev_upload_bytes(d_wstage, buf, nbytes);
    free(buf);
    return ok;
}

/* Stage a ConvRot int8 [nn, kk] weight + [nn] scale zero-copy via mmap into
 * reusable device staging buffers. Returns 0 if not a matching ConvRot tensor. */
static int whisper_stage_i8_into(const lcat_st_header *h, const char *name,
                                 int64_t kk, int64_t nn, void *d_qstage,
                                 float *d_scstage) {
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t || t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2 ||
        (int64_t)t->shape[0] != nn || (int64_t)t->shape[1] != kk)
        return 0;
    char sname[512];
    size_t nl = strlen(name);
    if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
    snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);
    const lcat_st_tensor *st = lcat_st_find(h, sname);
    if (!st || st->dtype != LCAT_T_DTYPE_F32 ||
        (int64_t)lcat_st_elements(st) != nn)
        return 0;

    const void *qp = NULL, *scp = NULL;
    size_t qn = 0, sn = 0;
    if (lcat_st_tensor_ptr(h, name, &qp, &qn) &&
        lcat_st_tensor_ptr(h, sname, &scp, &sn) &&
        qn == (size_t)nn * (size_t)kk &&
        sn == (size_t)nn * sizeof(float)) {
        return lcat_cuda_dev_upload_bytes(d_qstage, qp, qn) &&
               lcat_cuda_dev_upload_bytes(d_scstage, scp, sn);
    }
    int8_t *q = NULL;
    float *sc = NULL;
    uint64_t qr = 0, qc = 0;
    if (!lcat_st_read_convrot_raw(h, name, &q, &sc, &qr, &qc, NULL, 0) ||
        (int64_t)qr != nn || (int64_t)qc != kk) {
        free(q);
        free(sc);
        return 0;
    }
    int ok = lcat_cuda_dev_upload_bytes(d_qstage, q, (size_t)(qr * qc)) &&
             lcat_cuda_dev_upload(d_scstage, sc, (size_t)qr);
    free(q);
    free(sc);
    return ok;
}

/* Stage optional bias into a reusable device buffer (`*has_bias` = 0 when
 * absent, e.g. k_proj). */
static int whisper_stage_bias_into(const lcat_st_header *h, const char *name,
                                   int64_t nn, float *d_bstage, int *has_bias,
                                   char *error, size_t size) {
    char bname[512];
    size_t len = strlen(name);
    if (len > 7 && !strcmp(name + len - 7, ".weight"))
        snprintf(bname, sizeof(bname), "%.*s.bias", (int)(len - 7), name);
    else
        snprintf(bname, sizeof(bname), "%s.bias", name);
    *has_bias = 0;
    if (!lcat_st_find(h, bname)) return 1;
    lcat_f32_tensor b = {0};
    if (!load_f32(h, bname, &b, error, size)) return 0;
    int64_t got = 1;
    for (int i = 0; i < b.ndim && i < 4; ++i) got *= b.shape[i];
    int ok = (got == nn) && lcat_cuda_dev_upload(d_bstage, b.data, (size_t)nn);
    lcat_f32_free(&b);
    if (!ok) {
        failf(error, size, "%s: bias upload failed", name);
        return 0;
    }
    *has_bias = 1;
    return 1;
}

/* Stage one ConvRot Linear as [n,k] int8 + [n] scale, no dequantisation.
 * Returns 0 when the tensor is not an I8 ConvRot payload (e.g. the fp16
 * reference checkpoint), so the caller can fall back to the F32 path. */
typedef struct {
    void *q;
    float *sc;
} whisper_i8w;

static int whisper_dev_weight_i8(const lcat_st_header *h, const char *name,
                                 int64_t kk, int64_t nn, whisper_i8w *wi,
                                 char *error, size_t size) {
    int8_t *q = NULL;
    float *sc = NULL;
    uint64_t qr = 0, qc = 0;
    memset(wi, 0, sizeof(*wi));
    if (!lcat_st_read_convrot_raw(h, name, &q, &sc, &qr, &qc, NULL, 0) ||
        (int64_t)qr != nn || (int64_t)qc != kk) {
        free(q);
        free(sc);
        return 0; /* not ConvRot int8: caller uses the ordinary path */
    }
    wi->q = lcat_cuda_dev_alloc_bytes((size_t)(qr * qc));
    wi->sc = lcat_cuda_dev_alloc((size_t)qr);
    int ok = wi->q && wi->sc &&
             lcat_cuda_dev_upload_bytes(wi->q, q, (size_t)(qr * qc)) &&
             lcat_cuda_dev_upload(wi->sc, sc, (size_t)qr);
    free(q);
    free(sc);
    if (!ok) {
        if (wi->q) lcat_cuda_dev_free((float *)wi->q);
        if (wi->sc) lcat_cuda_dev_free(wi->sc);
        memset(wi, 0, sizeof(*wi));
        failf(error, size, "%s: convrot i8 upload: %s", name,
              lcat_cuda_last_error());
        return 0;
    }
    whisper_mem_probe(0);
    return 1;
}

/* Upload just a Linear's bias; k_proj has none, which is not an error. */
static int whisper_dev_bias_for(const lcat_st_header *h, const char *name,
                                float **d_b, char *error, size_t size) {
    char bname[512];
    size_t len = strlen(name);
    if (len > 7 && !strcmp(name + len - 7, ".weight"))
        snprintf(bname, sizeof(bname), "%.*s.bias", (int)(len - 7), name);
    else
        snprintf(bname, sizeof(bname), "%s.bias", name);
    *d_b = NULL;
    if (!lcat_st_find(h, bname)) return 1;
    lcat_f32_tensor b = {0};
    if (!load_f32(h, bname, &b, error, size)) return 0;
    *d_b = whisper_dev_bias(&b);
    lcat_f32_free(&b);
    if (!*d_b) {
        failf(error, size, "%s: bias upload failed", name);
        return 0;
    }
    return 1;
}

static int whisper_dev_weight(const lcat_st_header *h, const char *name,
                              int64_t kk, int64_t nn, float **d_w,
                              float **d_b, char *error, size_t size) {
    *d_w = NULL; *d_b = NULL;
    if (!whisper_dev_bias_for(h, name, d_b, error, size)) return 0;

    /* ConvRot int8: keep the payload quantised across PCIe, dequantise on GPU */
    {
        int8_t *q = NULL;
        float *sc = NULL;
        uint64_t qr = 0, qc = 0;
        if (whisper_wdeq_enabled() &&
            lcat_st_read_convrot_raw(h, name, &q, &sc, &qr, &qc, NULL, 0) &&
            (int64_t)qr == nn && (int64_t)qc == kk) {
            int8_t *d_q = (int8_t *)lcat_cuda_dev_alloc_bytes((size_t)(qr * qc));
            float *d_sc = lcat_cuda_dev_alloc((size_t)qr);
            float *d_ww = lcat_cuda_dev_alloc((size_t)(qr * qc));
            int ok = d_q && d_sc && d_ww &&
                     lcat_cuda_dev_upload_bytes(d_q, q, (size_t)(qr * qc)) &&
                     lcat_cuda_dev_upload(d_sc, sc, (size_t)qr) &&
                     lcat_cuda_convrot_dequantize_f32_into(d_q, d_sc, qr, qc, 1,
                                                           d_ww);
            if (d_q) lcat_cuda_dev_free((float *)d_q);
            if (d_sc) lcat_cuda_dev_free(d_sc);
            free(q); free(sc);
            if (!ok) {
                if (d_ww) lcat_cuda_dev_free(d_ww);
                if (*d_b) { lcat_cuda_dev_free(*d_b); *d_b = NULL; }
                failf(error, size, "%s: device dequant: %s", name,
                      lcat_cuda_last_error());
                return 0;
            }
            *d_w = d_ww;
            whisper_mem_probe(0);
            return 1;
        }
        free(q); free(sc);
    }

    /* Everything else: host dequant (if needed) + transpose, then F32 upload */
    {
        lcat_f32_tensor raw = {0}, w = {0};
        int ok = 0;
        if (!load_f32(h, name, &raw, error, size)) goto fallback_done;
        if (!lcat_f32_transpose(&raw, &w)) {
            lcat_f32_free(&raw);
            failf(error, size, "%s: transpose failed", name);
            goto fallback_done;
        }
        lcat_f32_free(&raw);
        {
            int64_t got = 1;
            for (int i = 0; i < w.ndim && i < 4; ++i) got *= w.shape[i];
            if (got != kk * nn) {
                lcat_f32_free(&w);
                failf(error, size, "%s: unexpected weight shape", name);
                goto fallback_done;
            }
        }
        *d_w = lcat_cuda_dev_alloc((size_t)(kk * nn));
        if (*d_w && lcat_cuda_dev_upload(*d_w, w.data, (size_t)(kk * nn))) ok = 1;
        else if (*d_w) { lcat_cuda_dev_free(*d_w); *d_w = NULL; }
        if (ok) whisper_mem_probe(0);
        lcat_f32_free(&w);
        if (!ok && *d_b) { lcat_cuda_dev_free(*d_b); *d_b = NULL; }
        if (!ok) failf(error, size, "%s: weight upload failed", name);
fallback_done:
        return ok;
    }
}

/* Runs layers [0,layers) entirely on the device. `x0` is the host
 * [WH_TOKENS, WH_DIM] input embedding; `out` and `all_layers` are filled the
 * same way the host path fills them. */
static int whisper_layers_dev(const lcat_st_header *h, int layers,
                              const lcat_f32_tensor *x0,
                              lcat_f32_tensor *out, lcat_f32_tensor *all_layers,
                              char *error, size_t size) {
    const size_t rows = (size_t)WH_TOKENS, dim = (size_t)WH_DIM;
    const size_t ff = (size_t)WH_FF;
    const size_t act = rows * dim;
    float *d_x = NULL, *d_norm = NULL, *d_q = NULL, *d_k = NULL, *d_v = NULL;
    float *d_att = NULL, *d_proj = NULL, *d_a = NULL, *d_ffn = NULL;
    /* C-3: reusable staging buffers eliminate ~400 cudaMalloc/cudaFree calls
     * per encode() and keep zero-copy mmap uploads off the host allocator. */
    void *d_xstage = NULL;  /* FP16 cast or INT8 rotquant activation [rows, maxk] */
    float *d_xs = NULL;     /* per-row activation scales for I8MMA [rows] */
    void *d_wstage = NULL;  /* FP16 [ff, dim] or ConvRot I8 [ff, dim] */
    float *d_wsc = NULL;    /* ConvRot weight scales [ff] */
    float *d_wf32 = NULL;   /* reusable F32 dequant target [ff, dim] */
    float *d_bstage = NULL; /* reusable bias [ff] */
    float *d_lnw = NULL, *d_lnb = NULL; /* reusable LayerNorm params [dim] */
    int ok = 0;
    const int use_i8mma = whisper_i8mma_enabled();
    const int use_f16 = whisper_f16_enabled();
    const int use_attn_tc = whisper_attn_tc_enabled();
    whisper_mem_probe(1);

    {
        size_t maxk = ff > dim ? ff : dim;
        d_xstage = lcat_cuda_dev_alloc_bytes(rows * maxk * sizeof(uint16_t));
        d_wstage = lcat_cuda_dev_alloc_bytes(ff * dim * sizeof(uint16_t));
        d_wsc = lcat_cuda_dev_alloc(ff);
        d_wf32 = lcat_cuda_dev_alloc(ff * dim);
        d_bstage = lcat_cuda_dev_alloc(ff);
        d_lnw = lcat_cuda_dev_alloc(dim);
        d_lnb = lcat_cuda_dev_alloc(dim);
        if (use_i8mma) d_xs = lcat_cuda_dev_alloc(rows);
        if (!d_xstage || !d_wstage || !d_wsc || !d_wf32 || !d_bstage ||
            !d_lnw || !d_lnb || (use_i8mma && !d_xs)) {
            failf(error, size, "whisper dev: staging alloc failed: %s",
                  lcat_cuda_last_error());
            goto cleanup;
        }
    }

    d_x = lcat_cuda_dev_alloc(act);
    d_norm = lcat_cuda_dev_alloc(act);
    d_q = lcat_cuda_dev_alloc(act);
    d_k = lcat_cuda_dev_alloc(act);
    d_v = lcat_cuda_dev_alloc(act);
    d_att = lcat_cuda_dev_alloc(act);
    d_proj = lcat_cuda_dev_alloc(act);
    d_a = lcat_cuda_dev_alloc(rows * ff);
    d_ffn = lcat_cuda_dev_alloc(rows * ff);
    if (!d_x || !d_norm || !d_q || !d_k || !d_v || !d_att || !d_proj ||
        !d_a || !d_ffn) {
        failf(error, size, "whisper dev: device alloc failed: %s",
              lcat_cuda_last_error());
        goto cleanup;
    }
    if (!lcat_cuda_dev_upload(d_x, x0->data, act)) {
        failf(error, size, "whisper dev: upload x0: %s", lcat_cuda_last_error());
        goto cleanup;
    }

    const int prof = getenv("LCAT_WHISPER_PROF") != NULL;
    double t_ln = 0, t_lin = 0, t_attn = 0, t_misc = 0, t_lin_wait = 0;
    for (int layer = 0; layer < layers; ++layer) {
        lcat_f32_tensor lnw = {0}, lnb = {0};
        double t0 = prof ? whisper_now_ms() : 0.0, t1 = 0.0;
        float *d_w = NULL, *d_b = NULL;
        int qkv_prepped = 0;

/* LayerNorm weights uploaded into the reusable d_lnw/d_lnb buffers. */
#define DEV_LN(suffix)                                                          \
        do {                                                                    \
            char p_[256];                                                       \
            snprintf(p_, sizeof(p_), "model.encoder.layers.%d.%s.weight",        \
                     layer, (suffix));                                          \
            if (!load_f32(h, p_, &lnw, error, size)) goto layer_cleanup;         \
            snprintf(p_, sizeof(p_), "model.encoder.layers.%d.%s.bias",          \
                     layer, (suffix));                                          \
            if (!load_f32(h, p_, &lnb, error, size)) goto layer_cleanup;         \
            if (!lcat_cuda_dev_upload(d_lnw, lnw.data, dim) ||                   \
                !lcat_cuda_dev_upload(d_lnb, lnb.data, dim)) {                   \
                failf(error, size, "layer %d %s upload: %s", layer, (suffix),    \
                      lcat_cuda_last_error());                                  \
                goto layer_cleanup;                                             \
            }                                                                   \
            lcat_f32_free(&lnw); lcat_f32_free(&lnb);                           \
        } while (0)

/* C-3 unified fast device Linear:
 *   1. FP16 checkpoint (production): zero-copy mmap -> d_wstage -> FP16 TC GEMM
 *      (F32 accum, no CPU transpose/dequant, shared x_f16 cast across Q/K/V).
 *   2. ConvRot I8 + LCAT_WHISPER_I8MMA=1: zero-copy mmap -> d_wstage/d_wsc ->
 *      shared rotquant + fused INT8 MMA epilogue.
 *   3. ConvRot I8 default: zero-copy mmap -> d_wstage/d_wsc -> device dequant
 *      into reusable d_wf32 -> cublasSgemm (no per-linear cudaMalloc/host copy).
 *   4. Fallback: ordinary F32 upload path. */
#define DEV_LIN_EX(suffix, xdev, kk, nn, od, reuse_prep_flag)                   \
        do {                                                                    \
            char p_[256];                                                       \
            int rok_ = 0, has_b_ = 0;                                           \
            const float *bias_ptr_ = NULL;                                      \
            snprintf(p_, sizeof(p_), "model.encoder.layers.%d.%s.weight",        \
                     layer, (suffix));                                          \
            if (!whisper_stage_bias_into(h, p_, (int64_t)(nn), d_bstage,         \
                                         &has_b_, error, size))                 \
                goto layer_cleanup;                                             \
            bias_ptr_ = has_b_ ? d_bstage : NULL;                               \
            if (use_f16 && whisper_stage_f16_into(h, p_, (int64_t)(kk),         \
                                                  (int64_t)(nn), d_wstage)) {   \
                rok_ = 1;                                                       \
                if (!(reuse_prep_flag)) {                                       \
                    rok_ = lcat_cuda_dev_cast_f16(d_xstage, (xdev),             \
                                                  (size_t)rows * (size_t)(kk)); \
                    (reuse_prep_flag) = 1;                                      \
                }                                                               \
                if (rok_)                                                       \
                    rok_ = lcat_cuda_dev_gemm_f16_nt(d_xstage, (int64_t)rows,   \
                                                     (int64_t)(kk), d_wstage,   \
                                                     (int64_t)(nn), bias_ptr_,  \
                                                     (od));                     \
            } else if (use_i8mma &&                                             \
                       whisper_stage_i8_into(h, p_, (int64_t)(kk),              \
                                             (int64_t)(nn), d_wstage, d_wsc)) { \
                rok_ = 1;                                                       \
                if (!(reuse_prep_flag)) {                                       \
                    rok_ = lcat_cuda_dev_rotquant((xdev), (int64_t)rows,        \
                                                  (int64_t)(kk), d_xstage, d_xs);\
                    (reuse_prep_flag) = 1;                                      \
                }                                                               \
                if (rok_)                                                       \
                    rok_ = lcat_cuda_dev_gemm_i8_mma_fused(                     \
                        d_xstage, (int64_t)rows, (int64_t)(kk), d_wstage,       \
                        (int64_t)(nn), d_xs, d_wsc, bias_ptr_, (od));           \
            } else if (whisper_wdeq_enabled() &&                                \
                       whisper_stage_i8_into(h, p_, (int64_t)(kk),              \
                                             (int64_t)(nn), d_wstage, d_wsc)) { \
                rok_ = lcat_cuda_convrot_dequantize_f32_into(                   \
                           (const int8_t *)d_wstage, d_wsc,                     \
                           (uint64_t)(nn), (uint64_t)(kk), 1, d_wf32) &&        \
                       lcat_cuda_dev_linear((xdev), (int64_t)rows,              \
                                            (int64_t)(kk), d_wf32,              \
                                            (int64_t)(nn), bias_ptr_, (od));    \
            } else {                                                            \
                rok_ = whisper_dev_weight(h, p_, (int64_t)(kk), (int64_t)(nn),   \
                                          (float **)&d_w, &d_b, error, size) &&  \
                       lcat_cuda_dev_linear((xdev), (int64_t)rows, (int64_t)(kk),\
                                            (const float *)d_w, (int64_t)(nn),   \
                                            d_b, (od));                          \
                if (d_w) { lcat_cuda_dev_free((float *)d_w); d_w = NULL; }       \
                if (d_b) { lcat_cuda_dev_free(d_b); d_b = NULL; }                \
            }                                                                   \
            if (!rok_) {                                                        \
                failf(error, size, "layer %d %s: %s", layer, (suffix),           \
                      lcat_cuda_last_error());                                  \
                goto layer_cleanup;                                             \
            }                                                                   \
        } while (0)

#define DEV_LIN(suffix, xdev, kk, nn, od)                                       \
        do {                                                                    \
            int once_ = 0;                                                      \
            DEV_LIN_EX(suffix, xdev, kk, nn, od, once_);                        \
        } while (0)

        DEV_LN("self_attn_layer_norm");
        if (!lcat_cuda_dev_layernorm_eps(d_x, d_lnw, d_lnb, (int64_t)rows,
                                         (int64_t)dim, WH_EPS, d_norm)) {
            failf(error, size, "layer %d ln1: %s", layer, lcat_cuda_last_error());
            goto layer_cleanup;
        }

        if (prof) t1 = whisper_now_ms();
        qkv_prepped = 0;
        DEV_LIN_EX("self_attn.q_proj", d_norm, dim, dim, d_q, qkv_prepped);
        DEV_LIN_EX("self_attn.k_proj", d_norm, dim, dim, d_k, qkv_prepped);
        DEV_LIN_EX("self_attn.v_proj", d_norm, dim, dim, d_v, qkv_prepped);
        if (prof) { lcat_cuda_dev_sync(); t_lin += whisper_now_ms() - t1; t1 = whisper_now_ms(); }

        /* C-3: FP16 Tensor-Core FlashAttention-2 (head_dim=64, F32 accum).
         * Replaces the 568.7 ms scalar F32 path (~17.8 ms -> ~0.3 ms/layer). */
        if (!(use_attn_tc
                  ? lcat_cuda_attention_tc_dev(d_q, d_k, d_v, (int64_t)rows,
                                               (int64_t)rows, WH_HEADS,
                                               WH_HEAD_DIM, 0, d_att)
                  : lcat_cuda_dev_attention(d_q, d_k, d_v, WH_HEADS,
                                            WH_HEAD_DIM, (int)rows, (int)rows,
                                            0, d_att))) {
            failf(error, size, "layer %d attn: %s", layer, lcat_cuda_last_error());
            goto layer_cleanup;
        }

        if (prof) { lcat_cuda_dev_sync(); t_attn += whisper_now_ms() - t1; t1 = whisper_now_ms(); }
        DEV_LIN("self_attn.out_proj", d_att, dim, dim, d_proj);
        if (prof) { lcat_cuda_dev_sync(); t_lin += whisper_now_ms() - t1; t1 = whisper_now_ms(); }
        if (!lcat_cuda_dev_add(d_x, d_proj, (int64_t)act)) {
            failf(error, size, "layer %d residual1: %s", layer, lcat_cuda_last_error());
            goto layer_cleanup;
        }

        DEV_LN("final_layer_norm");
        if (!lcat_cuda_dev_layernorm_eps(d_x, d_lnw, d_lnb, (int64_t)rows,
                                         (int64_t)dim, WH_EPS, d_norm)) {
            failf(error, size, "layer %d ln2: %s", layer, lcat_cuda_last_error());
            goto layer_cleanup;
        }

        DEV_LIN("fc1", d_norm, dim, ff, d_a);
        if (prof) { lcat_cuda_dev_sync(); t_lin += whisper_now_ms() - t1; t1 = whisper_now_ms(); }
        if (!lcat_cuda_dev_gelu(d_a, (int64_t)(rows * ff), d_a)) {
            failf(error, size, "layer %d gelu: %s", layer, lcat_cuda_last_error());
            goto layer_cleanup;
        }
        DEV_LIN("fc2", d_a, ff, dim, d_ffn);
        if (prof) { lcat_cuda_dev_sync(); t_lin += whisper_now_ms() - t1; t1 = whisper_now_ms(); }
        if (!lcat_cuda_dev_add(d_x, d_ffn, (int64_t)act)) {
            failf(error, size, "layer %d residual2: %s", layer, lcat_cuda_last_error());
            goto layer_cleanup;
        }

        if (all_layers &&
            !lcat_cuda_dev_download(all_layers->data + (size_t)(layer + 1) * act,
                                    d_x, act)) {
            failf(error, size, "layer %d download: %s", layer, lcat_cuda_last_error());
            goto layer_cleanup;
        }
        if (prof) {
            double tot = whisper_now_ms() - t0;
            t_misc = tot - t_lin - t_attn;
            fprintf(stderr,
                    "wh-prof layer %2d  total %6.1f  lin %6.1f  attn %6.1f  "
                    "rest %6.1f\n", layer, tot, t_lin, t_attn, t_misc);
            t_lin = t_attn = t_misc = 0.0;
        }
        whisper_mem_probe(0);
        continue;

layer_cleanup:
        if (d_w) lcat_cuda_dev_free((float *)d_w);
        if (d_b) lcat_cuda_dev_free(d_b);
        lcat_f32_free(&lnw); lcat_f32_free(&lnb);
        goto cleanup;
    }
#undef DEV_LN
#undef DEV_LIN
#undef DEV_LIN_EX

    {
        lcat_f32_tensor lnw = {0}, lnb = {0};
        int rok;
        if (!load_f32(h, "model.encoder.layer_norm.weight", &lnw, error, size) ||
            !load_f32(h, "model.encoder.layer_norm.bias", &lnb, error, size)) {
            lcat_f32_free(&lnw); lcat_f32_free(&lnb);
            goto cleanup;
        }
        rok = lcat_cuda_dev_upload(d_lnw, lnw.data, dim) &&
              lcat_cuda_dev_upload(d_lnb, lnb.data, dim) &&
              lcat_cuda_dev_layernorm_eps(d_x, d_lnw, d_lnb, (int64_t)rows,
                                          (int64_t)dim, WH_EPS, d_proj);
        lcat_f32_free(&lnw); lcat_f32_free(&lnb);
        if (!rok) {
            failf(error, size, "final ln: %s", lcat_cuda_last_error());
            goto cleanup;
        }
    }

    {
        int64_t oshape[2];
        oshape[0] = WH_TOKENS;
        oshape[1] = WH_DIM;
        if (!alloc_tensor(out, 2, oshape)) {
            failf(error, size, "whisper dev: out OOM");
            goto cleanup;
        }
    }
    if (!lcat_cuda_dev_download(out->data, d_proj, act)) {
        failf(error, size, "whisper dev: download: %s", lcat_cuda_last_error());
        goto cleanup;
    }
    if (all_layers)
        memcpy(all_layers->data + (size_t)(layers + 1) * act, out->data,
               act * sizeof(float));
    /* Public contract is [1,1500,1280] even though the kernel returns [1500,1280]. */
    out->ndim = 3;
    out->shape[0] = 1; out->shape[1] = WH_TOKENS; out->shape[2] = WH_DIM; out->shape[3] = 0;
    ok = 1;

cleanup:
    lcat_cuda_dev_free((float *)d_xstage);
    lcat_cuda_dev_free(d_xs);
    lcat_cuda_dev_free((float *)d_wstage);
    lcat_cuda_dev_free(d_wsc);
    lcat_cuda_dev_free(d_wf32);
    lcat_cuda_dev_free(d_bstage);
    lcat_cuda_dev_free(d_lnw);
    lcat_cuda_dev_free(d_lnb);
    lcat_cuda_dev_free(d_x);
    lcat_cuda_dev_free(d_norm);
    lcat_cuda_dev_free(d_q);
    lcat_cuda_dev_free(d_k);
    lcat_cuda_dev_free(d_v);
    lcat_cuda_dev_free(d_att);
    lcat_cuda_dev_free(d_proj);
    lcat_cuda_dev_free(d_a);
    lcat_cuda_dev_free(d_ffn);
    if (!ok) lcat_f32_free(out);
    whisper_mem_report();
    return ok;
}

/* ------------------------------------------------------------------------ */

int lcat_whisper_encode(const char *model_path,
                        const lcat_f32_tensor *audio,
                        int sample_rate,
                        const lcat_whisper_options *options,
                        lcat_f32_tensor *out,
                        lcat_f32_tensor *all_layers,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!model_path || !audio || !audio->data || !out || sample_rate != 16000) {
        failf(error, error_size, "whisper_encode: bad arguments (sample_rate must be 16000)");
        return 0;
    }
    if (!lcat_cuda_runtime_available()) {
        failf(error, error_size, "%s", lcat_cuda_last_error()); return 0;
    }
    memset(out, 0, sizeof(*out));
    if (all_layers) memset(all_layers, 0, sizeof(*all_layers));

    int layers = options && options->layers > 0 ? options->layers : WH_LAYERS;
    if (layers < 1 || layers > WH_LAYERS) {
        failf(error, error_size, "whisper_encode: layers must be 1..%d", WH_LAYERS); return 0;
    }

    lcat_st_header h;
    if (!lcat_st_open(model_path, &h, error, error_size)) return 0;

    lcat_f32_tensor mel = {0}, c1 = {0}, c2 = {0}, pos = {0}, wraw = {0};
    lcat_f32_tensor w = {0}, bias = {0}, x = {0}, norm = {0};
    lcat_f32_tensor q = {0}, k = {0}, v = {0}, att = {0}, proj = {0};
    lcat_f32_tensor a = {0}, ffn = {0}, qv = {0}, kv = {0}, vv = {0}, av = {0};
    lcat_f32_tensor c1w = {0}, c1b = {0}, c2w = {0}, c2b = {0}, mel_t = {0};
    int ok = 0;
    char tag[128];

    if (!compute_mel(audio, &mel, error, error_size)) goto cleanup;
    /* [128,3000] -> [3000,128] for im2col matmul. */
    {
        int64_t shape[2] = {WH_FRAMES, WH_MELS};
        if (!alloc_tensor(&mel_t, 2, shape)) { failf(error, error_size, "mel transpose OOM"); goto cleanup; }
        for (int m = 0; m < WH_MELS; ++m)
            for (int t = 0; t < WH_FRAMES; ++t)
                mel_t.data[(size_t)(t * WH_MELS + m)] = mel.data[(size_t)(m * WH_FRAMES + t)];
    }
    if (!load_f32(&h, "model.encoder.conv1.weight", &wraw, error, error_size) ||
        !conv_weight_matrix(&wraw, &c1w) ||
        !load_f32(&h, "model.encoder.conv1.bias", &c1b, error, error_size) ||
        !conv1d_fwd(&mel_t, &c1w, &c1b, 1, &c1, error, error_size)) goto cleanup;
    dump_whisper("conv1_tchw", &c1);
    if (!load_f32(&h, "model.encoder.conv2.weight", &wraw, error, error_size) ||
        !conv_weight_matrix(&wraw, &c2w) ||
        !load_f32(&h, "model.encoder.conv2.bias", &c2b, error, error_size) ||
        !conv1d_fwd(&c1, &c2w, &c2b, 2, &c2, error, error_size)) goto cleanup;
    dump_whisper("conv2_tchw", &c2);
    if (!load_f32(&h, "model.encoder.embed_positions.weight", &pos, error, error_size)) goto cleanup;
    {
        int64_t shape[2] = {WH_TOKENS, WH_DIM};
        if (!alloc_tensor(&x, 2, shape)) { failf(error, error_size, "x OOM"); goto cleanup; }
        for (int t = 0; t < WH_TOKENS; ++t)
            for (int d = 0; d < WH_DIM; ++d)
                x.data[(size_t)(t * WH_DIM + d)] =
                    c2.data[(size_t)(t * WH_DIM + d)] + pos.data[(size_t)t * WH_DIM + d];
    }
    dump_whisper("x0", &x);

    if (all_layers) {
        int64_t shape[3] = {layers + 2, WH_TOKENS, WH_DIM};
        if (!alloc_tensor(all_layers, 3, shape)) { failf(error, error_size, "all_layers OOM"); goto cleanup; }
        memcpy(all_layers->data, x.data, (size_t)WH_TOKENS * WH_DIM * sizeof(float));
    }

    /* M10a: keep the whole 32-layer stack on the device. The host loop below is
     * retained as the A/B reference (LCAT_WHISPER_DEV=0) and as the numeric
     * baseline the dump-based gates were generated from. */
    if (whisper_dev_enabled()) {
        ok = whisper_layers_dev(&h, layers, &x, out, all_layers, error, error_size);
        goto cleanup;
    }

    for (int layer = 0; layer < layers; ++layer) {
        char name[256];
        snprintf(name, sizeof(name), "model.encoder.layers.%d.", layer);
#define LOAD_LIN(field, suffix)                                                     \
        do {                                                                        \
            snprintf(tag, sizeof(tag), "%s%s.weight", name, suffix);                \
            lcat_f32_free(&w); lcat_f32_free(&bias);                                \
            if (!load_linear(&h, tag, &w, &bias, error, error_size)) goto cleanup;  \
        } while (0)

        {
            char wname[256], bname[256];
            lcat_f32_tensor lnw = {0}, lnb = {0};
            snprintf(wname, sizeof(wname), "model.encoder.layers.%d.self_attn_layer_norm.weight", layer);
            snprintf(bname, sizeof(bname), "model.encoder.layers.%d.self_attn_layer_norm.bias", layer);
            if (!load_f32(&h, wname, &lnw, error, error_size) ||
                !load_f32(&h, bname, &lnb, error, error_size) ||
                !lcat_cuda_layernorm_f32(&x, lnw.data, lnb.data, WH_EPS, &norm)) {
                failf(error, error_size, "layer %d ln1: %s", layer, lcat_cuda_last_error());
                lcat_f32_free(&lnw); lcat_f32_free(&lnb); goto cleanup;
            }
            lcat_f32_free(&lnw); lcat_f32_free(&lnb);
        }
        snprintf(name, sizeof(name), "model.encoder.layers.%d.self_attn.q_proj", layer);
        LOAD_LIN(q, "");
        lcat_f32_tensor wq = w, bq = bias; memset(&w, 0, sizeof(w)); memset(&bias, 0, sizeof(bias));
        if (!linear_fwd(&norm, &wq, &bq, &q, error, error_size, "q")) goto cleanup;
        lcat_f32_free(&wq); lcat_f32_free(&bq);
        snprintf(name, sizeof(name), "model.encoder.layers.%d.self_attn.k_proj", layer);
        LOAD_LIN(k, "");
        lcat_f32_tensor wk = w, bk = bias; memset(&w, 0, sizeof(w)); memset(&bias, 0, sizeof(bias));
        if (!linear_fwd(&norm, &wk, &bk, &k, error, error_size, "k")) goto cleanup;
        lcat_f32_free(&wk); lcat_f32_free(&bk);
        snprintf(name, sizeof(name), "model.encoder.layers.%d.self_attn.v_proj", layer);
        LOAD_LIN(v, "");
        lcat_f32_tensor wv = w, bv = bias; memset(&w, 0, sizeof(w)); memset(&bias, 0, sizeof(bias));
        if (!linear_fwd(&norm, &wv, &bv, &v, error, error_size, "v")) goto cleanup;
        lcat_f32_free(&wv); lcat_f32_free(&bv);
        if (layer == 0) {
            dump_whisper("l0_q", &q); dump_whisper("l0_k", &k); dump_whisper("l0_v", &v);
        }
        if (layer == WH_LAYERS - 1) {
            char dt[64];
            snprintf(dt, sizeof(dt), "l%d_q", layer); dump_whisper(dt, &q);
            snprintf(dt, sizeof(dt), "l%d_k", layer); dump_whisper(dt, &k);
            snprintf(dt, sizeof(dt), "l%d_v", layer); dump_whisper(dt, &v);
        }

        qv = q; kv = k; vv = v; av = att;
        qv.ndim = kv.ndim = vv.ndim = 3;
        qv.shape[0] = kv.shape[0] = vv.shape[0] = WH_TOKENS;
        qv.shape[1] = kv.shape[1] = vv.shape[1] = WH_HEADS;
        qv.shape[2] = kv.shape[2] = vv.shape[2] = WH_HEAD_DIM;
        if (!lcat_cuda_attention_f32(&qv, &kv, &vv, 0, &av)) {
            failf(error, error_size, "layer %d attn: %s", layer, lcat_cuda_last_error()); goto cleanup;
        }
        att = av; memset(&av, 0, sizeof(av));
        if (layer == 0) dump_whisper("l0_attn", &att);
        if (layer == WH_LAYERS - 1) { char dt[64]; snprintf(dt, sizeof(dt), "l%d_attn", layer); dump_whisper(dt, &att); }
        att.ndim = 2; att.shape[0] = WH_TOKENS; att.shape[1] = WH_DIM;
        snprintf(name, sizeof(name), "model.encoder.layers.%d.self_attn.out_proj", layer);
        LOAD_LIN(proj, "");
        if (!linear_fwd(&att, &w, &bias, &proj, error, error_size, "attn.o")) goto cleanup;
        if (layer == WH_LAYERS - 1) { char dt[64]; snprintf(dt, sizeof(dt), "l%d_proj", layer); dump_whisper(dt, &proj); }
        add_inplace(&x, &proj);

        {
            lcat_f32_tensor lnw = {0}, lnb = {0};
            snprintf(name, sizeof(name), "model.encoder.layers.%d.final_layer_norm", layer);
            {
                char wname[256];
                snprintf(wname, sizeof(wname), "%s.weight", name);
                if (!load_f32(&h, wname, &lnw, error, error_size)) { lcat_f32_free(&lnw); goto cleanup; }
            }
            char bname[256];
            snprintf(bname, sizeof(bname), "model.encoder.layers.%d.final_layer_norm.bias", layer);
            if (!load_f32(&h, bname, &lnb, error, error_size)) { lcat_f32_free(&lnw); lcat_f32_free(&lnb); goto cleanup; }
            if (!lcat_cuda_layernorm_f32(&x, lnw.data, lnb.data, WH_EPS, &norm)) {
                failf(error, error_size, "layer %d ln2: %s", layer, lcat_cuda_last_error());
                lcat_f32_free(&lnw); lcat_f32_free(&lnb); goto cleanup;
            }
            lcat_f32_free(&lnw); lcat_f32_free(&lnb);
        }
        if (layer == WH_LAYERS - 1) { char dt[64]; snprintf(dt, sizeof(dt), "l%d_norm2", layer); dump_whisper(dt, &norm); }
        snprintf(name, sizeof(name), "model.encoder.layers.%d.fc1", layer);
        LOAD_LIN(a, "");
        lcat_f32_tensor wa = w, ba = bias; memset(&w, 0, sizeof(w)); memset(&bias, 0, sizeof(bias));
        if (!linear_fwd(&norm, &wa, &ba, &a, error, error_size, "fc1")) goto cleanup;
        lcat_f32_free(&wa); lcat_f32_free(&ba);
        if (!lcat_cuda_gelu_f32(&a, &norm)) { failf(error, error_size, "fc1 gelu: %s", lcat_cuda_last_error()); goto cleanup; }
        lcat_f32_free(&a); a = norm; memset(&norm, 0, sizeof(norm));
        if (layer == WH_LAYERS - 1) { char dt[64]; snprintf(dt, sizeof(dt), "l%d_gelu", layer); dump_whisper(dt, &a); }
        snprintf(name, sizeof(name), "model.encoder.layers.%d.fc2", layer);
        LOAD_LIN(ffn, "");
        if (!linear_fwd(&a, &w, &bias, &ffn, error, error_size, "fc2")) goto cleanup;
        if (layer == WH_LAYERS - 1) { char dt[64]; snprintf(dt, sizeof(dt), "l%d_ffn", layer); dump_whisper(dt, &ffn); }
        add_inplace(&x, &ffn);
#undef LOAD_LIN
        if (all_layers)
            memcpy(all_layers->data + ((size_t)(layer + 1) * WH_TOKENS * WH_DIM),
                   x.data, (size_t)WH_TOKENS * WH_DIM * sizeof(float));
    }

    {
        lcat_f32_tensor lnw = {0}, lnb = {0};
        if (!load_f32(&h, "model.encoder.layer_norm.weight", &lnw, error, error_size) ||
            !load_f32(&h, "model.encoder.layer_norm.bias", &lnb, error, error_size) ||
            !lcat_cuda_layernorm_f32(&x, lnw.data, lnb.data, WH_EPS, out)) {
            failf(error, error_size, "final ln: %s", lcat_cuda_last_error());
            lcat_f32_free(&lnw); lcat_f32_free(&lnb); goto cleanup;
        }
        lcat_f32_free(&lnw); lcat_f32_free(&lnb);
    }
    if (all_layers)
        memcpy(all_layers->data + ((size_t)(layers + 1) * WH_TOKENS * WH_DIM),
               out->data, (size_t)WH_TOKENS * WH_DIM * sizeof(float));
    /* Public contract is [1,1500,1280] even though the kernel returns [1500,1280]. */
    out->ndim = 3;
    out->shape[0] = 1; out->shape[1] = WH_TOKENS; out->shape[2] = WH_DIM; out->shape[3] = 0;
    ok = 1;

cleanup:
    (void)reflected;  /* kept for readability of boundary semantics */
    lcat_f32_free(&mel); lcat_f32_free(&mel_t); lcat_f32_free(&c1); lcat_f32_free(&c2);
    lcat_f32_free(&pos); lcat_f32_free(&wraw); lcat_f32_free(&w); lcat_f32_free(&bias);
    lcat_f32_free(&x); lcat_f32_free(&norm); lcat_f32_free(&q); lcat_f32_free(&k);
    lcat_f32_free(&v); lcat_f32_free(&att); lcat_f32_free(&proj); lcat_f32_free(&a);
    lcat_f32_free(&ffn); lcat_f32_free(&c1w); lcat_f32_free(&c1b);
    lcat_f32_free(&c2w); lcat_f32_free(&c2b);
    lcat_st_close(&h);
    return ok;
}

#ifndef LCAT_WHISPER_TINY_ONLY
/* ------------------------------------------------------------------------ */
/* I2: Whisper hidden states -> MultiTalk audio conditioning features        */
/* ------------------------------------------------------------------------ */

/* nodes_wan.py: four 8-layer means plus the last captured layer, resampled
 * from 50 Hz to 25 Hz with F.interpolate(align_corners=True).  Writes 5 planes
 * of `dst_frames` x WH_DIM into `dst` with an explicit plane stride so several
 * windows can be concatenated along the time axis in one buffer. */
static int planes_from_layers(const lcat_f32_tensor *all_layers, int layers,
                              float *dst, int dst_offset, int dst_frames,
                              char *error, size_t size) {
    const int resampled = WH_TOKENS / 2;
    if (dst_frames < resampled) {
        failf(error, size, "planes: destination too small");
        return 0;
    }
    size_t src_n = (size_t)WH_TOKENS * (size_t)WH_DIM;
    float *src = (float *)malloc(src_n * sizeof(float));
    if (!src) { failf(error, size, "planes: OOM"); return 0; }
    double scale = (double)(WH_TOKENS - 1) / (double)(resampled - 1);
    for (int f = 0; f < 5; ++f) {
        if (f < 4) {
            for (int t = 0; t < WH_TOKENS; ++t)
                for (int d = 0; d < WH_DIM; ++d) {
                    double s = 0.0;
                    for (int k = 0; k < 8; ++k)
                        s += (double)all_layers->data[
                            (size_t)((f * 8 + k) * WH_TOKENS + t) * WH_DIM +
                            (size_t)d];
                    src[(size_t)t * WH_DIM + (size_t)d] = (float)(s / 8.0);
                }
        } else {
            memcpy(src,
                   all_layers->data +
                       (size_t)(layers - 1) * WH_TOKENS * WH_DIM,
                   src_n * sizeof(float));
        }
        for (int i = 0; i < resampled; ++i) {
            double pos = (double)i * scale;
            int i0 = (int)floor(pos);
            if (i0 < 0) i0 = 0;
            if (i0 >= WH_TOKENS - 1) i0 = WH_TOKENS - 2;
            double w = pos - (double)i0;
            if (w < 0.0) w = 0.0;
            if (w > 1.0) w = 1.0;
            const float *a = src + (size_t)i0 * WH_DIM;
            const float *b = a + WH_DIM;
            float *row = dst + ((size_t)f * (size_t)dst_frames +
                                (size_t)(dst_offset + i)) * WH_DIM;
            for (int d = 0; d < WH_DIM; ++d)
                row[d] = (float)((1.0 - w) * (double)a[d] + w * (double)b[d]);
        }
    }
    free(src);
    return 1;
}

/* Encode an arbitrary-length waveform into 25 Hz conditioning planes.
 *
 * comfy/audio_encoders/whisper.py pads one zero sample and splits the waveform
 * into 30 s windows, encoding each window independently and concatenating the
 * per-layer outputs along time.  Reproducing that here removes the 30 s cap the
 * runtime used to impose on modes 1/2/3 while keeping the per-window arithmetic
 * bit-identical to the single-window path. */
int lcat_whisper_encode_planes(const char *model_path, const float *pcm,
                               int samples, lcat_f32_tensor *planes,
                               int *out_frames,
                               char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!model_path || !pcm || samples <= 0 || !planes) {
        failf(error, error_size, "whisper_planes: bad arguments");
        return 0;
    }
    memset(planes, 0, sizeof(*planes));
    const int resampled = WH_TOKENS / 2;
    /* pad(audio, (0, 1)).split(480000): the extra zero sample makes the last
     * window always end in padding, exactly like the reference. */
    int64_t windows = ((int64_t)samples + 1 + WH_SAMPLES - 1) / WH_SAMPLES;
    if (windows < 1) windows = 1;
    int64_t total = windows * resampled;
    if (total > INT32_MAX) {
        failf(error, error_size, "whisper_planes: audio too long");
        return 0;
    }
    int64_t shape[3] = {5, total, WH_DIM};
    if (!alloc_tensor(planes, 3, shape)) {
        failf(error, error_size, "whisper_planes: OOM");
        return 0;
    }
    float *window = (float *)calloc((size_t)WH_SAMPLES, sizeof(float));
    if (!window) {
        failf(error, error_size, "whisper_planes: OOM");
        lcat_f32_free(planes);
        return 0;
    }
    int ok = 0;
    for (int64_t w = 0; w < windows; ++w) {
        int64_t start = w * WH_SAMPLES;
        int64_t n = (int64_t)samples - start;
        if (n > WH_SAMPLES) n = WH_SAMPLES;
        if (n < 0) n = 0;
        if (n > 0) memcpy(window, pcm + start, (size_t)n * sizeof(float));
        if (n < WH_SAMPLES)
            memset(window + n, 0, (size_t)(WH_SAMPLES - n) * sizeof(float));
        lcat_f32_tensor audio_in = {0}, out = {0}, all_layers = {0};
        audio_in.ndim = 2;
        audio_in.shape[0] = 1;
        audio_in.shape[1] = WH_SAMPLES;
        audio_in.data = window;
        lcat_whisper_options options;
        memset(&options, 0, sizeof(options));
        if (!lcat_whisper_encode(model_path, &audio_in, 16000, &options, &out,
                                 &all_layers, error, error_size)) {
            lcat_f32_free(&out);
            lcat_f32_free(&all_layers);
            goto cleanup;
        }
        int layers = (int)all_layers.shape[0];
        int rc = planes_from_layers(&all_layers, layers, planes->data,
                                    (int)(w * resampled), (int)total,
                                    error, error_size);
        lcat_f32_free(&out);
        lcat_f32_free(&all_layers);
        if (!rc) goto cleanup;
    }
    if (out_frames) *out_frames = (int)total;
    ok = 1;
cleanup:
    free(window);
    if (!ok) lcat_f32_free(planes);
    return ok;
}

/* Slice [5,total,1280] planes into the [frames,5,5,1280] window tensor the
 * MultiTalk projection consumes (get_audio_embeds: +/-2 frames, clamped). */
int lcat_whisper_planes_window(const lcat_f32_tensor *planes,
                               int frame_start, int frame_end,
                               lcat_f32_tensor *out,
                               char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!planes || !planes->data || !out || planes->ndim != 3 ||
        planes->shape[0] != 5 || planes->shape[2] != WH_DIM ||
        frame_start < 0 || frame_end <= frame_start) {
        failf(error, error_size, "audio_window: bad arguments");
        return 0;
    }
    int total = (int)planes->shape[1];
    /* M9: nodes_wan.py extends the audio track by repeating its last frame
     * until `video_frame_offset + length` fits, so a window that runs past the
     * end is valid and reads the final frame.  Every tap below already clamps
     * to [0, total-1], which is exactly that padding. */
    int frames = frame_end - frame_start;
    int64_t shape[4] = {frames, 5, 5, WH_DIM};
    if (!alloc_tensor(out, 4, shape)) {
        failf(error, error_size, "audio_window: OOM");
        return 0;
    }
    const size_t plane_stride = (size_t)total * WH_DIM;
    for (int fr = 0; fr < frames; ++fr) {
        int center = frame_start + fr;
        for (int w = 0; w < 5; ++w) {
            int src = center + w - 2;
            if (src < 0) src = 0;
            if (src >= total) src = total - 1;
            for (int l = 0; l < 5; ++l)
                memcpy(out->data + (((size_t)fr * 5 + (size_t)w) * 5 + (size_t)l) * WH_DIM,
                       planes->data + (size_t)l * plane_stride +
                           (size_t)src * WH_DIM,
                       (size_t)WH_DIM * sizeof(float));
        }
    }
    return 1;
}

/* Single-window convenience wrapper kept for the I2 tests and callers that
 * already hold one 30 s encoder pass. */
int lcat_whisper_audio_features(const lcat_f32_tensor *all_layers,
                                int frame_start, int frame_end,
                                lcat_f32_tensor *out,
                                char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!all_layers || !all_layers->data || !out ||
        frame_start < 0 || frame_end <= frame_start) {
        failf(error, error_size, "audio_features: bad arguments");
        return 0;
    }

    int layers, tokens, dim;
    if (all_layers->ndim == 3) {
        layers = (int)all_layers->shape[0];
        tokens = (int)all_layers->shape[1];
        dim = (int)all_layers->shape[2];
    } else if (all_layers->ndim == 4 && all_layers->shape[0] == 1) {
        layers = (int)all_layers->shape[1];
        tokens = (int)all_layers->shape[2];
        dim = (int)all_layers->shape[3];
    } else {
        failf(error, error_size,
              "audio_features: expect [L,1500,1280] or [1,L,1500,1280]");
        return 0;
    }
    if (layers < 33 || tokens != WH_TOKENS || dim != WH_DIM) {
        failf(error, error_size,
              "audio_features: expect >=33 layers, got [%d,%d,%d]",
              layers, tokens, dim);
        return 0;
    }
    const int resampled = WH_TOKENS / 2;
    lcat_f32_tensor planes = {0};
    int64_t shape[3] = {5, resampled, WH_DIM};
    if (!alloc_tensor(&planes, 3, shape)) {
        failf(error, error_size, "audio_features: OOM");
        return 0;
    }
    int ok = planes_from_layers(all_layers, layers, planes.data, 0, resampled,
                                error, error_size) &&
             lcat_whisper_planes_window(&planes, frame_start, frame_end, out,
                                        error, error_size);
    lcat_f32_free(&planes);
    return ok;
}
#endif /* LCAT_WHISPER_TINY_ONLY */
