/* H3: full 48-layer LongCat DiT two-stream forward.
 *
 * The 48 blocks share ~53 GB of F32 weights when dequantised, far beyond a
 * 24 GB card. This implementation streams one block at a time: load/dequant
 * the block's weights, run the cond stream (clean frames at t=0) and the
 * noise stream (sampled frames at t=sigma) against them, then free them.
 * Only the token activations and the optional condition K/V cache persist.
 *
 * Graph reference: comfy/ldm/wan/model_longcat.py, LongCatVideoModel._forward.
 */
#include "lcat_dit.h"
#include "lcat_dit_audio.h"
#include "lcat_sol_attn.h"
#include "lcat_cuda.h"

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
#else
#  include <pthread.h>
#endif
#if defined(_M_X64) || defined(__SSE2__)
#  include <emmintrin.h>
#endif

#define LCAT_DIT_EPS 1e-6f
#define LCAT_DEFAULT_FFN_CHUNK 8192

/* M11j: the bypass-LoRA deltas of self-attn q/k/v and of the FFN's w1/w3 all
 * read one activation.  Grouping them lets lcat_lora_delta_dev_shared cast that
 * activation to bf16 once instead of once per module, which used to cost more
 * than the two GEMMs it fed (3 redundant [rows,4096] casts per block). */
static int lora_group2(const lcat_lora_ctx *lora, int layer,
                       lcat_lora_module_id a, lcat_lora_module_id b,
                       const float *x, int64_t rows, float *oa, float *ob,
                       char *error, size_t size) {
    const lcat_lora_module_id mods[2] = {a, b};
    float *outs[2] = {oa, ob};
    return lcat_lora_delta_dev_shared(lora, layer, mods, 2, x, rows, outs,
                                      error, size);
}

static int lora_group3(const lcat_lora_ctx *lora, int layer,
                       lcat_lora_module_id a, lcat_lora_module_id b,
                       lcat_lora_module_id c, const float *x, int64_t rows,
                       float *oa, float *ob, float *oc,
                       char *error, size_t size) {
    const lcat_lora_module_id mods[3] = {a, b, c};
    float *outs[3] = {oa, ob, oc};
    return lcat_lora_delta_dev_shared(lora, layer, mods, 3, x, rows, outs,
                                      error, size);
}

/* M8b: LCAT_DIT_PROF=1 splits a full forward into weight fetch/dequant and
 * block compute.  The 48-layer default measured 54 min without producing an
 * MP4, and the plan blamed per-step re-dequantisation; measuring is cheaper
 * than guessing which half to rewrite. */
static int g_dit_prof = 0;
static double g_dit_load_ms = 0.0;   /* cumulative time inside load_f32 */
static double g_dit_attn_ms = 0.0;   /* cumulative time inside self-attention */
static double g_dit_wdeq_ms = 0.0;   /* M8j: cumulative device-side dequant+H2D */

/* M8q diagnostic: LCAT_DIT_FINE=1 splits each block's device chains. */
static int g_dit_fine = 0;
/* M8y-3: print the true GPU cost of the dequant launches (diagnostic). */
static int g_dit_wdeq_probe = 0;
/* M9c diagnostic: LCAT_DIT_NOLORA=1 skips the bypass-LoRA deltas so their
 * cost can be read off the ffn/self buckets as a plain A/B difference.  The
 * output is numerically wrong on purpose; never use it for consistency runs. */
static int g_dit_nolora = 0;
static double g_dit_self_ms = 0.0;
static double g_dit_cross_ms = 0.0;
static double g_dit_ffn_ms = 0.0;
/* M8s diagnostic: break the remaining "rest" of a block into its pieces so the
 * next optimisation targets measured cost instead of the largest-looking code
 * region.  Buckets cover modulation, the cond stream, the host-side norm/adaLN
 * passes that still straddle PCIe, the K/V concat, the speaker map probe and
 * the audio cross-attention block. */
static double g_dit_mod_ms = 0.0;
static double g_dit_cond_ms = 0.0;
static double g_dit_norm_ms = 0.0;
static double g_dit_kv_ms = 0.0;
static double g_dit_audio_ms = 0.0;
/* M11b: the projection half of the self-attention chain (norm, cast, QKV, O).
 * g_dit_attn_ms was only ever incremented by the host path, so the device
 * chain's attention cost had never been measured at all. */
static double g_dit_proj_ms = 0.0;
static double g_dit_qkv_ms = 0.0;    /* norm + cast + the three QKV GEMMs */
static double g_dit_rms_ms = 0.0;    /* q/k rmsnorm + RoPE */

static int dit_dev_enabled(void);    /* defined below the weight-pool helpers */
static int dit_i8_enabled(void);     /* M11h: W8A8 path, defined with the chains */
static int dit_bf16_act_enabled(void); /* C-1: native BF16 backbone activations */
static int dit_prefetch_enabled(void);
static void cond_pin_pool_free(void);
static int dev_act_prep(const float *x, int64_t rows, int64_t k, void *scratch,
                        float *xs);
static int dev_linear_prepped(void *scratch, int64_t rows, int64_t k,
                              void *w_bf16, const void *w_i8,
                              const float *w_scale, int64_t n,
                              const float *bias, float *xs, void *acc,
                              float *out);

static double dit_now_ms(void) {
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

static void failf(char *error, size_t size, const char *fmt, ...) {
    if (!error || !size) return;
    va_list args; va_start(args, fmt);
    vsnprintf(error, size, fmt, args);
    va_end(args);
}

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
    double t0 = g_dit_prof ? dit_now_ms() : 0.0;
    int read_ok = lcat_st_read_f32(h, name, &raw, local, sizeof(local));
    int ok;
    if (!read_ok) {
        failf(error, size, "%s: %s", name, local);
        if (g_dit_prof) g_dit_load_ms += dit_now_ms() - t0;
        return 0;
    }
    if (!transpose) {
        *out = raw;
        if (g_dit_prof) g_dit_load_ms += dit_now_ms() - t0;
        return 1;
    }
    ok = lcat_f32_transpose(&raw, out);
    lcat_f32_free(&raw);
    if (!ok) failf(error, size, "%s: transpose failed", name);
    if (g_dit_prof) g_dit_load_ms += dit_now_ms() - t0;
    return ok;
}

/* PyTorch Linear: y = x @ W^T + b. `w` is already stored transposed. */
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
    if (!lcat_st_find(h, bname)) return 1;  /* FFN / patch head may be bias-free */
    return load_f32(h, bname, b, error, size, 0);
}

/* M8j: load one ConvRot I8 weight straight from safetensors into a device-resident
 * bf16 matrix in the layout `lcat_cuda_dev_linear_wbf16` consumes.
 *
 * The old path was load_f32(name, transpose=1) [mmap read + 16-thread host
 * butterfly dequant + host transpose] followed by lcat_cuda_dev_weight_bf16()
 * [F32 H2D + device F32->bf16 conversion].  At realistic geometry that cost
 * ~620 ms and a 1.07 GB F32 H2D per layer.  M8i proved the device butterfly
 * yields bit-identical bf16, so read the raw I8/scales bytes and let the GPU do
 * both dequant and transpose in one kernel.  Only the ~0.27 GB I8 payload
 * crosses PCIe; the caller owns `*out` and frees it with lcat_cuda_free_device.
 *
 * `transpose` is always 1 here: PyTorch Linear weights are stored
 * [out,in], but the GEMM wants [in,out], exactly like load_f32(...,1). */
static int load_dev_weight_bf16(const lcat_st_header *h, const char *name,
                                void **out, char *error, size_t size) {
    char local[512];
    double t0 = g_dit_prof ? dit_now_ms() : 0.0;
    *out = NULL;
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t || t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2) {
        failf(error, size, "%s: device dequant needs a 2-D I8 weight", name);
        return 0;
    }
    uint64_t rows = t->shape[0], cols = t->shape[1];
    if (!rows || !cols || (cols % 256)) {
        failf(error, size, "%s: invalid ConvRot shape %llux%llu", name,
              (unsigned long long)rows, (unsigned long long)cols);
        return 0;
    }
    char sname[512];
    size_t nl = strlen(name);
    if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
    snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);

    const void *qp = NULL, *scp = NULL;
    uint8_t *q_alloc = NULL, *sc_alloc = NULL;
    size_t qn = 0, sn = 0;
    int ok = lcat_st_tensor_ptr(h, name, &qp, &qn) &&
             lcat_st_tensor_ptr(h, sname, &scp, &sn);
    if (!ok) {
        ok = lcat_st_read_bytes(h, name, &q_alloc, &qn, local, sizeof(local)) &&
             lcat_st_read_bytes(h, sname, &sc_alloc, &sn, local, sizeof(local));
        qp = q_alloc; scp = sc_alloc;
    }
    if (!ok) {
        failf(error, size, "%s: %s", name, local);
        goto done;
    }
    ok = lcat_cuda_convrot_dequantize_bf16((const int8_t *)qp,
             (const float *)scp, rows, cols, 1, out);
    if (!ok) {
        failf(error, size, "%s: device dequant: %s", name, lcat_cuda_last_error());
        goto done;
    }
done:
    free(q_alloc); free(sc_alloc);
    if (g_dit_prof) g_dit_wdeq_ms += dit_now_ms() - t0;
    return ok;
}

enum {
    LCAT_DIT_DEVW_BASE  = 11,
    LCAT_DIT_DEVW_AUDIO = 4,
    LCAT_DIT_DEVW_COUNT = LCAT_DIT_DEVW_BASE + LCAT_DIT_DEVW_AUDIO
};

/* M8j: the 11 big ConvRot matrices consumed by the three device-resident
 * chains (self q/k/v/o, cross q/k/v/o, ffn w1/w2/w3).  The M8j path built them
 * once per layer and freed them before the next block; M8k keeps the same
 * shape but reuses one pool of device buffers for the whole forward.
 *
 * M10: four more slots hold the audio block's ConvRot matrices.  They are only
 * filled when the forward actually has audio conditioning, so the video-only
 * path keeps paying for 11.
 *
 * M11h: with the int8 GEMM path active the bf16 slots above are left NULL and
 * these two arrays carry the raw ConvRot payload plus its per-output-channel
 * scales, in the same lcat_devw_names order.  The chains pick whichever pair
 * is filled, so one binary can A/B the two paths. */
typedef struct {
    void *sq, *sk, *sv, *so;
    void *cq, *ck, *cv, *co;
    void *w1, *w2, *w3;
    void *aq, *akv, *ap, *am;
    void *i8[LCAT_DIT_DEVW_COUNT];
    float *sc[LCAT_DIT_DEVW_COUNT];
} lcat_dev_weights;
static const char *const lcat_devw_names[LCAT_DIT_DEVW_COUNT] = {
    "self_attn.q.weight", "self_attn.k.weight",
    "self_attn.v.weight", "self_attn.o.weight",
    "cross_attn.q.weight", "cross_attn.k.weight",
    "cross_attn.v.weight", "cross_attn.o.weight",
    "ffn.w1.weight", "ffn.w2.weight", "ffn.w3.weight",
    "audio_cross_attn.q_linear.weight", "audio_cross_attn.kv_linear.weight",
    "audio_cross_attn.proj.weight", "audio_modulation.1.weight"
};

/* M1/A3: analytic per-block device working set.
 *
 * The three device chains (self-attention, FFN, cross-attention) run one
 * after another and release their scratch in between, so the pool's live peak
 * is the largest chain rather than their sum.  The sizes mirror the
 * allocations in self_attn_dev / ffn_dev_run_normed / cross_attn_dev.  Used for
 * two decisions that must agree: how much idle scratch the pool may keep, and
 * how much VRAM the I8 residency budget must leave free.  Guessing either one wrong is what makes a 24 GB
 * card page and every kernel 10x slower. */
static size_t dit_act_peak_estimate(int64_t rows, int64_t cond_kv,
                                    int64_t ffn, int chunk) {
    if (rows <= 0) return 0;
    const size_t D = LCAT_DIT_DIM;
    const int bf16 = dit_bf16_act_enabled();
    const int i8 = dit_i8_enabled();
    const size_t eb = bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t sc_b = bf16 ? (i8 ? 1u : 0u) : 2u;
    const int64_t blk = (chunk > 0 && chunk < rows) ? chunk : rows;
    size_t self_ = (size_t)rows * D * eb * 3            /* x, nm/att, q/o */
                 + (size_t)(rows + cond_kv) * D * eb * 2 /* kall,vall */
                 + (size_t)rows * D * sc_b;              /* scratch */
    size_t ffnc = (size_t)rows * D * eb * 2             /* x + nm */
                + (size_t)blk * (size_t)ffn * eb * 3     /* h1,h3,g */
                + (size_t)blk * D * eb                   /* f */
                + (size_t)blk * (size_t)ffn * sc_b;      /* scratch */
    size_t cross = (size_t)rows * D * eb * 3            /* x, fn/att, cq/qn/o */
                 + (size_t)rows * D * sc_b;              /* scratch */
    size_t condc = (size_t)cond_kv * D * eb * 6         /* workspace */
                 + (size_t)cond_kv * LCAT_DIT_HEAD_DIM * sizeof(float) * 2 /* d_pe_cond */
                 + (size_t)cond_kv * D * sc_b;           /* scratch */
    size_t peak = self_ > ffnc ? self_ : ffnc;
    if (cross > peak) peak = cross;
    if (condc > peak) peak = condc;
    return peak;
}

/* Set per forward so dev_resident_init can size the I8 residency budget
 * against the activation working set instead of a fixed 8 GB guess. */
static size_t g_dit_res_margin = 0;

static void dev_weights_slots(lcat_dev_weights *dw, void **slots[LCAT_DIT_DEVW_COUNT]) {
    slots[0] = &dw->sq; slots[1] = &dw->sk; slots[2] = &dw->sv; slots[3] = &dw->so;
    slots[4] = &dw->cq; slots[5] = &dw->ck; slots[6] = &dw->cv; slots[7] = &dw->co;
    slots[8] = &dw->w1; slots[9] = &dw->w2; slots[10] = &dw->w3;
    slots[11] = &dw->aq; slots[12] = &dw->akv;
    slots[13] = &dw->ap; slots[14] = &dw->am;
}

/* Two ownership flavours: `load_dev_weight_bf16` hands back raw cudaMalloc
 * buffers, while the M8k staging pool allocates its bf16 slots through
 * lcat_cuda_dev_alloc_bytes() and must release them through the matching
 * lcat_cuda_dev_free().  Mixing the two leaves a stale in-use entry in the
 * device-memory pool pointing at memory CUDA has already reclaimed, so the
 * pool later hands that address out twice. */
static void dev_weights_free_ex(lcat_dev_weights *dw, int pooled) {
    void **slots[LCAT_DIT_DEVW_COUNT];
    dev_weights_slots(dw, slots);
    for (int i = 0; i < LCAT_DIT_DEVW_COUNT; ++i) {
        if (!*slots[i]) continue;
        if (pooled) lcat_cuda_dev_free((float *)*slots[i]);
        else lcat_cuda_free_device((float *)*slots[i]);
        *slots[i] = NULL;
    }
}

static void dev_weights_free(lcat_dev_weights *dw) {
    dev_weights_free_ex(dw, 0);
}

/* M8k: rewrite one weight into a caller-owned bf16 buffer.  The raw I8 and
 * scales are staged in device buffers supplied by the pool, so the only work
 * left per matrix is two H2D copies and the butterfly kernel. */
static int load_dev_weight_bf16_into(const lcat_st_header *h, const char *name,
                                     void *d_q, float *d_sc,
                                     size_t q_cap, size_t sc_cap,
                                     void *out, char *error, size_t size) {
    char local[512];
    double t0 = g_dit_prof ? dit_now_ms() : 0.0;
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t || t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2) {
        failf(error, size, "%s: device dequant needs a 2-D I8 weight", name);
        return 0;
    }
    uint64_t rows = t->shape[0], cols = t->shape[1];
    if (!rows || !cols || (cols % 256)) {
        failf(error, size, "%s: invalid ConvRot shape %llux%llu", name,
              (unsigned long long)rows, (unsigned long long)cols);
        return 0;
    }
    char sname[512];
    size_t nl = strlen(name);
    if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
    snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);

    const void *qp = NULL, *scp = NULL;
    uint8_t *q_alloc = NULL, *sc_alloc = NULL;
    size_t qn = 0, sn = 0;
    int ok = lcat_st_tensor_ptr(h, name, &qp, &qn) &&
             lcat_st_tensor_ptr(h, sname, &scp, &sn);
    if (!ok) {
        ok = lcat_st_read_bytes(h, name, &q_alloc, &qn, local, sizeof(local)) &&
             lcat_st_read_bytes(h, sname, &sc_alloc, &sn, local, sizeof(local));
        qp = q_alloc; scp = sc_alloc;
    }
    if (!ok) {
        failf(error, size, "%s: %s", name, local);
        goto done;
    }
    if (qn > q_cap || sn > sc_cap) {
        failf(error, size, "%s: staging too small (I8 %u/%u, scales %u/%u)",
              name, (unsigned)qn, (unsigned)q_cap, (unsigned)sn, (unsigned)sc_cap);
        ok = 0;
        goto done;
    }
    {
        double tu0 = g_dit_wdeq_probe ? dit_now_ms() : 0.0;
        ok = lcat_cuda_dev_upload_bytes(d_q, qp, qn) &&
             lcat_cuda_dev_upload_bytes(d_sc, scp, sn);
        if (ok && g_dit_wdeq_probe) {
            double tu1 = dit_now_ms();
            ok = lcat_cuda_convrot_dequantize_bf16_into((const int8_t *)d_q, d_sc,
                                                        rows, cols, 1, out);
            if (ok) {
                lcat_cuda_dev_sync();
                double tu2 = dit_now_ms();
                fprintf(stderr, "dit-deq-nr %-28s %6.1f MB  up %6.2f ms  "
                        "kernel %6.2f ms\n", name,
                        (double)qn / (1024.0 * 1024.0), tu1 - tu0, tu2 - tu1);
                fflush(stderr);
            }
        } else if (ok) {
            ok = lcat_cuda_convrot_dequantize_bf16_into((const int8_t *)d_q, d_sc,
                                                        rows, cols, 1, out);
        }
    }
    if (!ok) {
        failf(error, size, "%s: staged device dequant: %s",
              name, lcat_cuda_last_error());
    }
done:
    free(q_alloc); free(sc_alloc);
    if (g_dit_prof) g_dit_wdeq_ms += dit_now_ms() - t0;
    return ok;
}

/* M11h: the streaming counterpart of the resident int8 borrow.  Only the H2D
 * remains -- no butterfly, and half the bytes of the bf16 path (the payload
 * stays int8 because that is what the mma kernel consumes). */
static int load_dev_weight_i8_into(const lcat_st_header *h, const char *name,
                                   void *d_q, float *d_sc,
                                   char *error, size_t size) {
    char local[512];
    double t0 = g_dit_prof ? dit_now_ms() : 0.0;
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t || t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2) {
        failf(error, size, "%s: int8 weight expected", name);
        return 0;
    }
    char sname[512];
    size_t nl = strlen(name);
    if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
    snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);

    const void *qp = NULL, *scp = NULL;
    uint8_t *q_alloc = NULL, *sc_alloc = NULL;
    size_t qn = 0, sn = 0;
    int ok = lcat_st_tensor_ptr(h, name, &qp, &qn) &&
             lcat_st_tensor_ptr(h, sname, &scp, &sn);
    if (!ok) {
        ok = lcat_st_read_bytes(h, name, &q_alloc, &qn, local, sizeof(local)) &&
             lcat_st_read_bytes(h, sname, &sc_alloc, &sn, local, sizeof(local));
        qp = q_alloc; scp = sc_alloc;
    }
    if (ok)
        ok = lcat_cuda_dev_upload_bytes(d_q, qp, qn) &&
             lcat_cuda_dev_upload_bytes(d_sc, scp, sn);
    if (!ok)
        failf(error, size, "%s: int8 staging: %s", name, lcat_cuda_last_error());
    free(q_alloc); free(sc_alloc);
    if (g_dit_prof) g_dit_wdeq_ms += dit_now_ms() - t0;
    return ok;
}

/* Per-row activation scales for the W8A8 path: one float per token, so at the
 * production shape this is 200 KB.  Shared by every chain and grown on demand;
 * freed with the weight pool. */
static float *g_dev_xs = NULL;
static int64_t g_dev_xs_cap = 0;

static float *dev_xs(int64_t rows) {
    if (rows > g_dev_xs_cap) {
        if (g_dev_xs) lcat_cuda_dev_free(g_dev_xs);
        g_dev_xs = lcat_cuda_dev_alloc((size_t)rows);
        g_dev_xs_cap = g_dev_xs ? rows : 0;
        if (!g_dev_xs) return NULL;
    }
    return g_dev_xs;
}

/* x (f32) times one ConvRot matrix, whichever path is live.  `acc` is the
 * caller's output buffer: lcat_cuda_dev_scale_i32 is elementwise, so the int32
 * accumulator can alias the f32 result and no extra m*n buffer is needed. */
static int dev_linear(const float *x, int64_t rows, int64_t k,
                      void *w_bf16, const void *w_i8, const float *w_scale,
                      int64_t n, const float *bias, float *out, void *scratch) {
    if (w_i8 && w_scale && dit_i8_enabled()) {
        float *xs = dev_xs(rows);
        if (!xs) return 0;
        return dev_act_prep(x, rows, k, scratch, xs) &&
               dev_linear_prepped(scratch, rows, k, NULL, w_i8, w_scale, n,
                                  bias, xs, out, out);
    }
    return lcat_cuda_dev_linear_wbf16(x, rows, k, w_bf16, n, bias, out, scratch);
}

/* M8j: build all 11 big matrices into freshly allocated device buffers.  M10
 * adds the audio block's four when the forward has audio conditioning. */
static int dev_weights_load(const lcat_st_header *h, int layer, int want_audio,
                            lcat_dev_weights *dw, char *error, size_t size) {
    char prefix[64], name[256];
    snprintf(prefix, sizeof(prefix), "blocks.%d.", layer);
    memset(dw, 0, sizeof(*dw));
    void **slots[LCAT_DIT_DEVW_COUNT];
    dev_weights_slots(dw, slots);
    const int count = want_audio ? LCAT_DIT_DEVW_COUNT : LCAT_DIT_DEVW_BASE;
    for (int i = 0; i < count; ++i) {
        snprintf(name, sizeof(name), "%s%s", prefix, lcat_devw_names[i]);
        if (!load_dev_weight_bf16(h, name, slots[i], error, size)) {
            dev_weights_free(dw);
            return 0;
        }
    }
    return 1;
}

/* M8k: one staging pool per DiT forward.  Sizes are the maximum across all
 * blocks, so every layer writes into the same 11 bf16 matrices and the same
 * I8/scales staging buffers; no cudaMalloc/cudaFree happens inside the loop. */
/* M8p: optional all-layer I8/scales residency.  The 11 big ConvRot matrices
 * are 12.94 GB in I8 for 48 layers, leaving ~11 GB of a 24 GB card for the
 * bf16 pool and activations.  Keeping the raw payloads across sampling steps
 * removes the per-layer safetensors read + H2D; only the butterfly dequant
 * into the shared bf16 pool remains. */
typedef struct {
    void *q[LCAT_DIT_DEVW_COUNT];
    float *sc[LCAT_DIT_DEVW_COUNT];
    uint64_t rows[LCAT_DIT_DEVW_COUNT], cols[LCAT_DIT_DEVW_COUNT];
    int loaded;
} lcat_dev_res_layer;

typedef struct {
    lcat_dev_res_layer *layers;
    int count;
    int ready;
} lcat_dev_resident;

typedef struct {
    int enabled;
    void *qi2[LCAT_DIT_DEVW_COUNT];
    float *qsc2[LCAT_DIT_DEVW_COUNT];
    uint8_t *h_stage;
    size_t h_stage_cap;
    int last_dma_slot;
    int cur_layer;
    int cur_slot;
    const lcat_st_header *req_h;
    int req_layer;
    int req_count;
    int req_slot;
    int req_to_res;
    int req_ok;
    int inflight;
#ifdef _WIN32
    HANDLE thread;
    HANDLE ev_start;
    HANDLE ev_done;
    int stop;
#else
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    int thread_started;
    int has_req;
    int done;
    int stop;
#endif
} lcat_dev_prefetch;

#define DIT_SMALL_PAR_FLOATS (10 * LCAT_DIT_DIM + 4 * LCAT_DIT_HEAD_DIM)

typedef struct {
    const float *qb, *kb, *vb, *ob;
    const float *n3g, *n3b;
    const float *cqb, *ckb, *cvb, *cob;
    const float *qnw, *knw, *cqnw, *cknw;
} lcat_dit_small_dev;

typedef struct {
    void *d_q;
    float *d_sc;
    size_t q_cap, sc_cap;
    lcat_dev_weights weights;
    /* M11h: per-matrix int8 residency for the W8A8 path.  Filled instead of
     * the bf16 slots above, so it costs half the VRAM and skips the butterfly
     * dequant entirely. */
    void *qi[LCAT_DIT_DEVW_COUNT];
    float *qsc[LCAT_DIT_DEVW_COUNT];
    lcat_dev_resident resident;
    lcat_dev_prefetch prefetch;
    /* M8t: host-side bf16 cache of blocks.N.modulation.1.weight, already in the
     * GEMM's [512, 6*dim] layout.  The matrix is 50 MB of F32 per block and the
     * same for every sampling step, so the per-step host transpose was ~17 ms x
     * 48 layers x 16 forwards of pure repetition.  Host RAM only: it must not
     * compete with the I8 residency for VRAM. */
    uint16_t **mod_bf16;
    int mod_n;
    /* Per-layer small F32 param cache (48 x 162 KB = 7.6 MB VRAM) + host
     * modulation biases (4.5 MB RAM) + pinned mod output ring (9 MB RAM) +
     * reusable 96 KB GPU modulation buffers (eliminates 11,520 safetensors
     * reads and 12,288 small pageable cudaMemcpy calls per 2-segment job). */
    float **small_gpu;
    float **mod_bias;
    int small_n;
    float *h_mod_pin;
    float *d_mod_noise;
    float *d_mod_cond;
    int ready;
} lcat_dev_wpool;

/* M8p: upload raw I8/scales for every block once.  A failure is non-fatal:
 * the caller keeps the per-forward staging path and still produces the same
 * output. */
static void dev_resident_free(lcat_dev_resident *r) {
    if (!r || !r->layers) return;
    for (int i = 0; i < r->count; ++i) {
        for (int k = 0; k < LCAT_DIT_DEVW_COUNT; ++k) {
            /* M10: the audio slots stay empty when the forward has no audio. */
            if (r->layers[i].q[k]) lcat_cuda_dev_free((float *)r->layers[i].q[k]);
            lcat_cuda_dev_free(r->layers[i].sc[k]);
        }
    }
    free(r->layers);
    memset(r, 0, sizeof(*r));
}

static int dev_resident_init(const lcat_st_header *h, int num_layers,
                             int want_audio, lcat_dev_resident *r,
                             char *error, size_t size) {
    memset(r, 0, sizeof(*r));
    const char *re = getenv("LCAT_DIT_WRESIDENT");
    if (re && (!strcmp(re, "0") || !strcmp(re, "off") || !strcmp(re, "false")))
        return 1;
    /* M8s: residency is now budget-driven and on by default.
     *
     * The 11 ConvRot payloads are 12.94 GB of I8 across 48 layers, and a 24 GB
     * card cannot hold those plus a 36k-token activation working set (the
     * attention chain alone wants ~7 GB).  The old switch was all-or-nothing,
     * so it either worked or silently did nothing.  Instead, measure the real
     * free VRAM, reserve LCAT_DIT_WRES_MARGIN_MB for activations (default
     * 8000), and keep as many whole layers as fit.  Unresided layers fall back
     * to the streaming path, so any count is correct.
     *
     * LCAT_DIT_WRESIDENT=<n> pins the count, which is what the perf A/B uses.
     * M10 adds the four audio matrices (2.2 GB of I8 across 48 layers) to the
     * budget when the forward carries audio conditioning. */
    const int count = want_audio ? LCAT_DIT_DEVW_COUNT : LCAT_DIT_DEVW_BASE;
    size_t *per_layer = (size_t *)calloc((size_t)num_layers, sizeof(size_t));
    if (!per_layer) { failf(error, size, "dit weight residency: host OOM"); return 0; }
    char local[512];
    for (int layer = 0; layer < num_layers; ++layer) {
        char prefix[64], name[256], sname[512];
        snprintf(prefix, sizeof(prefix), "blocks.%d.", layer);
        for (int k = 0; k < count; ++k) {
            snprintf(name, sizeof(name), "%s%s", prefix, lcat_devw_names[k]);
            const lcat_st_tensor *t = lcat_st_find(h, name);
            if (!t || t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2 ||
                !t->shape[0] || !t->shape[1] || (t->shape[1] % 256)) {
                failf(error, size, "dit weight residency: %s is not ConvRot I8", name);
                goto fail;
            }
            size_t nl = strlen(name);
            if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
            snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);
            const lcat_st_tensor *st = lcat_st_find(h, sname);
            if (!st || st->dtype != LCAT_T_DTYPE_F32 ||
                lcat_st_elements(st) != t->shape[0]) {
                failf(error, size, "dit weight residency: %s has no scales", name);
                goto fail;
            }
            per_layer[layer] += lcat_st_elements(t) +
                                lcat_st_elements(st) * sizeof(float);
        }
    }
    {
        int want;
        long env_n = -1;
        if (re && *re) {
            char *end = NULL;
            long v = strtol(re, &end, 10);
            if (end && *end == '\0' && v >= 0) env_n = v;
        }
        if (env_n >= 0) {
            want = env_n > num_layers ? num_layers : (int)env_n;
        } else {
            uint64_t margin = 8000ULL * 1024ULL * 1024ULL;
            const char *me = getenv("LCAT_DIT_WRES_MARGIN_MB");
            if (g_dit_res_margin) margin = (uint64_t)g_dit_res_margin;
            if (me && *me) {
                long v = strtol(me, NULL, 10);
                if (v >= 0) margin = (uint64_t)v * 1024ULL * 1024ULL;
            }
            uint64_t fb = 0, tb = 0;
            if (!lcat_cuda_mem_info(&fb, &tb)) { free(per_layer); return 1; }
            /* Reserve an extra 3.0 GB safety buffer against WDDM / WSL2 paging
             * when computing from free VRAM (`fb`); on an idle 24 GB card
             * `by_ceiling` (tb*0.70 - margin) still governs (~43/48 layers),
             * while on a shared GPU (e.g. 6 GB occupied by another process)
             * this prevents crossing the ~21.5 GB WDDM paging cliff. */
            uint64_t fb_reserve = margin + 3000ULL * 1024ULL * 1024ULL;
            uint64_t budget = fb > fb_reserve ? fb - fb_reserve : 0;
            /* M1/A3 measured a cliff at ~15 GB live on a 24 GB card: 16 or 24
             * resident layers ran at 295-307 ms/layer, 32 collapsed to
             * 6.6 s/layer and 48 to 8.6 s/layer, so the live set was capped at
             * 60% of the card and the rest left to the streaming path.
             *
             * M10d re-measured that on the current code and the cliff is gone:
             * with 48/48 resident the whole live set is ~21 GB (12.96 GB I8 +
             * pool + the activation peak) and a 48-layer forward runs at
             * 15.35-15.81 s versus 16.37-16.80 s at 24/48.  The earlier
             * collapse was the pre-M9o activation working set, which the device
             * handoff and the fused head have since removed.
             *
             * M11e: that A/B was taken at 35880+1560 tokens, a shape whose
             * whole live set fits in either configuration -- so it measured
             * the win without ever exercising the cliff.  On the production
             * 480x832 x 125-frame job (49920 tokens) the same raise is a
             * disaster, measured end to end on an idle card:
             *
             *   LCAT_DIT_WRES_PCT   layers   peak VRAM   total
             *   50                  17       23718 MB    362.0 s
             *   60                  20       23718 MB    364.1 s
             *   75                  31       24112 MB    401.1 s
             *   90                  45       24058 MB    >1500 s (paged)
             *
             * The non-weight working set is ~17.4 GB on this shape, so the
             * I8 residency budget is what is left over: 50-60% is the whole
             * usable range and 75% already costs 37 s.  At 90% the job pins
             * VRAM at 98% and the driver starts paging to system memory --
             * 100% SM utilisation at 100 W, which is the signature.
             *
             * So the ceiling goes back to 60%, which is where M1/A3 put it
             * after the same observation.  The M10d reasoning was sound for
             * the shape it was measured on and wrong for the shipped one. */
            /* A-5: after P0-2 (RoPE 32x + self_attn_dev aliasing) and A-5
             * (cross_attn_dev aliasing), the non-weight activation peak dropped
             * from ~11 GB to ~4.75 GB at 49920 tokens.  Reserve `margin`
             * (act_peak + 2-3 GB) from `min(free_vram, tb * frac)` with a
             * default ceiling frac=0.85 (~20.4 GB on a 24 GB card, leaving
             * ~3.6 GB below WDDM paging).  Override with LCAT_DIT_WRES_PCT. */
            uint64_t ceiling = 0;
            {
                /* With BF16 activations + I8 weights + C-6 async streaming prefetch,
                 * cap residency at 70% (~38-40/48 layers on 24 GB) so total live VRAM
                 * stays comfortably below Windows WDDM's ~21.5 GB paging cliff while
                 * the remaining 8-10 layers overlap H2D with compute at 0 ms! */
                double frac = (dit_bf16_act_enabled() && dit_i8_enabled())
                                ? (dit_prefetch_enabled() ? 0.70 : 0.78)
                            : (dit_bf16_act_enabled() ? 0.85 : 0.82);
                const char *fe = getenv("LCAT_DIT_WRES_PCT");
                if (fe && *fe) {
                    long v = strtol(fe, NULL, 10);
                    if (v > 0 && v <= 95) frac = (double)v / 100.0;
                }
                ceiling = tb ? (uint64_t)((double)tb * frac) : 0;
            }
            if (ceiling > margin) {
                uint64_t by_ceiling = ceiling - margin;
                if (by_ceiling < budget) budget = by_ceiling;
            } else {
                budget = 0;
            }
            uint64_t acc = 0;
            want = 0;
            for (int layer = 0; layer < num_layers; ++layer) {
                if (acc + per_layer[layer] > budget) break;
                acc += per_layer[layer];
                want = layer + 1;
            }
        }
        if (want <= 0) { free(per_layer); return 1; }
        r->layers = (lcat_dev_res_layer *)calloc((size_t)want, sizeof(*r->layers));
        if (!r->layers) {
            failf(error, size, "dit weight residency: host OOM");
            free(per_layer);
            return 0;
        }
        r->count = want;
    }
    free(per_layer);
    per_layer = NULL;
    /* Lazy async-fill resident on Step 0: when W8A8 + C-6 prefetch + mmap are
     * active, only allocate resident device buffers here (~30 ms instead of
     * 6.4 s blocking upload!) and let dev_prefetch_worker fill resident[L+1]
     * via pinned g_copy_stream DMA in parallel with Step 0's 190-240 ms/layer
     * Dense compute! Set LCAT_DIT_LAZY_RES=0 to restore eager cold upload. */
    int lazy_res = 0;
    {
        const char *le = getenv("LCAT_DIT_LAZY_RES");
        int lazy_on = !(le && (!strcmp(le, "0") || !strcmp(le, "off")));
        if (lazy_on && dit_i8_enabled() && dit_prefetch_enabled()) {
            char probe[256];
            const void *pp = NULL;
            size_t pn = 0;
            snprintf(probe, sizeof(probe), "blocks.0.%s", lcat_devw_names[0]);
            if (lcat_st_tensor_ptr(h, probe, &pp, &pn)) lazy_res = 1;
        }
    }
    for (int layer = 0; layer < r->count; ++layer) {
        char prefix[64], name[256], sname[512];
        snprintf(prefix, sizeof(prefix), "blocks.%d.", layer);
        for (int k = 0; k < count; ++k) {
            lcat_dev_res_layer *dst = &r->layers[layer];
            snprintf(name, sizeof(name), "%s%s", prefix, lcat_devw_names[k]);
            const lcat_st_tensor *t = lcat_st_find(h, name);
            if (!t || t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2 ||
                !t->shape[0] || !t->shape[1] || (t->shape[1] % 256)) {
                failf(error, size, "dit weight residency: %s is not ConvRot I8", name);
                goto fail;
            }
            size_t nl = strlen(name);
            if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
            snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);
            const lcat_st_tensor *st = lcat_st_find(h, sname);
            if (!st || st->dtype != LCAT_T_DTYPE_F32 ||
                lcat_st_elements(st) != t->shape[0]) {
                failf(error, size, "dit weight residency: %s has no scales", name);
                goto fail;
            }
            size_t qn = (size_t)lcat_st_elements(t);
            size_t sn = (size_t)lcat_st_elements(st) * sizeof(float);
            dst->q[k] = lcat_cuda_dev_alloc_bytes(qn);
            dst->sc[k] = lcat_cuda_dev_alloc(sn / sizeof(float));
            int ok = (dst->q[k] != NULL && dst->sc[k] != NULL);
            if (ok && !lazy_res) {
                const void *qp = NULL, *scp = NULL;
                uint8_t *q_alloc = NULL, *sc_alloc = NULL;
                size_t qn2 = 0, sn2 = 0;
                int ptr_ok = lcat_st_tensor_ptr(h, name, &qp, &qn2) &&
                             lcat_st_tensor_ptr(h, sname, &scp, &sn2);
                if (!ptr_ok) {
                    if (!lcat_st_read_bytes(h, name, &q_alloc, &qn2, local, sizeof(local)) ||
                        !lcat_st_read_bytes(h, sname, &sc_alloc, &sn2, local, sizeof(local))) {
                        failf(error, size, "dit weight residency: %s: %s", name, local);
                        free(q_alloc); free(sc_alloc); goto fail;
                    }
                    qp = q_alloc; scp = sc_alloc;
                }
                ok = lcat_cuda_dev_upload_bytes(dst->q[k], qp, qn) &&
                     lcat_cuda_dev_upload_bytes(dst->sc[k], scp, sn);
                free(q_alloc); free(sc_alloc);
            }
            if (!ok) {
                failf(error, size, "dit weight residency: alloc/upload %s: %s",
                      name, lcat_cuda_last_error());
                /* Budgeting is an estimate; if the card still runs out, keep
                 * the whole layers already resident and stream the rest. */
                r->count = layer;
                goto partial;
            }
            dst->rows[k] = t->shape[0];
            dst->cols[k] = t->shape[1];
        }
        r->layers[layer].loaded = lazy_res ? 0 : 1;
    }
    r->ready = 1;
    return 1;
partial:
    if (r->count > 0) { r->ready = 1; return 1; }
fail:
    free(per_layer);
    dev_resident_free(r);
    return 0;
}

static int dit_prefetch_enabled(void) {
    const char *e = getenv("LCAT_DIT_PREFETCH");
    return !(e && (!strcmp(e, "0") || !strcmp(e, "off") || !strcmp(e, "false")));
}

static int dev_prefetch_exec_one(lcat_dev_wpool *p) {
    lcat_dev_prefetch *pf = &p->prefetch;
    const lcat_st_header *h = pf->req_h;
    const int layer = pf->req_layer;
    const int count = pf->req_count;
    const int slot = pf->req_slot;
    const int to_res = pf->req_to_res;
    void **dq_arr = to_res ? p->resident.layers[layer].q
                           : ((slot == 0) ? p->qi : pf->qi2);
    float **dsc_arr = to_res ? p->resident.layers[layer].sc
                             : ((slot == 0) ? p->qsc : pf->qsc2);
    int ok = 1;
    /* Wait for the previous DMA to finish reading h_stage before we
     * overwrite h_stage with the next layer's weights. */
    if (pf->last_dma_slot >= 0) {
        if (!lcat_cuda_copy_stream_wait_slot_done(pf->last_dma_slot))
            ok = 0;
    }
    size_t off = 0;
    size_t q_off[LCAT_DIT_DEVW_COUNT], q_len[LCAT_DIT_DEVW_COUNT];
    size_t s_off[LCAT_DIT_DEVW_COUNT], s_len[LCAT_DIT_DEVW_COUNT];
    char prefix[64], name[256], sname[512];
    snprintf(prefix, sizeof(prefix), "blocks.%d.", layer);
    for (int i = 0; i < count && ok; ++i) {
        q_len[i] = 0; s_len[i] = 0;
        if (!dq_arr[i] || !dsc_arr[i]) continue;
        snprintf(name, sizeof(name), "%s%s", prefix, lcat_devw_names[i]);
        size_t nl = strlen(name);
        if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
        snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);
        const void *qp = NULL, *scp = NULL;
        size_t qn = 0, sn = 0;
        if (!lcat_st_tensor_ptr(h, name, &qp, &qn) ||
            !lcat_st_tensor_ptr(h, sname, &scp, &sn) ||
            off + qn + sn + 64 > pf->h_stage_cap) {
            ok = 0;
            break;
        }
        q_off[i] = off; q_len[i] = qn;
        memcpy(pf->h_stage + off, qp, qn);
        off = (off + qn + 31) & ~(size_t)31;
        s_off[i] = off; s_len[i] = sn;
        memcpy(pf->h_stage + off, scp, sn);
        off = (off + sn + 31) & ~(size_t)31;
    }
    if (ok && !to_res && !lcat_cuda_copy_wait_compute(slot)) ok = 0;
    for (int i = 0; i < count && ok; ++i) {
        if (q_len[i] == 0) continue;
        if (!lcat_cuda_copy_stream_upload_bytes(dq_arr[i], pf->h_stage + q_off[i], q_len[i]) ||
            !lcat_cuda_copy_stream_upload_bytes(dsc_arr[i], pf->h_stage + s_off[i], s_len[i])) {
            ok = 0;
            break;
        }
    }
    if (ok && !lcat_cuda_copy_stream_record(slot)) ok = 0;
    if (ok) pf->last_dma_slot = slot;
    return ok;
}

#ifdef _WIN32
static DWORD WINAPI dev_prefetch_worker(LPVOID arg) {
    lcat_dev_wpool *p = (lcat_dev_wpool *)arg;
    lcat_dev_prefetch *pf = &p->prefetch;
    for (;;) {
        WaitForSingleObject(pf->ev_start, INFINITE);
        if (pf->stop) break;
        pf->req_ok = dev_prefetch_exec_one(p);
        SetEvent(pf->ev_done);
    }
    return 0;
}
#else
static void *dev_prefetch_worker(void *arg) {
    lcat_dev_wpool *p = (lcat_dev_wpool *)arg;
    lcat_dev_prefetch *pf = &p->prefetch;
    for (;;) {
        pthread_mutex_lock(&pf->mu);
        while (!pf->has_req && !pf->stop)
            pthread_cond_wait(&pf->cv_start, &pf->mu);
        if (pf->stop) {
            pthread_mutex_unlock(&pf->mu);
            break;
        }
        pf->has_req = 0;
        pthread_mutex_unlock(&pf->mu);
        int ok = dev_prefetch_exec_one(p);
        pthread_mutex_lock(&pf->mu);
        pf->req_ok = ok;
        pf->done = 1;
        pthread_cond_signal(&pf->cv_done);
        pthread_mutex_unlock(&pf->mu);
    }
    return NULL;
}
#endif

static void dev_prefetch_drain(lcat_dev_wpool *p) {
    if (!p || !p->prefetch.enabled) return;
    lcat_dev_prefetch *pf = &p->prefetch;
#ifdef _WIN32
    if (pf->inflight && pf->ev_done) {
        WaitForSingleObject(pf->ev_done, INFINITE);
        pf->inflight = 0;
    }
#else
    if (pf->inflight && pf->thread_started) {
        pthread_mutex_lock(&pf->mu);
        while (!pf->done) pthread_cond_wait(&pf->cv_done, &pf->mu);
        pthread_mutex_unlock(&pf->mu);
        pf->inflight = 0;
    }
#endif
    lcat_cuda_copy_stream_sync();
    pf->cur_layer = -1;
    pf->cur_slot = -1;
}

static void dev_prefetch_free(lcat_dev_wpool *p) {
    if (!p) return;
    lcat_dev_prefetch *pf = &p->prefetch;
#ifdef _WIN32
    if (pf->thread) {
        if (pf->inflight && pf->ev_done)
            WaitForSingleObject(pf->ev_done, INFINITE);
        pf->stop = 1;
        SetEvent(pf->ev_start);
        WaitForSingleObject(pf->thread, INFINITE);
        CloseHandle(pf->thread);
        pf->thread = NULL;
    }
    if (pf->ev_start) { CloseHandle(pf->ev_start); pf->ev_start = NULL; }
    if (pf->ev_done) { CloseHandle(pf->ev_done); pf->ev_done = NULL; }
#else
    if (pf->thread_started) {
        pthread_mutex_lock(&pf->mu);
        while (pf->inflight && !pf->done)
            pthread_cond_wait(&pf->cv_done, &pf->mu);
        pf->stop = 1;
        pthread_cond_signal(&pf->cv_start);
        pthread_mutex_unlock(&pf->mu);
        pthread_join(pf->thread, NULL);
        pthread_cond_destroy(&pf->cv_start);
        pthread_cond_destroy(&pf->cv_done);
        pthread_mutex_destroy(&pf->mu);
        pf->thread_started = 0;
    }
#endif
    lcat_cuda_copy_stream_sync();
    lcat_cuda_host_free_pinned(pf->h_stage);
    for (int i = 0; i < LCAT_DIT_DEVW_COUNT; ++i) {
        lcat_cuda_dev_free((float *)pf->qi2[i]);
        lcat_cuda_dev_free(pf->qsc2[i]);
    }
    memset(pf, 0, sizeof(*pf));
    pf->cur_layer = -1;
    pf->cur_slot = -1;
    pf->last_dma_slot = -1;
}

static void dev_prefetch_init(const lcat_st_header *h, int num_layers,
                              int count, const uint64_t *max_elems,
                              const uint64_t *max_rows, lcat_dev_wpool *p) {
    lcat_dev_prefetch *pf = &p->prefetch;
    memset(pf, 0, sizeof(*pf));
    pf->cur_layer = -1;
    pf->cur_slot = -1;
    pf->last_dma_slot = -1;
    if (!dit_i8_enabled() || !dit_prefetch_enabled()) return;
    int res_cnt = p->resident.ready ? p->resident.count : 0;
    int has_lazy = 0;
    for (int i = 0; i < res_cnt; ++i)
        if (!p->resident.layers[i].loaded) { has_lazy = 1; break; }
    if (res_cnt >= num_layers && !has_lazy) return;
    /* Require mmap-backed zero-copy safetensors header so worker reads are lock-free. */
    {
        char probe[256];
        const void *pp = NULL;
        size_t pn = 0;
        snprintf(probe, sizeof(probe), "blocks.0.%s", lcat_devw_names[0]);
        if (!lcat_st_tensor_ptr(h, probe, &pp, &pn)) return;
    }
    if (!lcat_cuda_copy_stream_init()) return;
    size_t stage_bytes = 0;
    for (int i = 0; i < count; ++i) {
        if (res_cnt < num_layers) {
            pf->qi2[i] = lcat_cuda_dev_alloc_bytes((size_t)max_elems[i]);
            pf->qsc2[i] = lcat_cuda_dev_alloc((int64_t)max_rows[i]);
            if (!pf->qi2[i] || !pf->qsc2[i]) {
                dev_prefetch_free(p);
                return;
            }
        }
        stage_bytes += ((size_t)max_elems[i] + 31) & ~(size_t)31;
        stage_bytes += ((size_t)max_rows[i] * sizeof(float) + 31) & ~(size_t)31;
    }
    stage_bytes += 1024;
    pf->h_stage = (uint8_t *)lcat_cuda_host_alloc_pinned(stage_bytes);
    if (!pf->h_stage) { dev_prefetch_free(p); return; }
    pf->h_stage_cap = stage_bytes;
#ifdef _WIN32
    pf->ev_start = CreateEventA(NULL, FALSE, FALSE, NULL);
    pf->ev_done = CreateEventA(NULL, TRUE, TRUE, NULL);
    if (!pf->ev_start || !pf->ev_done) { dev_prefetch_free(p); return; }
    pf->thread = CreateThread(NULL, 0, dev_prefetch_worker, p, 0, NULL);
    if (!pf->thread) { dev_prefetch_free(p); return; }
#else
    if (pthread_mutex_init(&pf->mu, NULL) != 0) { dev_prefetch_free(p); return; }
    if (pthread_cond_init(&pf->cv_start, NULL) != 0) {
        pthread_mutex_destroy(&pf->mu);
        dev_prefetch_free(p);
        return;
    }
    if (pthread_cond_init(&pf->cv_done, NULL) != 0) {
        pthread_cond_destroy(&pf->cv_start);
        pthread_mutex_destroy(&pf->mu);
        dev_prefetch_free(p);
        return;
    }
    pf->done = 1;
    if (pthread_create(&pf->thread, NULL, dev_prefetch_worker, p) != 0) {
        pthread_cond_destroy(&pf->cv_done);
        pthread_cond_destroy(&pf->cv_start);
        pthread_mutex_destroy(&pf->mu);
        dev_prefetch_free(p);
        return;
    }
    pf->thread_started = 1;
#endif
    pf->enabled = 1;
    fprintf(stderr, "dit streaming prefetch: enabled (%s, %.0f MB pinned staging)\n",
            has_lazy ? "lazy-resident + streaming" : "2 slots",
            (double)stage_bytes / (1024.0 * 1024.0));
    fflush(stderr);
}

static void dev_prefetch_kick(lcat_dev_wpool *p, const lcat_st_header *h,
                              int layer, int count, int slot, int to_res) {
    lcat_dev_prefetch *pf = &p->prefetch;
    if (!pf->enabled) return;
#ifdef _WIN32
    if (pf->inflight) WaitForSingleObject(pf->ev_done, INFINITE);
    ResetEvent(pf->ev_done);
    pf->req_h = h;
    pf->req_layer = layer;
    pf->req_count = count;
    pf->req_slot = slot;
    pf->req_to_res = to_res;
    pf->req_ok = 0;
    pf->inflight = 1;
    SetEvent(pf->ev_start);
#else
    pthread_mutex_lock(&pf->mu);
    while (pf->inflight && !pf->done)
        pthread_cond_wait(&pf->cv_done, &pf->mu);
    pf->req_h = h;
    pf->req_layer = layer;
    pf->req_count = count;
    pf->req_slot = slot;
    pf->req_to_res = to_res;
    pf->req_ok = 0;
    pf->done = 0;
    pf->has_req = 1;
    pf->inflight = 1;
    pthread_cond_signal(&pf->cv_start);
    pthread_mutex_unlock(&pf->mu);
#endif
}

static int layer_needs_prefetch(const lcat_dev_wpool *p, int layer, int pf_first) {
    if (!p) return 0;
    if (layer >= pf_first) return 1;
    return p->resident.ready && layer >= 0 && layer < p->resident.count &&
           !p->resident.layers[layer].loaded;
}

static int dev_prefetch_wait_and_bind(lcat_dev_wpool *p, int layer, int slot) {
    lcat_dev_prefetch *pf = &p->prefetch;
    if (!pf->enabled || !pf->inflight) return 0;
    double t0 = g_dit_prof ? dit_now_ms() : 0.0;
#ifdef _WIN32
    WaitForSingleObject(pf->ev_done, INFINITE);
    pf->inflight = 0;
    int req_ok = pf->req_ok;
#else
    pthread_mutex_lock(&pf->mu);
    while (!pf->done) pthread_cond_wait(&pf->cv_done, &pf->mu);
    int req_ok = pf->req_ok;
    pthread_mutex_unlock(&pf->mu);
    pf->inflight = 0;
#endif
    if (!req_ok || pf->req_layer != layer || pf->req_slot != slot) {
        pf->cur_layer = -1;
        pf->cur_slot = -1;
        return 0;
    }
    if (!lcat_cuda_compute_wait_copy(slot)) {
        pf->cur_layer = -1;
        pf->cur_slot = -1;
        return 0;
    }
    pf->cur_layer = layer;
    pf->cur_slot = slot;
    if (g_dit_prof) g_dit_wdeq_ms += dit_now_ms() - t0;
    return 1;
}

static void dev_wpool_free(lcat_dev_wpool *p) {
    if (!p) return;
    dev_prefetch_free(p);
    /* The bf16 slots came from the device pool, so they must go back through
     * it; a bare cudaFree here would strand the pool's bookkeeping. */
    dev_weights_free_ex(&p->weights, 1);
    dev_resident_free(&p->resident);
    if (p->mod_bf16) {
        for (int i = 0; i < p->mod_n; ++i) free(p->mod_bf16[i]);
        free(p->mod_bf16);
    }
    if (p->small_gpu) {
        for (int i = 0; i < p->small_n; ++i) lcat_cuda_dev_free(p->small_gpu[i]);
        free(p->small_gpu);
    }
    if (p->mod_bias) {
        for (int i = 0; i < p->small_n; ++i) free(p->mod_bias[i]);
        free(p->mod_bias);
    }
    if (p->h_mod_pin) {
        lcat_cuda_dev_sync();
        lcat_cuda_host_free_pinned(p->h_mod_pin);
    }
    lcat_cuda_dev_free(p->d_mod_noise);
    lcat_cuda_dev_free(p->d_mod_cond);
    lcat_cuda_dev_free((float *)p->d_q);
    lcat_cuda_dev_free(p->d_sc);
    /* M11h: the int8 streaming slots.  These bypass the device pool, so
     * nothing else would ever return them. */
    for (int i = 0; i < LCAT_DIT_DEVW_COUNT; ++i) {
        lcat_cuda_dev_free((float *)p->qi[i]);
        lcat_cuda_dev_free(p->qsc[i]);
    }
    memset(p, 0, sizeof(*p));
}

static int dev_wpool_init(const lcat_st_header *h, int num_layers,
                          int want_audio, lcat_dev_wpool *p,
                          char *error, size_t size) {
    memset(p, 0, sizeof(*p));
    const char *we = getenv("LCAT_DIT_WDEQ");
    if (we && (!strcmp(we, "0") || !strcmp(we, "off"))) return 1;
    const char *pe = getenv("LCAT_DIT_WPOOL");
    if (pe && (!strcmp(pe, "0") || !strcmp(pe, "off"))) return 1;
    if (!dit_dev_enabled()) return 1;

    const int count = want_audio ? LCAT_DIT_DEVW_COUNT : LCAT_DIT_DEVW_BASE;
    uint64_t max_elems[LCAT_DIT_DEVW_COUNT] = {0};
    uint64_t max_rows[LCAT_DIT_DEVW_COUNT] = {0};
    size_t max_q = 0, max_sc = 0;
    for (int layer = 0; layer < num_layers; ++layer) {
        char prefix[64], name[256], sname[512];
        snprintf(prefix, sizeof(prefix), "blocks.%d.", layer);
        for (int i = 0; i < count; ++i) {
            snprintf(name, sizeof(name), "%s%s", prefix, lcat_devw_names[i]);
            const lcat_st_tensor *t = lcat_st_find(h, name);
            if (!t || t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2 ||
                !t->shape[0] || !t->shape[1] || (t->shape[1] % 256)) {
                failf(error, size, "dit weight pool: %s is not a ConvRot I8 matrix", name);
                goto fail;
            }
            size_t nl = strlen(name);
            if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
            snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);
            const lcat_st_tensor *st = lcat_st_find(h, sname);
            if (!st || st->dtype != LCAT_T_DTYPE_F32 ||
                lcat_st_elements(st) != t->shape[0]) {
                failf(error, size, "dit weight pool: %s has no matching F32 scales", name);
                goto fail;
            }
            uint64_t elems = lcat_st_elements(t);
            size_t qb = (size_t)elems * lcat_st_dtype_size(t->dtype);
            size_t sb = (size_t)lcat_st_elements(st) * lcat_st_dtype_size(st->dtype);
            if (elems > max_elems[i]) max_elems[i] = elems;
            if (t->shape[0] > max_rows[i]) max_rows[i] = t->shape[0];
            if (qb > max_q) max_q = qb;
            if (sb > max_sc) max_sc = sb;
        }
    }
    if (!max_q || !max_sc) {
        failf(error, size, "dit weight pool: no ConvRot weights found");
        goto fail;
    }

    p->d_q = lcat_cuda_dev_alloc_bytes(max_q);
    p->d_sc = lcat_cuda_dev_alloc((size_t)(max_sc / sizeof(float)));
    if (!p->d_q || !p->d_sc) goto fail;
    p->q_cap = max_q;
    p->sc_cap = max_sc;

    void **slots[LCAT_DIT_DEVW_COUNT];
    dev_weights_slots(&p->weights, slots);
    for (int i = 0; i < count; ++i) {
        if (dit_i8_enabled()) {
            /* Half the bytes of the bf16 slot and no dequant pass later. */
            p->qi[i] = lcat_cuda_dev_alloc_bytes((size_t)max_elems[i]);
            p->qsc[i] = lcat_cuda_dev_alloc((int64_t)max_rows[i]);
            if (!p->qi[i] || !p->qsc[i]) goto fail;
            continue;
        }
        size_t bytes = (size_t)max_elems[i] * 2;  /* bf16 output */
        if (!bytes) goto fail;
        *slots[i] = lcat_cuda_dev_alloc_bytes(bytes);
        if (!*slots[i]) goto fail;
    }
    /* M8t: the modulation cache is host RAM and lazily filled, so a failure
     * here only costs the optimisation, never correctness. */
    {
        const char *mc = getenv("LCAT_DIT_MODCACHE");
        if (!mc || (strcmp(mc, "0") && strcmp(mc, "off"))) {
            p->mod_bf16 = (uint16_t **)calloc((size_t)num_layers, sizeof(uint16_t *));
            if (p->mod_bf16) p->mod_n = num_layers;
        }
        p->small_gpu = (float **)calloc((size_t)num_layers, sizeof(float *));
        p->mod_bias = (float **)calloc((size_t)num_layers, sizeof(float *));
        if (p->small_gpu && p->mod_bias) {
            p->small_n = num_layers;
            p->h_mod_pin = (float *)lcat_cuda_host_alloc_pinned(
                (size_t)num_layers * 12 * (size_t)LCAT_DIT_DIM * sizeof(float));
            p->d_mod_noise = lcat_cuda_dev_alloc((size_t)6 * LCAT_DIT_DIM);
            p->d_mod_cond = lcat_cuda_dev_alloc((size_t)6 * LCAT_DIT_DIM);
        }
    }
    p->ready = 1;
    {
        char rerr[512] = {0};
        if (!dev_resident_init(h, num_layers, want_audio, &p->resident,
                               rerr, sizeof(rerr))) {
            /* VRAM or model mismatch: keep the per-forward staging path. */
            if (g_dit_prof)
                fprintf(stderr, "dit-prof weight residency disabled: %s\n", rerr);
            dev_resident_free(&p->resident);
        } else {
            /* Always report: the residency count is what decides whether the
             * late layers pay the streaming dequant, so it must be visible in
             * a plain run, not only under LCAT_DIT_PROF. */
            fprintf(stderr, "dit weight residency: %d/%d layers I8 on device\n",
                    p->resident.ready ? p->resident.count : 0, num_layers);
            fflush(stderr);
        }
    }
    dev_prefetch_init(h, num_layers, count, max_elems, max_rows, p);
    return 1;
fail:
    dev_wpool_free(p);
    if (error && size && !error[0])
        failf(error, size, "dit weight pool: device allocation failed");
    return 0;
}

/* M8u: the RoPE cos/sin table depends only on the token geometry (frame,
 * height and width ids), never on the timestep, so inside a segment every
 * sampling step rebuilds a table that is byte-for-byte identical.  One rebuild
 * costs ~1.06 s of host pow/cosf/sinf (2.3 M pairs at 32k tokens), ~3.5 GB of
 * host copies and a 1.18 GB H2D.  Cache it per segment, keyed on everything
 * that feeds the positions, and drop it in lcat_dit_release_cache() so the
 * 1.44 GB of device tables does not sit in VRAM during the VAE decode. */
typedef struct {
    int valid;
    int noise_len, cond_len, t_noise, tc;
    int hw, gh, gw, ref_len_frames, ref_index, n_cond;
    float *pe_noise, *pe_cond;
    float *d_pe_noise, *d_pe_cond;
} lcat_rope_cache;
static lcat_rope_cache g_rope_cache;

static void rope_cache_free(void) {
    free(g_rope_cache.pe_noise);
    free(g_rope_cache.pe_cond);
    lcat_cuda_dev_free(g_rope_cache.d_pe_noise);
    lcat_cuda_dev_free(g_rope_cache.d_pe_cond);
    memset(&g_rope_cache, 0, sizeof(g_rope_cache));
}

static int rope_cache_enabled(void) {
    const char *e = getenv("LCAT_DIT_ROPECACHE");
    return !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
}

/* D-2: Segment-level Cross-Attn Text K/V cache across denoising steps.
 * Text embeddings t2 [ctx, 4096] are identical across all denoising steps in a
 * segment, so post-k_norm K and V for each layer are computed once on step 0
 * and reused verbatim on steps 1..N-1 (skipping 96 K/V GEMMs + LoRA + k_norm).
 * Capped at 512 MB total VRAM (384 MB at ctx=512 x 48 layers) and freed in
 * lcat_dit_release_cache(). */
typedef struct {
    int valid;
    char model_path[1400];
    int64_t ctx;
    uint64_t t2_hash;
    int lora_id;
    float lora_strength;
    int use_i8;
    int is_bf16;
    size_t total_bytes;
    void *d_k[48];
    void *d_v[48];
} lcat_text_kv_cache;
static lcat_text_kv_cache g_text_kv_cache = {0};

static int text_kv_cache_enabled(void) {
    const char *e = getenv("LCAT_DIT_TEXT_KV_CACHE");
    return !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
}

static void text_kv_cache_free(void) {
    for (int i = 0; i < 48; ++i) {
        if (g_text_kv_cache.d_k[i]) lcat_cuda_dev_free((float *)g_text_kv_cache.d_k[i]);
        if (g_text_kv_cache.d_v[i]) lcat_cuda_dev_free((float *)g_text_kv_cache.d_v[i]);
    }
    memset(&g_text_kv_cache, 0, sizeof(g_text_kv_cache));
}

static uint64_t hash_f32_fnv1a(const float *data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    const uint32_t *p = (const uint32_t *)data;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void text_kv_cache_prepare(const char *model_path, int64_t ctx,
                                  const float *t2_data, const lcat_lora_ctx *lora,
                                  int use_i8, int is_bf16) {
    if (!text_kv_cache_enabled() || !is_bf16 || !model_path || !t2_data || ctx <= 0) {
        if (g_text_kv_cache.valid) text_kv_cache_free();
        return;
    }
    const uint64_t h = hash_f32_fnv1a(t2_data, (size_t)ctx * LCAT_DIT_DIM);
    const int lid = (!g_dit_nolora && lora && lora->active >= 0) ? lora->active : -1;
    const float lstr = (lid >= 0) ? lora->strength : 0.0f;
    if (g_text_kv_cache.valid &&
        strcmp(g_text_kv_cache.model_path, model_path) == 0 &&
        g_text_kv_cache.ctx == ctx &&
        g_text_kv_cache.t2_hash == h &&
        g_text_kv_cache.lora_id == lid &&
        g_text_kv_cache.lora_strength == lstr &&
        g_text_kv_cache.use_i8 == use_i8 &&
        g_text_kv_cache.is_bf16 == is_bf16) {
        return;
    }
    text_kv_cache_free();
    g_text_kv_cache.valid = 1;
    snprintf(g_text_kv_cache.model_path, sizeof(g_text_kv_cache.model_path), "%s", model_path);
    g_text_kv_cache.ctx = ctx;
    g_text_kv_cache.t2_hash = h;
    g_text_kv_cache.lora_id = lid;
    g_text_kv_cache.lora_strength = lstr;
    g_text_kv_cache.use_i8 = use_i8;
    g_text_kv_cache.is_bf16 = is_bf16;
}

static int text_kv_cache_get(int layer, int64_t ctx,
                             const void **k_out, const void **v_out) {
    if (!g_text_kv_cache.valid || layer < 0 || layer >= 48 ||
        g_text_kv_cache.ctx != ctx)
        return 0;
    if (!g_text_kv_cache.d_k[layer] || !g_text_kv_cache.d_v[layer]) return 0;
    *k_out = g_text_kv_cache.d_k[layer];
    *v_out = g_text_kv_cache.d_v[layer];
    return 1;
}

static void text_kv_cache_put(int layer, int64_t ctx,
                              const void *d_k, const void *d_v, size_t bytes) {
    if (!g_text_kv_cache.valid || layer < 0 || layer >= 48 ||
        g_text_kv_cache.ctx != ctx || !d_k || !d_v || !bytes)
        return;
    if (g_text_kv_cache.d_k[layer] && g_text_kv_cache.d_v[layer]) return;
    /* Cap GPU text K/V cache at 512 MB across all layers. */
    if (g_text_kv_cache.total_bytes + bytes * 2 > 512ULL * 1024ULL * 1024ULL)
        return;
    void *ck = lcat_cuda_dev_alloc_bytes(bytes);
    void *cv = lcat_cuda_dev_alloc_bytes(bytes);
    if (!ck || !cv ||
        !lcat_cuda_dev_copy_bytes(ck, d_k, bytes) ||
        !lcat_cuda_dev_copy_bytes(cv, d_v, bytes)) {
        lcat_cuda_dev_free((float *)ck);
        lcat_cuda_dev_free((float *)cv);
        return;
    }
    g_text_kv_cache.d_k[layer] = ck;
    g_text_kv_cache.d_v[layer] = cv;
    g_text_kv_cache.total_bytes += bytes * 2;
}

/* Persistent process-level DiT header + GPU weight pool cache. Reuses the
 * opened mmap header and the 12-15 GB resident I8 weight layers across all 8
 * sampling steps (saving ~120 GB of redundant PCIe uploads per segment).
 * Released explicitly by lcat_dit_release_cache() before Wan2.1 VAE / SR /
 * MuseTalk load so 24 GB VRAM stays bounded. */
typedef struct {
    int valid;
    char model_path[1400];
    int num_layers;
    int want_audio;
    lcat_st_header h;
    lcat_dev_wpool wpool;
} dit_persistent_cache;
static dit_persistent_cache g_dit_cache = {0};

typedef struct {
    int valid;
    char model_path[1400];
    int64_t ctx;
    uint64_t ctx_hash;
    lcat_f32_tensor t2;
} dit_t2_cache;
static dit_t2_cache g_t2_cache = {0};

static void t2_cache_free(void) {
    lcat_f32_free(&g_t2_cache.t2);
    memset(&g_t2_cache, 0, sizeof(g_t2_cache));
}

void lcat_dit_release_cache(void) {
    lcat_cuda_pool_leave_sampling();
    if (g_dit_cache.valid) {
        dev_wpool_free(&g_dit_cache.wpool);
        lcat_st_close(&g_dit_cache.h);
        memset(&g_dit_cache, 0, sizeof(g_dit_cache));
    }
    rope_cache_free();
    text_kv_cache_free();
    t2_cache_free();
    cond_pin_pool_free();
    lcat_lora_release_gpu_cache();
    lcat_dit_audio_release_cache();
    lcat_cuda_release_scratch();
}

void lcat_dit_release_workspace(void) {
    const char *ke = getenv("LCAT_DIT_KEEP_RESIDENT");
    if (ke && (!strcmp(ke, "0") || !strcmp(ke, "off"))) {
        lcat_dit_release_cache();
        return;
    }
    lcat_cuda_pool_leave_sampling();
    rope_cache_free();
    text_kv_cache_free();
    lcat_dit_audio_release_scratch();
    lcat_cuda_release_scratch();
    /* Keep resident I8 layers + mod_bf16 + LoRA GPU cache + small params hot
     * across Wan2.1 VAE decode and consecutive jobs as long as >= 5.5 GB VRAM is free. */
    uint64_t fb = 0, tb = 0;
    if (!lcat_cuda_mem_info(&fb, &tb) || fb < 5500ULL * 1024ULL * 1024ULL) {
        lcat_dit_release_cache();
    }
}

static int dit_cache_acquire(const char *model_path, int num_layers,
                             int want_audio, lcat_st_header **out_h,
                             lcat_dev_wpool **out_wpool,
                             char *error, size_t error_size) {
    const char *ce = getenv("LCAT_DIT_PERSIST_CACHE");
    if (ce && (!strcmp(ce, "0") || !strcmp(ce, "off"))) return 0;

    if (g_dit_cache.valid &&
        strcmp(g_dit_cache.model_path, model_path) == 0 &&
        g_dit_cache.num_layers >= num_layers &&
        (!want_audio || g_dit_cache.want_audio)) {
        *out_h = &g_dit_cache.h;
        *out_wpool = &g_dit_cache.wpool;
        return 1;
    }
    /* Path changed, or layer/audio coverage needs to grow: rebuild cleanly. */
    lcat_dit_release_cache();
    if (!lcat_st_open(model_path, &g_dit_cache.h, error, error_size))
        return 0;
    {
        char wperr[512] = {0};
        if (!dev_wpool_init(&g_dit_cache.h, num_layers, want_audio,
                            &g_dit_cache.wpool, wperr, sizeof(wperr))) {
            const char *prof = getenv("LCAT_DIT_PROF");
            if (prof && *prof && *prof != '0')
                fprintf(stderr, "dit-prof weight pool disabled: %s\n", wperr);
        }
    }
    /* M8v: opt-in only.  Queueing the 12.9 GB page-in *before* the resident
     * upload measured as a loss: the prefetch competes with the 5.4 GB of
     * synchronous I8 reads, so the cold setup grows 6270 -> 8007 ms and the
     * first segment-1 forward 49.3 -> 55.7 s.  Kept behind LCAT_ST_PREFETCH=1
     * and issued after the upload so a narrower prefetch can be tried later. */
    {
        const char *pe = getenv("LCAT_ST_PREFETCH");
        if (pe && (!strcmp(pe, "1") || !strcmp(pe, "on")))
            lcat_st_prefetch(&g_dit_cache.h);
    }
    snprintf(g_dit_cache.model_path, sizeof(g_dit_cache.model_path), "%s", model_path);
    g_dit_cache.num_layers = num_layers;
    g_dit_cache.want_audio = want_audio;
    g_dit_cache.valid = 1;
    *out_h = &g_dit_cache.h;
    *out_wpool = &g_dit_cache.wpool;
    return 1;
}

static int dev_weights_load_into(const lcat_st_header *h, int layer,
                                 int want_audio,
                                 const lcat_dev_wpool *pool,
                                 lcat_dev_weights *dw,
                                 char *error, size_t size) {
    char prefix[64], name[256];
    snprintf(prefix, sizeof(prefix), "blocks.%d.", layer);
    *dw = pool->weights;  /* borrowed pointers; the pool owns every buffer */
    void **slots[LCAT_DIT_DEVW_COUNT];
    dev_weights_slots(dw, slots);
    /* The pool always allocates the audio buffers, but they only hold valid
     * weights when this forward loaded them.  Clear them otherwise so a
     * caller cannot accidentally consume stale bytes. */
    const int count = want_audio ? LCAT_DIT_DEVW_COUNT : LCAT_DIT_DEVW_BASE;
    if (!want_audio) {
        for (int i = LCAT_DIT_DEVW_BASE; i < LCAT_DIT_DEVW_COUNT; ++i)
            *slots[i] = NULL;
    }
    if (pool->resident.ready && layer >= 0 && layer < pool->resident.count) {
        /* M11h: the resident payload is already int8, so the W8A8 path just
         * borrows it -- no dequant pass at all. */
        if (dit_i8_enabled()) {
            lcat_dev_res_layer *r = &pool->resident.layers[layer];
            if (!r->loaded) {
                /* Fallback sync fill if lazy async prefetch was unavailable. */
                for (int i = 0; i < count; ++i) {
                    snprintf(name, sizeof(name), "%s%s", prefix, lcat_devw_names[i]);
                    if (!load_dev_weight_i8_into(h, name, r->q[i], r->sc[i],
                                                 error, size)) {
                        memset(dw, 0, sizeof(*dw));
                        return 0;
                    }
                }
                r->loaded = 1;
            }
            for (int i = 0; i < count; ++i) {
                dw->i8[i] = r->q[i];
                dw->sc[i] = r->sc[i];
            }
            return 1;
        }
        /* M8p: no safetensors read, no H2D, no cudaMalloc in the step loop;
         * only the device butterfly writes the shared bf16 pool. */
        const lcat_dev_res_layer *r = &pool->resident.layers[layer];
        double t0 = g_dit_prof ? dit_now_ms() : 0.0;
        /* the W8A8 path returned above, so every slot here is a bf16 one */
        for (int i = 0; i < count; ++i) {
            if (!lcat_cuda_convrot_dequantize_bf16_into(
                    (const int8_t *)r->q[i], r->sc[i], r->rows[i], r->cols[i],
                    1, *slots[i])) {
                failf(error, size, "%s: resident dequant: %s",
                      lcat_devw_names[i], lcat_cuda_last_error());
                memset(dw, 0, sizeof(*dw));
                return 0;
            }
        }
        if (g_dit_prof) g_dit_wdeq_ms += dit_now_ms() - t0;
        /* M8y-3: LCAT_DIT_WDEQ_PROBE=1 separates "the CPU spent this long in
         * the launch loop" from "the GPU needed this long for those kernels".
         * The profiler's `devdeq` bucket is the former, and section 19/21
         * showed the two differ by more than 20x. */
        if (g_dit_wdeq_probe) {
            double s0 = dit_now_ms();
            lcat_cuda_dev_sync();
            double s1 = dit_now_ms();
            fprintf(stderr, "dit-deq layer %2d  launch %6.2f ms  gpu %6.2f ms\n",
                    layer, t0 > 0 ? (s0 - t0) : 0.0, s1 - s0);
            fflush(stderr);
        }
        return 1;
    }
    if (pool->prefetch.enabled && dit_i8_enabled() &&
        pool->prefetch.cur_layer == layer && pool->prefetch.cur_slot >= 0) {
        void *const *dq_arr = (pool->prefetch.cur_slot == 0)
            ? pool->qi : pool->prefetch.qi2;
        float *const *dsc_arr = (pool->prefetch.cur_slot == 0)
            ? pool->qsc : pool->prefetch.qsc2;
        for (int i = 0; i < count; ++i) {
            dw->i8[i] = dq_arr[i];
            dw->sc[i] = dsc_arr[i];
        }
        return 1;
    }
    for (int i = 0; i < count; ++i) {
        snprintf(name, sizeof(name), "%s%s", prefix, lcat_devw_names[i]);
        if (dit_i8_enabled()) {
            if (!load_dev_weight_i8_into(h, name, pool->qi[i], pool->qsc[i],
                                         error, size)) {
                memset(dw, 0, sizeof(*dw));
                return 0;
            }
            dw->i8[i] = pool->qi[i];
            dw->sc[i] = pool->qsc[i];
            continue;
        }
        if (!load_dev_weight_bf16_into(h, name, pool->d_q, pool->d_sc,
                                       pool->q_cap, pool->sc_cap,
                                       *slots[i], error, size)) {
            memset(dw, 0, sizeof(*dw));
            return 0;
        }
    }
    return 1;
}

static int linear_fwd(const lcat_f32_tensor *x, const lcat_f32_tensor *w,
                      const lcat_f32_tensor *b, lcat_f32_tensor *out,
                      char *error, size_t size, const char *tag) {
    /* M8e: every DiT linear layer is a 4096-wide GEMM, and the F32 SGEMM path
     * measured ~1 TFLOPS on this 4090 (165 peak for bf16).  LCAT_DIT_GEMM=f32
     * pins the full-precision product, which the numeric alignment tests use. */
    static int use_bf16 = -1;
    if (use_bf16 < 0) {
        const char *e = getenv("LCAT_DIT_GEMM");
        use_bf16 = (e && (!strcmp(e, "f32") || !strcmp(e, "0"))) ? 0 : 1;
    }
    lcat_f32_tensor mm = {0};
    int mm_ok = use_bf16 ? lcat_cuda_matmul_bf16(x, w, &mm)
                         : lcat_cuda_matmul_f32(x, w, &mm);
    if (!mm_ok && use_bf16 && lcat_cuda_matmul_f32(x, w, &mm)) mm_ok = 1;
    if (!mm_ok) {
        failf(error, size, "%s: matmul: %s", tag, lcat_cuda_last_error());
        return 0;
    }
    if (!b || !b->data) { *out = mm; return 1; }
    int ok = lcat_cuda_add_bias_f32(&mm, b->data, out);
    lcat_f32_free(&mm);
    if (!ok) failf(error, size, "%s: bias: %s", tag, lcat_cuda_last_error());
    return ok;
}

/* M8t: linear_fwd against a weight that is already bf16 in [k,n] layout. */
static int linear_fwd_bt(const lcat_f32_tensor *x, const uint16_t *w_bf16,
                         int64_t k, int64_t n, const lcat_f32_tensor *b,
                         lcat_f32_tensor *out, char *error, size_t size,
                         const char *tag) {
    lcat_f32_tensor mm = {0};
    if (!lcat_cuda_matmul_bf16_bt(x, w_bf16, k, n, &mm)) {
        failf(error, size, "%s: matmul: %s", tag, lcat_cuda_last_error());
        return 0;
    }
    if (!b || !b->data) { *out = mm; return 1; }
    int ok = lcat_cuda_add_bias_f32(&mm, b->data, out);
    lcat_f32_free(&mm);
    if (!ok) failf(error, size, "%s: bias: %s", tag, lcat_cuda_last_error());
    return ok;
}

/* M8a: Linear plus ComfyUI's bypass LoRA delta.  `mod` selects the adapter
 * module for this projection; the modulation / patch / head projections have
 * no LoRA entry and keep calling linear_fwd directly. */
static int linear_lora_fwd(const lcat_f32_tensor *x, const lcat_f32_tensor *w,
                           const lcat_f32_tensor *b,
                           const lcat_lora_ctx *lora, int layer,
                           lcat_lora_module_id mod,
                           lcat_f32_tensor *out, char *error, size_t size,
                           const char *tag) {
    if (!linear_fwd(x, w, b, out, error, size, tag)) return 0;
    if (!lora || lora->active < 0) return 1;
    lcat_f32_tensor delta = {0};
    char local[256];
    if (!lcat_lora_delta_cuda(lora, layer, mod, x, &delta, local, sizeof(local))) {
        failf(error, size, "%s: lora: %s", tag, local);
        lcat_f32_free(out);
        return 0;
    }
    size_t n = (size_t)out->shape[0] * (size_t)out->shape[1];
    for (size_t i = 0; i < n; ++i) out->data[i] += delta.data[i];
    lcat_f32_free(&delta);
    return 1;
}

/* M8b: tensor-core self-attention with an F32 fallback.  The checkpoint
 * declares {"attention": "comfy_kitchen_int8"} for all 48 blocks, so the
 * reference runs these on tensor cores; bf16 GEMMs with an F32 softmax are
 * the closest we can get through cuBLAS.  LCAT_DIT_ATTN=f32 pins the
 * full-precision kernel, which the numeric alignment tests rely on. */
static int dit_self_attention(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                              const lcat_f32_tensor *v, lcat_f32_tensor *out) {
    static int use_tc = -1;
    if (use_tc < 0) {
        const char *e = getenv("LCAT_DIT_ATTN");
        use_tc = (e && (!strcmp(e, "f32") || !strcmp(e, "0"))) ? 0 : 1;
    }
    double a0 = g_dit_prof ? dit_now_ms() : 0.0;
    int ok;
    if (use_tc && q->shape[0] >= 256 &&
        lcat_cuda_attention_tc_f32(q, k, v, 0, out)) ok = 1;
    else ok = lcat_cuda_attention_f32(q, k, v, 0, out);
    if (g_dit_prof) g_dit_attn_ms += dit_now_ms() - a0;
    return ok;
}

/* Build per-token 3D RoPE cos/sin from (t,h,w) positions, axes (44,42,42).
 *
 * P0-2: the table is per token, not per (token, head).  Every head sees the
 * same 128-dim rotation, so storing 32 copies was 1.53 GB of pure waste on a
 * 32k-token segment; the kernel now indexes head 0 for all of them. */
static int build_rope(const int32_t *positions, int n, int heads,
                      float **cos_out, float **sin_out) {
    const int axes[3] = {44, 42, 42};
    (void)heads;
    size_t count = (size_t)n * LCAT_DIT_HEAD_DIM;
    float *cos = (float *)malloc(count * sizeof(float));
    float *sin = (float *)malloc(count * sizeof(float));
    if (!cos || !sin) { free(cos); free(sin); *cos_out = *sin_out = NULL; return 0; }
    for (int tok = 0; tok < n; ++tok) {
        /* lcat_apply_rope_kernel reads cos/sin at the even index of every
         * interleaved (x0,x1) pair. Keep both arrays [head_dim] and place
         * cos/sin there; the odd lanes are unused. */
        float cos_values[LCAT_DIT_HEAD_DIM] = {0};
        float sin_values[LCAT_DIT_HEAD_DIM] = {0};
        int off = 0;
        for (int a = 0; a < 3; ++a) {
            int pairs = axes[a] / 2;
            for (int j = 0; j < pairs; ++j) {
                double omega = 1.0 / pow(10000.0, (double)(2 * j) / (double)axes[a]);
                double angle = (double)positions[tok * 3 + a] * omega;
                cos_values[off] = cosf((float)angle);
                sin_values[off] = sinf((float)angle);
                off += 2;  /* interleaved pair: even lane holds cos/sin */
            }
        }
        memcpy(cos + (size_t)tok * LCAT_DIT_HEAD_DIM, cos_values,
               sizeof(cos_values));
        memcpy(sin + (size_t)tok * LCAT_DIT_HEAD_DIM, sin_values,
               sizeof(sin_values));
    }
    *cos_out = cos; *sin_out = sin;
    return 1;
}

/* View a flat [n,4096] tensor as [n,heads,dim] without copying. */
static void as_heads(lcat_f32_tensor *t, int n, int heads, int dim) {
    t->ndim = 3; t->shape[0] = n; t->shape[1] = heads; t->shape[2] = dim;
}
/* View a flat [n,4096] tensor as [n,4096]. */
static void as_flat(lcat_f32_tensor *t, int n) {
    t->ndim = 2; t->shape[0] = n; t->shape[1] = LCAT_DIT_DIM;
}
/* Slice a contiguous token range [a,b) of a 2-D/3-D tensor into a view. */
static int slice_tokens(const lcat_f32_tensor *src, int a, int b,
                        lcat_f32_tensor *view) {
    if (!src || !src->data || a < 0 || b < a || b > src->shape[0]) return 0;
    *view = *src;
    view->data = src->data + (size_t)a * LCAT_DIT_DIM;
    view->shape[0] = b - a;
    return 1;
}

int lcat_dit_cache_init(lcat_dit_cond_cache *cache, int num_layers, int cond_len) {
    return lcat_dit_cache_init_dtype(cache, num_layers, cond_len,
                                     LCAT_DIT_CACHE_F32);
}

/* M9: LongCatCache storage precision.  The reference offers int8/int4 with a
 * convrot (Hadamard) rotation to retain accuracy; the same idea is used here.
 * Each 256-element block of the 4096-wide K/V row is rotated, scaled by its
 * absmax and stored as int8 or packed int4.  The rotation is its own inverse up
 * to 256 (four 4-point butterflies over 256 elements square to 256*I), so the
 * dequantize path applies it again and divides by 256. */
#define COND_CACHE_BLOCK 256

static int cache_row_blocks(int dim) { return dim / COND_CACHE_BLOCK; }

/* M7: bf16 storage.  The cond K/V only ever feeds a bf16 tensor-core GEMM, so
 * rounding once here is exactly what the kernel would do anyway, while the
 * cache drops from 12.3 GB to 6.1 GB at seg 1 and the per-layer upload from
 * 256 MB to 128 MB.  Rounding is round-to-nearest-even, matching
 * __float2bfloat16 in the pack kernel. */
static uint16_t f32_to_bf16_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void cache_bf16_store(const float *src, uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_bits(src[i]);
}

static void cache_bf16_load(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_bits_to_f32(src[i]);
}

/* M8t: blocks.N.modulation.1.weight is [6*dim, 512] of F32 and the modulation
 * projection is [2,512] x [512,6*dim].  Every sampling step used to re-read it
 * from the safetensors mapping and transpose it on the host (~17 ms per block),
 * then upload 50 MB of F32 for the GEMM to cast straight back to bf16.  Both
 * operands are constant across steps, so keep the transposed bf16 form and
 * upload 25 MB with no cast.  The rounding is the same round-to-nearest-even
 * that __float2bfloat16 performs in lcat_f32_to_bf16_kernel, so the GEMM sees
 * bit-identical operands and the output does not move.
 *
 * Returns NULL when the cache is unavailable (disabled, OOM, or the tensor does
 * not have the expected rank); the caller then falls back to load_f32. */
/* Zero-sync CPU BF16 modulation into a caller-supplied [2, 6*dim] buffer
 * (pinned host RAM when available, skipping malloc/free and enabling async H2D). */
static void mod_bf16_cpu_eval_into(const float *e_noise, const float *e_cond,
                                   int need_cond, const uint16_t *w_bf16,
                                   const float *bias, float *out_data) {
    const int K = LCAT_DIT_ADALN;
    const int N = 6 * LCAT_DIT_DIM;
    float s0[LCAT_DIT_ADALN], s1[LCAT_DIT_ADALN];
    for (int k = 0; k < K; ++k) {
        float x0 = e_noise[k];
        s0[k] = x0 / (1.0f + expf(-x0));
        if (need_cond) {
            float x1 = e_cond[k];
            s1[k] = x1 / (1.0f + expf(-x1));
        }
    }
    float *o0 = out_data;
    float *o1 = out_data + N;
    if (bias) {
        memcpy(o0, bias, (size_t)N * sizeof(float));
        if (need_cond) memcpy(o1, bias, (size_t)N * sizeof(float));
        else memset(o1, 0, (size_t)N * sizeof(float));
    } else {
        memset(o0, 0, (size_t)2 * (size_t)N * sizeof(float));
    }
#if defined(_M_X64) || defined(__SSE2__)
    const __m128i z = _mm_setzero_si128();
    if (need_cond) {
        for (int k = 0; k < K; ++k) {
            const __m128 a0 = _mm_set1_ps(s0[k]);
            const __m128 a1 = _mm_set1_ps(s1[k]);
            const uint16_t *wr = w_bf16 + (size_t)k * (size_t)N;
            for (int n = 0; n < N; n += 8) {
                __m128i w8 = _mm_loadu_si128((const __m128i *)(wr + n));
                __m128 wf0 = _mm_castsi128_ps(_mm_unpacklo_epi16(z, w8));
                __m128 wf1 = _mm_castsi128_ps(_mm_unpackhi_epi16(z, w8));
                _mm_storeu_ps(o0 + n,     _mm_add_ps(_mm_loadu_ps(o0 + n),     _mm_mul_ps(a0, wf0)));
                _mm_storeu_ps(o0 + n + 4, _mm_add_ps(_mm_loadu_ps(o0 + n + 4), _mm_mul_ps(a0, wf1)));
                _mm_storeu_ps(o1 + n,     _mm_add_ps(_mm_loadu_ps(o1 + n),     _mm_mul_ps(a1, wf0)));
                _mm_storeu_ps(o1 + n + 4, _mm_add_ps(_mm_loadu_ps(o1 + n + 4), _mm_mul_ps(a1, wf1)));
            }
        }
    } else {
        for (int k = 0; k < K; ++k) {
            const __m128 a0 = _mm_set1_ps(s0[k]);
            const uint16_t *wr = w_bf16 + (size_t)k * (size_t)N;
            for (int n = 0; n < N; n += 8) {
                __m128i w8 = _mm_loadu_si128((const __m128i *)(wr + n));
                __m128 wf0 = _mm_castsi128_ps(_mm_unpacklo_epi16(z, w8));
                __m128 wf1 = _mm_castsi128_ps(_mm_unpackhi_epi16(z, w8));
                _mm_storeu_ps(o0 + n,     _mm_add_ps(_mm_loadu_ps(o0 + n),     _mm_mul_ps(a0, wf0)));
                _mm_storeu_ps(o0 + n + 4, _mm_add_ps(_mm_loadu_ps(o0 + n + 4), _mm_mul_ps(a0, wf1)));
            }
        }
    }
#else
    for (int k = 0; k < K; ++k) {
        const float a0 = s0[k], a1 = need_cond ? s1[k] : 0.0f;
        const uint16_t *wr = w_bf16 + (size_t)k * (size_t)N;
        for (int n = 0; n < N; ++n) {
            float wf = bf16_bits_to_f32(wr[n]);
            o0[n] += a0 * wf;
            if (need_cond) o1[n] += a1 * wf;
        }
    }
#endif
}

static int mod_bf16_cpu_eval(const float *e_noise, const float *e_cond,
                             int need_cond, const uint16_t *w_bf16,
                             const float *bias, lcat_f32_tensor *out) {
    const int N = 6 * LCAT_DIT_DIM;
    memset(out, 0, sizeof(*out));
    out->ndim = 2; out->shape[0] = 2; out->shape[1] = N;
    out->data = (float *)malloc((size_t)2 * (size_t)N * sizeof(float));
    if (!out->data) return 0;
    mod_bf16_cpu_eval_into(e_noise, e_cond, need_cond, w_bf16, bias, out->data);
    return 1;
}

static int dit_small_params_get(const lcat_st_header *h, lcat_dev_wpool *pool,
                                int layer, lcat_dit_small_dev *out,
                                const float **mod_bias_out) {
    if (!pool || !pool->small_gpu || !pool->mod_bias ||
        layer < 0 || layer >= pool->small_n)
        return 0;
    const size_t D = (size_t)LCAT_DIT_DIM;
    const size_t HD = (size_t)LCAT_DIT_HEAD_DIM;
    if (!pool->small_gpu[layer] || !pool->mod_bias[layer]) {
        static const char *const names[14] = {
            "self_attn.q.bias", "self_attn.k.bias",
            "self_attn.v.bias", "self_attn.o.bias",
            "norm3.weight", "norm3.bias",
            "cross_attn.q.bias", "cross_attn.k.bias",
            "cross_attn.v.bias", "cross_attn.o.bias",
            "self_attn.norm_q.weight", "self_attn.norm_k.weight",
            "cross_attn.norm_q.weight", "cross_attn.norm_k.weight"
        };
        float *host_par = (float *)malloc((size_t)DIT_SMALL_PAR_FLOATS * sizeof(float));
        float *mb = (float *)malloc(6 * D * sizeof(float));
        if (!host_par || !mb) { free(host_par); free(mb); return 0; }
        char full[256], local[256];
        int ok = 1;
        size_t off = 0;
        for (int i = 0; i < 14 && ok; ++i) {
            const size_t want = (i < 10) ? D : HD;
            lcat_f32_tensor t = {0};
            snprintf(full, sizeof(full), "blocks.%d.%s", layer, names[i]);
            size_t got = 1;
            if (!load_f32(h, full, &t, local, sizeof(local), 0) || !t.data) {
                ok = 0;
            } else {
                for (int d = 0; d < t.ndim; ++d) got *= (size_t)t.shape[d];
                if (got != want) ok = 0;
                else {
                    memcpy(host_par + off, t.data, want * sizeof(float));
                    off += want;
                }
            }
            lcat_f32_free(&t);
        }
        if (ok) {
            lcat_f32_tensor t = {0};
            snprintf(full, sizeof(full), "blocks.%d.modulation.1.bias", layer);
            size_t got = 1;
            if (!load_f32(h, full, &t, local, sizeof(local), 0) || !t.data) {
                ok = 0;
            } else {
                for (int d = 0; d < t.ndim; ++d) got *= (size_t)t.shape[d];
                if (got != 6 * D) ok = 0;
                else memcpy(mb, t.data, 6 * D * sizeof(float));
            }
            lcat_f32_free(&t);
        }
        float *d_par = ok ? lcat_cuda_dev_alloc((size_t)DIT_SMALL_PAR_FLOATS) : NULL;
        if (!ok || !d_par || !lcat_cuda_dev_upload(d_par, host_par, (size_t)DIT_SMALL_PAR_FLOATS)) {
            lcat_cuda_dev_free(d_par);
            free(host_par);
            free(mb);
            return 0;
        }
        free(host_par);
        pool->small_gpu[layer] = d_par;
        pool->mod_bias[layer] = mb;
    }
    const float *p = pool->small_gpu[layer];
    out->qb   = p + 0 * D;
    out->kb   = p + 1 * D;
    out->vb   = p + 2 * D;
    out->ob   = p + 3 * D;
    out->n3g  = p + 4 * D;
    out->n3b  = p + 5 * D;
    out->cqb  = p + 6 * D;
    out->ckb  = p + 7 * D;
    out->cvb  = p + 8 * D;
    out->cob  = p + 9 * D;
    out->qnw  = p + 10 * D + 0 * HD;
    out->knw  = p + 10 * D + 1 * HD;
    out->cqnw = p + 10 * D + 2 * HD;
    out->cknw = p + 10 * D + 3 * HD;
    if (mod_bias_out) *mod_bias_out = pool->mod_bias[layer];
    return 1;
}

static const uint16_t *mod_weight_bf16(const lcat_st_header *h,
                                       lcat_dev_wpool *pool, int layer,
                                       char *error, size_t size) {
    if (!pool || !pool->mod_bf16 || layer < 0 || layer >= pool->mod_n)
        return NULL;
    if (pool->mod_bf16[layer]) return pool->mod_bf16[layer];
    char name[256];
    snprintf(name, sizeof(name), "blocks.%d.modulation.1.weight", layer);
    /* Fast zero-copy cache-blocked uint16_t BF16 transpose directly from mmap
     * [N=6*dim, K=512] -> [K=512, N=6*dim]: skips 50 MB F32 widen, transpose,
     * and F32->BF16 re-conversion (~2.0 s saved on cold step 0!). */
    {
        const lcat_st_tensor *t = lcat_st_find(h, name);
        const void *raw_p = NULL;
        size_t raw_n = 0;
        if (t && t->dtype == LCAT_T_DTYPE_BF16 && t->ndim == 2 &&
            t->shape[1] == LCAT_DIT_ADALN &&
            lcat_st_tensor_ptr(h, name, &raw_p, &raw_n)) {
            const size_t N = (size_t)t->shape[0];
            const size_t K = (size_t)t->shape[1];
            uint16_t *slot = (uint16_t *)malloc(N * K * sizeof(uint16_t));
            if (slot) {
                const uint16_t *src = (const uint16_t *)raw_p;
                const size_t B = 32;
                for (size_t n0 = 0; n0 < N; n0 += B) {
                    const size_t n1 = (n0 + B < N) ? (n0 + B) : N;
                    for (size_t k0 = 0; k0 < K; k0 += B) {
                        const size_t k1 = (k0 + B < K) ? (k0 + B) : K;
                        for (size_t n = n0; n < n1; ++n) {
                            const uint16_t *sr = src + n * K;
                            for (size_t k = k0; k < k1; ++k)
                                slot[k * N + n] = sr[k];
                        }
                    }
                }
                pool->mod_bf16[layer] = slot;
                (void)error; (void)size;
                return slot;
            }
        }
    }
    char local[512];
    lcat_f32_tensor raw = {0}, tr = {0};
    if (!load_f32(h, name, &raw, local, sizeof(local), 0)) return NULL;
    int ok = lcat_f32_transpose(&raw, &tr);
    lcat_f32_free(&raw);
    if (!ok || tr.ndim != 2 || tr.shape[0] != LCAT_DIT_ADALN) {
        lcat_f32_free(&tr);
        return NULL;
    }
    const size_t n = (size_t)tr.shape[0] * (size_t)tr.shape[1];
    uint16_t *slot = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!slot) { lcat_f32_free(&tr); return NULL; }
    cache_bf16_store(tr.data, slot, n);
    lcat_f32_free(&tr);
    pool->mod_bf16[layer] = slot;
    (void)error; (void)size;
    return slot;
}

static void cache_quantize(const float *src, int rows, int dim, int dtype,
                           int8_t *q, float *scales) {
    const int nb = cache_row_blocks(dim);
    float block[COND_CACHE_BLOCK];
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const size_t base = (size_t)r * (size_t)dim +
                                (size_t)b * COND_CACHE_BLOCK;
            memcpy(block, src + base, sizeof(block));
            lcat_convrot_hadamard_256(block);
            float mx = 0.0f;
            for (int i = 0; i < COND_CACHE_BLOCK; ++i) {
                float a = fabsf(block[i]);
                if (a > mx) mx = a;
            }
            if (dtype == LCAT_DIT_CACHE_I4) {
                const float s = mx > 0.0f ? mx / 7.0f : 0.0f;
                const float inv = s > 0.0f ? 1.0f / s : 0.0f;
                scales[(size_t)r * nb + b] = s;
                for (int i = 0; i < COND_CACHE_BLOCK; i += 2) {
                    int q0 = (int)lrintf(block[i] * inv);
                    int q1 = (int)lrintf(block[i + 1] * inv);
                    if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
                    if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
                    q[(base + (size_t)i) / 2] =
                        (int8_t)(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
                }
            } else {
                const float s = mx > 0.0f ? mx / 127.0f : 0.0f;
                const float inv = s > 0.0f ? 1.0f / s : 0.0f;
                scales[(size_t)r * nb + b] = s;
                for (int i = 0; i < COND_CACHE_BLOCK; ++i) {
                    int v = (int)lrintf(block[i] * inv);
                    if (v < -127) v = -127; else if (v > 127) v = 127;
                    q[base + (size_t)i] = (int8_t)v;
                }
            }
        }
    }
}

static void cache_dequantize(const int8_t *q, const float *scales, int rows,
                             int dim, int dtype, float *out) {
    if (dtype == LCAT_DIT_CACHE_BF16) {
        cache_bf16_load((const uint16_t *)q, out, (size_t)rows * (size_t)dim);
        return;
    }
    const int nb = cache_row_blocks(dim);
    float block[COND_CACHE_BLOCK];
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const size_t base = (size_t)r * (size_t)dim +
                                (size_t)b * COND_CACHE_BLOCK;
            const float s = scales[(size_t)r * nb + b];
            if (dtype == LCAT_DIT_CACHE_I4) {
                for (int i = 0; i < COND_CACHE_BLOCK; i += 2) {
                    const int byte = (unsigned char)q[(base + (size_t)i) / 2];
                    block[i] = (float)((byte & 0xF) - 8) * s;
                    block[i + 1] = (float)(((byte >> 4) & 0xF) - 8) * s;
                }
            } else {
                for (int i = 0; i < COND_CACHE_BLOCK; ++i)
                    block[i] = (float)q[base + (size_t)i] * s;
            }
            lcat_convrot_hadamard_256(block);
            for (int i = 0; i < COND_CACHE_BLOCK; ++i)
                out[base + (size_t)i] = block[i] * (1.0f / 256.0f);
        }
    }
}

/* Persistent reusable pinned host buffers for BF16 LongCatCache (up to 6.14 GB
 * at Seg 2): eliminates ~2.0 s of Windows WDDM cudaHostAlloc/cudaFreeHost page-
 * locking overhead on every segment & repeat. Freed in lcat_dit_release_cache(). */
static int8_t *g_cond_pin_k = NULL;
static int8_t *g_cond_pin_v = NULL;
static size_t g_cond_pin_cap = 0;
static int g_cond_pin_busy = 0;

static void cond_pin_pool_free(void) {
    if (g_cond_pin_busy) return;
    if (g_cond_pin_k || g_cond_pin_v) {
        lcat_cuda_copy_stream_sync();
        lcat_cuda_host_free_pinned(g_cond_pin_k);
        lcat_cuda_host_free_pinned(g_cond_pin_v);
        g_cond_pin_k = g_cond_pin_v = NULL;
        g_cond_pin_cap = 0;
    }
}

int lcat_dit_cache_init_dtype(lcat_dit_cond_cache *cache, int num_layers,
                              int cond_len, int dtype) {
    if (!cache || num_layers <= 0 || num_layers > 48 || cond_len < 0) return 0;
    if (dtype != LCAT_DIT_CACHE_F32 && dtype != LCAT_DIT_CACHE_I8 &&
        dtype != LCAT_DIT_CACHE_I4 && dtype != LCAT_DIT_CACHE_BF16)
        return 0;
    memset(cache, 0, sizeof(*cache));
    cache->k = (lcat_f32_tensor *)calloc((size_t)num_layers, sizeof(lcat_f32_tensor));
    cache->v = (lcat_f32_tensor *)calloc((size_t)num_layers, sizeof(lcat_f32_tensor));
    if (!cache->k || !cache->v) { lcat_dit_cache_free(cache); return 0; }
    cache->num_layers = num_layers;
    cache->cond_len = cond_len;
    cache->dtype = dtype;
    cache->dim = LCAT_DIT_DIM;
    cache->scratch_layer = -1;
    if (dtype != LCAT_DIT_CACHE_F32 && cond_len > 0) {
        const size_t rows = (size_t)num_layers * (size_t)cond_len;
        const size_t qbytes = dtype == LCAT_DIT_CACHE_I4
                                  ? rows * (size_t)LCAT_DIT_DIM / 2
                              : dtype == LCAT_DIT_CACHE_BF16
                                  ? rows * (size_t)LCAT_DIT_DIM * 2
                                  : rows * (size_t)LCAT_DIT_DIM;
        if (dtype == LCAT_DIT_CACHE_BF16) {
            /* Pin BF16 LongCatCache host memory so self_attn_bf16_dev can overlap
             * 24 GB/s async H2D DMA on g_copy_stream with QKV+LoRA+RoPE compute. */
            const char *pe = getenv("LCAT_COND_PINNED");
            if (!(pe && (!strcmp(pe, "0") || !strcmp(pe, "off")))) {
                if (!g_cond_pin_busy) {
                    if (qbytes > g_cond_pin_cap) {
                        cond_pin_pool_free();
                        g_cond_pin_k = (int8_t *)lcat_cuda_host_alloc_pinned(qbytes);
                        g_cond_pin_v = g_cond_pin_k
                            ? (int8_t *)lcat_cuda_host_alloc_pinned(qbytes) : NULL;
                        if (g_cond_pin_k && g_cond_pin_v) {
                            g_cond_pin_cap = qbytes;
                        } else {
                            lcat_cuda_host_free_pinned(g_cond_pin_k);
                            lcat_cuda_host_free_pinned(g_cond_pin_v);
                            g_cond_pin_k = g_cond_pin_v = NULL;
                            g_cond_pin_cap = 0;
                        }
                    }
                    if (g_cond_pin_k && g_cond_pin_v) {
                        cache->qk = g_cond_pin_k;
                        cache->qv = g_cond_pin_v;
                        cache->pinned = 2; /* borrowed from persistent pinned pool */
                        g_cond_pin_busy = 1;
                    }
                } else {
                    cache->qk = (int8_t *)lcat_cuda_host_alloc_pinned(qbytes);
                    cache->qv = cache->qk ? (int8_t *)lcat_cuda_host_alloc_pinned(qbytes) : NULL;
                    if (cache->qk && cache->qv) {
                        cache->pinned = 1;
                    } else {
                        lcat_cuda_host_free_pinned(cache->qk);
                        lcat_cuda_host_free_pinned(cache->qv);
                        cache->qk = cache->qv = NULL;
                    }
                }
            }
        }
        if (!cache->qk || !cache->qv) {
            cache->qk = (int8_t *)malloc(qbytes);
            cache->qv = (int8_t *)malloc(qbytes);
        }
        if (!cache->qk || !cache->qv) {
            lcat_dit_cache_free(cache);
            return 0;
        }
        if (dtype != LCAT_DIT_CACHE_BF16) {
            const size_t nscale = rows * (size_t)cache_row_blocks(LCAT_DIT_DIM);
            cache->scale_k = (float *)malloc(nscale * sizeof(float));
            cache->scale_v = (float *)malloc(nscale * sizeof(float));
            if (!cache->scale_k || !cache->scale_v) {
                lcat_dit_cache_free(cache);
                return 0;
            }
        }
    }
    return 1;
}

int lcat_dit_cache_ready(const lcat_dit_cond_cache *cache, int layer) {
    if (!cache || layer < 0 || layer >= cache->num_layers) return 0;
    if (cache->dtype == LCAT_DIT_CACHE_F32)
        return cache->k && cache->k[layer].data != NULL;
    if (cache->dtype == LCAT_DIT_CACHE_BF16) return cache->qk != NULL;
    return cache->qk != NULL && cache->scale_k != NULL;
}

int lcat_dit_cache_put(lcat_dit_cond_cache *cache, int layer,
                       lcat_f32_tensor *k, lcat_f32_tensor *v) {
    if (!cache || !k || !v || !k->data || !v->data) return 0;
    if (layer < 0 || layer >= cache->num_layers) return 0;
    if (cache->dtype == LCAT_DIT_CACHE_F32) {
        if (cache->k[layer].data) {
            lcat_f32_free(&cache->k[layer]);
            lcat_f32_free(&cache->v[layer]);
        }
        cache->k[layer] = *k;
        cache->v[layer] = *v;
        memset(k, 0, sizeof(*k));
        memset(v, 0, sizeof(*v));
        return 1;
    }
    if (!cache->qk || !cache->qv) return 0;
    if (cache->dtype == LCAT_DIT_CACHE_BF16) {
        const size_t base = (size_t)layer * (size_t)cache->cond_len *
                            (size_t)LCAT_DIT_DIM;
        const size_t n = (size_t)cache->cond_len * (size_t)LCAT_DIT_DIM;
        cache_bf16_store(k->data, (uint16_t *)cache->qk + base, n);
        cache_bf16_store(v->data, (uint16_t *)cache->qv + base, n);
        lcat_f32_free(k);
        lcat_f32_free(v);
        if (cache->scratch_layer == layer) cache->scratch_layer = -1;
        return 1;
    }
    {
        const size_t rows = (size_t)cache->cond_len;
        const size_t base_q = (size_t)layer * rows * (size_t)LCAT_DIT_DIM /
                              (cache->dtype == LCAT_DIT_CACHE_I4 ? 2u : 1u);
        const size_t base_s = (size_t)layer * rows *
                              (size_t)cache_row_blocks(LCAT_DIT_DIM);
        cache_quantize(k->data, cache->cond_len, LCAT_DIT_DIM, cache->dtype,
                       cache->qk + base_q, cache->scale_k + base_s);
        cache_quantize(v->data, cache->cond_len, LCAT_DIT_DIM, cache->dtype,
                       cache->qv + base_q, cache->scale_v + base_s);
    }
    lcat_f32_free(k);
    lcat_f32_free(v);
    if (cache->scratch_layer == layer) cache->scratch_layer = -1;
    return 1;
}

int lcat_dit_cache_get(lcat_dit_cond_cache *cache, int layer,
                       lcat_f32_tensor **k, lcat_f32_tensor **v) {
    if (!cache || !k || !v) return 0;
    if (layer < 0 || layer >= cache->num_layers) return 0;
    if (cache->dtype == LCAT_DIT_CACHE_F32) {
        if (!cache->k[layer].data) return 0;
        *k = &cache->k[layer];
        *v = &cache->v[layer];
        return 1;
    }
    if (!cache->qk || !cache->qv) return 0;
    if (cache->scratch_layer != layer) {
        const int rows = cache->cond_len;
        const size_t row_elems = (size_t)LCAT_DIT_DIM;
        const int bf16 = cache->dtype == LCAT_DIT_CACHE_BF16;
        /* byte offset of this layer inside qk/qv */
        size_t base_q = (size_t)layer * (size_t)rows * row_elems;
        if (cache->dtype == LCAT_DIT_CACHE_I4) base_q /= 2u;
        else if (bf16) base_q *= 2u;
        const size_t base_s = (size_t)layer * (size_t)rows *
                              (size_t)cache_row_blocks(LCAT_DIT_DIM);
        lcat_f32_tensor *dst[2] = {&cache->scratch_k, &cache->scratch_v};
        const int8_t *src_q[2] = {cache->qk + base_q, cache->qv + base_q};
        const float *src_s[2] = {
            bf16 ? NULL : cache->scale_k + base_s,
            bf16 ? NULL : cache->scale_v + base_s};
        for (int i = 0; i < 2; ++i) {
            lcat_f32_tensor *t = dst[i];
            if (t->data && (size_t)t->shape[0] * (size_t)t->shape[1] !=
                               (size_t)rows * row_elems) {
                lcat_f32_free(t);
            }
            if (!t->data) {
                t->ndim = 2;
                t->shape[0] = rows;
                t->shape[1] = LCAT_DIT_DIM;
                t->data = (float *)malloc((size_t)rows * row_elems *
                                          sizeof(float));
                if (!t->data) return 0;
            }
            cache_dequantize(src_q[i], src_s[i], rows, LCAT_DIT_DIM,
                             cache->dtype, t->data);
            /* the consumer expects [cond_len, heads, head_dim] */
            t->ndim = 3;
            t->shape[0] = cache->cond_len;
            t->shape[1] = LCAT_DIT_HEADS;
            t->shape[2] = LCAT_DIT_HEAD_DIM;
        }
        cache->scratch_layer = layer;
    }
    *k = &cache->scratch_k;
    *v = &cache->scratch_v;
    return 1;
}

int lcat_dit_cache_get_bf16(const lcat_dit_cond_cache *cache, int layer,
                            const uint16_t **k, const uint16_t **v) {
    if (!cache || !k || !v || cache->dtype != LCAT_DIT_CACHE_BF16) return 0;
    if (layer < 0 || layer >= cache->num_layers) return 0;
    if (!cache->qk || !cache->qv) return 0;
    const size_t base = (size_t)layer * (size_t)cache->cond_len *
                        (size_t)LCAT_DIT_DIM;
    *k = (const uint16_t *)cache->qk + base;
    *v = (const uint16_t *)cache->qv + base;
    return 1;
}

void lcat_dit_cache_free(lcat_dit_cond_cache *cache) {
    if (!cache) return;
    if (cache->k && cache->v) {
        for (int i = 0; i < cache->num_layers; ++i) {
            lcat_f32_free(&cache->k[i]);
            lcat_f32_free(&cache->v[i]);
        }
    }
    free(cache->k); free(cache->v);
    if (cache->pinned == 2) {
        lcat_cuda_copy_stream_sync();
        g_cond_pin_busy = 0;
    } else if (cache->pinned == 1) {
        lcat_cuda_copy_stream_sync();
        lcat_cuda_host_free_pinned(cache->qk);
        lcat_cuda_host_free_pinned(cache->qv);
    } else {
        free(cache->qk); free(cache->qv);
    }
    free(cache->scale_k); free(cache->scale_v);
    lcat_f32_free(&cache->scratch_k);
    lcat_f32_free(&cache->scratch_v);
    memset(cache, 0, sizeof(*cache));
}

/* M8s: device-resident activation handoff between the per-block device chains.
 *
 * self-attention, text cross-attention and the FFN all read and write the same
 * noise activation, and each used to upload it on entry and download it on
 * exit.  At 36864 tokens one hop is 1.2 GB, and LCAT_XFER_STAT measured 3.4 GB
 * per block for three chains.  Passing the buffer from chain to chain removes
 * the intermediate hops: the activation is uploaded once and downloaded once.
 *
 *   ptr   in: an already-resident activation to consume (no upload), or NULL
 *         out: the resident activation left behind when keep is set
 *   keep  in: leave the result on the device instead of downloading it
 *
 * A chain that receives `ptr` owns it from then on: it frees the buffer unless
 * it hands it on again. */
typedef struct {
    float *ptr;
    int keep;
    int is_bf16;   /* C-1: 1 when ptr points to [rows, D] __nv_bfloat16 */
} lcat_dev_act;

static int dit_bf16_act_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_DIT_BF16_ACT");
        const char *ae = getenv("LCAT_DIT_ATTN");
        const char *ge = getenv("LCAT_DIT_GEMM");
        if (e && (!strcmp(e, "0") || !strcmp(e, "off"))) v = 0;
        else if ((ae && (!strcmp(ae, "f32") || !strcmp(ae, "0"))) ||
                 (ge && (!strcmp(ge, "f32") || !strcmp(ge, "0")))) v = 0;
        else v = 1;
    }
    return v;
}

static uint16_t dit_f32_to_bf16_rn(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)((u + bias) >> 16);
}

static float dit_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static int dev_upload_bf16_from_f32(void *d_bf16, const float *host_f32, size_t n) {
    if (!d_bf16 || !host_f32 || !n) return 0;
    if (n <= 65536u) {
        uint16_t *tmp = (uint16_t *)malloc(n * sizeof(uint16_t));
        if (!tmp) return 0;
        for (size_t i = 0; i < n; ++i) tmp[i] = dit_f32_to_bf16_rn(host_f32[i]);
        int ok = lcat_cuda_dev_upload_bytes(d_bf16, tmp, n * sizeof(uint16_t));
        free(tmp);
        return ok;
    }
    const size_t chunk = 4u * 1024u * 1024u; /* 16 MB F32 staging */
    size_t stage_n = n < chunk ? n : chunk;
    float *d_stage = lcat_cuda_dev_alloc(stage_n);
    if (!d_stage) return 0;
    int ok = 1;
    uint16_t *dst = (uint16_t *)d_bf16;
    for (size_t off = 0; off < n && ok; off += stage_n) {
        size_t cnt = (n - off) < stage_n ? (n - off) : stage_n;
        ok = lcat_cuda_dev_upload(d_stage, host_f32 + off, cnt) &&
             lcat_cuda_dev_cast_bf16(dst + off, d_stage, cnt);
    }
    lcat_cuda_dev_free(d_stage);
    return ok;
}

static int dev_download_f32_from_bf16(float *host_f32, const void *d_bf16, size_t n) {
    if (!host_f32 || !d_bf16 || !n) return 0;
    if (n <= 65536u) {
        uint16_t *tmp = (uint16_t *)malloc(n * sizeof(uint16_t));
        if (!tmp) return 0;
        int ok = lcat_cuda_dev_download_bytes(tmp, d_bf16, n * sizeof(uint16_t));
        if (ok) {
            for (size_t i = 0; i < n; ++i) host_f32[i] = dit_bf16_to_f32(tmp[i]);
        }
        free(tmp);
        return ok;
    }
    const size_t chunk = 4u * 1024u * 1024u; /* 16 MB F32 staging */
    size_t stage_n = n < chunk ? n : chunk;
    float *d_stage = lcat_cuda_dev_alloc(stage_n);
    if (!d_stage) return 0;
    int ok = 1;
    const uint16_t *src = (const uint16_t *)d_bf16;
    for (size_t off = 0; off < n && ok; off += stage_n) {
        size_t cnt = (n - off) < stage_n ? (n - off) : stage_n;
        ok = lcat_cuda_dev_widen_bf16(d_stage, src + off, cnt) &&
             lcat_cuda_dev_download(host_f32 + off, d_stage, cnt);
    }
    lcat_cuda_dev_free(d_stage);
    return ok;
}

static int dev_act_pull_to_host(float *host_dst, lcat_dev_act *act, size_t elems) {
    if (!act || !act->ptr) return 1;
    int ok = act->is_bf16
        ? dev_download_f32_from_bf16(host_dst, act->ptr, elems)
        : lcat_cuda_dev_download(host_dst, act->ptr, elems);
    lcat_cuda_dev_free(act->ptr);
    act->ptr = NULL;
    act->is_bf16 = 0;
    return ok;
}

static int dev_act_prep_bf16(const void *x_bf16, int64_t rows, int64_t k,
                             void *scratch_i8, float *xs) {
    if (dit_i8_enabled() && xs)
        return lcat_cuda_dev_rotquant_bf16(x_bf16, rows, k, scratch_i8, xs);
    return 1; /* already BF16: zero cast needed */
}

static int dev_linear_prepped_bf16(const void *a_src, int64_t rows, int64_t k,
                                   void *w_bf16, const void *w_i8,
                                   const float *w_scale, int64_t n,
                                   const float *bias, float *xs,
                                   void *out_bf16) {
    if (w_i8 && w_scale && dit_i8_enabled()) {
        static int fused = -1;
        if (fused < 0) {
            const char *e = getenv("LCAT_I8_FUSED");
            fused = !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
        }
        if (fused)
            return lcat_cuda_dev_gemm_i8_mma_fused_bf16(
                a_src, rows, k, w_i8, n, xs, w_scale, bias, out_bf16);
        void *acc = lcat_cuda_dev_alloc_bytes((size_t)rows * (size_t)n * sizeof(int32_t));
        if (!acc) return 0;
        int ok = lcat_cuda_dev_gemm_i8_mma(a_src, rows, k, w_i8, n, acc) &&
                 lcat_cuda_dev_scale_i32_bf16(acc, xs, w_scale, bias, rows, n, out_bf16);
        lcat_cuda_dev_free((float *)acc);
        return ok;
    }
    return lcat_cuda_dev_gemm_bf16_out(a_src, rows, k, w_bf16, n, bias, out_bf16);
}

static int dit_i8_fused_lora_ok(void) {
    static int v = -1;
    if (v < 0) {
        const char *ef = getenv("LCAT_I8_FUSED");
        const char *em = getenv("LCAT_I8MMA");
        int f_ok = !(ef && (!strcmp(ef, "0") || !strcmp(ef, "off")));
        int m_ok = !(em && (!strcmp(em, "0") || !strcmp(em, "off")));
        v = (f_ok && m_ok) ? 1 : 0;
    }
    return v;
}

static int dev_linear_prepped_bf16_lora(const void *a_src, int64_t rows, int64_t k,
                                        void *w_bf16, const void *w_i8,
                                        const float *w_scale, int64_t n,
                                        const float *bias, float *xs,
                                        const void *lora_h, int64_t lora_ld_h,
                                        const void *lora_up, int64_t lora_rank,
                                        void *out_bf16) {
    if (lora_h && lora_up && w_i8 && w_scale && dit_i8_enabled() &&
        dit_i8_fused_lora_ok()) {
        return lcat_cuda_dev_gemm_i8_mma_fused_bf16_lora(
            a_src, rows, k, w_i8, n, xs, w_scale, bias,
            lora_h, lora_ld_h, lora_up, lora_rank, out_bf16);
    }
    return dev_linear_prepped_bf16(a_src, rows, k, w_bf16, w_i8, w_scale,
                                   n, bias, xs, out_bf16);
}

static int dev_linear_bf16(const void *x_bf16, int64_t rows, int64_t k,
                           void *w_bf16, const void *w_i8,
                           const float *w_scale, int64_t n,
                           const float *bias, void *out_bf16,
                           void *scratch_i8) {
    if (w_i8 && w_scale && dit_i8_enabled()) {
        float *axs = dev_xs(rows);
        if (!axs) return 0;
        return dev_act_prep_bf16(x_bf16, rows, k, scratch_i8, axs) &&
               dev_linear_prepped_bf16(scratch_i8, rows, k, NULL, w_i8, w_scale,
                                       n, bias, axs, out_bf16);
    }
    return lcat_cuda_dev_gemm_bf16_out(x_bf16, rows, k, w_bf16, n, bias, out_bf16);
}

static int dev_linear_bf16_lora(const void *x_bf16, int64_t rows, int64_t k,
                                void *w_bf16, const void *w_i8,
                                const float *w_scale, int64_t n,
                                const float *bias, void *out_bf16,
                                void *scratch_i8,
                                const lcat_lora_ctx *lora, int layer,
                                lcat_lora_module_id mod, int has_lora,
                                char *error, size_t size) {
    if (has_lora && w_i8 && w_scale && dit_i8_enabled() &&
        dit_i8_fused_lora_ok()) {
        const void *lh = NULL, *lup = NULL;
        int64_t lld = 0, lrank = 0;
        int prc = lcat_lora_prep_group_bf16(lora, layer, &mod, 1, x_bf16, rows,
                                            &lh, &lld, &lrank, &lup, error, size);
        if (prc < 0) return 0;
        if (prc == 1) {
            float *axs = dev_xs(rows);
            if (!axs) return 0;
            return dev_act_prep_bf16(x_bf16, rows, k, scratch_i8, axs) &&
                   dev_linear_prepped_bf16_lora(scratch_i8, rows, k, NULL, w_i8,
                                                w_scale, n, bias, axs,
                                                lh, lld, lup, lrank, out_bf16);
        }
    }
    if (!dev_linear_bf16(x_bf16, rows, k, w_bf16, w_i8, w_scale, n, bias,
                         out_bf16, scratch_i8))
        return 0;
    if (has_lora)
        return lcat_lora_delta_dev_bf16_io(lora, layer, mod, x_bf16, rows,
                                           out_bf16, error, size);
    return 1;
}

static int lora_group2_bf16(const lcat_lora_ctx *lora, int layer,
                            lcat_lora_module_id m0, lcat_lora_module_id m1,
                            const void *x_bf16, int64_t rows,
                            void *o0, void *o1, char *error, size_t size) {
    if (!lora || lora->active < 0) return 1;
    return lcat_lora_delta_dev_bf16_io(lora, layer, m0, x_bf16, rows, o0, error, size) &&
           lcat_lora_delta_dev_bf16_io(lora, layer, m1, x_bf16, rows, o1, error, size);
}

static int lora_group3_bf16(const lcat_lora_ctx *lora, int layer,
                            lcat_lora_module_id m0, lcat_lora_module_id m1,
                            lcat_lora_module_id m2, const void *x_bf16,
                            int64_t rows, void *o0, void *o1, void *o2,
                            char *error, size_t size) {
    if (!lora || lora->active < 0) return 1;
    return lcat_lora_delta_dev_bf16_io(lora, layer, m0, x_bf16, rows, o0, error, size) &&
           lcat_lora_delta_dev_bf16_io(lora, layer, m1, x_bf16, rows, o1, error, size) &&
           lcat_lora_delta_dev_bf16_io(lora, layer, m2, x_bf16, rows, o2, error, size);
}

/* M8s: fused LayerNorm + adaLN + SwiGLU FFN, entirely device-resident.
 *
 * block_two_stream used to materialise the normalised activation on the host
 * (lcat_cuda_layernorm_f32 then lcat_cuda_affine_f32) and hand the result to
 * ffn_dev_run, which uploaded it again.  At 36864 tokens that is three 604 MB
 * transfers plus two host-visible kernel round trips, measured at 332 ms per
 * block -- the largest single line item in the "rest" bucket.  Folding the two
 * norms into the FFN chain leaves x on the device for the whole sub-chain.
 *
 * Numerically this is the same op sequence the device path already ran, only
 * without the host hop, so results stay bit-identical. */
static int ffn_dev_run_normed_bf16(lcat_f32_tensor *x, lcat_dev_act *act,
                                   const float *ln_gain, const float *ln_bias,
                                   const float *ada_scale, const float *ada_shift,
                                   const float *gate, const float *d_mod_in,
                                   int chunk,
                                   const lcat_dev_weights *dw, int64_t ffn,
                                   const lcat_lora_ctx *lora, int layer,
                                   char *error, size_t size) {
    const int64_t rows = x->shape[0];
    if (rows <= 0) return 0;
    const int64_t blk = chunk > 0 && chunk < rows ? chunk : rows;
    const int use_i8_w13 = dit_i8_enabled() && dw->i8[8] && dw->sc[8] && dw->i8[10] && dw->sc[10];
    const int use_i8_w2 = dit_i8_enabled() && dw->i8[9] && dw->sc[9];
    const int has_lora = (!g_dit_nolora && lora && lora->active >= 0);
    const int need_g16 = !use_i8_w2 || has_lora;
    const int need_scratch = use_i8_w13 || use_i8_w2;

    void *d_x = NULL, *d_nm = NULL, *d_h1 = NULL, *d_h3 = NULL, *d_g16 = NULL;
    void *d_f = NULL, *d_scratch = NULL;
    float *d_gate_own = NULL, *d_scale_own = NULL, *d_shift_own = NULL;
    const float *d_gate = NULL, *d_scale = NULL, *d_shift = NULL;
    float *d_gain = NULL, *d_bias = NULL;
    int ok = 0, own_x = 1, free_x = 1;

    if (act && act->ptr && act->is_bf16) {
        d_x = act->ptr; act->ptr = NULL; act->is_bf16 = 0; own_x = 0;
    } else if (act && act->ptr) {
        /* Defensive: convert incoming F32 handoff to BF16 once. */
        d_x = lcat_cuda_dev_alloc_bytes((size_t)rows * LCAT_DIT_DIM * 2);
        if (!d_x || !lcat_cuda_dev_cast_bf16(d_x, act->ptr, (size_t)rows * LCAT_DIT_DIM)) {
            lcat_cuda_dev_free(act->ptr); act->ptr = NULL;
            failf(error, size, "ffn bf16: cast incoming x"); goto done;
        }
        lcat_cuda_dev_free(act->ptr); act->ptr = NULL; own_x = 0;
    } else {
        d_x = lcat_cuda_dev_alloc_bytes((size_t)rows * LCAT_DIT_DIM * 2);
    }
    const int need_nm = !use_i8_w13 || has_lora;
    if (need_nm) d_nm = lcat_cuda_dev_alloc_bytes((size_t)(use_i8_w13 ? blk : rows) * LCAT_DIT_DIM * 2);
    if (d_mod_in) {
        d_shift = d_mod_in + 3 * LCAT_DIT_DIM;
        d_scale = d_mod_in + 4 * LCAT_DIT_DIM;
        d_gate  = d_mod_in + 5 * LCAT_DIT_DIM;
    } else {
        d_gate_own = lcat_cuda_dev_alloc((size_t)LCAT_DIT_DIM);
        d_scale_own = lcat_cuda_dev_alloc((size_t)LCAT_DIT_DIM);
        d_shift_own = lcat_cuda_dev_alloc((size_t)LCAT_DIT_DIM);
        d_gate = d_gate_own; d_scale = d_scale_own; d_shift = d_shift_own;
    }
    d_h1 = lcat_cuda_dev_alloc_bytes((size_t)blk * (size_t)ffn * 2);
    d_h3 = lcat_cuda_dev_alloc_bytes((size_t)blk * (size_t)ffn * 2);
    if (need_g16) d_g16 = lcat_cuda_dev_alloc_bytes((size_t)blk * (size_t)ffn * 2);
    d_f = lcat_cuda_dev_alloc_bytes((size_t)blk * LCAT_DIT_DIM * 2);
    if (need_scratch) d_scratch = lcat_cuda_dev_alloc_bytes((size_t)blk * (size_t)ffn);
    if (!d_x || (need_nm && !d_nm) || !d_gate || !d_scale || !d_shift || !d_h1 || !d_h3 ||
        !d_f || (need_g16 && !d_g16) || (need_scratch && !d_scratch)) {
        failf(error, size, "ffn bf16: device OOM"); goto done;
    }
    if (ln_gain && ln_bias) {
        d_gain = lcat_cuda_dev_alloc((size_t)LCAT_DIT_DIM);
        d_bias = lcat_cuda_dev_alloc((size_t)LCAT_DIT_DIM);
        if (!d_gain || !d_bias) { failf(error, size, "ffn bf16: OOM norm"); goto done; }
    }
    if ((own_x && !dev_upload_bf16_from_f32(d_x, x->data, (size_t)rows * LCAT_DIT_DIM)) ||
        (d_gate_own && !lcat_cuda_dev_upload(d_gate_own, gate, (size_t)LCAT_DIT_DIM)) ||
        (d_scale_own && !lcat_cuda_dev_upload(d_scale_own, ada_scale, (size_t)LCAT_DIT_DIM)) ||
        (d_shift_own && !lcat_cuda_dev_upload(d_shift_own, ada_shift, (size_t)LCAT_DIT_DIM)) ||
        (d_gain && !lcat_cuda_dev_upload(d_gain, ln_gain, (size_t)LCAT_DIT_DIM)) ||
        (d_bias && !lcat_cuda_dev_upload(d_bias, ln_bias, (size_t)LCAT_DIT_DIM))) {
        failf(error, size, "ffn bf16 upload: %s", lcat_cuda_last_error()); goto done;
    }
    if (!use_i8_w13 &&
        !lcat_cuda_dev_layernorm_affine_bf16(d_x, d_gain, d_bias, d_scale, d_shift,
                                             rows, LCAT_DIT_DIM, d_nm)) {
        failf(error, size, "ffn bf16 norm: %s", lcat_cuda_last_error()); goto done;
    }
    for (int64_t start = 0; start < rows; start += blk) {
        const int64_t count = rows - start < blk ? rows - start : blk;
        const uint16_t *xs = use_i8_w13
            ? (const uint16_t *)d_nm
            : ((const uint16_t *)d_nm + start * LCAT_DIT_DIM);
        uint16_t *ys = (uint16_t *)d_x + start * LCAT_DIT_DIM;
        float *axs = use_i8_w13 || use_i8_w2 ? dev_xs(count) : NULL;
        if ((use_i8_w13 || use_i8_w2) && !axs) {
            failf(error, size, "ffn bf16: xs OOM"); goto done;
        }
        const void *a13 = use_i8_w13 ? d_scratch : (const void *)xs;
        if (use_i8_w13 && !lcat_cuda_dev_layernorm_affine_rotquant_bf16(
                              ys, d_gain, d_bias, d_scale, d_shift, count,
                              LCAT_DIT_DIM, d_scratch, axs,
                              has_lora ? d_nm : NULL)) {
            failf(error, size, "ffn bf16 norm_rq: %s", lcat_cuda_last_error()); goto done;
        }
        {
            const void *lh13 = NULL, *ups13[2] = {NULL, NULL};
            int64_t lld13 = 0, lrank13 = 0;
            int fused13 = 0;
            if (has_lora && use_i8_w13 && dit_i8_fused_lora_ok()) {
                static const lcat_lora_module_id m13[2] = { LCAT_LORA_FFN_W1, LCAT_LORA_FFN_W3 };
                int prc = lcat_lora_prep_group_bf16(lora, layer, m13, 2, xs, count,
                                                    &lh13, &lld13, &lrank13, ups13, error, size);
                if (prc < 0) goto done;
                fused13 = (prc == 1);
            }
            const void *lh1 = lh13;
            const void *lh3 = lh13 ? ((const uint16_t *)lh13 + lrank13) : NULL;
            if (!dev_linear_prepped_bf16_lora(a13, count, LCAT_DIT_DIM, dw->w1, dw->i8[8],
                                              dw->sc[8], ffn, NULL, axs,
                                              lh1, lld13, ups13[0], lrank13, d_h1) ||
                !dev_linear_prepped_bf16_lora(a13, count, LCAT_DIT_DIM, dw->w3, dw->i8[10],
                                              dw->sc[10], ffn, NULL, axs,
                                              lh3, lld13, ups13[1], lrank13, d_h3) ||
                (has_lora && !fused13 &&
                 !lora_group2_bf16(lora, layer, LCAT_LORA_FFN_W1,
                                   LCAT_LORA_FFN_W3, xs, count,
                                   d_h1, d_h3, error, size))) {
                failf(error, size, "ffn bf16 w13: %s", lcat_cuda_last_error()); goto done;
            }
        }
        if (use_i8_w2) {
            if (!lcat_cuda_dev_swiglu_rotquant_bf16(d_h1, d_h3, count, ffn,
                                                    d_scratch, axs,
                                                    has_lora ? d_g16 : NULL)) {
                failf(error, size, "ffn bf16 swiglu_rq: %s", lcat_cuda_last_error()); goto done;
            }
            const void *lh2 = NULL, *up2 = NULL;
            int64_t lld2 = 0, lrank2 = 0;
            int fused2 = 0;
            if (has_lora && dit_i8_fused_lora_ok()) {
                static const lcat_lora_module_id m2 = LCAT_LORA_FFN_W2;
                int prc = lcat_lora_prep_group_bf16(lora, layer, &m2, 1, d_g16, count,
                                                    &lh2, &lld2, &lrank2, &up2, error, size);
                if (prc < 0) goto done;
                fused2 = (prc == 1);
            }
            if (!dev_linear_prepped_bf16_lora(d_scratch, count, ffn, NULL, dw->i8[9],
                                              dw->sc[9], LCAT_DIT_DIM, NULL, axs,
                                              lh2, lld2, up2, lrank2, d_f) ||
                (has_lora && !fused2 &&
                 !lcat_lora_delta_dev_bf16_io(lora, layer,
                                              LCAT_LORA_FFN_W2, d_g16,
                                              count, d_f, error, size))) {
                failf(error, size, "ffn bf16 w2 i8: %s", lcat_cuda_last_error()); goto done;
            }
        } else {
            if (!lcat_cuda_dev_silu_mul_bf16_io(d_h1, d_h3, count * ffn, d_g16) ||
                !lcat_cuda_dev_gemm_bf16_out(d_g16, count, ffn, dw->w2,
                                             LCAT_DIT_DIM, NULL, d_f) ||
                (has_lora && !lcat_lora_delta_dev_bf16_io(lora, layer,
                                                          LCAT_LORA_FFN_W2, d_g16,
                                                          count, d_f, error, size))) {
                failf(error, size, "ffn bf16 w2: %s", lcat_cuda_last_error()); goto done;
            }
        }
        if (!lcat_cuda_dev_gated_residual_bf16(ys, d_f, d_gate,
                                               count * LCAT_DIT_DIM, LCAT_DIT_DIM)) {
            failf(error, size, "ffn bf16 gate: %s", lcat_cuda_last_error()); goto done;
        }
    }
    if ((!(act && act->keep) || g_dit_fine) && !lcat_cuda_dev_sync()) {
        failf(error, size, "ffn bf16 sync: %s", lcat_cuda_last_error()); goto done;
    }
    if (act && act->keep) {
        act->ptr = (float *)d_x;
        act->is_bf16 = 1;
        free_x = 0;
    } else if (!dev_download_f32_from_bf16(x->data, d_x, (size_t)rows * LCAT_DIT_DIM)) {
        failf(error, size, "ffn bf16 download: %s", lcat_cuda_last_error()); goto done;
    }
    ok = 1;
done:
    if (free_x) lcat_cuda_dev_free((float *)d_x);
    lcat_cuda_dev_free((float *)d_nm);
    lcat_cuda_dev_free(d_gate_own); lcat_cuda_dev_free(d_scale_own);
    lcat_cuda_dev_free(d_shift_own); lcat_cuda_dev_free(d_gain);
    lcat_cuda_dev_free(d_bias);
    lcat_cuda_dev_free((float *)d_h1); lcat_cuda_dev_free((float *)d_h3);
    lcat_cuda_dev_free((float *)d_g16); lcat_cuda_dev_free((float *)d_f);
    lcat_cuda_dev_free((float *)d_scratch);
    return ok;
}

static int ffn_dev_run_normed(lcat_f32_tensor *x, lcat_dev_act *act,
                              const float *ln_gain, const float *ln_bias,
                              const float *ada_scale, const float *ada_shift,
                              const float *gate, const float *d_mod_in,
                              int chunk,
                              const lcat_dev_weights *dw, int64_t ffn,
                              const lcat_lora_ctx *lora, int layer,
                              char *error, size_t size) {
    if (dit_bf16_act_enabled())
        return ffn_dev_run_normed_bf16(x, act, ln_gain, ln_bias, ada_scale,
                                       ada_shift, gate, d_mod_in, chunk, dw,
                                       ffn, lora, layer, error, size);
    const int64_t rows = x->shape[0];
    if (rows <= 0) return 0;
    const int64_t blk = chunk > 0 && chunk < rows ? chunk : rows;
    /* M9i: with the bypass LoRA folded into the weights there is no W2 delta,
     * so the swiglu result is only ever consumed as the w2 GEMM's bf16 input.
     * It can then be rounded in the silu kernel itself and d_g -- 1.58 GB at
     * the production width -- is never allocated.  A live W2 delta still needs
     * the f32 copy, so that case keeps the old chain. */
    /* C-4: fused SwiGLU + rotquant eliminates F32 d_g completely on the W8A8
     * path (emits half-size d_g_bf16 only when bypass LoRA W2 is active, which
     * also skips lora_cast_fill's F32->BF16 pass). */
    const int use_i8_w2 = dit_i8_enabled() && dw->i8[9] && dw->sc[9];
    const int has_lora = (!g_dit_nolora && lora && lora->active >= 0);
    const int need_g32 = !use_i8_w2 && has_lora;
    const int need_g16 = use_i8_w2 && has_lora;
    float *d_x = NULL, *d_nm = NULL, *d_gate = NULL, *d_scale = NULL;
    float *d_shift = NULL, *d_gain = NULL, *d_bias = NULL;
    float *d_h1 = NULL, *d_h3 = NULL, *d_g = NULL, *d_f = NULL;
    void *d_g_bf16 = NULL;
    void *d_scratch = NULL;
    int ok = 0;
    int own_x = 1;   /* M8s: borrow the incoming activation when handed one */
    int free_x = 1;

    /* take ownership of the handed-off activation: the caller's slot is
     * cleared so a later keep=0 free cannot double-release it */
    if (act && act->ptr) { d_x = act->ptr; act->ptr = NULL; own_x = 0; }
    else d_x = lcat_cuda_dev_alloc((size_t)rows * LCAT_DIT_DIM);
    d_nm = lcat_cuda_dev_alloc((size_t)rows * LCAT_DIT_DIM);
    d_gate = lcat_cuda_dev_alloc((size_t)LCAT_DIT_DIM);
    d_scale = lcat_cuda_dev_alloc((size_t)LCAT_DIT_DIM);
    d_shift = lcat_cuda_dev_alloc((size_t)LCAT_DIT_DIM);
    d_h1 = lcat_cuda_dev_alloc((size_t)blk * ffn);
    d_h3 = lcat_cuda_dev_alloc((size_t)blk * ffn);
    if (need_g32) d_g = lcat_cuda_dev_alloc((size_t)blk * ffn);
    if (need_g16) d_g_bf16 = lcat_cuda_dev_alloc_bytes((size_t)blk * (size_t)ffn * 2);
    d_f = lcat_cuda_dev_alloc((size_t)blk * LCAT_DIT_DIM);
    d_scratch = lcat_cuda_dev_alloc_bytes((size_t)blk * (size_t)ffn * 2);
    if (!d_x || !d_nm || !d_gate || !d_scale || !d_shift || !d_h1 || !d_h3 ||
        !d_f || !d_scratch || (need_g32 && !d_g) || (need_g16 && !d_g_bf16)) {
        failf(error, size, "ffn dev(normed): device OOM");
        goto done;
    }
    if (ln_gain && ln_bias) {
        d_gain = lcat_cuda_dev_alloc((size_t)LCAT_DIT_DIM);
        d_bias = lcat_cuda_dev_alloc((size_t)LCAT_DIT_DIM);
        if (!d_gain || !d_bias) { failf(error, size, "ffn dev(normed): OOM norm"); goto done; }
    }
    if ((own_x && !lcat_cuda_dev_upload(d_x, x->data, (size_t)rows * LCAT_DIT_DIM)) ||
        !lcat_cuda_dev_upload(d_gate, gate, (size_t)LCAT_DIT_DIM) ||
        !lcat_cuda_dev_upload(d_scale, ada_scale, (size_t)LCAT_DIT_DIM) ||
        !lcat_cuda_dev_upload(d_shift, ada_shift, (size_t)LCAT_DIT_DIM) ||
        (d_gain && !lcat_cuda_dev_upload(d_gain, ln_gain, (size_t)LCAT_DIT_DIM)) ||
        (d_bias && !lcat_cuda_dev_upload(d_bias, ln_bias, (size_t)LCAT_DIT_DIM))) {
        failf(error, size, "ffn dev(normed) upload: %s", lcat_cuda_last_error());
        goto done;
    }
    /* C-4: fused norm2 + adaLN2 in one HBM pass. */
    if (!lcat_cuda_dev_layernorm_affine(d_x, d_gain, d_bias, d_scale, d_shift,
                                        rows, LCAT_DIT_DIM, d_nm)) {
        failf(error, size, "ffn dev(normed) norm: %s", lcat_cuda_last_error());
        goto done;
    }
    for (int64_t start = 0; start < rows; start += blk) {
        const int64_t count = rows - start < blk ? rows - start : blk;
        const float *xs = d_nm + start * LCAT_DIT_DIM;
        float *ys = d_x + start * LCAT_DIT_DIM;
        /* M9f: w1 and w3 share the same activation, so cast it once.  The
         * scalar cast cost as much as a whole GEMM (4.6 ms per 8192-row
         * chunk), and it was being paid twice.
         * M11h: the same "prepare once" split serves the W8A8 path -- the
         * activation is rotated and quantised once and feeds both products. */
        float *axs = dev_xs(count);
        if (!axs || !dev_act_prep(xs, count, LCAT_DIT_DIM, d_scratch, axs) ||
            !dev_linear_prepped(d_scratch, count, LCAT_DIT_DIM, dw->w1,
                                dw->i8[8], dw->sc[8], ffn, NULL, axs, d_h1,
                                d_h1) ||
            !dev_linear_prepped(d_scratch, count, LCAT_DIT_DIM, dw->w3,
                                dw->i8[10], dw->sc[10], ffn, NULL, axs, d_h3,
                                d_h3) ||
            (!g_dit_nolora &&
             !lora_group2(lora, layer, LCAT_LORA_FFN_W1, LCAT_LORA_FFN_W3,
                          xs, count, d_h1, d_h3, error, size))) {
            failf(error, size, "ffn dev(normed) compute: %s", lcat_cuda_last_error());
            goto done;
        }
        if (use_i8_w2) {
            if (!lcat_cuda_dev_swiglu_rotquant(d_h1, d_h3, count, ffn,
                                               d_scratch, axs, d_g_bf16) ||
                !dev_linear_prepped(d_scratch, count, ffn, NULL, dw->i8[9],
                                    dw->sc[9], LCAT_DIT_DIM, NULL, axs,
                                    d_f, d_f) ||
                (has_lora &&
                 !lcat_lora_delta_dev_bf16(lora, layer, LCAT_LORA_FFN_W2,
                                           d_g_bf16, count, d_f, error, size))) {
                failf(error, size, "ffn dev(normed) w2 i8: %s",
                      lcat_cuda_last_error());
                goto done;
            }
        } else {
            if ((need_g32
                     ? !lcat_cuda_dev_silu_mul(d_h1, d_h3, count * ffn, d_g)
                     : !lcat_cuda_dev_silu_mul_bf16(d_h1, d_h3, count * ffn,
                                                    d_scratch)) ||
                (need_g32
                     ? !dev_linear(d_g, count, ffn, dw->w2, dw->i8[9], dw->sc[9],
                                   LCAT_DIT_DIM, NULL, d_f, d_scratch)
                     : !lcat_cuda_dev_gemm_bf16(d_scratch, count, ffn, dw->w2,
                                                LCAT_DIT_DIM, NULL, d_f)) ||
                (has_lora &&
                 !lcat_lora_delta_dev(lora, layer, LCAT_LORA_FFN_W2,
                                      d_g, count, d_f, error, size))) {
                failf(error, size, "ffn dev(normed) w2: %s",
                      lcat_cuda_last_error());
                goto done;
            }
        }
        if (!lcat_cuda_dev_gated_residual(ys, d_f, d_gate,
                                          count * LCAT_DIT_DIM, LCAT_DIT_DIM)) {
            failf(error, size, "ffn dev(normed) gate: %s", lcat_cuda_last_error());
            goto done;
        }
    }
    if ((!(act && act->keep) || g_dit_fine) && !lcat_cuda_dev_sync()) {
        failf(error, size, "ffn dev(normed) sync: %s", lcat_cuda_last_error());
        goto done;
    }
    if (act && act->keep) {
        act->ptr = d_x;
        free_x = 0;
    } else if (!lcat_cuda_dev_download(x->data, d_x, (size_t)rows * LCAT_DIT_DIM)) {
        failf(error, size, "ffn dev(normed) download: %s", lcat_cuda_last_error());
        goto done;
    }
    ok = 1;
done:
    if (free_x) lcat_cuda_dev_free(d_x);
    lcat_cuda_dev_free(d_nm);
    lcat_cuda_dev_free(d_gate); lcat_cuda_dev_free(d_scale);
    lcat_cuda_dev_free(d_shift); lcat_cuda_dev_free(d_gain);
    lcat_cuda_dev_free(d_bias);
    lcat_cuda_dev_free(d_h1); lcat_cuda_dev_free(d_h3);
    lcat_cuda_dev_free(d_g); lcat_cuda_dev_free((float *)d_g_bf16);
    lcat_cuda_dev_free(d_f);
    lcat_cuda_dev_free((float *)d_scratch);
    return ok;
}

/* M8e: whether the device-resident chains are enabled (LCAT_DIT_DEV=0 pins the
 * host path, which the numeric tests use as the reference). */
static int dit_dev_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_DIT_DEV");
        v = !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
    }
    return v;
}

/* M11h: run the three device chains' linears as W8A8 int8 against the raw
 * ConvRot payload instead of dequantising it to bf16 first.
 *
 * Off by default until it has been measured end to end: it changes the
 * arithmetic (the activation gets a per-row scale) so it cannot be validated
 * by the mp4 md5 the other rounds used. */
static int dit_i8_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_DIT_I8");
        v = !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
    }
    return v;
}

/* One "x times a ConvRot matrix" for the device chains.
 *
 * Both operand layouts are accepted so the chains never have to know which
 * path is live: pass `w_bf16` (dequantised, [k,n]) or `w_i8` + `w_scale`
 * (raw checkpoint layout, [n,k]).  `scratch` is the caller's per-chunk staging
 * buffer -- bf16 needs rows*k*2 bytes, int8 needs rows*k, so one allocation
 * serves either.  `acc` may alias `out`.
 *
 * Split into prep + product so a caller that feeds two matrices from the same
 * activation (FFN w1/w3) only pays the cast / rotquant once. */
static int dev_act_prep(const float *x, int64_t rows, int64_t k, void *scratch,
                        float *xs) {
    if (dit_i8_enabled() && xs)
        return lcat_cuda_dev_rotquant(x, rows, k, scratch, xs);
    return lcat_cuda_dev_cast_bf16(scratch, x, (size_t)rows * (size_t)k);
}

static int dev_linear_prepped(void *scratch, int64_t rows, int64_t k,
                              void *w_bf16, const void *w_i8,
                              const float *w_scale, int64_t n,
                              const float *bias, float *xs, void *acc,
                              float *out) {
    if (w_i8 && w_scale && dit_i8_enabled()) {
        /* P1-2: fuse the scale+bias writeback into the MMA kernel.  `scratch`
         * is already rotquantised by dev_act_prep, so call the product-level
         * API directly rather than the linear wrapper. */
        static int fused = -1;
        if (fused < 0) {
            const char *e = getenv("LCAT_I8_FUSED");
            fused = !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
        }
        if (fused &&
            !lcat_cuda_dev_gemm_i8_mma_fused(scratch, rows, k, w_i8, n,
                                             xs, w_scale, bias, out)) {
            fprintf(stderr, "dit-i8 fused gemm %lldx%lldx%lld: %s\n",
                    (long long)rows, (long long)k, (long long)n,
                    lcat_cuda_last_error());
            return 0;
        }
        if (fused) return 1;
        if (!lcat_cuda_dev_gemm_i8_mma(scratch, rows, k, w_i8, n, acc)) {
            fprintf(stderr, "dit-i8 gemm %lldx%lldx%lld: %s\n",
                    (long long)rows, (long long)k, (long long)n,
                    lcat_cuda_last_error());
            return 0;
        }
        if (!lcat_cuda_dev_scale_i32(acc, xs, w_scale, bias, rows, n, out)) {
            fprintf(stderr, "dit-i8 scale %lldx%lld: %s\n",
                    (long long)rows, (long long)n, lcat_cuda_last_error());
            return 0;
        }
        return 1;
    }
    return lcat_cuda_dev_gemm_bf16(scratch, rows, k, w_bf16, n, bias, out);
}

/* M8e: text cross-attention chain on the device.
 *
 * norm3 -> q/k/v -> rmsnorm q/k -> attention -> o -> residual is five
 * 511 MB activations crossing PCIe twice each at 31k tokens.  The attention
 * here already runs the F32 kernel, so no tensor-core variant is needed and
 * the whole chain can stay resident.  Returns 0 so the caller can fall back. */
static int cross_attn_bf16_dev(lcat_f32_tensor *x_noise,
                               const lcat_f32_tensor *context,
                               const void *d_ctx_shared_bf16,
                               const lcat_f32_tensor *n3g, const lcat_f32_tensor *n3b,
                               const lcat_f32_tensor *cqw, const lcat_f32_tensor *cqb,
                               const lcat_f32_tensor *ckw, const lcat_f32_tensor *ckb,
                               const lcat_f32_tensor *cvw, const lcat_f32_tensor *cvb,
                               const lcat_f32_tensor *cow, const lcat_f32_tensor *cob,
                               const lcat_f32_tensor *cqn, const lcat_f32_tensor *ckn,
                               const lcat_dit_small_dev *d_small,
                               const lcat_lora_ctx *lora, int layer,
                               const lcat_dev_weights *devw, lcat_dev_act *act,
                               char *error, size_t size) {
    const int64_t rows = x_noise->shape[0], ctx = context->shape[0];
    const int64_t D = LCAT_DIT_DIM, H = LCAT_DIT_HEADS, HD = LCAT_DIT_HEAD_DIM;
    if (rows <= 0 || ctx <= 0 || HD != 128) return 0;

    void *d_x = NULL, *d_fn = NULL, *d_cq = NULL, *d_ctx_own = NULL;
    const void *d_ctx = NULL;
    void *d_ck = NULL, *d_cv = NULL, *scratch = NULL;
    float *d_n3g_own = NULL, *d_n3b_own = NULL, *d_qnw_own = NULL, *d_knw_own = NULL;
    const float *d_n3g = NULL, *d_n3b = NULL, *d_qnw = NULL, *d_knw = NULL;
    void *wq = NULL, *wk = NULL, *wv = NULL, *wo = NULL;
    const void *wq8 = NULL, *wk8 = NULL, *wv8 = NULL, *wo8 = NULL;
    const float *sq8 = NULL, *sk8 = NULL, *sv8 = NULL, *so8 = NULL;
    int ok = 0, own_x = 1, free_x = 1;
    const int use_i8 = dit_i8_enabled();

    if (act && act->ptr && act->is_bf16) {
        d_x = act->ptr; act->ptr = NULL; act->is_bf16 = 0; own_x = 0;
    } else if (act && act->ptr) {
        d_x = lcat_cuda_dev_alloc_bytes((size_t)rows * D * 2);
        if (!d_x || !lcat_cuda_dev_cast_bf16(d_x, act->ptr, (size_t)rows * D)) {
            lcat_cuda_dev_free(act->ptr); act->ptr = NULL;
            failf(error, size, "cross bf16: cast x"); goto done;
        }
        lcat_cuda_dev_free(act->ptr); act->ptr = NULL; own_x = 0;
    } else {
        d_x = lcat_cuda_dev_alloc_bytes((size_t)rows * D * 2);
    }
    /* Non-overlapping BF16 aliases: d_qn=d_cq, d_att=d_fn, d_o=d_cq, d_kn=d_ck. */
    const void *d_ck_cached = NULL, *d_cv_cached = NULL;
    const int kv_hit = text_kv_cache_get(layer, ctx, &d_ck_cached, &d_cv_cached);
    const int has_lora = (!g_dit_nolora && lora && lora->active >= 0);
    d_fn = lcat_cuda_dev_alloc_bytes((size_t)rows * D * 2);
    d_cq = lcat_cuda_dev_alloc_bytes((size_t)rows * D * 2);
    void *d_qn = d_cq, *d_att = d_fn, *d_o = d_cq;
    if (!kv_hit) {
        if (d_ctx_shared_bf16) { d_ctx = d_ctx_shared_bf16; }
        else { d_ctx_own = lcat_cuda_dev_alloc_bytes((size_t)ctx * D * 2); d_ctx = d_ctx_own; }
        d_ck = lcat_cuda_dev_alloc_bytes((size_t)ctx * D * 2);
        d_cv = lcat_cuda_dev_alloc_bytes((size_t)ctx * D * 2);
    }
    if (d_small) {
        d_n3g = d_small->n3g; d_n3b = d_small->n3b;
        d_qnw = d_small->cqnw; d_knw = d_small->cknw;
    } else {
        d_n3g_own = lcat_cuda_dev_alloc((size_t)D);
        d_n3b_own = lcat_cuda_dev_alloc((size_t)D);
        d_qnw_own = lcat_cuda_dev_alloc((size_t)HD);
        if (!kv_hit) d_knw_own = lcat_cuda_dev_alloc((size_t)HD);
        d_n3g = d_n3g_own; d_n3b = d_n3b_own; d_qnw = d_qnw_own; d_knw = d_knw_own;
    }
    if (use_i8) {
        int64_t sr = (!kv_hit && ctx > rows) ? ctx : rows;
        scratch = lcat_cuda_dev_alloc_bytes((size_t)sr * (size_t)D);
    }
    if (!d_x || !d_fn || !d_cq || (!kv_hit && (!d_ctx || !d_ck || !d_cv || !d_knw)) ||
        !d_n3g || !d_n3b || !d_qnw || (use_i8 && !scratch)) {
        failf(error, size, "cross bf16: device OOM"); goto done;
    }
    if (devw) {
        wq = devw->cq; wk = devw->ck; wv = devw->cv; wo = devw->co;
        wq8 = devw->i8[4]; wk8 = devw->i8[5]; wv8 = devw->i8[6]; wo8 = devw->i8[7];
        sq8 = devw->sc[4]; sk8 = devw->sc[5]; sv8 = devw->sc[6]; so8 = devw->sc[7];
    } else {
        wq = lcat_cuda_dev_weight_bf16(cqw->data, cqw->shape[0], cqw->shape[1]);
        if (!kv_hit) {
            wk = lcat_cuda_dev_weight_bf16(ckw->data, ckw->shape[0], ckw->shape[1]);
            wv = lcat_cuda_dev_weight_bf16(cvw->data, cvw->shape[0], cvw->shape[1]);
        }
        wo = lcat_cuda_dev_weight_bf16(cow->data, cow->shape[0], cow->shape[1]);
    }
    if (!(wq || wq8) || (!kv_hit && (!(wk || wk8) || !(wv || wv8))) || !(wo || wo8)) {
        failf(error, size, "cross bf16: weight upload failed"); goto done;
    }
    if ((own_x && !dev_upload_bf16_from_f32(d_x, x_noise->data, (size_t)rows * D)) ||
        (!kv_hit && d_ctx_own && !dev_upload_bf16_from_f32(d_ctx_own, context->data, (size_t)ctx * D)) ||
        (d_n3g_own && !lcat_cuda_dev_upload(d_n3g_own, n3g->data, (size_t)D)) ||
        (d_n3b_own && !lcat_cuda_dev_upload(d_n3b_own, n3b->data, (size_t)D)) ||
        (d_qnw_own && !lcat_cuda_dev_upload(d_qnw_own, cqn->data, (size_t)HD)) ||
        (d_knw_own && !lcat_cuda_dev_upload(d_knw_own, ckn->data, (size_t)HD))) {
        failf(error, size, "cross bf16 upload: %s", lcat_cuda_last_error()); goto done;
    }
    {
        float *d_cqb_own = NULL, *d_ckb_own = NULL, *d_cvb_own = NULL, *d_cob_own = NULL;
        const float *d_cqb = NULL, *d_ckb = NULL, *d_cvb = NULL, *d_cob = NULL;
        int bias_ok = 1;
        if (d_small) {
            d_cqb = d_small->cqb; d_ckb = d_small->ckb;
            d_cvb = d_small->cvb; d_cob = d_small->cob;
        } else {
            d_cqb_own = lcat_cuda_dev_alloc((size_t)D);
            d_ckb_own = kv_hit ? NULL : lcat_cuda_dev_alloc((size_t)D);
            d_cvb_own = kv_hit ? NULL : lcat_cuda_dev_alloc((size_t)D);
            d_cob_own = lcat_cuda_dev_alloc((size_t)D);
            d_cqb = d_cqb_own; d_ckb = d_ckb_own; d_cvb = d_cvb_own; d_cob = d_cob_own;
            bias_ok = d_cqb_own && d_cob_own &&
                      lcat_cuda_dev_upload(d_cqb_own, cqb->data, (size_t)D) &&
                      lcat_cuda_dev_upload(d_cob_own, cob->data, (size_t)D) &&
                      (kv_hit || (d_ckb_own && d_cvb_own &&
                                  lcat_cuda_dev_upload(d_ckb_own, ckb->data, (size_t)D) &&
                                  lcat_cuda_dev_upload(d_cvb_own, cvb->data, (size_t)D)));
        }
        if (!bias_ok) {
            failf(error, size, "cross bf16: bias upload failed");
            lcat_cuda_dev_free(d_cqb_own); lcat_cuda_dev_free(d_ckb_own);
            lcat_cuda_dev_free(d_cvb_own); lcat_cuda_dev_free(d_cob_own);
            goto done;
        }
        int fused_cq = 0;
        if (use_i8 && wq8 && sq8) {
            float *rxs = dev_xs(rows);
            ok = rxs != NULL &&
                 lcat_cuda_dev_layernorm_affine_rotquant_bf16(
                     d_x, d_n3g, d_n3b, NULL, NULL, rows, D, scratch, rxs,
                     has_lora ? d_fn : NULL);
            const void *lhq = NULL, *upq = NULL;
            int64_t lldq = 0, lrankq = 0;
            if (ok && has_lora && dit_i8_fused_lora_ok()) {
                static const lcat_lora_module_id mq = LCAT_LORA_CROSS_ATTN_Q;
                int prc = lcat_lora_prep_group_bf16(lora, layer, &mq, 1, d_fn, rows,
                                                    &lhq, &lldq, &lrankq, &upq, error, size);
                if (prc < 0) ok = 0;
                else fused_cq = (prc == 1);
            }
            if (ok)
                ok = dev_linear_prepped_bf16_lora(scratch, rows, D, NULL, wq8, sq8, D,
                                                  d_cqb, rxs, lhq, lldq, upq, lrankq, d_cq);
        } else {
            ok = lcat_cuda_dev_layernorm_bf16(d_x, d_n3g, d_n3b, rows, D, d_fn) &&
                 dev_linear_bf16(d_fn, rows, D, wq, wq8, sq8, D, d_cqb, d_cq, scratch);
        }
        if (ok && has_lora && !fused_cq) {
            ok = lcat_lora_delta_dev_bf16_io(lora, layer, LCAT_LORA_CROSS_ATTN_Q,
                                             d_fn, rows, d_cq, error, size);
        }
        if (ok && !kv_hit) {
            int fused_ckv = 0;
            if (use_i8 && wk8 && sk8 && wv8 && sv8) {
                float *cxs = dev_xs(ctx);
                ok = cxs != NULL &&
                     lcat_cuda_dev_rotquant_bf16(d_ctx, ctx, D, scratch, cxs);
                const void *lhkv = NULL, *upkv[2] = {NULL, NULL};
                int64_t lldkv = 0, lrankkv = 0;
                if (ok && has_lora && dit_i8_fused_lora_ok()) {
                    static const lcat_lora_module_id mkv[2] = {
                        LCAT_LORA_CROSS_ATTN_K, LCAT_LORA_CROSS_ATTN_V
                    };
                    int prc = lcat_lora_prep_group_bf16(lora, layer, mkv, 2, d_ctx, ctx,
                                                        &lhkv, &lldkv, &lrankkv, upkv, error, size);
                    if (prc < 0) ok = 0;
                    else fused_ckv = (prc == 1);
                }
                const void *lhk = lhkv;
                const void *lhv = lhkv ? ((const uint16_t *)lhkv + lrankkv) : NULL;
                if (ok)
                    ok = dev_linear_prepped_bf16_lora(scratch, ctx, D, NULL, wk8, sk8, D,
                                                      d_ckb, cxs, lhk, lldkv, upkv[0], lrankkv, d_ck) &&
                         dev_linear_prepped_bf16_lora(scratch, ctx, D, NULL, wv8, sv8, D,
                                                      d_cvb, cxs, lhv, lldkv, upkv[1], lrankkv, d_cv);
            } else {
                ok = dev_linear_bf16(d_ctx, ctx, D, wk, wk8, sk8, D, d_ckb, d_ck, scratch) &&
                     dev_linear_bf16(d_ctx, ctx, D, wv, wv8, sv8, D, d_cvb, d_cv, scratch);
            }
            if (ok && has_lora && !fused_ckv) {
                ok = lora_group2_bf16(lora, layer, LCAT_LORA_CROSS_ATTN_K,
                                      LCAT_LORA_CROSS_ATTN_V, d_ctx, ctx,
                                      d_ck, d_cv, error, size);
            }
            if (ok) {
                ok = lcat_cuda_dev_rmsnorm_bf16(d_ck, d_knw, ctx * H, HD, d_ck);
                if (ok) text_kv_cache_put(layer, ctx, d_ck, d_cv, (size_t)ctx * D * 2);
            }
        }
        if (ok) {
            const void *k_use = kv_hit ? d_ck_cached : (const void *)d_ck;
            const void *v_use = kv_hit ? d_cv_cached : (const void *)d_cv;
            ok = lcat_cuda_dev_rmsnorm_bf16(d_cq, d_qnw, rows * H, HD, d_qn) &&
                 lcat_cuda_attention_tc_bf16_dev(d_qn, k_use, v_use, rows, ctx, H, HD, 0, d_att) &&
                 dev_linear_bf16(d_att, rows, D, wo, wo8, so8, D, d_cob, d_o, scratch) &&
                 lcat_cuda_dev_add_bf16(d_x, d_o, rows * D) &&
                 ((act && act->keep && !g_dit_fine) ? 1 : lcat_cuda_dev_sync());
        }
        if (ok && act && act->keep) {
            act->ptr = (float *)d_x;
            act->is_bf16 = 1;
            free_x = 0;
        } else if (ok) {
            ok = dev_download_f32_from_bf16(x_noise->data, d_x, (size_t)rows * D);
        }
        if (!ok) failf(error, size, "cross bf16 compute: %s", lcat_cuda_last_error());
        lcat_cuda_dev_free(d_cqb_own); lcat_cuda_dev_free(d_ckb_own);
        lcat_cuda_dev_free(d_cvb_own); lcat_cuda_dev_free(d_cob_own);
    }
done:
    if (free_x) lcat_cuda_dev_free((float *)d_x);
    lcat_cuda_dev_free((float *)d_fn); lcat_cuda_dev_free((float *)d_cq);
    lcat_cuda_dev_free((float *)d_ctx_own); lcat_cuda_dev_free((float *)d_ck);
    lcat_cuda_dev_free((float *)d_cv); lcat_cuda_dev_free(d_n3g_own);
    lcat_cuda_dev_free(d_n3b_own); lcat_cuda_dev_free(d_qnw_own); lcat_cuda_dev_free(d_knw_own);
    lcat_cuda_dev_free((float *)scratch);
    if (!devw) {
        lcat_cuda_dev_free((float *)wq); lcat_cuda_dev_free((float *)wk);
        lcat_cuda_dev_free((float *)wv); lcat_cuda_dev_free((float *)wo);
    }
    return ok;
}

static int cross_attn_dev(lcat_f32_tensor *x_noise,
                          const lcat_f32_tensor *context,
                          const float *d_ctx_shared,
                          const lcat_f32_tensor *n3g, const lcat_f32_tensor *n3b,
                          const lcat_f32_tensor *cqw, const lcat_f32_tensor *cqb,
                          const lcat_f32_tensor *ckw, const lcat_f32_tensor *ckb,
                          const lcat_f32_tensor *cvw, const lcat_f32_tensor *cvb,
                          const lcat_f32_tensor *cow, const lcat_f32_tensor *cob,
                          const lcat_f32_tensor *cqn, const lcat_f32_tensor *ckn,
                          const lcat_dit_small_dev *d_small,
                          const lcat_lora_ctx *lora, int layer,
                          const lcat_dev_weights *devw, lcat_dev_act *act,
                          char *error, size_t size) {
    if (dit_bf16_act_enabled())
        return cross_attn_bf16_dev(x_noise, context, (const void *)d_ctx_shared,
                                   n3g, n3b, cqw, cqb, ckw, ckb, cvw, cvb,
                                   cow, cob, cqn, ckn, d_small, lora, layer,
                                   devw, act, error, size);
    const int64_t rows = x_noise->shape[0], ctx = context->shape[0];
    const int64_t D = LCAT_DIT_DIM, H = LCAT_DIT_HEADS, HD = LCAT_DIT_HEAD_DIM;
    if (rows <= 0 || ctx <= 0 || HD > 128) return 0;

    float *d_x = NULL, *d_fn = NULL, *d_cq = NULL, *d_qn = NULL;
    float *d_att = NULL, *d_o = NULL, *d_ctx_own = NULL, *d_ck = NULL;
    const float *d_ctx = NULL;
    float *d_kn = NULL, *d_cv = NULL;
    float *d_n3g = NULL, *d_n3b = NULL, *d_qnw = NULL, *d_knw = NULL;
    void *wq = NULL, *wk = NULL, *wv = NULL, *wo = NULL;
    const void *wq8 = NULL, *wk8 = NULL, *wv8 = NULL, *wo8 = NULL;
    const float *sq8 = NULL, *sk8 = NULL, *sv8 = NULL, *so8 = NULL;
    void *scratch = NULL;
    int ok = 0;
    int own_x = 1;   /* M8s: borrow the incoming activation when handed one */
    int free_x = 1;  /* cleared when the result is handed to the next chain */

    /* take ownership of the handed-off activation: the caller's slot is
     * cleared so a later keep=0 free cannot double-release it */
    if (act && act->ptr) { d_x = act->ptr; act->ptr = NULL; own_x = 0; }
    else d_x = lcat_cuda_dev_alloc((size_t)rows * D);
    /* A-5: reuse non-overlapping activation buffers in cross_attn_dev:
     *   d_qn  aliases d_cq  (lcat_cuda_dev_rmsnorm is strictly in-place safe)
     *   d_att aliases d_fn  (d_fn is dead after cross_attn.q + its LoRA delta)
     *   d_o   aliases d_cq  (d_qn/d_cq is dead after attention)
     * Cuts cross_attn_dev peak from 6 -> 3 F32 buffers (5.32 -> 2.86 GB at
     * 49920 tokens).  Only d_fn and d_cq are freed at done:. */
    d_fn = lcat_cuda_dev_alloc((size_t)rows * D);
    d_cq = lcat_cuda_dev_alloc((size_t)rows * D);
    d_qn = d_cq;
    d_att = d_fn;
    d_o = d_cq;
    if (d_ctx_shared) { d_ctx = d_ctx_shared; }
    else { d_ctx_own = lcat_cuda_dev_alloc((size_t)ctx * D); d_ctx = d_ctx_own; }
    d_ck = lcat_cuda_dev_alloc((size_t)ctx * D);
    d_kn = lcat_cuda_dev_alloc((size_t)ctx * D);
    d_cv = lcat_cuda_dev_alloc((size_t)ctx * D);
    d_n3g = lcat_cuda_dev_alloc((size_t)D);
    d_n3b = lcat_cuda_dev_alloc((size_t)D);
    d_qnw = lcat_cuda_dev_alloc((size_t)HD);
    d_knw = lcat_cuda_dev_alloc((size_t)HD);
    /* M8b fix: cross k/v GEMMs use m=ctx (text tokens), which can exceed the
     * noise rows on long segments.  dev_linear_wbf16 casts the whole m*k input
     * into `scratch`, so it must hold max(rows,ctx)*D bf16 elements. */
    {
        int64_t scratch_rows = rows > ctx ? rows : ctx;
        scratch = lcat_cuda_dev_alloc_bytes((size_t)scratch_rows * (size_t)D * 2);
    }
    if (!d_x || !d_fn || !d_cq || !d_ctx || !d_ck ||
        !d_kn || !d_cv || !d_n3g || !d_n3b || !d_qnw || !d_knw || !scratch) {
        failf(error, size, "cross dev: device OOM");
        goto done;
    }
    if (devw) {
        wq = devw->cq; wk = devw->ck; wv = devw->cv; wo = devw->co;
        wq8 = devw->i8[4]; wk8 = devw->i8[5];
        wv8 = devw->i8[6]; wo8 = devw->i8[7];
        sq8 = devw->sc[4]; sk8 = devw->sc[5];
        sv8 = devw->sc[6]; so8 = devw->sc[7];
    } else {
        wq = lcat_cuda_dev_weight_bf16(cqw->data, cqw->shape[0], cqw->shape[1]);
        wk = lcat_cuda_dev_weight_bf16(ckw->data, ckw->shape[0], ckw->shape[1]);
        wv = lcat_cuda_dev_weight_bf16(cvw->data, cvw->shape[0], cvw->shape[1]);
        wo = lcat_cuda_dev_weight_bf16(cow->data, cow->shape[0], cow->shape[1]);
    }
    if (!(wq || wq8) || !(wk || wk8) || !(wv || wv8) || !(wo || wo8)) {
        failf(error, size, "cross dev: weight upload failed");
        goto done;
    }
    if ((own_x && !lcat_cuda_dev_upload(d_x, x_noise->data, (size_t)rows * D)) ||
        (d_ctx_own && !lcat_cuda_dev_upload(d_ctx_own, context->data, (size_t)ctx * D)) ||
        !lcat_cuda_dev_upload(d_n3g, n3g->data, (size_t)D) ||
        !lcat_cuda_dev_upload(d_n3b, n3b->data, (size_t)D) ||
        !lcat_cuda_dev_upload(d_qnw, cqn->data, (size_t)HD) ||
        !lcat_cuda_dev_upload(d_knw, ckn->data, (size_t)HD)) {
        failf(error, size, "cross dev upload: %s", lcat_cuda_last_error());
        goto done;
    }
    /* The q/k/v biases live on the host; the gated-residual style kernels take
     * the modulation pointers directly, but dev_linear needs a device copy. */
    {
        float *d_cqb = lcat_cuda_dev_alloc((size_t)D);
        float *d_ckb = lcat_cuda_dev_alloc((size_t)D);
        float *d_cvb = lcat_cuda_dev_alloc((size_t)D);
        float *d_cob = lcat_cuda_dev_alloc((size_t)D);
        int bias_ok = d_cqb && d_ckb && d_cvb && d_cob &&
                      lcat_cuda_dev_upload(d_cqb, cqb->data, (size_t)D) &&
                      lcat_cuda_dev_upload(d_ckb, ckb->data, (size_t)D) &&
                      lcat_cuda_dev_upload(d_cvb, cvb->data, (size_t)D) &&
                      lcat_cuda_dev_upload(d_cob, cob->data, (size_t)D);
        if (!bias_ok) {
            failf(error, size, "cross dev: bias upload failed");
            lcat_cuda_dev_free(d_cqb); lcat_cuda_dev_free(d_ckb);
            lcat_cuda_dev_free(d_cvb); lcat_cuda_dev_free(d_cob);
            goto done;
        }
        ok = lcat_cuda_dev_layernorm(d_x, d_n3g, d_n3b, rows, D, d_fn) &&
             dev_linear(d_fn, rows, D, wq, wq8, sq8, D, d_cqb, d_cq, scratch) &&
             dev_linear(d_ctx, ctx, D, wk, wk8, sk8, D, d_ckb, d_ck, scratch) &&
             dev_linear(d_ctx, ctx, D, wv, wv8, sv8, D, d_cvb, d_cv, scratch);
        /* M8f: q/k/v LoRA deltas on device before rmsnorm.  cross_attn.o has
         * no LoRA module in the checkpoint, so it stays on the base weight. */
        if (ok && lora && lora->active >= 0) {
            /* q reads the noise activation, k/v share the text context. */
            ok = lcat_lora_delta_dev(lora, layer, LCAT_LORA_CROSS_ATTN_Q,
                                     d_fn, rows, d_cq, error, size) &&
                 lora_group2(lora, layer, LCAT_LORA_CROSS_ATTN_K,
                             LCAT_LORA_CROSS_ATTN_V, d_ctx, ctx, d_ck, d_cv,
                             error, size);
        }
        if (ok) {
            int use_tc_cross = (HD == 128);
            const char *ae = getenv("LCAT_DIT_ATTN");
            if (ae && !strcmp(ae, "f32")) use_tc_cross = 0;
            ok = lcat_cuda_dev_rmsnorm(d_cq, d_qnw, rows * H, HD, d_qn) &&
                 lcat_cuda_dev_rmsnorm(d_ck, d_knw, ctx * H, HD, d_kn) &&
                 (use_tc_cross
                     ? lcat_cuda_attention_tc_dev(d_qn, d_kn, d_cv, rows, ctx, H, HD, 0, d_att)
                     : lcat_cuda_dev_attention(d_qn, d_kn, d_cv, (int)H, (int)HD,
                                               (int)rows, (int)ctx, 0, d_att)) &&
                 dev_linear(d_att, rows, D, wo, wo8, so8, D, d_cob, d_o, scratch) &&
                 lcat_cuda_dev_add(d_x, d_o, rows * D) &&
                 ((act && act->keep && !g_dit_fine) ? 1 : lcat_cuda_dev_sync());
        }
        if (ok && act && act->keep) {
            act->ptr = d_x;   /* hand off to the FFN chain */
            free_x = 0;
        } else if (ok) {
            ok = lcat_cuda_dev_download(x_noise->data, d_x, (size_t)rows * D);
        }
        if (!ok) failf(error, size, "cross dev compute: %s", lcat_cuda_last_error());
        lcat_cuda_dev_free(d_cqb); lcat_cuda_dev_free(d_ckb);
        lcat_cuda_dev_free(d_cvb); lcat_cuda_dev_free(d_cob);
    }
done:
    if (free_x) lcat_cuda_dev_free(d_x);
    /* d_qn/d_o alias d_cq and d_att aliases d_fn; free only owning bases. */
    lcat_cuda_dev_free(d_fn); lcat_cuda_dev_free(d_cq);
    lcat_cuda_dev_free(d_ctx_own); lcat_cuda_dev_free(d_ck); lcat_cuda_dev_free(d_kn);
    lcat_cuda_dev_free(d_cv); lcat_cuda_dev_free(d_n3g); lcat_cuda_dev_free(d_n3b);
    lcat_cuda_dev_free(d_qnw); lcat_cuda_dev_free(d_knw);
    lcat_cuda_dev_free((float *)scratch);
    if (!devw) {  /* M8j: borrowed weights are owned by block_two_stream */
        lcat_cuda_dev_free((float *)wq); lcat_cuda_dev_free((float *)wk);
        lcat_cuda_dev_free((float *)wv); lcat_cuda_dev_free((float *)wo);
    }
    return ok;
}

/* M2-2: the condition stream on the device.
 *
 * The cond stream was the last chain still running entirely on the host:
 * layernorm, adaLN, four `linear_lora_fwd` calls, two rmsnorms, RoPE, two
 * attention calls and a gated residual, each one a host-facing op with its own
 * H2D, kernel, D2H and blocking sync.  At the real geometry that is
 * 190-1120 ms per layer (cond 1560 tokens on segment 0, 7800 on segment 1),
 * paid on the first step of every segment -- 48 layers x 2 segments, measured
 * at ~68 s per 2-segment run, i.e. 10% of the whole job.  It also forced the
 * *host* F32 copy of the self-attention weights to be materialised on those
 * steps (`need_host_self`), another ~240 ms/layer, ~24 s per run, for weights
 * nothing else consumes.
 *
 * The op sequence below is identical to the host path -- same matrices, same
 * order, same F32 accumulation -- so the cached cond K/V stay bit-comparable;
 * only the data path changes.  Two details keep it honest:
 *
 *   - the two reference/condition segments still attend separately, and the
 *     o-projection is then done once over all rows: it is row-wise, so fusing
 *     the two segments there is exact, not an approximation;
 *   - the workspace is one pooled allocation sliced by hand, so the pool sees
 *     a single block instead of six and the sampling-time cap is unaffected.
 *
 * Returns 0 (with the pool untouched) when the device weights or the RoPE
 * table are unavailable, so the caller can fall back to the host path. */
static int cond_attn_bf16_dev(lcat_f32_tensor *x_cond, int cond_len,
                              const float *d_pe_cond, int ref_len,
                              lcat_dev_act *act,
                              const lcat_f32_tensor *qb, const lcat_f32_tensor *kb,
                              const lcat_f32_tensor *vb, const lcat_f32_tensor *ob,
                              const lcat_f32_tensor *qn, const lcat_f32_tensor *kn,
                              float *const *m_cond,
                              const lcat_dit_small_dev *d_small,
                              const float *d_mod_in,
                              const lcat_lora_ctx *lora, int layer,
                              const lcat_dev_weights *devw,
                              lcat_dit_cond_cache *cache,
                              lcat_f32_tensor *kc_out, lcat_f32_tensor *vc_out,
                              char *error, size_t size) {
    const int64_t rows = cond_len, D = LCAT_DIT_DIM;
    const int64_t H = LCAT_DIT_HEADS, HD = LCAT_DIT_HEAD_DIM;
    if (rows <= 0 || x_cond->shape[0] != rows || HD != 128) return 0;
    if (!d_pe_cond || !devw || !(devw->sq || devw->i8[0]) ||
        !(devw->sk || devw->i8[1]) || !(devw->sv || devw->i8[2]) ||
        !(devw->so || devw->i8[3]))
        return 0;
    if ((!cache && (!kc_out || !vc_out)) ||
        (!d_small && (!qb || !kb || !vb || !ob || !qn || !kn))) return 0;

    const int use_i8 = dit_i8_enabled();
    void *d_x = NULL;
    int own_x = 1, free_x = 1;
    if (act && act->ptr && act->is_bf16) {
        d_x = act->ptr; act->ptr = NULL; act->is_bf16 = 0; own_x = 0;
    } else if (act && act->ptr) {
        d_x = lcat_cuda_dev_alloc_bytes((size_t)rows * D * 2);
        if (!d_x || !lcat_cuda_dev_cast_bf16(d_x, act->ptr, (size_t)rows * D)) {
            lcat_cuda_dev_free(act->ptr); act->ptr = NULL;
            failf(error, size, "cond bf16: cast x"); return 0;
        }
        lcat_cuda_dev_free(act->ptr); act->ptr = NULL; own_x = 0;
    } else {
        d_x = lcat_cuda_dev_alloc_bytes((size_t)rows * D * 2);
    }
    uint16_t *ws = (uint16_t *)lcat_cuda_dev_alloc_bytes((size_t)rows * D * 5 * 2);
    void *scratch = use_i8 ? lcat_cuda_dev_alloc_bytes((size_t)rows * D) : NULL;
    float *d_qb_own = NULL, *d_kb_own = NULL, *d_vb_own = NULL, *d_ob_own = NULL;
    float *d_qnw_own = NULL, *d_knw_own = NULL;
    float *d_m0_own = NULL, *d_m1_own = NULL, *d_gate_own = NULL;
    const float *d_qb = NULL, *d_kb = NULL, *d_vb = NULL, *d_ob = NULL;
    const float *d_qnw = NULL, *d_knw = NULL;
    const float *d_m0 = NULL, *d_m1 = NULL, *d_gate = NULL;
    if (d_small) {
        d_qb = d_small->qb; d_kb = d_small->kb; d_vb = d_small->vb; d_ob = d_small->ob;
        d_qnw = d_small->qnw; d_knw = d_small->knw;
    } else {
        d_qb_own = lcat_cuda_dev_alloc((size_t)D);
        d_kb_own = lcat_cuda_dev_alloc((size_t)D);
        d_vb_own = lcat_cuda_dev_alloc((size_t)D);
        d_ob_own = lcat_cuda_dev_alloc((size_t)D);
        d_qnw_own = lcat_cuda_dev_alloc((size_t)HD);
        d_knw_own = lcat_cuda_dev_alloc((size_t)HD);
        d_qb = d_qb_own; d_kb = d_kb_own; d_vb = d_vb_own; d_ob = d_ob_own;
        d_qnw = d_qnw_own; d_knw = d_knw_own;
    }
    if (d_mod_in) {
        d_m0 = d_mod_in; d_m1 = d_mod_in + D; d_gate = d_mod_in + 2 * D;
    } else {
        d_m0_own = lcat_cuda_dev_alloc((size_t)D);
        d_m1_own = lcat_cuda_dev_alloc((size_t)D);
        d_gate_own = lcat_cuda_dev_alloc((size_t)D);
        d_m0 = d_m0_own; d_m1 = d_m1_own; d_gate = d_gate_own;
    }
    int ok = 0;

    if (!d_x || !ws || (use_i8 && !scratch) || !d_qb || !d_kb || !d_vb || !d_ob ||
        !d_qnw || !d_knw || !d_m0 || !d_m1 || !d_gate) {
        failf(error, size, "cond bf16: device OOM"); goto done;
    }
    {
        uint16_t *d_nm = ws;
        uint16_t *d_q = ws + (size_t)rows * D;
        uint16_t *d_k = ws + (size_t)rows * D * 2;
        uint16_t *d_v = ws + (size_t)rows * D * 3;
        uint16_t *d_att = ws + (size_t)rows * D * 4;
        if ((own_x && !dev_upload_bf16_from_f32(d_x, x_cond->data, (size_t)rows * D)) ||
            (d_m0_own && !lcat_cuda_dev_upload(d_m0_own, m_cond[0], (size_t)D)) ||
            (d_m1_own && !lcat_cuda_dev_upload(d_m1_own, m_cond[1], (size_t)D)) ||
            (d_gate_own && !lcat_cuda_dev_upload(d_gate_own, m_cond[2], (size_t)D)) ||
            (d_qb_own && !lcat_cuda_dev_upload(d_qb_own, qb->data, (size_t)D)) ||
            (d_kb_own && !lcat_cuda_dev_upload(d_kb_own, kb->data, (size_t)D)) ||
            (d_vb_own && !lcat_cuda_dev_upload(d_vb_own, vb->data, (size_t)D)) ||
            (d_ob_own && !lcat_cuda_dev_upload(d_ob_own, ob->data, (size_t)D)) ||
            (d_qnw_own && !lcat_cuda_dev_upload(d_qnw_own, qn->data, (size_t)HD)) ||
            (d_knw_own && !lcat_cuda_dev_upload(d_knw_own, kn->data, (size_t)HD))) {
            failf(error, size, "cond bf16 upload: %s", lcat_cuda_last_error()); goto done;
        }
        const int has_lora = (!g_dit_nolora && lora && lora->active >= 0);
        float *axs = use_i8 ? dev_xs(rows) : NULL;
        const void *aqkv = use_i8 ? scratch : (const void *)d_nm;
        if (use_i8) {
            ok = axs != NULL &&
                 lcat_cuda_dev_layernorm_affine_rotquant_bf16(
                     d_x, NULL, NULL, d_m1, d_m0, rows, D, scratch, axs,
                     has_lora ? d_nm : NULL);
        } else {
            ok = lcat_cuda_dev_layernorm_affine_bf16(d_x, NULL, NULL, d_m1, d_m0, rows, D, d_nm);
        }
        {
            const void *lhqkv = NULL, *upqkv[3] = {NULL, NULL, NULL};
            int64_t lldqkv = 0, lrankqkv = 0;
            int fused_qkv = 0;
            if (ok && has_lora && use_i8 && devw->i8[0] && devw->sc[0] &&
                devw->i8[1] && devw->sc[1] && devw->i8[2] && devw->sc[2] &&
                dit_i8_fused_lora_ok()) {
                static const lcat_lora_module_id mqkv[3] = {
                    LCAT_LORA_SELF_ATTN_Q, LCAT_LORA_SELF_ATTN_K, LCAT_LORA_SELF_ATTN_V
                };
                int prc = lcat_lora_prep_group_bf16(lora, layer, mqkv, 3, d_nm, rows,
                                                    &lhqkv, &lldqkv, &lrankqkv, upqkv, error, size);
                if (prc < 0) ok = 0;
                else fused_qkv = (prc == 1);
            }
            const void *lhq = lhqkv;
            const void *lhk = lhqkv ? ((const uint16_t *)lhqkv + lrankqkv) : NULL;
            const void *lhv = lhqkv ? ((const uint16_t *)lhqkv + 2 * lrankqkv) : NULL;
            ok = ok &&
                 dev_linear_prepped_bf16_lora(aqkv, rows, D, devw->sq, devw->i8[0], devw->sc[0], D, d_qb, axs, lhq, lldqkv, upqkv[0], lrankqkv, d_q) &&
                 dev_linear_prepped_bf16_lora(aqkv, rows, D, devw->sk, devw->i8[1], devw->sc[1], D, d_kb, axs, lhk, lldqkv, upqkv[1], lrankqkv, d_k) &&
                 dev_linear_prepped_bf16_lora(aqkv, rows, D, devw->sv, devw->i8[2], devw->sc[2], D, d_vb, axs, lhv, lldqkv, upqkv[2], lrankqkv, d_v);
            if (ok && has_lora && !fused_qkv) {
                ok = lora_group3_bf16(lora, layer, LCAT_LORA_SELF_ATTN_Q,
                                      LCAT_LORA_SELF_ATTN_K, LCAT_LORA_SELF_ATTN_V,
                                      d_nm, rows, d_q, d_k, d_v, error, size);
            }
        }
        if (ok)
            ok = lcat_cuda_dev_rmsnorm_rope_heads_bf16(
                     d_q, d_k, d_qnw, d_knw, d_pe_cond,
                     d_pe_cond + rows * LCAT_DIT_HEAD_DIM, rows, H, HD);
        if (!ok) { failf(error, size, "cond bf16 qkv: %s", lcat_cuda_last_error()); goto done; }
        /* On the final layer of a cached step 0, x_cond is never consumed again:
         * skip cond self-attention, o_proj, gated residual, and host download! */
        const int need_cond_x = (act && act->keep) || !cache || (getenv("LCAT_DIT_DUMP") != NULL);
        if (need_cond_x) {
            const int64_t segs_a[2] = {0, ref_len};
            const int64_t segs_b[2] = {ref_len, cond_len};
            for (int s = 0; s < 2 && ok; ++s) {
                const int64_t a = segs_a[s], b = segs_b[s];
                if (b <= a) continue;
                ok = lcat_cuda_attention_tc_bf16_dev(d_q + a * D, d_k + a * D,
                                                     d_v + a * D, b - a, b - a,
                                                     H, HD, 0, d_att + a * D);
            }
            if (!ok) { failf(error, size, "cond bf16 attn: %s", lcat_cuda_last_error()); goto done; }
            ok = dev_linear_bf16_lora(d_att, rows, D, devw->so, devw->i8[3], devw->sc[3],
                                      D, d_ob, d_nm, scratch, lora, layer,
                                      LCAT_LORA_SELF_ATTN_O, has_lora, error, size);
            if (!ok) { failf(error, size, "cond bf16 oproj: %s", lcat_cuda_last_error()); goto done; }
            ok = lcat_cuda_dev_gated_residual_bf16(d_x, d_nm, d_gate, rows * D, D);
            if (!ok) { failf(error, size, "cond bf16 residual: %s", lcat_cuda_last_error()); goto done; }
        }
        if (cache && cache->dtype == LCAT_DIT_CACHE_BF16 &&
            cache->qk && cache->qv && layer >= 0 && layer < cache->num_layers &&
            cache->cond_len == (int)rows) {
            /* Direct BF16 download straight into LongCatCache: skips 256 MB
             * F32 malloc, GPU BF16->F32 widen, 2x PCIe transfer, and CPU cast! */
            const size_t base = (size_t)layer * (size_t)rows * (size_t)D;
            const size_t bytes = (size_t)rows * (size_t)D * sizeof(uint16_t);
            if ((need_cond_x && !(act && act->keep) &&
                 !dev_download_f32_from_bf16(x_cond->data, d_x, (size_t)rows * D)) ||
                !lcat_cuda_dev_download_bytes((uint16_t *)cache->qk + base, d_k, bytes) ||
                !lcat_cuda_dev_download_bytes((uint16_t *)cache->qv + base, d_v, bytes)) {
                failf(error, size, "cond bf16 direct cache download: %s",
                      lcat_cuda_last_error());
                goto done;
            }
            if (cache->scratch_layer == layer) cache->scratch_layer = -1;
        } else {
            lcat_f32_tensor kh = {0}, vh = {0};
            kh.ndim = vh.ndim = 3;
            kh.shape[0] = vh.shape[0] = rows;
            kh.shape[1] = vh.shape[1] = H;
            kh.shape[2] = vh.shape[2] = HD;
            kh.data = (float *)malloc((size_t)rows * D * sizeof(float));
            vh.data = (float *)malloc((size_t)rows * D * sizeof(float));
            if (!kh.data || !vh.data ||
                (need_cond_x && !(act && act->keep) &&
                 !dev_download_f32_from_bf16(x_cond->data, d_x, (size_t)rows * D)) ||
                !dev_download_f32_from_bf16(kh.data, d_k, (size_t)rows * D) ||
                !dev_download_f32_from_bf16(vh.data, d_v, (size_t)rows * D)) {
                free(kh.data); free(vh.data);
                failf(error, size, "cond bf16 download: %s", lcat_cuda_last_error());
                goto done;
            }
            if (cache) {
                if (!lcat_dit_cache_put(cache, layer, &kh, &vh)) {
                    free(kh.data); free(vh.data);
                    failf(error, size, "cond bf16: cond_cache store failed");
                    goto done;
                }
                free(kh.data); free(vh.data);
            } else {
                *kc_out = kh;
                *vc_out = vh;
            }
        }
        if (act && act->keep) { act->ptr = (float *)d_x; act->is_bf16 = 1; free_x = 0; }
        ok = 1;
    }
done:
    if (free_x) lcat_cuda_dev_free((float *)d_x);
    lcat_cuda_dev_free((float *)ws);
    lcat_cuda_dev_free((float *)scratch);
    lcat_cuda_dev_free(d_qb_own); lcat_cuda_dev_free(d_kb_own);
    lcat_cuda_dev_free(d_vb_own); lcat_cuda_dev_free(d_ob_own);
    lcat_cuda_dev_free(d_qnw_own); lcat_cuda_dev_free(d_knw_own);
    lcat_cuda_dev_free(d_m0_own); lcat_cuda_dev_free(d_m1_own);
    lcat_cuda_dev_free(d_gate_own);
    return ok;
}

static int cond_attn_dev(lcat_f32_tensor *x_cond, int cond_len,
                         const float *d_pe_cond, int ref_len,
                         lcat_dev_act *act,
                         const lcat_f32_tensor *qb, const lcat_f32_tensor *kb,
                         const lcat_f32_tensor *vb, const lcat_f32_tensor *ob,
                         const lcat_f32_tensor *qn, const lcat_f32_tensor *kn,
                         float *const *m_cond,
                         const lcat_dit_small_dev *d_small,
                         const float *d_mod_in,
                         const lcat_lora_ctx *lora, int layer,
                         const lcat_dev_weights *devw,
                         lcat_dit_cond_cache *cache,
                         lcat_f32_tensor *kc_out, lcat_f32_tensor *vc_out,
                         char *error, size_t size) {
    if (dit_bf16_act_enabled())
        return cond_attn_bf16_dev(x_cond, cond_len, d_pe_cond, ref_len, act,
                                  qb, kb, vb, ob, qn, kn, m_cond, d_small,
                                  d_mod_in, lora, layer, devw, cache,
                                  kc_out, vc_out, error, size);
    const int64_t rows = cond_len, D = LCAT_DIT_DIM;
    const int64_t H = LCAT_DIT_HEADS, HD = LCAT_DIT_HEAD_DIM;
    if (rows <= 0 || x_cond->shape[0] != rows || HD > 128) return 0;
    /* M11h: either layout satisfies the chain -- int8 leaves the bf16 slots
     * NULL on purpose, so the guard has to accept that pair instead. */
    if (!d_pe_cond || !devw || !(devw->sq || devw->i8[0]) ||
        !(devw->sk || devw->i8[1]) || !(devw->sv || devw->i8[2]) ||
        !(devw->so || devw->i8[3]))
        return 0;
    if ((!cache && (!kc_out || !vc_out)) ||
        !qb || !kb || !vb || !ob || !qn || !kn) return 0;

    /* x | nm(+o) | q | k | v | att
     * M8z: d_x is no longer part of this workspace.  The cond activation is
     * handed from block to block on the device (like the noise stream), so it
     * needs its own allocation that outlives this function. */
    float *d_x = NULL;
    int own_x = 1, free_x = 1;
    if (act && act->ptr) { d_x = act->ptr; act->ptr = NULL; own_x = 0; }
    else d_x = lcat_cuda_dev_alloc((size_t)rows * D);
    float *ws = lcat_cuda_dev_alloc((size_t)rows * D * 5);
    void *scratch = lcat_cuda_dev_alloc_bytes((size_t)rows * D * 2);
    float *d_qb = lcat_cuda_dev_alloc((size_t)D);
    float *d_kb = lcat_cuda_dev_alloc((size_t)D);
    float *d_vb = lcat_cuda_dev_alloc((size_t)D);
    float *d_ob = lcat_cuda_dev_alloc((size_t)D);
    float *d_qnw = lcat_cuda_dev_alloc((size_t)HD);
    float *d_knw = lcat_cuda_dev_alloc((size_t)HD);
    float *d_m0 = lcat_cuda_dev_alloc((size_t)D);
    float *d_m1 = lcat_cuda_dev_alloc((size_t)D);
    float *d_gate = lcat_cuda_dev_alloc((size_t)D);
    int ok = 0;

    if (!d_x || !ws || !scratch || !d_qb || !d_kb || !d_vb || !d_ob || !d_qnw ||
        !d_knw || !d_m0 || !d_m1 || !d_gate) {
        failf(error, size, "cond dev: device OOM");
        goto done;
    }
    {
        float *d_nm = ws;
        float *d_q = ws + (size_t)rows * D;
        float *d_k = ws + (size_t)rows * D * 2;
        float *d_v = ws + (size_t)rows * D * 3;
        float *d_att = ws + (size_t)rows * D * 4;
        if ((own_x && !lcat_cuda_dev_upload(d_x, x_cond->data, (size_t)rows * D)) ||
            !lcat_cuda_dev_upload(d_m0, m_cond[0], (size_t)D) ||
            !lcat_cuda_dev_upload(d_m1, m_cond[1], (size_t)D) ||
            !lcat_cuda_dev_upload(d_gate, m_cond[2], (size_t)D) ||
            !lcat_cuda_dev_upload(d_qb, qb->data, (size_t)D) ||
            !lcat_cuda_dev_upload(d_kb, kb->data, (size_t)D) ||
            !lcat_cuda_dev_upload(d_vb, vb->data, (size_t)D) ||
            !lcat_cuda_dev_upload(d_ob, ob->data, (size_t)D) ||
            !lcat_cuda_dev_upload(d_qnw, qn->data, (size_t)HD) ||
            !lcat_cuda_dev_upload(d_knw, kn->data, (size_t)HD)) {
            failf(error, size, "cond dev upload: %s", lcat_cuda_last_error());
            goto done;
        }
        ok = lcat_cuda_dev_layernorm_affine(d_x, NULL, NULL, d_m1, d_m0, rows, D, d_nm) &&
             dev_linear(d_nm, rows, D, devw->sq, devw->i8[0], devw->sc[0], D, d_qb, d_q, scratch) &&
             dev_linear(d_nm, rows, D, devw->sk, devw->i8[1], devw->sc[1], D, d_kb, d_k, scratch) &&
             dev_linear(d_nm, rows, D, devw->sv, devw->i8[2], devw->sc[2], D, d_vb, d_v, scratch);
        if (ok && lora && lora->active >= 0) {
            ok = lora_group3(lora, layer, LCAT_LORA_SELF_ATTN_Q,
                             LCAT_LORA_SELF_ATTN_K, LCAT_LORA_SELF_ATTN_V,
                             d_nm, rows, d_q, d_k, d_v, error, size);
        }
        if (ok)
            ok = lcat_cuda_dev_rmsnorm(d_q, d_qnw, rows * H, HD, d_q) &&
                 lcat_cuda_dev_rmsnorm(d_k, d_knw, rows * H, HD, d_k) &&
                 lcat_cuda_dev_apply_rope_heads(d_q, d_k, d_pe_cond,
                                                d_pe_cond + rows * LCAT_DIT_HEAD_DIM,
                                                rows, D, LCAT_DIT_HEAD_DIM, 1, 1);
        if (!ok) { failf(error, size, "cond dev qkv: %s", lcat_cuda_last_error()); goto done; }
        /* forward_cond: reference frames and condition frames attend separately */
        {
            const int64_t segs_a[2] = {0, ref_len};
            const int64_t segs_b[2] = {ref_len, cond_len};
            for (int s = 0; s < 2 && ok; ++s) {
                const int64_t a = segs_a[s], b = segs_b[s];
                if (b <= a) continue;
                ok = lcat_cuda_attention_tc_dev(d_q + a * D, d_k + a * D,
                                                d_v + a * D, b - a, b - a,
                                                H, HD, 0, d_att + a * D);
            }
        }
        if (!ok) { failf(error, size, "cond dev attn: %s", lcat_cuda_last_error()); goto done; }
        /* o-projection over all rows at once: row-wise, so segment-fusing is exact */
        ok = dev_linear(d_att, rows, D, devw->so, devw->i8[3], devw->sc[3], D, d_ob, d_nm, scratch);
        if (ok && lora && lora->active >= 0)
            ok = lcat_lora_delta_dev(lora, layer, LCAT_LORA_SELF_ATTN_O,
                                     d_att, rows, d_nm, error, size);
        if (!ok) { failf(error, size, "cond dev oproj: %s", lcat_cuda_last_error()); goto done; }
        ok = lcat_cuda_dev_gated_residual(d_x, d_nm, d_gate, rows * D, D) &&
             lcat_cuda_dev_sync();
        if (!ok) { failf(error, size, "cond dev residual: %s", lcat_cuda_last_error()); goto done; }

        /* The cache is host-resident, so hand back the post-RoPE K/V once.
         * M8z: the activation itself is NOT downloaded when the caller asked
         * for the handoff -- it goes straight to the cond FFN and on to the
         * next block.  At 7800 cond tokens the old upload+download pair was
         * 256 MB of PCIe per block. */
        {
            lcat_f32_tensor kh = {0}, vh = {0};
            kh.ndim = vh.ndim = 3;
            kh.shape[0] = vh.shape[0] = rows;
            kh.shape[1] = vh.shape[1] = H;
            kh.shape[2] = vh.shape[2] = HD;
            kh.data = (float *)malloc((size_t)rows * D * sizeof(float));
            vh.data = (float *)malloc((size_t)rows * D * sizeof(float));
            if (!kh.data || !vh.data ||
                (!(act && act->keep) &&
                 !lcat_cuda_dev_download(x_cond->data, d_x, (size_t)rows * D)) ||
                !lcat_cuda_dev_download(kh.data, d_k, (size_t)rows * D) ||
                !lcat_cuda_dev_download(vh.data, d_v, (size_t)rows * D)) {
                free(kh.data); free(vh.data);
                failf(error, size, "cond dev download: %s", lcat_cuda_last_error());
                goto done;
            }
            if (cache) {
                /* cache_put takes ownership (and clears) kh/vh in F32 mode */
                if (!lcat_dit_cache_put(cache, layer, &kh, &vh)) {
                    free(kh.data); free(vh.data);
                    failf(error, size, "cond dev: cond_cache store failed");
                    goto done;
                }
                free(kh.data); free(vh.data);
            } else {
                *kc_out = kh;
                *vc_out = vh;
            }
        }
        if (act && act->keep) { act->ptr = d_x; free_x = 0; }
        ok = 1;
    }
done:
    if (free_x) lcat_cuda_dev_free(d_x);
    lcat_cuda_dev_free(ws);
    lcat_cuda_dev_free((float *)scratch);
    lcat_cuda_dev_free(d_qb); lcat_cuda_dev_free(d_kb);
    lcat_cuda_dev_free(d_vb); lcat_cuda_dev_free(d_ob);
    lcat_cuda_dev_free(d_qnw); lcat_cuda_dev_free(d_knw);
    lcat_cuda_dev_free(d_m0); lcat_cuda_dev_free(d_m1);
    lcat_cuda_dev_free(d_gate);
    return ok;
}

/* M8e: self-attention chain of the noise stream on the device.
 *
 * norm1 -> adaLN -> q/k/v -> rmsnorm q/k -> RoPE -> attention over
 * [cond | noise] K/V -> o -> gated residual.  This is the last chain that was
 * still shuttling 511 MB activations across PCIe once per op; the attention
 * itself runs the same bf16 tensor-core core, now with device operands.
 * Returns 0 so the caller can fall back to the host path. */
static int self_attn_bf16_dev(lcat_f32_tensor *x_noise, int noise_len,
                              lcat_dev_act *act,
                              float *const *m_noise,
                              const lcat_f32_tensor *qw, const lcat_f32_tensor *qb,
                              const lcat_f32_tensor *kw, const lcat_f32_tensor *kb,
                              const lcat_f32_tensor *vw, const lcat_f32_tensor *vb,
                              const lcat_f32_tensor *ow, const lcat_f32_tensor *ob,
                              const lcat_f32_tensor *qn, const lcat_f32_tensor *kn,
                              const lcat_dit_small_dev *d_small,
                              const float *d_mod_in,
                              const float *d_pe_noise,
                              const lcat_f32_tensor *kc, const lcat_f32_tensor *vc,
                              const uint16_t *kc_bf, const uint16_t *vc_bf,
                              int cond_kv_in,
                              int ref_len, int ref_mask_a, int ref_mask_b,
                              const float *speaker_masks, int mask_speakers,
                              int frame_tokens, lcat_f32_tensor *attn_map_out,
                              const lcat_sol_attn_options *sol, float sigma,
                              const lcat_lora_ctx *lora, int layer,
                              const lcat_dev_weights *devw,
                              char *error, size_t size) {
    const int64_t rows = noise_len, D = LCAT_DIT_DIM;
    const int64_t H = LCAT_DIT_HEADS, HD = LCAT_DIT_HEAD_DIM;
    const int64_t cond_kv = (kc_bf && vc_bf && cond_kv_in > 0) ? cond_kv_in
                          : (kc && kc->data) ? kc->shape[0] : 0;
    const int64_t total_kv = rows + cond_kv;
    if (rows <= 0 || x_noise->shape[0] != rows || HD != 128) return 0;

    const int use_i8 = dit_i8_enabled();
    uint16_t *d_x = NULL, *d_nm = NULL, *d_q = NULL;
    uint16_t *d_kall = NULL, *d_vall = NULL;
    uint16_t *d_att = NULL, *d_o = NULL, *d_k = NULL, *d_v = NULL;
    float *d_gate_own = NULL, *d_qb_own = NULL, *d_kb_own = NULL, *d_vb_own = NULL, *d_ob_own = NULL;
    float *d_qnw_own = NULL, *d_knw_own = NULL, *d_m0_own = NULL, *d_m1_own = NULL;
    const float *d_gate = NULL, *d_qb = NULL, *d_kb = NULL, *d_vb = NULL, *d_ob = NULL;
    const float *d_qnw = NULL, *d_knw = NULL, *d_m0 = NULL, *d_m1 = NULL;
    void *wq = NULL, *wk = NULL, *wv = NULL, *wo = NULL;
    const void *wq8 = NULL, *wk8 = NULL, *wv8 = NULL, *wo8 = NULL;
    const float *sq8 = NULL, *sk8 = NULL, *sv8 = NULL, *so8 = NULL;
    void *scratch = NULL;
    int ok = 0, own_x = 1, free_x = 1;
    double t_proj0 = g_dit_fine ? dit_now_ms() : 0.0;

    if (act && act->ptr && act->is_bf16) {
        d_x = (uint16_t *)act->ptr; act->ptr = NULL; act->is_bf16 = 0; own_x = 0;
    } else if (act && act->ptr) {
        d_x = (uint16_t *)lcat_cuda_dev_alloc_bytes((size_t)rows * D * 2);
        if (!d_x || !lcat_cuda_dev_cast_bf16(d_x, act->ptr, (size_t)rows * D)) {
            lcat_cuda_dev_free(act->ptr); act->ptr = NULL;
            failf(error, size, "self bf16: cast x"); goto done;
        }
        lcat_cuda_dev_free(act->ptr); act->ptr = NULL; own_x = 0;
    } else {
        d_x = (uint16_t *)lcat_cuda_dev_alloc_bytes((size_t)rows * D * 2);
    }
    d_nm = (uint16_t *)lcat_cuda_dev_alloc_bytes((size_t)rows * D * 2);
    d_q = (uint16_t *)lcat_cuda_dev_alloc_bytes((size_t)rows * D * 2);
    d_kall = (uint16_t *)lcat_cuda_dev_alloc_bytes((size_t)total_kv * D * 2);
    d_vall = (uint16_t *)lcat_cuda_dev_alloc_bytes((size_t)total_kv * D * 2);
    d_att = d_nm;
    d_o = d_q;
    if (d_kall) d_k = d_kall + cond_kv * D;
    if (d_vall) d_v = d_vall + cond_kv * D;
    if (d_small) {
        d_qb = d_small->qb; d_kb = d_small->kb; d_vb = d_small->vb; d_ob = d_small->ob;
        d_qnw = d_small->qnw; d_knw = d_small->knw;
    } else {
        d_qb_own = lcat_cuda_dev_alloc((size_t)D);
        d_kb_own = lcat_cuda_dev_alloc((size_t)D);
        d_vb_own = lcat_cuda_dev_alloc((size_t)D);
        d_ob_own = lcat_cuda_dev_alloc((size_t)D);
        d_qnw_own = lcat_cuda_dev_alloc((size_t)HD);
        d_knw_own = lcat_cuda_dev_alloc((size_t)HD);
        d_qb = d_qb_own; d_kb = d_kb_own; d_vb = d_vb_own; d_ob = d_ob_own;
        d_qnw = d_qnw_own; d_knw = d_knw_own;
    }
    if (d_mod_in) {
        d_m0 = d_mod_in; d_m1 = d_mod_in + D; d_gate = d_mod_in + 2 * D;
    } else {
        d_gate_own = lcat_cuda_dev_alloc((size_t)D);
        d_m0_own = lcat_cuda_dev_alloc((size_t)D);
        d_m1_own = lcat_cuda_dev_alloc((size_t)D);
        d_gate = d_gate_own; d_m0 = d_m0_own; d_m1 = d_m1_own;
    }
    if (use_i8) scratch = lcat_cuda_dev_alloc_bytes((size_t)rows * D);
    if (!d_x || !d_nm || !d_q || !d_k || !d_v || !d_kall || !d_vall ||
        !d_gate || !d_qb || !d_kb || !d_vb || !d_ob || !d_qnw || !d_knw ||
        !d_m0 || !d_m1 || (use_i8 && !scratch)) {
        failf(error, size, "self bf16: device OOM"); goto done;
    }
    if (devw) {
        wq = devw->sq; wk = devw->sk; wv = devw->sv; wo = devw->so;
        wq8 = devw->i8[0]; wk8 = devw->i8[1]; wv8 = devw->i8[2]; wo8 = devw->i8[3];
        sq8 = devw->sc[0]; sk8 = devw->sc[1]; sv8 = devw->sc[2]; so8 = devw->sc[3];
    } else {
        wq = lcat_cuda_dev_weight_bf16(qw->data, qw->shape[0], qw->shape[1]);
        wk = lcat_cuda_dev_weight_bf16(kw->data, kw->shape[0], kw->shape[1]);
        wv = lcat_cuda_dev_weight_bf16(vw->data, vw->shape[0], vw->shape[1]);
        wo = lcat_cuda_dev_weight_bf16(ow->data, ow->shape[0], ow->shape[1]);
    }
    if (!(wq || wq8) || !(wk || wk8) || !(wv || wv8) || !(wo || wo8)) {
        failf(error, size, "self bf16: weight upload failed"); goto done;
    }
    if (!d_pe_noise) {
        failf(error, size, "self bf16: no device RoPE table"); goto done;
    }
    const float *d_cos = d_pe_noise;
    const float *d_sin = d_pe_noise + rows * LCAT_DIT_HEAD_DIM;
    /* Overlap cond_cache BF16 H2D on g_copy_stream (slot 2) with the ~18 ms of
     * layernorm_affine_rotquant + Q/K/V I8MMA + LoRA + rms_rope compute! */
    int cond_async = 0;
    if (cond_kv > 0 && kc_bf && vc_bf && lcat_cuda_copy_stream_init()) {
        const size_t bytes = (size_t)cond_kv * D * sizeof(uint16_t);
        if (lcat_cuda_compute_record(2) &&
            lcat_cuda_copy_wait_compute(2) &&
            lcat_cuda_copy_stream_upload_bytes(d_kall, kc_bf, bytes) &&
            lcat_cuda_copy_stream_upload_bytes(d_vall, vc_bf, bytes) &&
            lcat_cuda_copy_stream_record(2)) {
            cond_async = 1;
        }
    }
    if ((own_x && !dev_upload_bf16_from_f32(d_x, x_noise->data, (size_t)rows * D)) ||
        (d_gate_own && !lcat_cuda_dev_upload(d_gate_own, m_noise[2], (size_t)D)) ||
        (d_m0_own && !lcat_cuda_dev_upload(d_m0_own, m_noise[0], (size_t)D)) ||
        (d_m1_own && !lcat_cuda_dev_upload(d_m1_own, m_noise[1], (size_t)D)) ||
        (d_qb_own && !lcat_cuda_dev_upload(d_qb_own, qb->data, (size_t)D)) ||
        (d_kb_own && !lcat_cuda_dev_upload(d_kb_own, kb->data, (size_t)D)) ||
        (d_vb_own && !lcat_cuda_dev_upload(d_vb_own, vb->data, (size_t)D)) ||
        (d_ob_own && !lcat_cuda_dev_upload(d_ob_own, ob->data, (size_t)D)) ||
        (d_qnw_own && !lcat_cuda_dev_upload(d_qnw_own, qn->data, (size_t)HD)) ||
        (d_knw_own && !lcat_cuda_dev_upload(d_knw_own, kn->data, (size_t)HD))) {
        if (cond_async) lcat_cuda_copy_stream_wait_slot_done(2);
        failf(error, size, "self bf16 upload: %s", lcat_cuda_last_error()); goto done;
    }
    const int has_lora = (!g_dit_nolora && lora && lora->active >= 0);
    float *axs = use_i8 ? dev_xs(rows) : NULL;
    if (use_i8 && !axs) {
        if (cond_async) lcat_cuda_copy_stream_wait_slot_done(2);
        failf(error, size, "self bf16: scale buffer"); goto done;
    }
    const void *aqkv = use_i8 ? scratch : (const void *)d_nm;
    if (use_i8) {
        ok = lcat_cuda_dev_layernorm_affine_rotquant_bf16(
                 d_x, NULL, NULL, d_m1, d_m0, rows, D, scratch, axs,
                 has_lora ? d_nm : NULL);
    } else {
        ok = lcat_cuda_dev_layernorm_affine_bf16(d_x, NULL, NULL, d_m1, d_m0, rows, D, d_nm);
    }
    {
        const void *lhqkv = NULL, *upqkv[3] = {NULL, NULL, NULL};
        int64_t lldqkv = 0, lrankqkv = 0;
        int fused_qkv = 0;
        if (ok && has_lora && use_i8 && wq8 && sq8 && wk8 && sk8 && wv8 && sv8 &&
            dit_i8_fused_lora_ok()) {
            static const lcat_lora_module_id mqkv[3] = {
                LCAT_LORA_SELF_ATTN_Q, LCAT_LORA_SELF_ATTN_K, LCAT_LORA_SELF_ATTN_V
            };
            int prc = lcat_lora_prep_group_bf16(lora, layer, mqkv, 3, d_nm, rows,
                                                &lhqkv, &lldqkv, &lrankqkv, upqkv, error, size);
            if (prc < 0) ok = 0;
            else fused_qkv = (prc == 1);
        }
        const void *lhq = lhqkv;
        const void *lhk = lhqkv ? ((const uint16_t *)lhqkv + lrankqkv) : NULL;
        const void *lhv = lhqkv ? ((const uint16_t *)lhqkv + 2 * lrankqkv) : NULL;
        ok = ok &&
             dev_linear_prepped_bf16_lora(aqkv, rows, D, wq, wq8, sq8, D, d_qb, axs, lhq, lldqkv, upqkv[0], lrankqkv, d_q) &&
             dev_linear_prepped_bf16_lora(aqkv, rows, D, wk, wk8, sk8, D, d_kb, axs, lhk, lldqkv, upqkv[1], lrankqkv, d_k) &&
             dev_linear_prepped_bf16_lora(aqkv, rows, D, wv, wv8, sv8, D, d_vb, axs, lhv, lldqkv, upqkv[2], lrankqkv, d_v);
        if (g_dit_fine) {
            lcat_cuda_dev_sync();
            g_dit_qkv_ms += dit_now_ms() - t_proj0;
            t_proj0 = dit_now_ms();
        }
        if (ok && has_lora && !fused_qkv) {
            ok = lora_group3_bf16(lora, layer, LCAT_LORA_SELF_ATTN_Q,
                                  LCAT_LORA_SELF_ATTN_K, LCAT_LORA_SELF_ATTN_V,
                                  d_nm, rows, d_q, d_k, d_v, error, size);
        }
    }
    if (ok)
        ok = lcat_cuda_dev_rmsnorm_rope_heads_bf16(
                 d_q, d_k, d_qnw, d_knw, d_cos, d_sin, rows, H, HD);
    if (g_dit_fine) {
        lcat_cuda_dev_sync();
        g_dit_rms_ms += dit_now_ms() - t_proj0;
        t_proj0 = dit_now_ms();
    }
    if (!ok) {
        if (cond_async) lcat_cuda_copy_stream_wait_slot_done(2);
        failf(error, size, "self bf16 qkv: %s", lcat_cuda_last_error()); goto done;
    }
    if (cond_kv > 0) {
        if (cond_async) {
            ok = lcat_cuda_compute_wait_copy(2);
        } else if (kc_bf && vc_bf) {
            const size_t bytes = (size_t)cond_kv * D * sizeof(uint16_t);
            ok = lcat_cuda_dev_upload_bytes(d_kall, kc_bf, bytes) &&
                 lcat_cuda_dev_upload_bytes(d_vall, vc_bf, bytes);
        } else {
            ok = dev_upload_bf16_from_f32(d_kall, kc->data, (size_t)cond_kv * D) &&
                 dev_upload_bf16_from_f32(d_vall, vc->data, (size_t)cond_kv * D);
        }
    }
    if (!ok) { failf(error, size, "self bf16 kv: %s", lcat_cuda_last_error()); goto done; }
    if (speaker_masks && mask_speakers > 0 && frame_tokens > 0 &&
        frame_tokens <= total_kv && attn_map_out) {
        if (!lcat_cuda_attention_speaker_map_bf16_dev(
                d_q, d_kall, speaker_masks, rows, frame_tokens, H, HD,
                mask_speakers, attn_map_out)) {
            failf(error, size, "self bf16 speaker_map: %s", lcat_cuda_last_error());
            goto done;
        }
        dump_dit("speaker_attn_map", attn_map_out);
    }
    if (ref_mask_a >= 0 && ref_mask_b > ref_mask_a && ref_mask_b <= rows) {
        struct { int64_t qa, qb, ka, kb; } parts[3] = {
            {0, ref_mask_a, 0, total_kv},
            {ref_mask_a, ref_mask_b, ref_len, total_kv},
            {ref_mask_b, rows, 0, total_kv}
        };
        for (int p = 0; p < 3 && ok; ++p) {
            int64_t qa = parts[p].qa, qb = parts[p].qb;
            int64_t ka = parts[p].ka, kb = parts[p].kb;
            if (qb <= qa) continue;
            ok = lcat_cuda_attention_tc_bf16_dev(d_q + qa * D,
                                                 d_kall + ka * D,
                                                 d_vall + ka * D,
                                                 qb - qa, kb - ka, H, HD, 0,
                                                 d_att + qa * D);
        }
        if (!ok) { failf(error, size, "self bf16 refmask: %s", lcat_cuda_last_error()); goto done; }
    } else if (lcat_sol_attn_should_use(sol, layer, sigma, (int)total_kv)) {
        lcat_sol_attn_options sopt = *sol;
        const int sink1 = (int)((cond_kv + LCAT_SOL_BLOCK - 1) / LCAT_SOL_BLOCK);
        sopt.sink_block0 = 0;
        sopt.sink_block1 = sink1;
        ok = lcat_cuda_sol_attn_bf16_dev(d_q, d_kall, d_vall, (int)total_kv, (int)H,
                                         sopt.tau, sopt.token_aug, sopt.sink_block0,
                                         sopt.sink_block1, sopt.sink_q0, sopt.sink_q1,
                                         (int)cond_kv, d_att);
        if (!ok) { failf(error, size, "self bf16 sol: %s", lcat_cuda_last_error()); goto done; }
    } else {
        ok = lcat_cuda_attention_tc_bf16_dev(d_q, d_kall, d_vall, rows, total_kv,
                                             H, HD, 0, d_att);
    }
    if (g_dit_fine) {
        lcat_cuda_dev_sync();
        g_dit_attn_ms += dit_now_ms() - t_proj0;
        t_proj0 = dit_now_ms();
    }
    ok = ok && dev_linear_bf16_lora(d_att, rows, D, wo, wo8, so8, D, d_ob, d_o,
                                    scratch, lora, layer, LCAT_LORA_SELF_ATTN_O,
                                    has_lora, error, size);
    if (g_dit_fine) {
        lcat_cuda_dev_sync();
        g_dit_proj_ms += dit_now_ms() - t_proj0;
    }
    if (ok) {
        ok = lcat_cuda_dev_gated_residual_bf16(d_x, d_o, d_gate, rows * D, D) &&
             ((act && act->keep && !g_dit_fine) ? 1 : lcat_cuda_dev_sync());
        if (ok && act && act->keep) {
            act->ptr = (float *)d_x;
            act->is_bf16 = 1;
            free_x = 0;
        } else if (ok) {
            ok = dev_download_f32_from_bf16(x_noise->data, d_x, (size_t)rows * D);
        }
    }
    if (!ok) failf(error, size, "self bf16 attn: %s", lcat_cuda_last_error());
done:
    if (free_x) lcat_cuda_dev_free((float *)d_x);
    lcat_cuda_dev_free((float *)d_nm); lcat_cuda_dev_free((float *)d_q);
    lcat_cuda_dev_free((float *)d_kall); lcat_cuda_dev_free((float *)d_vall);
    lcat_cuda_dev_free(d_gate_own);
    lcat_cuda_dev_free(d_qb_own); lcat_cuda_dev_free(d_kb_own); lcat_cuda_dev_free(d_vb_own);
    lcat_cuda_dev_free(d_ob_own); lcat_cuda_dev_free(d_qnw_own); lcat_cuda_dev_free(d_knw_own);
    lcat_cuda_dev_free(d_m0_own); lcat_cuda_dev_free(d_m1_own);
    lcat_cuda_dev_free((float *)scratch);
    if (!devw) {
        lcat_cuda_dev_free((float *)wq); lcat_cuda_dev_free((float *)wk);
        lcat_cuda_dev_free((float *)wv); lcat_cuda_dev_free((float *)wo);
    }
    return ok;
}

static int self_attn_dev(lcat_f32_tensor *x_noise, int noise_len,
                         lcat_dev_act *act,
                         float *const *m_noise,
                         const lcat_f32_tensor *qw, const lcat_f32_tensor *qb,
                         const lcat_f32_tensor *kw, const lcat_f32_tensor *kb,
                         const lcat_f32_tensor *vw, const lcat_f32_tensor *vb,
                         const lcat_f32_tensor *ow, const lcat_f32_tensor *ob,
                         const lcat_f32_tensor *qn, const lcat_f32_tensor *kn,
                         const lcat_dit_small_dev *d_small,
                         const float *d_mod_in,
                         const float *d_pe_noise,
                         const lcat_f32_tensor *kc, const lcat_f32_tensor *vc,
                         const uint16_t *kc_bf, const uint16_t *vc_bf,
                         int cond_kv_in,
                         int ref_len, int ref_mask_a, int ref_mask_b,
                         const float *speaker_masks, int mask_speakers,
                         int frame_tokens, lcat_f32_tensor *attn_map_out,
                         const lcat_sol_attn_options *sol, float sigma,
                         const lcat_lora_ctx *lora, int layer,
                         const lcat_dev_weights *devw,
                         char *error, size_t size) {
    if (dit_bf16_act_enabled())
        return self_attn_bf16_dev(x_noise, noise_len, act, m_noise,
                                  qw, qb, kw, kb, vw, vb, ow, ob, qn, kn,
                                  d_small, d_mod_in,
                                  d_pe_noise, kc, vc, kc_bf, vc_bf, cond_kv_in,
                                  ref_len, ref_mask_a, ref_mask_b,
                                  speaker_masks, mask_speakers, frame_tokens,
                                  attn_map_out, sol, sigma, lora, layer, devw,
                                  error, size);
    const int64_t rows = noise_len, D = LCAT_DIT_DIM;
    const int64_t H = LCAT_DIT_HEADS, HD = LCAT_DIT_HEAD_DIM;
    const int64_t cond_kv = (kc_bf && vc_bf && cond_kv_in > 0) ? cond_kv_in
                          : (kc && kc->data) ? kc->shape[0] : 0;
    const int64_t total_kv = rows + cond_kv;
    if (rows <= 0 || x_noise->shape[0] != rows) return 0;

    /* P0 follow-up: the noise K/V are projected straight into the tail of the
     * [cond | noise] buffers, and d_nm / d_q are reused once their last reader
     * is done (attention output, o-projection), so the chain holds three
     * row-wide buffers instead of seven.  At 48k rows that is ~3.2 GB less
     * VRAM and one 1.6 GB D2D copy less per layer. */
    float *d_x = NULL, *d_nm = NULL, *d_q = NULL;
    float *d_att = NULL, *d_o = NULL, *d_kall = NULL, *d_vall = NULL;
    float *d_k = NULL, *d_v = NULL;
    float *d_gate = NULL;
    const float *d_cos = NULL, *d_sin = NULL;  /* alias into d_pe_noise */
    float *d_qb = NULL, *d_kb = NULL, *d_vb = NULL, *d_ob = NULL;
    float *d_qnw = NULL, *d_knw = NULL, *d_m0 = NULL, *d_m1 = NULL;
    void *wq = NULL, *wk = NULL, *wv = NULL, *wo = NULL;
    const void *wq8 = NULL, *wk8 = NULL, *wv8 = NULL, *wo8 = NULL;
    const float *sq8 = NULL, *sk8 = NULL, *sv8 = NULL, *so8 = NULL;
    void *scratch = NULL;
    int ok = 0;
    int own_x = 1;   /* M8s: borrow the incoming activation when handed one */
    int free_x = 1;  /* cleared when the result is handed to the next chain */
    double t_proj0 = g_dit_fine ? dit_now_ms() : 0.0;

    /* take ownership of the handed-off activation: the caller's slot is
     * cleared so a later keep=0 free cannot double-release it */
    if (act && act->ptr) { d_x = act->ptr; act->ptr = NULL; own_x = 0; }
    else d_x = lcat_cuda_dev_alloc((size_t)rows * D);
    d_nm = lcat_cuda_dev_alloc((size_t)rows * D);
    d_q = lcat_cuda_dev_alloc((size_t)rows * D);
    d_kall = lcat_cuda_dev_alloc((size_t)total_kv * D);
    d_vall = lcat_cuda_dev_alloc((size_t)total_kv * D);
    /* aliases: d_nm is dead after the LoRA deltas read it, d_q after the
     * attention kernels read it. */
    d_att = d_nm;
    d_o = d_q;
    if (d_kall) d_k = d_kall + cond_kv * D;
    if (d_vall) d_v = d_vall + cond_kv * D;
    d_gate = lcat_cuda_dev_alloc((size_t)D);
    d_qb = lcat_cuda_dev_alloc((size_t)D);
    d_kb = lcat_cuda_dev_alloc((size_t)D);
    d_vb = lcat_cuda_dev_alloc((size_t)D);
    d_ob = lcat_cuda_dev_alloc((size_t)D);
    d_qnw = lcat_cuda_dev_alloc((size_t)HD);
    d_knw = lcat_cuda_dev_alloc((size_t)HD);
    d_m0 = lcat_cuda_dev_alloc((size_t)D);
    d_m1 = lcat_cuda_dev_alloc((size_t)D);
    scratch = lcat_cuda_dev_alloc_bytes((size_t)rows * (size_t)D * 2);
    if (!d_x || !d_nm || !d_q || !d_k || !d_v || !d_kall ||
        !d_vall || !d_gate || !d_qb || !d_kb || !d_vb ||
        !d_ob || !d_qnw || !d_knw || !d_m0 || !d_m1 || !scratch) {
        failf(error, size, "self dev: device OOM");
        goto done;
    }
    if (devw) {
        /* M8j: pre-dequantised on device from raw I8+scales; borrow the
         * caller-owned pointers (freed in block_two_stream). */
        wq = devw->sq; wk = devw->sk; wv = devw->sv; wo = devw->so;
        /* M11h: the raw ConvRot payload the mma kernel consumes */
        wq8 = devw->i8[0]; wk8 = devw->i8[1];
        wv8 = devw->i8[2]; wo8 = devw->i8[3];
        sq8 = devw->sc[0]; sk8 = devw->sc[1];
        sv8 = devw->sc[2]; so8 = devw->sc[3];
    } else {
        wq = lcat_cuda_dev_weight_bf16(qw->data, qw->shape[0], qw->shape[1]);
        wk = lcat_cuda_dev_weight_bf16(kw->data, kw->shape[0], kw->shape[1]);
        wv = lcat_cuda_dev_weight_bf16(vw->data, vw->shape[0], vw->shape[1]);
        wo = lcat_cuda_dev_weight_bf16(ow->data, ow->shape[0], ow->shape[1]);
    }
    if (!(wq || wq8) || !(wk || wk8) || !(wv || wv8) || !(wo || wo8)) {
        failf(error, size, "self dev: weight upload failed");
        goto done;
    }
    /* M8e: RoPE cos/sin are uploaded once per forward (see lcat_dit_forward)
     * and stay device-resident; d_pe_noise holds [cos(rows,D),sin(rows,D)].
     * Re-uploading them here cost ~1 GB per layer at realistic token counts. */
    if (!d_pe_noise) {
        failf(error, size, "self dev: no device RoPE table");
        goto done;
    }
    d_cos = d_pe_noise;
    d_sin = d_pe_noise + rows * LCAT_DIT_HEAD_DIM;
    if ((own_x && !lcat_cuda_dev_upload(d_x, x_noise->data, (size_t)rows * D)) ||
        !lcat_cuda_dev_upload(d_gate, m_noise[2], (size_t)D) ||
        !lcat_cuda_dev_upload(d_m0, m_noise[0], (size_t)D) ||
        !lcat_cuda_dev_upload(d_m1, m_noise[1], (size_t)D) ||
        !lcat_cuda_dev_upload(d_qb, qb->data, (size_t)D) ||
        !lcat_cuda_dev_upload(d_kb, kb->data, (size_t)D) ||
        !lcat_cuda_dev_upload(d_vb, vb->data, (size_t)D) ||
        !lcat_cuda_dev_upload(d_ob, ob->data, (size_t)D) ||
        !lcat_cuda_dev_upload(d_qnw, qn->data, (size_t)HD) ||
        !lcat_cuda_dev_upload(d_knw, kn->data, (size_t)HD)) {
        failf(error, size, "self dev upload: %s", lcat_cuda_last_error());
        goto done;
    }
    float *axs = dev_xs(rows);
    if (!axs) { failf(error, size, "self dev: scale buffer"); goto done; }
    ok = lcat_cuda_dev_layernorm_affine(d_x, NULL, NULL, d_m1, d_m0, rows, D, d_nm) &&
         /* M9i: q, k and v all read d_nm, so the f32->bf16 cast runs once
          * instead of three times (0.88 GB of traffic each at the production
          * width).  The GEMMs then take the shared bf16 copy. */
         dev_act_prep(d_nm, rows, D, scratch, axs) &&
         dev_linear_prepped(scratch, rows, D, wq, wq8, sq8, D, d_qb, axs, d_q, d_q) &&
         dev_linear_prepped(scratch, rows, D, wk, wk8, sk8, D, d_kb, axs, d_k, d_k) &&
         dev_linear_prepped(scratch, rows, D, wv, wv8, sv8, D, d_vb, axs, d_v, d_v);
    /* M11b: the profiler's `attn` counter only ever fired in the host path,
     * so every "attention is cheap" conclusion drawn from it was unfounded.
     * Split the device chain into projection / attention / o-projection here. */
    if (g_dit_fine) {
        /* every device GEMM here is async; without a sync the timestamp only
         * measures launches and the *next* bucket inherits the real work */
        lcat_cuda_dev_sync();
        g_dit_qkv_ms += dit_now_ms() - t_proj0;
        t_proj0 = dit_now_ms();
    }
    /* M8f: add the bypass LoRA deltas to q/k/v on the device before rmsnorm
     * and RoPE, matching the host path's linear_lora_fwd ordering. */
    if (ok && lora && lora->active >= 0) {
        ok = lora_group3(lora, layer, LCAT_LORA_SELF_ATTN_Q,
                         LCAT_LORA_SELF_ATTN_K, LCAT_LORA_SELF_ATTN_V,
                         d_nm, rows, d_q, d_k, d_v, error, size);
    }
    if (ok)
        ok = lcat_cuda_dev_rmsnorm(d_q, d_qnw, rows * H, HD, d_q) &&
             lcat_cuda_dev_rmsnorm(d_k, d_knw, rows * H, HD, d_k) &&
             lcat_cuda_dev_apply_rope_heads(d_q, d_k, d_cos, d_sin, rows, D,
                                            LCAT_DIT_HEAD_DIM, 1, 1);
    if (g_dit_fine) {
        lcat_cuda_dev_sync();
        g_dit_rms_ms += dit_now_ms() - t_proj0;
        t_proj0 = dit_now_ms();
    }
    if (!ok) { failf(error, size, "self dev qkv: %s", lcat_cuda_last_error()); goto done; }
    /* K/V for the attention are [cond | noise].  The noise half is already in
     * place: the projections above wrote straight into the tail of d_kall /
     * d_vall, so only the cached cond half has to be filled in. */
    if (cond_kv > 0) {
        if (kc_bf && vc_bf) {
            /* M7: bf16 cache -> half the H2D bytes, widened on the device. */
            const size_t bytes = (size_t)cond_kv * D * sizeof(uint16_t);
            void *stage = lcat_cuda_dev_alloc_bytes(bytes);
            ok = stage != NULL &&
                 lcat_cuda_dev_upload_bytes(stage, kc_bf, bytes) &&
                 lcat_cuda_bf16_to_f32_dev((const uint16_t *)stage, d_kall,
                                           (size_t)cond_kv * D) &&
                 lcat_cuda_dev_upload_bytes(stage, vc_bf, bytes) &&
                 lcat_cuda_bf16_to_f32_dev((const uint16_t *)stage, d_vall,
                                           (size_t)cond_kv * D);
            if (stage) lcat_cuda_dev_free((float *)stage);
        } else {
            ok = lcat_cuda_dev_upload(d_kall, kc->data, (size_t)cond_kv * D) &&
                 lcat_cuda_dev_upload(d_vall, vc->data, (size_t)cond_kv * D);
        }
    }
    if (!ok) { failf(error, size, "self dev kv: %s", lcat_cuda_last_error()); goto done; }
    /* Parity fix: compute speaker attention map directly on GPU from d_q and
     * the first frame of d_kall (matches model_longcat.py forward_noise). */
    if (speaker_masks && mask_speakers > 0 && frame_tokens > 0 &&
        frame_tokens <= total_kv && attn_map_out) {
        if (!lcat_cuda_attention_speaker_map_dev(d_q, d_kall, speaker_masks,
                                                 rows, frame_tokens, H, HD,
                                                 mask_speakers, attn_map_out)) {
            failf(error, size, "self dev speaker_map: %s", lcat_cuda_last_error());
            goto done;
        }
        dump_dit("speaker_attn_map", attn_map_out);
    }
    /* Parity fix: honour ref_mask_frame_range (3-part attention skipping the
     * leading ref_len tokens for frames near ref_frame_index). */
    if (ref_mask_a >= 0 && ref_mask_b > ref_mask_a && ref_mask_b <= rows) {
        struct { int64_t qa, qb, ka, kb; } parts[3] = {
            {0, ref_mask_a, 0, total_kv},
            {ref_mask_a, ref_mask_b, ref_len, total_kv},
            {ref_mask_b, rows, 0, total_kv}
        };
        for (int p = 0; p < 3 && ok; ++p) {
            int64_t qa = parts[p].qa, qb = parts[p].qb;
            int64_t ka = parts[p].ka, kb = parts[p].kb;
            if (qb <= qa) continue;
            ok = lcat_cuda_attention_tc_dev(d_q + qa * D,
                                            d_kall + ka * D,
                                            d_vall + ka * D,
                                            qb - qa, kb - ka, H, HD, 0,
                                            d_att + qa * D);
        }
        if (!ok) { failf(error, size, "self dev refmask: %s", lcat_cuda_last_error()); goto done; }
    } else if (lcat_sol_attn_should_use(sol, layer, sigma, (int)total_kv)) {
        lcat_sol_attn_options sopt = *sol;
        const int sink1 = (int)((cond_kv + LCAT_SOL_BLOCK - 1) / LCAT_SOL_BLOCK);
        sopt.sink_block0 = 0;
        sopt.sink_block1 = sink1;
        /* P0 follow-up: the kernel takes the query stream without the condition
         * prefix (off = cond_kv) and writes the noise rows straight into
         * d_att, so the [cond | noise] q pad and the sol output buffer -- and
         * the two full-size copies that fed them -- are gone. */
        ok = lcat_cuda_sol_attn_dev(d_q, d_kall, d_vall, (int)total_kv, (int)H,
                                    sopt.tau, sopt.token_aug, sopt.sink_block0,
                                    sopt.sink_block1, sopt.sink_q0, sopt.sink_q1,
                                    (int)cond_kv, d_att);
        if (!ok) { failf(error, size, "self dev sol: %s", lcat_cuda_last_error()); goto done; }
    } else {
        ok = lcat_cuda_attention_tc_dev(d_q, d_kall, d_vall, rows, total_kv, H, HD,
                                        0, d_att);
    }
    if (g_dit_fine) {
        lcat_cuda_dev_sync();
        g_dit_attn_ms += dit_now_ms() - t_proj0;
        t_proj0 = dit_now_ms();
    }
    ok = ok && dev_linear(d_att, rows, D, wo, wo8, so8, D, d_ob, d_o, scratch);
    if (g_dit_fine) {
        lcat_cuda_dev_sync();
        g_dit_proj_ms += dit_now_ms() - t_proj0;
    }
    /* M8f: the o-projection delta is applied to the attention output. */
    if (ok && lora && lora->active >= 0)
        ok = lcat_lora_delta_dev(lora, layer, LCAT_LORA_SELF_ATTN_O,
                                 d_att, rows, d_o, error, size);
    if (ok) {
        ok = lcat_cuda_dev_gated_residual(d_x, d_o, d_gate, rows * D, D) &&
             ((act && act->keep && !g_dit_fine) ? 1 : lcat_cuda_dev_sync());
        if (ok && act && act->keep) {
            /* hand the resident activation to the next chain */
            act->ptr = d_x;
            free_x = 0;
        } else if (ok) {
            ok = lcat_cuda_dev_download(x_noise->data, d_x, (size_t)rows * D);
        }
    }
    if (!ok) failf(error, size, "self dev attn: %s", lcat_cuda_last_error());
done:
    if (free_x) lcat_cuda_dev_free(d_x);
    /* d_att aliases d_nm and d_o aliases d_q; d_k/d_v are interior pointers
     * into d_kall/d_vall, so only the base allocations are released. */
    lcat_cuda_dev_free(d_nm); lcat_cuda_dev_free(d_q);
    lcat_cuda_dev_free(d_kall); lcat_cuda_dev_free(d_vall);
    /* d_cos/d_sin alias d_pe_noise (owned by lcat_dit_forward) -- do not free. */
    lcat_cuda_dev_free(d_gate);
    lcat_cuda_dev_free(d_qb); lcat_cuda_dev_free(d_kb); lcat_cuda_dev_free(d_vb);
    lcat_cuda_dev_free(d_ob); lcat_cuda_dev_free(d_qnw); lcat_cuda_dev_free(d_knw);
    lcat_cuda_dev_free(d_m0); lcat_cuda_dev_free(d_m1);
    lcat_cuda_dev_free((float *)scratch);
    if (!devw) {  /* M8j: borrowed weights are owned by block_two_stream */
        lcat_cuda_dev_free((float *)wq); lcat_cuda_dev_free((float *)wk);
        lcat_cuda_dev_free((float *)wv); lcat_cuda_dev_free((float *)wo);
    }
    return ok;
}

/* One transformer block on the two streams. All weights for `layer` are
 * loaded here and freed on return, so peak weight memory is one block. */
static int block_two_stream(const lcat_st_header *h, int layer,
                            lcat_f32_tensor *x_cond, int cond_len,
                            const float *pe_cond,
                            lcat_f32_tensor *x_noise, int noise_len,
                            const float *pe_noise, const float *d_pe_noise,
                            const float *d_pe_cond,
                            const lcat_f32_tensor *context, const float *d_context,
                            const float *e_cond, const float *e_noise,
                            const float *d_e_noise,
                            int ref_len, int ref_mask_a, int ref_mask_b,
                            lcat_dit_cond_cache *cache, int ffn_chunk,
                            int frames, int frame_tokens,
                            const lcat_f32_tensor *audio,
                            const lcat_f32_tensor *audio_null,
                            float audio_strength,
                            const float *d_audio, const float *d_audio_null,
                            const float *speaker_masks, int num_speakers,
                            int mask_speakers,
                            float sigma, const lcat_sol_attn_options *sol,
                            const lcat_lora_ctx *lora,
                            lcat_dev_wpool *wpool,
                            lcat_dev_act *act_inout, lcat_dev_act *cond_act,
                            int keep_after_block, int is_last_layer,
                            char *error, size_t size) {
    char prefix[64], name[256];
    snprintf(prefix, sizeof(prefix), "blocks.%d.", layer);
    /* M10: whether this block runs the audio chain at all.  Decided once here
     * because it also gates whether the audio ConvRot matrices are brought to
     * the device. */
    const int has_audio = audio && audio->data && frames > 0 &&
                          noise_len == frames * frame_tokens;
#define LOAD(suffix, var, tr) do {                                          \
        snprintf(name, sizeof(name), "%s%s", prefix, (suffix));             \
        if (!load_f32(h, name, &(var), error, size, (tr))) goto cleanup;    \
    } while (0)
/* M8j: skip the host F32 materialisation of a big matrix when its device
 * bf16 twin is already resident. */
#define LOAD_OR_DEV(suffix, var, tr, need) do {                             \
        if (need) LOAD(suffix, var, tr);                                    \
    } while (0)

    lcat_f32_tensor modw = {0}, modb = {0}, mod = {0};
    lcat_f32_tensor qw = {0}, qb = {0}, kw = {0}, kb = {0}, vw = {0}, vb = {0}, ow = {0}, ob = {0};
    lcat_f32_tensor qn = {0}, kn = {0}, n3g = {0}, n3b = {0};
    lcat_f32_tensor cqw = {0}, cqb = {0}, ckw = {0}, ckb = {0}, cvw = {0}, cvb = {0}, cow = {0}, cob = {0};
    lcat_f32_tensor cqn = {0}, ckn = {0};
    lcat_f32_tensor w1 = {0}, w2 = {0}, w3 = {0};
    lcat_f32_tensor *weights[] = {
        &modw, &modb, &mod, &qw, &qb, &kw, &kb, &vw, &vb, &ow, &ob,
        &qn, &kn, &n3g, &n3b, &cqw, &cqb, &ckw, &ckb, &cvw, &cvb, &cow, &cob,
        &cqn, &ckn, &w1, &w2, &w3
    };

    lcat_f32_tensor normed = {0}, ada = {0}, q = {0}, k = {0}, v = {0};
    /* cond K/V always live for this block, whether cached or freshly computed */
    lcat_f32_tensor kc_local = {0}, vc_local = {0};
    lcat_f32_tensor qn_out = {0}, kn_out = {0}, att = {0}, oproj = {0};
    lcat_f32_tensor sol_out = {0};   /* base allocation when att is a view */
    int att_is_view = 0;
    lcat_f32_tensor fn = {0}, cq = {0}, ck = {0}, cv = {0};
    lcat_f32_tensor cqn_out = {0}, ckn_out = {0}, catt = {0}, coproj = {0};
    lcat_f32_tensor h1 = {0}, h3 = {0}, gate = {0}, ff = {0};
    lcat_f32_tensor ev = {0}, attn_map = {0};
    float *rope_cos = NULL, *rope_sin = NULL;
    int ok = 0;
    /* M8s+: the noise activation is handed from chain to chain AND across all
     * 48 blocks on the device via act_inout (zero cross-block PCIe round-trips).
     * Dumps force per-stage host downloads so alignment tests see every tensor. */
    lcat_dev_act act_local = {0};
    lcat_dev_act *act = act_inout ? act_inout : &act_local;
    const int allow_handoff = getenv("LCAT_DIT_DUMP") == NULL;

    /* M8j: build the 11 big ConvRot matrices directly into device bf16.
     * When active, the host F32 copies of those matrices are never materialised
     * (no 620 ms butterfly dequant, no 1.07 GB F32 H2D).  Biases / RMSNorm
     * gains / modulation stay on the host: they are BF16 or tiny and are
     * uploaded by the device chains themselves.  A failure here is non-fatal:
     * clear the error and fall back to the original host-weight path. */
    lcat_dev_weights devw = {0};
    int devw_ok = 0;
    int devw_owned = 0;  /* M8k: pool buffers are borrowed, not freed per layer */
    /* M9e: the ctx handed to the device chains.  NULL once the adapter has
     * been folded into the bf16 weights, so no delta is applied twice. */
    const lcat_lora_ctx *dev_lora = lora;
    {
        const char *we = getenv("LCAT_DIT_WDEQ");
        int wdeq_off = we && (!strcmp(we, "0") || !strcmp(we, "off"));
        if (dit_dev_enabled() && !wdeq_off) {
            char werr[512] = {0};
            int loaded = 0;
            if (wpool && wpool->ready) {
                loaded = dev_weights_load_into(h, layer, has_audio, wpool, &devw,
                                               werr, sizeof(werr));
            } else {
                loaded = dev_weights_load(h, layer, has_audio, &devw, werr,
                                          sizeof(werr));
                if (loaded) devw_owned = 1;
            }
            if (loaded) {
                devw_ok = 1;
                /* M9e: bake the bypass LoRA into the bf16 weights once per
                 * layer.  Measured cost of the per-chunk deltas: 23 s per run
                 * (LCAT_DIT_NOLORA=1 A/B); the fold is ~0.4 ms for a block.
                 * Only the device chains get the folded weights, so the host
                 * fallback below keeps using `lora` on its own F32 copies. */
                if (lora && lcat_lora_fold_ready(lora, layer)) {
                    static const int fold_map[LCAT_DIT_DEVW_COUNT] = {
                        LCAT_LORA_SELF_ATTN_Q, LCAT_LORA_SELF_ATTN_K,
                        LCAT_LORA_SELF_ATTN_V, LCAT_LORA_SELF_ATTN_O,
                        LCAT_LORA_CROSS_ATTN_Q, LCAT_LORA_CROSS_ATTN_K,
                        LCAT_LORA_CROSS_ATTN_V, -1,
                        LCAT_LORA_FFN_W1, LCAT_LORA_FFN_W2, LCAT_LORA_FFN_W3,
                        -1, -1, -1, -1
                    };
                    void **fslots[LCAT_DIT_DEVW_COUNT];
                    dev_weights_slots(&devw, fslots);
                    const int fn = has_audio ? LCAT_DIT_DEVW_COUNT
                                             : LCAT_DIT_DEVW_BASE;
                    /* M11i: the W8A8 path has no bf16 slot to fold into, so
                     * it folds the quantised payload in place instead.  A
                     * resident payload survives the whole job and is folded
                     * once; the streaming scratch is re-uploaded every layer,
                     * so it is folded again each time.  Getting this wrong in
                     * either direction is silent: skipping a fold drops the
                     * adapter, repeating one applies it twice. */
                    if (dit_i8_enabled() && wpool && wpool->ready) {
                        /* A-3: use the lossless GPU-cached BF16 bypass LoRA
                         * delta uniformly across all 48 layers in I8 mode.
                         * Folding only streaming layers made output depend on
                         * LCAT_DIT_WRES_PCT, added second-quantisation error
                         * on layers [res..47], and wasted ~1.3 GB VRAM on
                         * down_f32/up_f32 fold copies.  Keep opt-in
                         * LCAT_DIT_I8_FOLD=1 only for legacy A/B debugging. */
                        static int i8_fold_opt = -1;
                        if (i8_fold_opt < 0) {
                            const char *e = getenv("LCAT_DIT_I8_FOLD");
                            i8_fold_opt = (e && (e[0] == '1' || !strcmp(e, "on")));
                        }
                        if (i8_fold_opt) {
                            const int resident_layer =
                                wpool->resident.ready && layer >= 0 &&
                                layer < wpool->resident.count;
                            int want = 0, i8_folded = 0, i8_fail = 0;
                            if (!resident_layer) {
                                for (int i = 0; i < fn; ++i)
                                    if (fold_map[i] >= 0 && devw.i8[i] && devw.sc[i])
                                        want++;
                                for (int i = 0; i < fn; ++i) {
                                    if (fold_map[i] < 0 || !devw.i8[i] || !devw.sc[i])
                                        continue;
                                    if (!lcat_lora_fold_into_i8(
                                            lora, layer,
                                            (lcat_lora_module_id)fold_map[i],
                                            devw.i8[i], devw.sc[i], 0, 0,
                                            werr, sizeof(werr))) {
                                        failf(error, size, "L%d lora fold i8: %s",
                                              layer, werr);
                                        i8_fail++;
                                    } else {
                                        i8_folded++;
                                    }
                                }
                            }
                            if (!i8_fail && want > 0 && i8_folded == want)
                                dev_lora = NULL;
                        }
                    } else {
                    /* All-or-nothing: a half-folded layer would silently
                     * apply the folded modules twice and the rest never. */
                    int fits = 1;
                    for (int i = 0; i < fn && fits; ++i) {
                        if (fold_map[i] < 0 || !*fslots[i]) continue;
                        fits = lcat_lora_fold_fits(
                            lora, layer, (lcat_lora_module_id)fold_map[i],
                            *fslots[i]);
                    }
                    if (fits) {
                        int folded = 0;
                        for (int i = 0; i < fn; ++i) {
                            if (fold_map[i] < 0 || !*fslots[i]) continue;
                            if (!lcat_lora_fold_into_dev(
                                    lora, layer,
                                    (lcat_lora_module_id)fold_map[i],
                                    *fslots[i], werr, sizeof(werr)))
                                failf(error, size, "L%d lora fold: %s",
                                      layer, werr);
                            /* keep folding: the layer is already half done */
                            folded++;
                        }
                        /* M11h: the int8 path leaves every bf16 slot NULL, so
                         * the loop above folds nothing.  Clearing dev_lora in
                         * that case would drop the adapter entirely and the
                         * layer would run with the base weights -- silently,
                         * and with a plausible-looking output.  Only stop
                         * applying deltas when something was really folded. */
                        if (folded) dev_lora = NULL;
                        if (g_dit_prof) {
                            fprintf(stderr, "dit-lorafold layer %d\n", layer);
                            fflush(stderr);
                        }
                    }
                    }
                }
            } else {
                (void)werr;  /* optional optimisation; host path remains valid */
                memset(&devw, 0, sizeof(devw));
            }
        }
    }

#define CALL(call, tag) do {                                                \
        if (!(call)) {                                                      \
            failf(error, size, "L%d %s: %s", layer, (tag),                  \
                  lcat_cuda_last_error()); goto cleanup;                    \
        }                                                                   \
    } while (0)

    /* modulation(e): SiLU(e) -> Linear(512 -> 6*dim), e stacked [noise, cond] */
    const int dump_on = getenv("LCAT_DIT_DUMP") != NULL;
    int cache_hit = cache && cache->filled && lcat_dit_cache_ready(cache, layer);
    const int need_cond_mod = (!cache_hit && cond_len > 0) ? 1 : 0;
    const int need_cond_ffn = (cond_len > 0 && !cache_hit && (!is_last_layer || dump_on)) ? 1 : 0;
    double t_mod0 = g_dit_fine ? dit_now_ms() : 0.0;
    lcat_dit_small_dev small_dev = {0};
    const float *mod_bias_cached = NULL;
    const int use_small = devw_ok && dit_bf16_act_enabled() && !dump_on &&
                          dit_small_params_get(h, wpool, layer, &small_dev, &mod_bias_cached);
    const float *d_mod_noise = NULL, *d_mod_cond = NULL;
    float *m_noise[6], *m_cond[6];
    /* M8t: the weight is step-invariant, so take the cached bf16 [512,6*dim]
     * copy when the pool has one and evaluate directly on CPU with SSE2
     * (skips 25 MB/layer PCIe upload + GPU sync; ~0.5 ms overlapped with GPU). */
    const uint16_t *modw_bf = mod_weight_bf16(h, wpool, layer, error, size);
    if (use_small && modw_bf && wpool && wpool->h_mod_pin &&
        wpool->d_mod_noise && layer >= 0 && layer < wpool->small_n) {
        float *pin_row = wpool->h_mod_pin + (size_t)layer * 12 * (size_t)LCAT_DIT_DIM;
        mod_bf16_cpu_eval_into(e_noise, e_cond, need_cond_mod, modw_bf,
                               mod_bias_cached, pin_row);
        const size_t half = (size_t)6 * LCAT_DIT_DIM;
        for (int i = 0; i < 6; ++i) {
            m_noise[i] = pin_row + i * LCAT_DIT_DIM;
            m_cond[i]  = pin_row + half + i * LCAT_DIT_DIM;
        }
        if (lcat_cuda_dev_upload_async_bytes(wpool->d_mod_noise, pin_row,
                                             half * sizeof(float))) {
            d_mod_noise = wpool->d_mod_noise;
        }
        if (need_cond_mod && wpool->d_mod_cond &&
            lcat_cuda_dev_upload_async_bytes(wpool->d_mod_cond, pin_row + half,
                                             half * sizeof(float))) {
            d_mod_cond = wpool->d_mod_cond;
        }
    } else {
        if (!modw_bf) LOAD("modulation.1.weight", modw, 1);
        if (!mod_bias_cached) LOAD("modulation.1.bias", modb, 0);
        const float *mb_ptr = mod_bias_cached ? mod_bias_cached : modb.data;
        if (modw_bf && !dump_on) {
            if (!mod_bf16_cpu_eval(e_noise, e_cond, need_cond_mod, modw_bf,
                                   mb_ptr, &mod)) {
                failf(error, size, "L%d OOM mod cpu", layer); goto cleanup;
            }
        } else {
            ev.ndim = 2; ev.shape[0] = 2; ev.shape[1] = LCAT_DIT_ADALN;
            ev.data = (float *)malloc(sizeof(float) * 2 * LCAT_DIT_ADALN);
            if (!ev.data) { failf(error, size, "L%d OOM", layer); goto cleanup; }
            memcpy(ev.data, e_noise, sizeof(float) * LCAT_DIT_ADALN);
            memcpy(ev.data + LCAT_DIT_ADALN, e_cond, sizeof(float) * LCAT_DIT_ADALN);
            lcat_f32_tensor silu_e = {0};
            if (!lcat_cuda_silu_f32(&ev, &silu_e)) {
                failf(error, size, "L%d modulation silu: %s", layer, lcat_cuda_last_error());
                goto cleanup;
            }
            if (modw_bf) {
                if (!linear_fwd_bt(&silu_e, modw_bf, LCAT_DIT_ADALN, 6 * LCAT_DIT_DIM,
                                   &modb, &mod, error, size, "modulation")) goto cleanup;
            } else if (!linear_fwd(&silu_e, &modw, &modb, &mod, error, size, "modulation")) {
                goto cleanup;
            }
            lcat_f32_free(&ev); lcat_f32_free(&silu_e);
        }
        dump_dit("mod", &mod);
        if (mod.shape[0] != 2 || mod.shape[1] != 6 * LCAT_DIT_DIM) {
            failf(error, size, "L%d modulation shape", layer); goto cleanup;
        }
        /* modulation(e) has rows [noise, cond]; each row is 6*dim. */
        {
            size_t half = (size_t)6 * LCAT_DIT_DIM;
            for (int i = 0; i < 6; ++i) {
                m_noise[i] = mod.data + i * LCAT_DIT_DIM;
                m_cond[i]  = mod.data + half + i * LCAT_DIT_DIM;
            }
        }
    }
    if (g_dit_fine) g_dit_mod_ms += dit_now_ms() - t_mod0;

    /* Host F32 self-attn weights are needed only when the host cond stream
     * actually runs (no cache) or when the device chain is unavailable.  On a
     * cond-cache hit the noise stream consumes the device-resident weights. */
    /* M2-2: the cond stream runs on the device whenever the noise stream can,
     * which removes the last consumer of the host F32 self-attention weights.
     * Dump mode keeps the host path so LCAT_DIT_DUMP output stays identical,
     * and LCAT_DIT_COND=0 pins it for A/B runs and rollback. */
    static int cond_dev_enabled_v = -1;
    if (cond_dev_enabled_v < 0) {
        const char *ce = getenv("LCAT_DIT_COND");
        cond_dev_enabled_v = !(ce && (!strcmp(ce, "0") || !strcmp(ce, "off")));
    }
    int cond_dev_ok = cond_dev_enabled_v && dit_dev_enabled() && devw_ok &&
                      d_pe_cond && cond_len > 0 && !dump_on;
    int need_host_self = !devw_ok ||
                         (cond_len > 0 && !cache_hit && !cond_dev_ok);
    const int load_self_small = !use_small || need_host_self || dump_on;
    LOAD_OR_DEV("self_attn.q.weight", qw, 1, need_host_self);
    LOAD_OR_DEV("self_attn.q.bias", qb, 0, load_self_small);
    LOAD_OR_DEV("self_attn.k.weight", kw, 1, need_host_self);
    LOAD_OR_DEV("self_attn.k.bias", kb, 0, load_self_small);
    LOAD_OR_DEV("self_attn.v.weight", vw, 1, need_host_self);
    LOAD_OR_DEV("self_attn.v.bias", vb, 0, load_self_small);
    dump_dit("v_wt", &vw); dump_dit("v_b", &vb);
    LOAD_OR_DEV("self_attn.o.weight", ow, 1, need_host_self);
    LOAD_OR_DEV("self_attn.o.bias", ob, 0, load_self_small);
    LOAD_OR_DEV("self_attn.norm_q.weight", qn, 0, load_self_small);
    LOAD_OR_DEV("self_attn.norm_k.weight", kn, 0, load_self_small);

    /* ---- condition stream ------------------------------------------------
     * On a cache hit the clean frames are unchanged, so their K/V (computed
     * on the first step and stored post-RoPE) are reused verbatim. */
    if (cond_len > 0 && !cache_hit) {
        double t_cond0 = g_dit_fine ? dit_now_ms() : 0.0;
        /* M2-2: device chain first; it leaves x_cond and the cached K/V in
         * exactly the state the host path below would have produced. */
        if (cond_act) {
            /* M8z: LCAT_DIT_CONDHO=0 pins the old per-block cond upload and
             * download so the handoff can be A/B'd from one binary. */
            static int cond_ho = -1;
            if (cond_ho < 0) {
                const char *e = getenv("LCAT_DIT_CONDHO");
                cond_ho = (e && (!strcmp(e, "0") || !strcmp(e, "off"))) ? 0 : 1;
            }
            cond_act->keep = cond_ho && allow_handoff && !is_last_layer;
        }
        int cond_dev_done = cond_dev_ok &&
            cond_attn_dev(x_cond, cond_len, d_pe_cond, ref_len, cond_act,
                          &qb, &kb, &vb, &ob, &qn, &kn, m_cond,
                          use_small ? &small_dev : NULL, d_mod_cond,
                          dev_lora, layer, &devw, cache,
                          &kc_local, &vc_local, error, size);
        if (cond_dev_done) {
            if (g_dit_fine) g_dit_cond_ms += dit_now_ms() - t_cond0;
            goto cond_stream_done;
        }
        /* M8z: a failed device chain may still hold the handed-off cond
         * activation; pull it back so the host fallback below sees it. */
        if (cond_act && cond_act->ptr)
            dev_act_pull_to_host(x_cond->data, cond_act,
                                 (size_t)cond_len * LCAT_DIT_DIM);
        CALL(lcat_cuda_layernorm_f32(x_cond, NULL, NULL, LCAT_DIT_EPS, &normed), "norm1 cond");
        dump_dit("c_norm", &normed);
        CALL(lcat_cuda_affine_f32(&normed, m_cond[1], m_cond[0], &ada), "adaLN cond");
        dump_dit("c_ada", &ada);
        if (!linear_lora_fwd(&ada, &qw, &qb, lora, layer, LCAT_LORA_SELF_ATTN_Q,
                             &q, error, size, "self.q cond") ||
            !linear_lora_fwd(&ada, &kw, &kb, lora, layer, LCAT_LORA_SELF_ATTN_K,
                             &k, error, size, "self.k cond") ||
            !linear_lora_fwd(&ada, &vw, &vb, lora, layer, LCAT_LORA_SELF_ATTN_V,
                             &v, error, size, "self.v cond")) goto cleanup;

        lcat_f32_tensor qh = q, kh = k;
        qh.ndim = kh.ndim = 2;
        qh.shape[0] = kh.shape[0] = (int64_t)cond_len * LCAT_DIT_HEADS;
        qh.shape[1] = kh.shape[1] = LCAT_DIT_HEAD_DIM;
        CALL(lcat_cuda_rmsnorm_f32(&qh, qn.data, &qn_out), "q norm cond");
        CALL(lcat_cuda_rmsnorm_f32(&kh, kn.data, &kn_out), "k norm cond");
        as_heads(&qn_out, cond_len, LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM);
        as_heads(&kn_out, cond_len, LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM);
        as_heads(&v, cond_len, LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM);
        dump_dit("c_qnorm", &qn_out);
        dump_dit("c_knorm", &kn_out);
        dump_dit("c_v", &v);
        /* pe_cond holds [cos(n,head_dim), sin(n,head_dim)] back to back;
         * every head shares the same rotation. */
        CALL(lcat_cuda_apply_rope_heads_f32(&qn_out, &kn_out,
              pe_cond, pe_cond + cond_len * LCAT_DIT_HEAD_DIM,
              LCAT_DIT_HEAD_DIM, LCAT_DIT_HEADS), "rope cond");
        dump_dit("c_qrope", &qn_out);
        dump_dit("c_krope", &kn_out);

        /* forward_cond: reference frames and condition frames attend separately */
        lcat_f32_tensor qseg, kseg, vseg, aseg, oseg;
        int segs_a[2] = {0, ref_len};
        int segs_b[2] = {ref_len, cond_len};
        lcat_f32_tensor oacc = {0};
        oacc.ndim = 2; oacc.shape[0] = cond_len; oacc.shape[1] = LCAT_DIT_DIM;
        oacc.data = (float *)calloc((size_t)cond_len * LCAT_DIT_DIM, sizeof(float));
        if (!oacc.data) { failf(error, size, "L%d OOM cond out", layer); goto cleanup; }
        for (int s = 0; s < 2; ++s) {
            int a = segs_a[s], b = segs_b[s];
            if (b <= a) continue;
            if (!slice_tokens(&qn_out, a, b, &qseg) ||
                !slice_tokens(&kn_out, a, b, &kseg) ||
                !slice_tokens(&v, a, b, &vseg)) goto cleanup;
            CALL(dit_self_attention(&qseg, &kseg, &vseg, &aseg), "self attn cond");
            dump_dit("c_att", &aseg);
            as_flat(&aseg, b - a);
            if (!linear_lora_fwd(&aseg, &ow, &ob, lora, layer,
                                 LCAT_LORA_SELF_ATTN_O, &oseg,
                                 error, size, "self.o cond")) goto cleanup;
            dump_dit("c_oproj", &oseg);
            for (int64_t t = 0; t < (b - a) * LCAT_DIT_DIM; ++t)
                oacc.data[(size_t)a * LCAT_DIT_DIM + t] += oseg.data[t];
            lcat_f32_free(&aseg); lcat_f32_free(&oseg);
        }
        CALL(lcat_cuda_gated_residual_f32(x_cond, &oacc, m_cond[2]), "gate cond");
        lcat_f32_free(&oacc);
        dump_dit("cond_after_attn", x_cond);

        /* keep the post-RoPE K/V for the noise stream (cached or local) */
        if (cache) {
            if (cache->cond_len != cond_len) {
                failf(error, size, "cond_cache size mismatch"); goto cleanup;
            }
            if (!lcat_dit_cache_put(cache, layer, &kn_out, &v)) {
                failf(error, size, "cond_cache store failed"); goto cleanup;
            }
        } else {
            kc_local = kn_out; memset(&kn_out, 0, sizeof(kn_out));
            vc_local = v;      memset(&v, 0, sizeof(v));
        }
        if (g_dit_fine) g_dit_cond_ms += dit_now_ms() - t_cond0;
    }
cond_stream_done:

    /* ---- noise stream ---------------------------------------------------- */
    {
        /* M8e: try the whole self-attention chain on the device first. */
        lcat_f32_tensor *kc_d = NULL, *vc_d = NULL;
        const uint16_t *kc_bf = NULL, *vc_bf = NULL;
        if (cache) {
            /* A bf16 cache needs no F32 materialisation here: the device chain
             * takes the packed view, and the host fallback below re-reads. */
            if (!lcat_dit_cache_get_bf16(cache, layer, &kc_bf, &vc_bf) &&
                !lcat_dit_cache_get(cache, layer, &kc_d, &vc_d)) {
                failf(error, size, "L%d cond_cache read failed", layer);
                goto cleanup;
            }
        } else if (kc_local.data) {
            kc_d = &kc_local;
            vc_d = &vc_local;
        }
        double fine0 = g_dit_fine ? dit_now_ms() : 0.0;
        act->keep = allow_handoff;   /* leave x on the device for cross-attn */
        int self_ok = dit_dev_enabled() &&
            self_attn_dev(x_noise, noise_len, act, m_noise, &qw, &qb, &kw, &kb,
                          &vw, &vb, &ow, &ob, &qn, &kn,
                          use_small ? &small_dev : NULL, d_mod_noise,
                          d_pe_noise, kc_d, vc_d,
                          kc_bf, vc_bf, cond_len,
                          ref_len, ref_mask_a, ref_mask_b,
                          speaker_masks, mask_speakers, frame_tokens, &attn_map,
                          sol, sigma, dev_lora, layer, devw_ok ? &devw : NULL,
                          error, size);
        if (g_dit_fine) g_dit_self_ms += dit_now_ms() - fine0;
        if (self_ok) {
            dump_dit("noise_after_attn", x_noise);
            goto self_done;
        }
        if (act->ptr)
            dev_act_pull_to_host(x_noise->data, act,
                                 (size_t)noise_len * LCAT_DIT_DIM);
        if (devw_ok) {
            /* M8j: device weights are authoritative (their host F32 twins were
             * skipped); a device failure cannot fall back.  LCAT_DIT_WDEQ=0
             * restores the original host-weight path. */
            failf(error, size, "L%d self dev failed with device weights: %s",
                  layer, lcat_cuda_last_error());
            goto cleanup;
        }
    }
    {
        CALL(lcat_cuda_layernorm_f32(x_noise, NULL, NULL, LCAT_DIT_EPS, &normed), "norm1 noise");
        CALL(lcat_cuda_affine_f32(&normed, m_noise[1], m_noise[0], &ada), "adaLN noise");
        dump_dit("n_ada", &ada);
        if (!linear_lora_fwd(&ada, &qw, &qb, lora, layer, LCAT_LORA_SELF_ATTN_Q,
                             &q, error, size, "self.q noise") ||
            !linear_lora_fwd(&ada, &kw, &kb, lora, layer, LCAT_LORA_SELF_ATTN_K,
                             &k, error, size, "self.k noise") ||
            !linear_lora_fwd(&ada, &vw, &vb, lora, layer, LCAT_LORA_SELF_ATTN_V,
                             &v, error, size, "self.v noise")) goto cleanup;

        lcat_f32_tensor qh = q, kh = k;
        qh.ndim = kh.ndim = 2;
        qh.shape[0] = kh.shape[0] = (int64_t)noise_len * LCAT_DIT_HEADS;
        qh.shape[1] = kh.shape[1] = LCAT_DIT_HEAD_DIM;
        CALL(lcat_cuda_rmsnorm_f32(&qh, qn.data, &qn_out), "q norm noise");
        CALL(lcat_cuda_rmsnorm_f32(&kh, kn.data, &kn_out), "k norm noise");
        as_heads(&qn_out, noise_len, LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM);
        as_heads(&kn_out, noise_len, LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM);
        as_heads(&v, noise_len, LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM);
        dump_dit("n_qnorm", &qn_out);
        dump_dit("n_knorm", &kn_out);
        dump_dit("n_v", &v);
        CALL(lcat_cuda_apply_rope_heads_f32(&qn_out, &kn_out,
              pe_noise, pe_noise + noise_len * LCAT_DIT_HEAD_DIM,
              LCAT_DIT_HEAD_DIM, LCAT_DIT_HEADS), "rope noise");
        dump_dit("n_qrope", &qn_out);
        dump_dit("n_krope", &kn_out);

        /* concatenate cached condition K/V in front of noise K/V */
        lcat_f32_tensor kall = {0}, vall = {0};
        int total_kv = noise_len;
        lcat_f32_tensor *kc = NULL, *vc = NULL;
        if (cache) {
            if (!lcat_dit_cache_get(cache, layer, &kc, &vc)) {
                failf(error, size, "L%d cond_cache read failed", layer);
                goto cleanup;
            }
        } else if (kc_local.data) {
            kc = &kc_local;
            vc = &vc_local;
        }
        if (kc && vc) {
            total_kv += (int)kc->shape[0];
            size_t kv_elems = (size_t)total_kv * LCAT_DIT_HEADS * LCAT_DIT_HEAD_DIM;
            kall.ndim = vall.ndim = 3;
            kall.shape[0] = vall.shape[0] = total_kv;
            kall.shape[1] = vall.shape[1] = LCAT_DIT_HEADS;
            kall.shape[2] = vall.shape[2] = LCAT_DIT_HEAD_DIM;
            kall.data = (float *)malloc(kv_elems * sizeof(float));
            vall.data = (float *)malloc(kv_elems * sizeof(float));
            if (!kall.data || !vall.data) { failf(error, size, "L%d OOM kv", layer); goto cleanup; }
            size_t cond_elems = (size_t)kc->shape[0] * LCAT_DIT_HEADS * LCAT_DIT_HEAD_DIM;
            memcpy(kall.data, kc->data, cond_elems * sizeof(float));
            memcpy(vall.data, vc->data, cond_elems * sizeof(float));
            memcpy(kall.data + cond_elems, kn_out.data,
                   (size_t)noise_len * LCAT_DIT_HEADS * LCAT_DIT_HEAD_DIM * sizeof(float));
            memcpy(vall.data + cond_elems, v.data,
                   (size_t)noise_len * LCAT_DIT_HEADS * LCAT_DIT_HEAD_DIM * sizeof(float));
        } else {
            kall = kn_out; vall = v;
            memset(&kn_out, 0, sizeof(kn_out)); memset(&v, 0, sizeof(v));
        }

        /* H4: ComfyUI derives the audio RoPE positions from the attention
         * mass the noise queries put on the first frame's speaker mask.
         * kall starts with the (optional) condition K tokens, so kall[0:hw]
         * is exactly the first frame's key tokens. */
        if (speaker_masks && mask_speakers > 0 && frame_tokens > 0 &&
            frame_tokens <= (int)kall.shape[0]) {
            lcat_f32_tensor kref = {0};
            if (!slice_tokens(&kall, 0, frame_tokens, &kref) ||
                !lcat_dit_speaker_attn_map(&qn_out, &kref, speaker_masks,
                                           mask_speakers, &attn_map,
                                           error, size)) goto cleanup;
            dump_dit("speaker_attn_map", &attn_map);
        }

        lcat_f32_tensor oacc = {0};
        oacc.ndim = 2; oacc.shape[0] = noise_len; oacc.shape[1] = LCAT_DIT_DIM;
        oacc.data = (float *)calloc((size_t)noise_len * LCAT_DIT_DIM, sizeof(float));
        if (!oacc.data) { failf(error, size, "L%d OOM noise out", layer); goto cleanup; }

        if (ref_mask_a >= 0 && ref_mask_b > ref_mask_a && ref_mask_b <= noise_len) {
            /* forward_noise ref_mask: frames near the reference slot do not
             * attend to the cached reference frame tokens. */
            int a = ref_mask_a, b = ref_mask_b;
            lcat_f32_tensor qs, ks, vs, as, os;
            struct { int qa, qb, ka, kb; } parts[3] = {
                {0, a, 0, total_kv},
                {a, b, ref_len, total_kv},
                {b, noise_len, 0, total_kv}
            };
            for (int p = 0; p < 3; ++p) {
                int qa = parts[p].qa, qb = parts[p].qb;
                int ka = parts[p].ka, kb = parts[p].kb;
                if (qb <= qa) continue;
                lcat_f32_tensor ksub, vsub;
                if (!slice_tokens(&qn_out, qa, qb, &qs) ||
                    !slice_tokens(&kall, ka, kb, &ksub) ||
                    !slice_tokens(&vall, ka, kb, &vsub)) goto cleanup;
                (void)ks; (void)vs;
                CALL(dit_self_attention(&qs, &ksub, &vsub, &as), "self attn refmask");
                as_flat(&as, qb - qa);
                if (!linear_lora_fwd(&as, &ow, &ob, lora, layer,
                                     LCAT_LORA_SELF_ATTN_O, &os,
                                     error, size, "self.o refmask")) goto cleanup;
                for (int64_t t = 0; t < (qb - qa) * LCAT_DIT_DIM; ++t)
                    oacc.data[(size_t)qa * LCAT_DIT_DIM + t] += os.data[t];
                lcat_f32_free(&as); lcat_f32_free(&os);
            }
        } else if (lcat_sol_attn_should_use(sol, layer, sigma, total_kv)) {
            /* L1: ComfyUI pads cond_len zero queries in front so query and key
             * blocks align, forces the leading condition blocks to be exact
             * sinks, and keeps only the real noise output rows. */
            size_t cond_elems = (size_t)cond_len * LCAT_DIT_HEADS * LCAT_DIT_HEAD_DIM;
            lcat_f32_tensor qpad = {0};
            qpad.ndim = 3;
            qpad.shape[0] = total_kv;
            qpad.shape[1] = LCAT_DIT_HEADS;
            qpad.shape[2] = LCAT_DIT_HEAD_DIM;
            qpad.data = (float *)calloc(
                (size_t)total_kv * LCAT_DIT_HEADS * LCAT_DIT_HEAD_DIM,
                sizeof(float));
            if (!qpad.data) { failf(error, size, "L%d OOM sol qpad", layer); goto cleanup; }
            memcpy(qpad.data + cond_elems, qn_out.data,
                   (size_t)noise_len * LCAT_DIT_HEADS * LCAT_DIT_HEAD_DIM * sizeof(float));
            lcat_sol_attn_options sopt = *sol;
            sopt.sink_block0 = 0;
            sopt.sink_block1 = (int)((cond_len + LCAT_SOL_BLOCK - 1) / LCAT_SOL_BLOCK);
            if (!lcat_sol_attn_f32(&qpad, &kall, &vall, &sopt, &sol_out,
                                   error, size)) goto cleanup;
            lcat_f32_free(&qpad);
            att = sol_out;                    /* view: base stays in sol_out */
            att.data = sol_out.data + cond_elems;
            att.shape[0] = noise_len;
            att_is_view = 1;
            dump_dit("n_att_sol", &att);
            as_flat(&att, noise_len);
            if (!linear_lora_fwd(&att, &ow, &ob, lora, layer,
                                 LCAT_LORA_SELF_ATTN_O, &oproj,
                                 error, size, "self.o noise")) goto cleanup;
        } else {
            CALL(dit_self_attention(&qn_out, &kall, &vall, &att), "self attn noise");
            dump_dit("n_att", &att);
            as_flat(&att, noise_len);
            if (!linear_lora_fwd(&att, &ow, &ob, lora, layer,
                                 LCAT_LORA_SELF_ATTN_O, &oproj,
                                 error, size, "self.o noise")) goto cleanup;
            dump_dit("n_oproj", &oproj);
            for (int64_t t = 0; t < (int64_t)noise_len * LCAT_DIT_DIM; ++t)
                oacc.data[t] = oproj.data[t];
        }
        CALL(lcat_cuda_gated_residual_f32(x_noise, &oacc, m_noise[2]), "gate noise");
        lcat_f32_free(&oacc);
        if (kall.data != kn_out.data) { lcat_f32_free(&kall); lcat_f32_free(&vall); }
        dump_dit("noise_after_attn", x_noise);

self_done:
        /* text cross-attention */
        int need_host_cross = !devw_ok || (cond_len > 0 && !cache_hit &&
                                           !cond_dev_ok);
        const int load_cross_small = !use_small || need_host_cross || dump_on;
        LOAD_OR_DEV("norm3.weight", n3g, 0, load_cross_small);
        LOAD_OR_DEV("norm3.bias", n3b, 0, load_cross_small);
        /* M8j: on a cond-cache hit the host F32 cross weights are never used;
         * the device chain consumes the pre-dequantised bf16 matrices.
         * M2-2: with the cond stream on the device nothing else reads them
         * either, so they are only materialised when the host chain will run. */
        LOAD_OR_DEV("cross_attn.q.weight", cqw, 1, need_host_cross);
        LOAD_OR_DEV("cross_attn.q.bias", cqb, 0, load_cross_small);
        LOAD_OR_DEV("cross_attn.k.weight", ckw, 1, need_host_cross);
        LOAD_OR_DEV("cross_attn.k.bias", ckb, 0, load_cross_small);
        LOAD_OR_DEV("cross_attn.v.weight", cvw, 1, need_host_cross);
        LOAD_OR_DEV("cross_attn.v.bias", cvb, 0, load_cross_small);
        LOAD_OR_DEV("cross_attn.o.weight", cow, 1, need_host_cross);
        LOAD_OR_DEV("cross_attn.o.bias", cob, 0, load_cross_small);
        LOAD_OR_DEV("cross_attn.norm_q.weight", cqn, 0, load_cross_small);
        LOAD_OR_DEV("cross_attn.norm_k.weight", ckn, 0, load_cross_small);
        /* M8e: the whole chain fits on the device, so try it first and fall
         * through to the host path only if it reports failure. */
        double cross0 = g_dit_fine ? dit_now_ms() : 0.0;
        /* M10: the audio block can now consume the resident activation, so the
         * two PCIe hops that used to bracket it (D2H after cross-attention,
         * H2D again for the FFN) are gone.  The handoff is only safe when the
         * device audio chain will actually run -- otherwise the host block
         * would read a stale x_noise. */
        const int audio_dev_ready = has_audio && allow_handoff && d_audio &&
            dit_dev_enabled() && devw_ok &&
            (devw.aq || devw.i8[11]) && (devw.akv || devw.i8[12]) &&
            (devw.ap || devw.i8[13]) && (devw.am || devw.i8[14]);
        act->keep = allow_handoff && (!has_audio || audio_dev_ready);
        int cross_ok = dit_dev_enabled() &&
            cross_attn_dev(x_noise, context, d_context, &n3g, &n3b, &cqw, &cqb,
                           &ckw, &ckb, &cvw, &cvb, &cow, &cob, &cqn, &ckn,
                           use_small ? &small_dev : NULL,
                           dev_lora, layer, devw_ok ? &devw : NULL, act, error, size);
        if (g_dit_fine) g_dit_cross_ms += dit_now_ms() - cross0;
        if (cross_ok) {
            dump_dit("noise_after_cross", x_noise);
            goto cross_done;
        }
        /* The chain that consumed the resident activation is gone: pull it back
         * before the host fallback reads x_noise, and release the buffer. */
        if (act->ptr)
            dev_act_pull_to_host(x_noise->data, act,
                                 (size_t)noise_len * LCAT_DIT_DIM);
        if (devw_ok) {
            failf(error, size, "L%d cross dev failed with device weights: %s",
                  layer, lcat_cuda_last_error());
            goto cleanup;
        }
        CALL(lcat_cuda_layernorm_f32(x_noise, n3g.data, n3b.data, LCAT_DIT_EPS, &fn), "norm3");
        if (!linear_lora_fwd(&fn, &cqw, &cqb, lora, layer,
                             LCAT_LORA_CROSS_ATTN_Q, &cq,
                             error, size, "cross.q") ||
            !linear_lora_fwd(context, &ckw, &ckb, lora, layer,
                             LCAT_LORA_CROSS_ATTN_K, &ck,
                             error, size, "cross.k") ||
            !linear_lora_fwd(context, &cvw, &cvb, lora, layer,
                             LCAT_LORA_CROSS_ATTN_V, &cv,
                             error, size, "cross.v")) goto cleanup;
        {
            int ctx = (int)ck.shape[0];
            lcat_f32_tensor cqh = cq, ckh = ck;
            cqh.ndim = 2; cqh.shape[0] = (int64_t)noise_len * LCAT_DIT_HEADS; cqh.shape[1] = LCAT_DIT_HEAD_DIM;
            ckh.ndim = 2; ckh.shape[0] = (int64_t)ctx * LCAT_DIT_HEADS; ckh.shape[1] = LCAT_DIT_HEAD_DIM;
            CALL(lcat_cuda_rmsnorm_f32(&cqh, cqn.data, &cqn_out), "cross q norm");
            CALL(lcat_cuda_rmsnorm_f32(&ckh, ckn.data, &ckn_out), "cross k norm");
            as_heads(&cqn_out, noise_len, LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM);
            as_heads(&ckn_out, ctx, LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM);
            as_heads(&cv, ctx, LCAT_DIT_HEADS, LCAT_DIT_HEAD_DIM);
            CALL(lcat_cuda_attention_f32(&cqn_out, &ckn_out, &cv, 0, &catt), "cross attn");
        }
        as_flat(&catt, noise_len);
        if (!linear_fwd(&catt, &cow, &cob, &coproj, error, size, "cross.o")) goto cleanup;
        for (int64_t t = 0; t < (int64_t)noise_len * LCAT_DIT_DIM; ++t)
            x_noise->data[t] += coproj.data[t];
        dump_dit("noise_after_cross", x_noise);

        /* H4: per-frame audio cross-attention + audio_modulation, applied
         * after the text cross-attention residual and before the FFN.
         *
         * M10: this used to be the most expensive line item in the block.  It
         * ran on the host, so cross-attention had to hand the activation back
         * and the FFN had to take it up again, and inside it re-read ~184 MB
         * of ConvRot weights per block per step.  With the audio matrices
         * resident and the chain on the device it costs neither. */
cross_done:
        if (1) {
            double t_audio0 = g_dit_fine ? dit_now_ms() : 0.0;
            if (has_audio) {
                int audio_done = 0;
                if (audio_dev_ready && act->ptr) {
                    lcat_dit_audio_dev_w aw = {
                        devw.aq, devw.akv, devw.ap, devw.am,
                        devw.i8[11], devw.i8[12], devw.i8[13], devw.i8[14],
                        devw.sc[11], devw.sc[12], devw.sc[13], devw.sc[14]
                    };
                    const int ntok = (int)audio->shape[1];
                    float *d_qpos = NULL, *d_kpos = NULL;
                    float *d_e_own = NULL;
                    const float *d_e = d_e_noise;
                    int pos_ok = 1;
                    if (!d_e) {
                        d_e_own = lcat_cuda_dev_alloc(LCAT_DIT_ADALN);
                        d_e = d_e_own;
                        pos_ok = d_e_own &&
                                 lcat_cuda_dev_upload(d_e_own, e_noise,
                                                      LCAT_DIT_ADALN);
                    }
                    if (!pos_ok)
                        failf(error, size, "L%d audio e512 upload: %s", layer,
                              lcat_cuda_last_error());
                    if (pos_ok && attn_map.data) {
                        float *q_pos = NULL, *k_pos = NULL;
                        pos_ok = lcat_dit_speaker_positions(&attn_map, ntok,
                                                            num_speakers,
                                                            &q_pos, &k_pos,
                                                            error, size);
                        if (pos_ok) {
                            d_qpos = lcat_cuda_dev_alloc((size_t)frames *
                                                         frame_tokens);
                            d_kpos = lcat_cuda_dev_alloc((size_t)ntok);
                            pos_ok = d_qpos && d_kpos &&
                                lcat_cuda_dev_upload(d_qpos, q_pos,
                                        (size_t)frames * frame_tokens) &&
                                lcat_cuda_dev_upload(d_kpos, k_pos, (size_t)ntok);
                            if (!pos_ok)
                                failf(error, size, "L%d audio rope upload: %s",
                                      layer, lcat_cuda_last_error());
                        }
                        free(q_pos); free(k_pos);
                    }
                    if (pos_ok) {
                        if (act->is_bf16)
                            audio_done = lcat_dit_audio_block_bf16_dev(
                                h, layer, &aw, (void *)act->ptr, (int)noise_len,
                                frames, frame_tokens, d_audio, d_audio_null,
                                ntok, audio_strength, d_e, d_qpos, d_kpos,
                                error, size);
                        else
                            audio_done = lcat_dit_audio_block_dev(
                                h, layer, &aw, act->ptr, (int)noise_len, frames,
                                frame_tokens, d_audio, d_audio_null, ntok,
                                audio_strength, d_e, d_qpos, d_kpos,
                                error, size);
                    }
                    lcat_cuda_dev_free(d_qpos);
                    lcat_cuda_dev_free(d_kpos);
                    lcat_cuda_dev_free(d_e_own);
                }
                if (!audio_done) {
                    if (act->ptr && audio_dev_ready) {
                        if (!error[0])
                            failf(error, size, "L%d audio dev failed: %s", layer,
                                  lcat_cuda_last_error());
                        goto cleanup;
                    }
                    if (!lcat_dit_audio_block(h, layer, x_noise, audio,
                                              audio_null, audio_strength,
                                              attn_map.data ? &attn_map : NULL,
                                              frames, num_speakers, e_noise,
                                              error, size)) goto cleanup;
                }
                dump_dit("noise_after_audio", x_noise);
            }
            if (g_dit_fine) g_dit_audio_ms += dit_now_ms() - t_audio0;
        }

        /* M8s: norm2 + adaLN2 are no longer materialised here.  The device FFN
         * chain fuses them (ffn_dev_run_normed); only the host fallback still
         * needs the host-side pass, which is done lazily below. */
    }

    /* M8j: FFN weights are used only by the device chain / its host fallback;
     * when the device matrices are resident the F32 copies are never needed. */
    int need_host_ffn = !devw_ok;
    LOAD_OR_DEV("ffn.w1.weight", w1, 1, need_host_ffn);  /* bias-free */
    LOAD_OR_DEV("ffn.w2.weight", w2, 1, need_host_ffn);
    LOAD_OR_DEV("ffn.w3.weight", w3, 1, need_host_ffn);
    /* M8f: the FFN is the densest op chain in a block, so run it device-resident
     * always.  The LoRA deltas are now applied on the device too (see
     * ffn_dev_run), so an active adapter no longer forces the host path.  This
     * is the whole point of M8e: real sampling uses bypass LoRA by default, and
     * previously paid the full PCIe round-trip cost of the host fallback.  On
     * success the two host loops below are skipped entirely. */
    {
        int use_dev = dit_dev_enabled();
        double ffn0 = g_dit_fine ? dit_now_ms() : 0.0;
        if (use_dev && (devw_ok || (w1.ndim == 2 && w2.ndim == 2))) {
            const int64_t ffn_dim = devw_ok ? LCAT_DIT_FFN : w1.shape[1];
            void *w1b = devw_ok ? devw.w1
                                : lcat_cuda_dev_weight_bf16(w1.data, w1.shape[0], w1.shape[1]);
            void *w2b = devw_ok ? devw.w2
                                : lcat_cuda_dev_weight_bf16(w2.data, w2.shape[0], w2.shape[1]);
            void *w3b = devw_ok ? devw.w3
                                : lcat_cuda_dev_weight_bf16(w3.data, w3.shape[0], w3.shape[1]);
            /* M11h: the int8 path leaves the bf16 FFN slots NULL on purpose. */
            int dev_ok = (w1b && w2b && w3b) ||
                         (devw_ok && devw.i8[8] && devw.i8[9] && devw.i8[10]);
            /* The host-weight fallback still hands the chain a dev_weights
             * view, so the chain has exactly one place to read a matrix from. */
            lcat_dev_weights hostw;
            memset(&hostw, 0, sizeof(hostw));
            hostw.w1 = w1b; hostw.w2 = w2b; hostw.w3 = w3b;
            if (dev_ok) {
                int chunk = ffn_chunk > 0 ? ffn_chunk : LCAT_DEFAULT_FFN_CHUNK;
                /* Keep x_noise resident on GPU across blocks 0..num_layers-2;
                 * only download once after the final block. */
                act->keep = (allow_handoff && keep_after_block) ? 1 : 0;
                dev_ok = ffn_dev_run_normed(x_noise, act, NULL, NULL,
                                            m_noise[4], m_noise[3], m_noise[5],
                                            d_mod_noise,
                                            chunk, devw_ok ? &devw : &hostw,
                                            ffn_dim, dev_lora, layer, error, size);
                /* Only run cond FFN when cond stream is live (!cache_hit) and
                 * feeds a subsequent block (not the final layer unless dumping). */
                if (dev_ok && need_cond_ffn)
                    dev_ok = ffn_dev_run_normed(x_cond, cond_act, NULL, NULL,
                                                m_cond[4], m_cond[3], m_cond[5],
                                                d_mod_cond,
                                                chunk, devw_ok ? &devw : &hostw,
                                                ffn_dim, dev_lora, layer, error, size);
            }
            if (!devw_ok) {  /* M8j: borrowed weights are owned by dev_weights_free */
                lcat_cuda_dev_free((float *)w1b);
                lcat_cuda_dev_free((float *)w2b);
                lcat_cuda_dev_free((float *)w3b);
            }
            if (dev_ok) {
                if (cond_len > 0) dump_dit("cond_final", x_cond);
                if (g_dit_fine) g_dit_ffn_ms += dit_now_ms() - ffn0;
                goto ffn_done;
            }
        }
        if (g_dit_fine) g_dit_ffn_ms += dit_now_ms() - ffn0;
        /* A failed device chain may still hold the resident activation; pull it
         * back so the host fallback below sees the right x_noise. */
        if (act->ptr)
            dev_act_pull_to_host(x_noise->data, act,
                                 (size_t)noise_len * LCAT_DIT_DIM);
        if (cond_len > 0 && cond_act && cond_act->ptr)
            dev_act_pull_to_host(x_cond->data, cond_act,
                                 (size_t)cond_len * LCAT_DIT_DIM);
        if (devw_ok) {
            failf(error, size, "L%d ffn dev failed with device weights: %s",
                  layer, lcat_cuda_last_error());
            goto cleanup;
        }
    }
    {
        /* M8s: host fallback only -- the device chain above already fused these
         * norms, so this pass exists solely when LCAT_DIT_DEV=0 pins the host
         * path (the numeric reference mode). */
        int chunk = ffn_chunk > 0 ? ffn_chunk : LCAT_DEFAULT_FFN_CHUNK;
        double t_norm0 = g_dit_fine ? dit_now_ms() : 0.0;
        CALL(lcat_cuda_layernorm_f32(x_noise, NULL, NULL, LCAT_DIT_EPS, &normed), "norm2 noise");
        CALL(lcat_cuda_affine_f32(&normed, m_noise[4], m_noise[3], &ada), "adaLN2 noise");
        if (g_dit_fine) g_dit_norm_ms += dit_now_ms() - t_norm0;
        for (int start = 0; start < noise_len; start += chunk) {
            int count = noise_len - start < chunk ? noise_len - start : chunk;
            lcat_f32_tensor xs, hs1, hs3, gs, fs;
            if (!slice_tokens(&ada, start, start + count, &xs)) goto cleanup;
            if (!linear_lora_fwd(&xs, &w1, NULL, lora, layer, LCAT_LORA_FFN_W1,
                                 &hs1, error, size, "ffn.w1") ||
                !linear_lora_fwd(&xs, &w3, NULL, lora, layer, LCAT_LORA_FFN_W3,
                                 &hs3, error, size, "ffn.w3") ||
                !lcat_cuda_silu_mul_f32(&hs1, &hs3, &gs)) goto cleanup;
            if (!linear_lora_fwd(&gs, &w2, NULL, lora, layer, LCAT_LORA_FFN_W2,
                                 &fs, error, size, "ffn.w2")) goto cleanup;
            lcat_f32_tensor xseg;
            if (!slice_tokens(x_noise, start, start + count, &xseg)) goto cleanup;
            for (int64_t t = 0; t < (int64_t)count * LCAT_DIT_DIM; ++t)
                xseg.data[t] += fs.data[t] * m_noise[5][t % LCAT_DIT_DIM];
            lcat_f32_free(&hs1); lcat_f32_free(&hs3);
            lcat_f32_free(&gs);  lcat_f32_free(&fs);
        }
    }

    /* cond-stream FFN (also chunked); apply after noise to keep weights shared */
    if (need_cond_ffn) {
        /* reload adaLN2 for cond from the normed cond activation is not kept;
         * recompute it from x_cond (already includes the attention residual). */
        lcat_f32_tensor cfn = {0}, cada = {0};
        CALL(lcat_cuda_layernorm_f32(x_cond, NULL, NULL, LCAT_DIT_EPS, &cfn), "norm2 cond");
        CALL(lcat_cuda_affine_f32(&cfn, m_cond[4], m_cond[3], &cada), "adaLN2 cond");
        int chunk = ffn_chunk > 0 ? ffn_chunk : LCAT_DEFAULT_FFN_CHUNK;
        for (int start = 0; start < cond_len; start += chunk) {
            int count = cond_len - start < chunk ? cond_len - start : chunk;
            lcat_f32_tensor xs, hs1, hs3, gs, fs, xseg;
            if (!slice_tokens(&cada, start, start + count, &xs) ||
                !slice_tokens(x_cond, start, start + count, &xseg)) goto cleanup;
            if (!linear_lora_fwd(&xs, &w1, NULL, lora, layer, LCAT_LORA_FFN_W1,
                                 &hs1, error, size, "ffn.w1 cond") ||
                !linear_lora_fwd(&xs, &w3, NULL, lora, layer, LCAT_LORA_FFN_W3,
                                 &hs3, error, size, "ffn.w3 cond") ||
                !lcat_cuda_silu_mul_f32(&hs1, &hs3, &gs)) goto cleanup;
            if (!linear_lora_fwd(&gs, &w2, NULL, lora, layer, LCAT_LORA_FFN_W2,
                                 &fs, error, size, "ffn.w2 cond")) goto cleanup;
            for (int64_t t = 0; t < (int64_t)count * LCAT_DIT_DIM; ++t)
                xseg.data[t] += fs.data[t] * m_cond[5][t % LCAT_DIT_DIM];
            lcat_f32_free(&hs1); lcat_f32_free(&hs3);
            lcat_f32_free(&gs);  lcat_f32_free(&fs);
        }
        lcat_f32_free(&cfn); lcat_f32_free(&cada);
        dump_dit("cond_final", x_cond);
    }

ffn_done:
    ok = 1;
#undef LOAD
#undef CALL
cleanup:
    if (!ok || !act_inout) {
        if (act->ptr) { lcat_cuda_dev_free(act->ptr); act->ptr = NULL; }
    }
    if (devw_owned) dev_weights_free(&devw);
    for (size_t i = 0; i < sizeof(weights) / sizeof(weights[0]); ++i) lcat_f32_free(weights[i]);
    lcat_f32_free(&normed); lcat_f32_free(&ada); lcat_f32_free(&q); lcat_f32_free(&k);
    lcat_f32_free(&v); lcat_f32_free(&qn_out); lcat_f32_free(&kn_out);
    if (!att_is_view) lcat_f32_free(&att);
    lcat_f32_free(&sol_out);
    lcat_f32_free(&oproj); lcat_f32_free(&fn); lcat_f32_free(&cq); lcat_f32_free(&ck);
    lcat_f32_free(&cv); lcat_f32_free(&cqn_out); lcat_f32_free(&ckn_out);
    lcat_f32_free(&catt); lcat_f32_free(&coproj);
    lcat_f32_free(&h1); lcat_f32_free(&h3); lcat_f32_free(&gate); lcat_f32_free(&ff);
    lcat_f32_free(&ev); lcat_f32_free(&attn_map);
    lcat_f32_free(&kc_local); lcat_f32_free(&vc_local);
    free(rope_cos); free(rope_sin);
    (void)pe_cond; (void)ref_len;
    return ok;
}

/* Pick the last `frames_out` frames per speaker from a projected audio token
 * tensor [speakers,frames_total,32,768] and lay speakers side by side:
 * [frames_out, speakers*32, 768], matching ComfyUI's
 * unflatten(0,(B,speakers)).transpose(1,2).flatten(2,3).flatten(0,1). */
static int select_audio_frames(const lcat_f32_tensor *proj, int speakers,
                               int frames_total, int frames_out,
                               lcat_f32_tensor *out,
                               char *error, size_t size) {
    if (!proj || !proj->data || !out || speakers <= 0 || frames_total <= 0 ||
        frames_out <= 0 || frames_out > frames_total ||
        proj->ndim != 4 || proj->shape[0] != speakers ||
        proj->shape[1] != frames_total || proj->shape[2] != 32 ||
        proj->shape[3] != 768) {
        failf(error, size, "audio: expect projected [speakers,frames,32,768]");
        return 0;
    }
    memset(out, 0, sizeof(*out));
    out->ndim = 3;
    out->shape[0] = frames_out;
    out->shape[1] = (int64_t)speakers * 32;
    out->shape[2] = 768;
    size_t n = (size_t)out->shape[0] * out->shape[1] * out->shape[2];
    out->data = (float *)malloc(n * sizeof(float));
    if (!out->data) { failf(error, size, "audio OOM frames"); return 0; }
    for (int f = 0; f < frames_out; ++f) {
        int src_frame = frames_total - frames_out + f;
        for (int s = 0; s < speakers; ++s) {
            const float *src = proj->data +
                ((size_t)s * frames_total + src_frame) * 32 * 768;
            float *dst = out->data + ((size_t)f * speakers + s) * 32 * 768;
            memcpy(dst, src, 32 * 768 * sizeof(float));
        }
    }
    return 1;
}

/* M10c: the head's norm -> adaLN -> projection chain, entirely on the device.
 *
 * lcat_cuda_layernorm_f32 and lcat_cuda_affine_f32 each upload the whole
 * [rows, dim] activation, launch one kernel and download it again, and
 * linear_fwd uploads it a third time, so the head used to move ~3.1 GB of
 * pageable PCIe to produce a [rows, 64] result.  Measured 589 ms of a 4700 ms
 * 8-layer forward, i.e. ~9 s per 16-forward job for almost no arithmetic.
 *
 * The device primitives launch the same lcat_layernorm_kernel and
 * lcat_affine_kernel with the same block shapes, and the projection goes
 * through the same cublasGemmEx(CUDA_R_16BF, COMPUTE_32F) as
 * lcat_cuda_matmul_bf16 followed by the same lcat_add_bias_kernel, so the
 * result is bit-identical; only the transfers change (one upload in, one
 * 9.6 MB download out).
 *
 * Returns 1 on success, 0 to let the caller run the host chain.  Any failure
 * here is treated as "decline" rather than an error, so LCAT_DIT_HEAD=0 and a
 * device without room both fall through to the reference path. */
static int head_project_dev(const lcat_f32_tensor *x, lcat_dev_act *act,
                            const lcat_f32_tensor *mod,
                            const lcat_f32_tensor *w, const lcat_f32_tensor *b,
                            int64_t rows, lcat_f32_tensor *hout,
                            char *error, size_t size) {
    static int enabled = -1;
    if (enabled < 0) {
        const char *e = getenv("LCAT_DIT_HEAD");
        enabled = !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
    }
    if (!enabled || !x || !mod || !mod->data || !w || !w->data ||
        !hout || rows <= 0) return 0;
    if (!(act && act->ptr) && !x->data) return 0;
    if (!lcat_cuda_build_enabled() || !dit_dev_enabled()) return 0;
    if (w->ndim != 2 || w->shape[0] != LCAT_DIT_DIM || w->shape[1] != 64) return 0;

    const int64_t dim = LCAT_DIT_DIM, out_c = 64;
    const size_t n = (size_t)rows * (size_t)dim;
    if (act && act->ptr && act->is_bf16) {
        /* Fast GPU-resident BF16 head: zero 588 MB D2H + zero 588 MB H2D! */
        void *d_x = (void *)act->ptr;
        act->ptr = NULL; act->is_bf16 = 0;
        void *d_a = lcat_cuda_dev_alloc_bytes(n * sizeof(uint16_t));
        float *d_s = lcat_cuda_dev_alloc((size_t)dim);
        float *d_t = lcat_cuda_dev_alloc((size_t)dim);
        float *d_b = (b && b->data) ? lcat_cuda_dev_alloc((size_t)out_c) : NULL;
        float *d_o = lcat_cuda_dev_alloc((size_t)rows * (size_t)out_c);
        void *d_wb = lcat_cuda_dev_weight_bf16(w->data, dim, out_c);
        int ok = d_a && d_s && d_t && d_o && d_wb && (!b || !b->data || d_b);
        if (ok)
            ok = lcat_cuda_dev_upload_bytes(d_s, mod->data + dim, (size_t)dim * sizeof(float)) &&
                 lcat_cuda_dev_upload_bytes(d_t, mod->data, (size_t)dim * sizeof(float)) &&
                 (!d_b || lcat_cuda_dev_upload_bytes(d_b, b->data, (size_t)out_c * sizeof(float))) &&
                 lcat_cuda_dev_layernorm_affine_bf16(d_x, NULL, NULL, d_s, d_t, rows, dim, d_a) &&
                 lcat_cuda_dev_gemm_bf16(d_a, rows, dim, d_wb, out_c, d_b, d_o);
        if (ok) {
            memset(hout, 0, sizeof(*hout));
            hout->ndim = 2; hout->shape[0] = rows; hout->shape[1] = out_c;
            hout->data = (float *)malloc((size_t)rows * (size_t)out_c * sizeof(float));
            ok = hout->data &&
                 lcat_cuda_dev_download(hout->data, d_o, (size_t)rows * (size_t)out_c);
            if (!ok) lcat_f32_free(hout);
        }
        lcat_cuda_dev_free((float *)d_x);
        lcat_cuda_dev_free((float *)d_a);
        lcat_cuda_dev_free(d_s); lcat_cuda_dev_free(d_t);
        lcat_cuda_dev_free(d_b); lcat_cuda_dev_free(d_o);
        lcat_cuda_dev_free((float *)d_wb);
        (void)error; (void)size;
        return ok;
    }

    float *d_x = lcat_cuda_dev_alloc(n);
    float *d_n = lcat_cuda_dev_alloc(n);
    float *d_a = lcat_cuda_dev_alloc(n);
    float *d_s = lcat_cuda_dev_alloc((size_t)dim);
    float *d_t = lcat_cuda_dev_alloc((size_t)dim);
    float *d_b = (b && b->data) ? lcat_cuda_dev_alloc((size_t)out_c) : NULL;
    float *d_o = lcat_cuda_dev_alloc((size_t)rows * (size_t)out_c);
    void *d_wb = NULL;      /* bf16 [dim, out_c], same layout matmul_bf16 casts */
    void *d_cast = NULL;    /* bf16 [rows, dim] scratch for the activation */
    int ok = d_x && d_n && d_a && d_s && d_t && d_o && (!b || !b->data || d_b);
    if (ok)
        ok = lcat_cuda_dev_upload_bytes(d_x, x->data, n * sizeof(float)) &&
             /* affine scale lives in the second half of modulation(e) */
             lcat_cuda_dev_upload_bytes(d_s, mod->data + dim,
                                        (size_t)dim * sizeof(float)) &&
             lcat_cuda_dev_upload_bytes(d_t, mod->data,
                                        (size_t)dim * sizeof(float)) &&
             lcat_cuda_dev_layernorm_affine(d_x, NULL, NULL, d_s, d_t, rows,
                                            dim, d_a);
    if (ok) {
        d_wb = lcat_cuda_dev_weight_bf16(w->data, dim, out_c);
        d_cast = lcat_cuda_dev_alloc_bytes((size_t)rows * (size_t)dim *
                                           sizeof(uint16_t));
        ok = d_wb && d_cast;
    }
    if (ok && d_b)
        ok = lcat_cuda_dev_upload_bytes(d_b, b->data,
                                        (size_t)out_c * sizeof(float));
    if (ok)
        ok = lcat_cuda_dev_linear_wbf16(d_a, rows, dim, d_wb, out_c, d_b, d_o,
                                        d_cast);
    if (ok) {
        memset(hout, 0, sizeof(*hout));
        hout->ndim = 2;
        hout->shape[0] = rows;
        hout->shape[1] = out_c;
        hout->data = (float *)malloc((size_t)rows * (size_t)out_c * sizeof(float));
        ok = hout->data &&
             lcat_cuda_dev_download(hout->data, d_o, (size_t)rows * (size_t)out_c);
        if (!ok) lcat_f32_free(hout);
    }
    lcat_cuda_dev_free(d_x); lcat_cuda_dev_free(d_n); lcat_cuda_dev_free(d_a);
    lcat_cuda_dev_free(d_s); lcat_cuda_dev_free(d_t); lcat_cuda_dev_free(d_b);
    lcat_cuda_dev_free(d_o);
    lcat_cuda_dev_free((float *)d_wb);
    lcat_cuda_dev_free((float *)d_cast);
    (void)error; (void)size;
    return ok;
}

int lcat_dit_forward(const char *model_path,
                     const lcat_f32_tensor *x,
                     float timestep,
                     const lcat_f32_tensor *context,
                     const lcat_f32_tensor *cond,
                     const lcat_f32_tensor *ref,
                     const lcat_dit_options *opts,
                     lcat_f32_tensor *out,
                     char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!model_path || !x || !x->data || !context || !context->data || !out) {
        failf(error, error_size, "dit_forward: bad arguments"); return 0;
    }
    /* M2-3: the per-block timers below only cover the layer loop.  A step also
     * pays the RoPE table build, the text/audio conditioning and the head, all
     * of which run outside it; at 16 steps that unaccounted slice was ~45 s per
     * 2-segment run.  These two marks make it visible. */
    const double fwd_t0 = dit_now_ms();
    memset(out, 0, sizeof(*out));
    if (!lcat_cuda_runtime_available()) {
        failf(error, error_size, "%s", lcat_cuda_last_error()); return 0;
    }
    int num_layers = opts && opts->num_layers > 0 ? opts->num_layers : 48;
    if (num_layers > 48) { failf(error, error_size, "num_layers > 48"); return 0; }
    int ref_len_frames = (ref && ref->data) ? 1 : (opts && opts->ref_len > 0 ? 1 : 0);
    if (ref_len_frames && (!ref || !ref->data)) {
        failf(error, error_size, "dit_forward: ref_len set without ref tensor"); return 0;
    }
    int ref_index = (opts && (opts->has_ref_frame_index || opts->ref_frame_index != 0))
                        ? opts->ref_frame_index : 10;
    int ref_range = opts ? opts->ref_mask_range : 0;
    int default_ffn_chunk = (dit_bf16_act_enabled() && dit_i8_enabled())
                                ? 16384 : LCAT_DEFAULT_FFN_CHUNK;
    {
        const char *fe = getenv("LCAT_FFN_CHUNK");
        if (fe && *fe) {
            int v = atoi(fe);
            if (v >= 512) default_ffn_chunk = v;
        }
    }
    int ffn_chunk = opts && opts->ffn_chunk > 0 ? opts->ffn_chunk : default_ffn_chunk;
    lcat_dit_cond_cache *cache = opts ? opts->cond_cache : NULL;
    int speakers = opts && opts->num_speakers > 0 ? opts->num_speakers : 0;
    /* ComfyUI's speaker_masks has one extra background row after the actual
     * speaker tracks; speaker_positions still uses `speakers` for k_pos. */
    int mask_speakers = speakers > 0 ? speakers + 1 : 0;
    float audio_strength = (opts && opts->has_audio_strength)
                               ? (opts->audio_strength < 0.0f ? 0.0f : opts->audio_strength)
                               : (opts && opts->audio_strength > 0.0f ? opts->audio_strength : 1.0f);
    lcat_f32_tensor projected = {0}, projected_null = {0};
    /* M8u: declared up here so an early `goto cleanup` cannot skip the
     * initialiser and hand the cleanup block an indeterminate value. */
    int rope_owned = 0;
    lcat_f32_tensor audio = {0}, audio_null = {0};
    /* M10: one device copy of the audio tokens, shared by all 48 blocks. */
    float *audio_dev_buf = NULL, *audio_null_dev_buf = NULL;
    const float *audio_dev = NULL, *audio_null_dev = NULL;
    float *d_t2_buf = NULL, *d_e_noise_buf = NULL;
    lcat_dev_act noise_act = {0};
    /* M8z: the cond activation is handed from block to block on the device
     * too; at 7800 cond tokens the per-block upload+download pair was 256 MB
     * of PCIe traffic (~135 ms at the measured pageable rate). */
    lcat_dev_act cond_act = {0};
    lcat_st_header h_local;
    lcat_dev_wpool wpool_local = {0};
    lcat_st_header *hp = NULL;
    lcat_dev_wpool *wpool_p = NULL;
    int using_cached_dit = 0;
    memset(&h_local, 0, sizeof(h_local));

    /* x is [16, T, H, W] flattened. */
    if (x->ndim != 4 || x->shape[0] != 16 || x->shape[2] % 2 || x->shape[3] % 2) {
        failf(error, error_size, "dit_forward: expect [16,T,H,W] with even H/W"); return 0;
    }
    int T = (int)x->shape[1], H = (int)x->shape[2], W = (int)x->shape[3];
    int gh = H / 2, gw = W / 2, hw = gh * gw;
    int Tc = cond ? (int)cond->shape[1] : 0;
    if (cond && (cond->ndim != 4 || cond->shape[0] != 16 ||
                 cond->shape[2] != H || cond->shape[3] != W)) {
        failf(error, error_size, "dit_forward: cond shape mismatch"); return 0;
    }
    if (ref && (ref->ndim != 3 || ref->shape[0] != 16 ||
                ref->shape[1] != H || ref->shape[2] != W)) {
        failf(error, error_size, "dit_forward: ref shape mismatch"); return 0;
    }
    if (Tc > T) { failf(error, error_size, "cond frames > T"); return 0; }
    int T_noise = T - Tc;
    int n_cond = (ref_len_frames ? 1 : 0) + Tc;
    int cond_len = n_cond * hw;
    int ref_tokens = (ref_len_frames ? 1 : 0) * hw;
    int noise_len = T_noise * hw;
    int total_frames = T + (ref_len_frames ? 1 : 0);
    if (context->ndim != 2 || context->shape[1] != LCAT_DIT_DIM) {
        failf(error, error_size, "dit_forward: expect context [ctx,4096]"); return 0;
    }

    /* M1/A1+A3: every forward runs ~25 device scratch allocations of 0.1-1.2 GB.
     * Entering sampling mode here keeps that working set warm for the whole
     * step loop (lcat_dit_release_cache switches it back), and the same
     * estimate tells the I8 residency budget how much VRAM must stay free. */
    {
        size_t act_peak = dit_act_peak_estimate(noise_len, cond_len,
                                                LCAT_DIT_FFN, ffn_chunk);
        if (act_peak) {
            /* C-1: BF16 activations cut per-layer working set in half while
             * keeping contiguous packed asc->k/v (818 MB at 49920 tokens) for
             * peak FA2/SOL L2 locality. */
            const uint64_t extra_mb = dit_bf16_act_enabled()
                ? (dit_i8_enabled() ? 2600ULL : 1800ULL)
                : (dit_i8_enabled() ? 3200ULL : 2200ULL);
            g_dit_res_margin = act_peak + extra_mb * 1024ULL * 1024ULL;
            lcat_cuda_pool_enter_sampling(act_peak);
        }
    }

    /* ---- H4 audio conditioning ------------------------------------------ */
    if (opts && opts->speaker_masks) {
        if (speakers <= 0) {
            failf(error, error_size, "speaker_masks require num_speakers"); return 0;
        }
        if (opts->speaker_masks_count) {
            if (opts->speaker_masks_count % (size_t)hw ||
                opts->speaker_masks_count / (size_t)hw < 1) {
                failf(error, error_size,
                      "speaker_masks must contain mask_speakers*(H/2)*(W/2) floats");
                return 0;
            }
            mask_speakers = (int)(opts->speaker_masks_count / (size_t)hw);
        }
    }
    if (opts && opts->audio_embed) {
        const lcat_f32_tensor *src = opts->audio_embed;
        if (speakers <= 0 || !src->data || src->ndim != 4 ||
            src->shape[0] != speakers || src->shape[1] <= 0) {
            failf(error, error_size,
                  "audio_embed: expect [speakers,frames,5,5*1280] or [speakers,frames,32,768]");
            goto cleanup;
        }
        const int raw_input = src->shape[2] == 5 && src->shape[3] == 5 * 1280;
        if (!raw_input && (src->shape[2] != 32 || src->shape[3] != 768)) {
            failf(error, error_size, "audio_embed: unexpected token shape");
            goto cleanup;
        }
        int frames_input = (int)src->shape[1];
        /* project_audio_frames outputs one token frame per group of four
         * video frames plus the first one: 1 + (frames-1)/4. */
        int frames_proj = raw_input ? 1 + (frames_input - 1) / 4 : frames_input;
        if (frames_proj < T_noise) {
            failf(error, error_size, "audio_embed has fewer frames than noise frames");
            goto cleanup;
        }

        const lcat_f32_tensor *tokens = src;
        if (raw_input) {
            if (!lcat_dit_audio_project(model_path, src, speakers, &projected,
                                        error, error_size)) goto cleanup;
            tokens = &projected;
        }
        if (!select_audio_frames(tokens, speakers, frames_proj, T_noise,
                                 &audio, error, error_size)) goto cleanup;

        if (audio_strength != 1.0f) {
            /* ComfyUI's negative conditioning uses zeroed audio features; the
             * projection biases still contribute, so project zeros again. */
            lcat_f32_tensor zero = *src;
            size_t count = 1;
            for (int d = 0; d < src->ndim; ++d) count *= (size_t)src->shape[d];
            zero.data = (float *)calloc(count, sizeof(float));
            if (!zero.data) { failf(error, error_size, "audio OOM null"); goto cleanup; }
            if (raw_input) {
                if (!lcat_dit_audio_project(model_path, &zero, speakers,
                                            &projected_null, error, error_size)) {
                    lcat_f32_free(&zero); goto cleanup;
                }
                tokens = &projected_null;
            } else {
                tokens = &zero;
            }
            if (!select_audio_frames(tokens, speakers, frames_proj, T_noise,
                                     &audio_null, error, error_size)) {
                lcat_f32_free(&zero); goto cleanup;
            }
            lcat_f32_free(&zero);
        }
    }

    if (dit_cache_acquire(model_path, num_layers, audio.data != NULL,
                          &hp, &wpool_p, error, error_size)) {
        using_cached_dit = 1;
    } else {
        if (!lcat_st_open(model_path, &h_local, error, error_size)) goto cleanup;
        hp = &h_local;
        wpool_p = &wpool_local;
        char wperr[512] = {0};
        if (!dev_wpool_init(hp, num_layers, audio.data != NULL, wpool_p,
                            wperr, sizeof(wperr))) {
            const char *prof = getenv("LCAT_DIT_PROF");
            if (prof && *prof && *prof != '0')
                fprintf(stderr, "dit-prof weight pool disabled: %s\n", wperr);
        }
    }

    /* M10: the audio tokens are constant across blocks, so they cross PCIe
     * once per forward instead of once per block per frame. */
    if (audio.data) {
        size_t n = 1;
        for (int d = 0; d < audio.ndim; ++d) n *= (size_t)audio.shape[d];
        audio_dev_buf = lcat_cuda_dev_alloc(n);
        if (audio_dev_buf && lcat_cuda_dev_upload(audio_dev_buf, audio.data, n))
            audio_dev = audio_dev_buf;
        else { lcat_cuda_dev_free(audio_dev_buf); audio_dev_buf = NULL; }
        if (audio_null.data) {
            audio_null_dev_buf = lcat_cuda_dev_alloc(n);
            if (audio_null_dev_buf &&
                lcat_cuda_dev_upload(audio_null_dev_buf, audio_null.data, n))
                audio_null_dev = audio_null_dev_buf;
            else {
                lcat_cuda_dev_free(audio_null_dev_buf);
                audio_null_dev_buf = NULL;
            }
        }
    }

    /* ---- patch_embedding Conv3d(16->4096, k=1,2,2, s=1,2,2) -------------- */
    lcat_f32_tensor pw = {0}, pb = {0}, pw2d = {0}, pwt = {0};
    char local[512];
    if (!lcat_st_read_f32(hp, "patch_embedding.weight", &pw, local, sizeof(local))) {
        failf(error, error_size, "patch_embedding.weight: %s", local); goto cleanup;
    }
    lcat_st_read_f32(hp, "patch_embedding.bias", &pb, local, sizeof(local));
    {
        const lcat_st_tensor *pt = lcat_st_find(hp, "patch_embedding.weight");
        if (!pt || pt->ndim != 5 || pt->shape[0] != (uint64_t)LCAT_DIT_DIM ||
            pt->shape[1] != 16 || pt->shape[2] != 1 ||
            pt->shape[3] != 2 || pt->shape[4] != 2) {
            failf(error, error_size, "patch_embedding weight shape"); goto cleanup;
        }
    }
    pw2d = pw; pw2d.ndim = 2; pw2d.shape[0] = LCAT_DIT_DIM; pw2d.shape[1] = 64;
    if (!lcat_f32_transpose(&pw2d, &pwt)) {
        failf(error, error_size, "patch_embedding transpose failed"); goto cleanup;
    }

    /* assemble frames [ref?][cond][noise]; gather 16*4 patch values each */
    int total_tokens = total_frames * hw;
    lcat_f32_tensor patches = {0};
    patches.ndim = 2; patches.shape[0] = total_tokens; patches.shape[1] = 64;
    patches.data = (float *)malloc((size_t)total_tokens * 64 * sizeof(float));
    if (!patches.data) { failf(error, error_size, "dit_forward OOM patches"); goto cleanup; }
    /* Latents are [C=16, T, H, W] channel-major: element (c,t,h,w) lives at
     * c*T*H*W + t*H*W + h*W + w. Gather Conv3d patches with those strides. */
    for (int f = 0; f < total_frames; ++f) {
        const float *base;       /* points at channel 0, this frame */
        int frames_in_tensor;    /* T for x/cond, 1 for ref */
        if (ref_len_frames && f == 0) { base = ref->data; frames_in_tensor = 1; }
        else if (f < ref_len_frames + Tc) {
            base = cond->data; frames_in_tensor = Tc;
        } else {
            /* Reference replaces the leading Tc frames of x with cond;
             * noise frames are x[:, Tc:]. */
            base = x->data; frames_in_tensor = T;
        }
        int t = (ref_len_frames && f == 0) ? 0 : (f - ref_len_frames);
        for (int hh = 0; hh < gh; ++hh) {
            for (int ww = 0; ww < gw; ++ww) {
                float *dst = patches.data + ((size_t)f * hw + hh * gw + ww) * 64;
                for (int c = 0; c < 16; ++c) {
                    const float *ch = base + (size_t)c * frames_in_tensor * H * W
                                           + (size_t)t * H * W;
                    dst[c * 4 + 0] = ch[(2 * hh + 0) * W + (2 * ww + 0)];
                    dst[c * 4 + 1] = ch[(2 * hh + 0) * W + (2 * ww + 1)];
                    dst[c * 4 + 2] = ch[(2 * hh + 1) * W + (2 * ww + 0)];
                    dst[c * 4 + 3] = ch[(2 * hh + 1) * W + (2 * ww + 1)];
                }
            }
        }
    }
    dump_dit("patches", &patches);
    dump_dit("patch_wt", &pwt);
    lcat_f32_tensor tokens = {0};
    lcat_f32_tensor x_cond = {0}, x_noise = {0};
    const int need_cond_tok = (cond_len > 0 && !(cache && cache->filled && !getenv("LCAT_DIT_DUMP")));
    x_cond.ndim = 2; x_cond.shape[0] = need_cond_tok ? cond_len : 1; x_cond.shape[1] = LCAT_DIT_DIM;
    x_cond.data = (float *)malloc((size_t)x_cond.shape[0] * LCAT_DIT_DIM * sizeof(float));
    x_noise.ndim = 2; x_noise.shape[0] = noise_len; x_noise.shape[1] = LCAT_DIT_DIM;
    x_noise.data = (float *)malloc((size_t)noise_len * LCAT_DIT_DIM * sizeof(float));
    if (!x_cond.data || !x_noise.data) { failf(error, error_size, "OOM streams"); goto cleanup; }
    {
        int patch_gpu_ok = 0;
        if (dit_dev_enabled() && dit_bf16_act_enabled() && !getenv("LCAT_DIT_DUMP")) {
            void *d_pw = lcat_cuda_dev_weight_bf16(pwt.data, 64, LCAT_DIT_DIM);
            float *d_pb = pb.data ? lcat_cuda_dev_alloc((size_t)LCAT_DIT_DIM) : NULL;
            void *d_pbf = lcat_cuda_dev_alloc_bytes((size_t)total_tokens * 64 * sizeof(uint16_t));
            void *d_xn = lcat_cuda_dev_alloc_bytes((size_t)noise_len * LCAT_DIT_DIM * sizeof(uint16_t));
            void *d_xc = need_cond_tok
                ? lcat_cuda_dev_alloc_bytes((size_t)cond_len * LCAT_DIT_DIM * sizeof(uint16_t))
                : NULL;
            if (d_pw && (!pb.data || d_pb) && d_pbf && d_xn && (!need_cond_tok || d_xc) &&
                (!d_pb || lcat_cuda_dev_upload(d_pb, pb.data, (size_t)LCAT_DIT_DIM)) &&
                dev_upload_bf16_from_f32(d_pbf, patches.data, (size_t)total_tokens * 64) &&
                lcat_cuda_dev_gemm_bf16_out(
                    (const uint16_t *)d_pbf + (size_t)cond_len * 64,
                    noise_len, 64, d_pw, LCAT_DIT_DIM, d_pb, d_xn) &&
                (!need_cond_tok ||
                 lcat_cuda_dev_gemm_bf16_out(
                     d_pbf, cond_len, 64, d_pw, LCAT_DIT_DIM, d_pb, d_xc))) {
                noise_act.ptr = (float *)d_xn;
                noise_act.is_bf16 = 1;
                d_xn = NULL;
                if (need_cond_tok) {
                    cond_act.ptr = (float *)d_xc;
                    cond_act.is_bf16 = 1;
                    d_xc = NULL;
                }
                patch_gpu_ok = 1;
            }
            lcat_cuda_dev_free((float *)d_pw);
            lcat_cuda_dev_free(d_pb);
            lcat_cuda_dev_free((float *)d_pbf);
            lcat_cuda_dev_free((float *)d_xn);
            lcat_cuda_dev_free((float *)d_xc);
        }
        if (!patch_gpu_ok) {
            if (!linear_fwd(&patches, &pwt, NULL, &tokens, error, error_size, "patch_embed")) goto cleanup;
            if (pb.data) {
                for (int64_t t = 0; t < (int64_t)total_tokens * LCAT_DIT_DIM; ++t)
                    tokens.data[t] += pb.data[t % LCAT_DIT_DIM];
            }
            dump_dit("patch_tokens", &tokens);
            if (need_cond_tok)
                memcpy(x_cond.data, tokens.data, (size_t)cond_len * LCAT_DIT_DIM * sizeof(float));
            memcpy(x_noise.data, tokens.data + (size_t)cond_len * LCAT_DIT_DIM,
                   (size_t)noise_len * LCAT_DIT_DIM * sizeof(float));
        }
    }

    /* ---- positions + RoPE cos/sin --------------------------------------- */
    /* frame ids: [ref_index]*n_ref + range(T) */
    int32_t *pos_cond = NULL, *pos_noise = NULL;
    float *pe_cond = NULL, *pe_noise = NULL;
    float *d_pe_noise = NULL;  /* M8e: cos/sin uploaded once for the whole forward */
    float *d_pe_cond = NULL;   /* M2-2: same, for the device cond stream */
    /* M8u: the table is a function of the token geometry only, so every step
     * inside a segment would rebuild the identical 1.44 GB table.  Reuse it
     * when the key matches; lcat_dit_release_cache() drops it before the VAE. */
    const int rope_hit = rope_cache_enabled() && g_rope_cache.valid &&
                         g_rope_cache.noise_len == noise_len &&
                         g_rope_cache.cond_len == cond_len &&
                         g_rope_cache.t_noise == T_noise &&
                         g_rope_cache.tc == Tc &&
                         g_rope_cache.hw == hw && g_rope_cache.gh == gh &&
                         g_rope_cache.gw == gw &&
                         g_rope_cache.ref_len_frames == ref_len_frames &&
                         g_rope_cache.ref_index == ref_index &&
                         g_rope_cache.n_cond == n_cond;
    if (rope_hit) {
        pe_noise = g_rope_cache.pe_noise;
        pe_cond = g_rope_cache.pe_cond;
        d_pe_noise = g_rope_cache.d_pe_noise;
        d_pe_cond = g_rope_cache.d_pe_cond;
        rope_owned = 1;
    } else {
        rope_cache_free();
    }
    if (!rope_hit && cond_len > 0) {
        pos_cond = (int32_t *)malloc((size_t)cond_len * 3 * sizeof(int32_t));
        if (!pos_cond) { failf(error, error_size, "OOM pos_cond"); goto cleanup; }
        for (int f = 0; f < n_cond; ++f) {
            int fid = ref_len_frames && f < ref_len_frames ? ref_index : f - ref_len_frames;
            for (int hh = 0; hh < gh; ++hh) for (int ww = 0; ww < gw; ++ww) {
                int32_t *p = pos_cond + ((size_t)f * hw + hh * gw + ww) * 3;
                p[0] = fid; p[1] = hh; p[2] = ww;
            }
        }
        float *c = NULL, *s = NULL;
        if (!build_rope(pos_cond, cond_len, LCAT_DIT_HEADS, &c, &s) ||
            !c || !s) { failf(error, error_size, "rope cond failed"); free(c); free(s); goto cleanup; }
        /* apply_rope takes two separate cos/sin arrays, each [n,dim] */
        pe_cond = (float *)malloc((size_t)cond_len * 2 * LCAT_DIT_HEAD_DIM *
                                  sizeof(float));
        memcpy(pe_cond, c,
               (size_t)cond_len * LCAT_DIT_HEAD_DIM * sizeof(float));
        memcpy(pe_cond + (size_t)cond_len * LCAT_DIT_HEAD_DIM, s,
               (size_t)cond_len * LCAT_DIT_HEAD_DIM * sizeof(float));
        free(c); free(s);
    }
    if (!rope_hit) {
        pos_noise = (int32_t *)malloc((size_t)noise_len * 3 * sizeof(int32_t));
        if (!pos_noise) { failf(error, error_size, "OOM pos_noise"); goto cleanup; }
        for (int f = 0; f < T_noise; ++f) {
            /* Reference: t_ids = [ref]*n_ref + range(T); noise frames are the
             * tail, so their temporal id is Tc + f (not 0 + f). */
            int fid = Tc + f;
            for (int hh = 0; hh < gh; ++hh) for (int ww = 0; ww < gw; ++ww) {
                int32_t *p = pos_noise + ((size_t)f * hw + hh * gw + ww) * 3;
                p[0] = fid; p[1] = hh; p[2] = ww;
            }
        }
        {
            float *c = NULL, *s = NULL;
            if (!build_rope(pos_noise, noise_len, LCAT_DIT_HEADS, &c, &s) ||
                !c || !s) { failf(error, error_size, "rope noise failed"); free(c); free(s); goto cleanup; }
            pe_noise = (float *)malloc((size_t)noise_len * 2 *
                                       LCAT_DIT_HEAD_DIM * sizeof(float));
            memcpy(pe_noise, c,
                   (size_t)noise_len * LCAT_DIT_HEAD_DIM * sizeof(float));
            memcpy(pe_noise + (size_t)noise_len * LCAT_DIT_HEAD_DIM, s,
                   (size_t)noise_len * LCAT_DIT_HEAD_DIM * sizeof(float));
            free(c); free(s);
        }
        /* M8e: upload the RoPE table to the device once per forward instead of
         * twice per layer (48 layers x ~1 GB at 32k tokens).  Failure is benign:
         * d_pe_noise stays NULL, self_attn_dev reports it and the host path
         * (still holding pe_noise) takes over. */
        d_pe_noise = lcat_cuda_dev_alloc((size_t)noise_len * 2 *
                                         LCAT_DIT_HEAD_DIM);
        if (!d_pe_noise ||
            !lcat_cuda_dev_upload(d_pe_noise, pe_noise,
                                  (size_t)noise_len * 2 * LCAT_DIT_HEAD_DIM)) {
            lcat_cuda_dev_free(d_pe_noise);
            d_pe_noise = NULL;
        }
        /* M2-2: same table for the cond stream, which now runs on the device
         * too.  Uploaded once per forward because the cond chain runs 48 times. */
        if (dit_dev_enabled() && cond_len > 0 && pe_cond) {
            d_pe_cond = lcat_cuda_dev_alloc((size_t)cond_len * 2 *
                                            LCAT_DIT_HEAD_DIM);
            if (!d_pe_cond ||
                !lcat_cuda_dev_upload(d_pe_cond, pe_cond,
                                      (size_t)cond_len * 2 * LCAT_DIT_HEAD_DIM)) {
                lcat_cuda_dev_free(d_pe_cond);
                d_pe_cond = NULL;
            }
        }
        /* Hand ownership to the segment cache.  The tables stay alive for the
         * rest of the segment and are released by lcat_dit_release_cache(). */
        if (rope_cache_enabled()) {
            g_rope_cache.valid = 1;
            g_rope_cache.noise_len = noise_len;
            g_rope_cache.cond_len = cond_len;
            g_rope_cache.t_noise = T_noise;
            g_rope_cache.tc = Tc;
            g_rope_cache.hw = hw;
            g_rope_cache.gh = gh;
            g_rope_cache.gw = gw;
            g_rope_cache.ref_len_frames = ref_len_frames;
            g_rope_cache.ref_index = ref_index;
            g_rope_cache.n_cond = n_cond;
            g_rope_cache.pe_noise = pe_noise;
            g_rope_cache.pe_cond = pe_cond;
            g_rope_cache.d_pe_noise = d_pe_noise;
            g_rope_cache.d_pe_cond = d_pe_cond;
            rope_owned = 1;
        }
    }

    /* ---- time embedding: noise at sigma, cond at t=0 --------------------- */
    float e_noise[LCAT_DIT_ADALN], e_cond[LCAT_DIT_ADALN];
    /* comfy/model_base.py:235 -- `t = self.model_sampling.timestep(t)` with
     * ModelSamplingDiscreteFlow.timestep(sigma) = sigma * multiplier, and the
     * multiplier is 1000 for LongCat (supported_models.py sampling_settings
     * only overrides `shift`).  The DiT's time embedding therefore sees
     * sigma*1000, not sigma: feeding the raw sigma leaves the AdaLN modulation
     * at the wrong point of the schedule, the blocks stop denoising and the
     * whole forward degenerates into a near-identity map of its input. */
    if (!lcat_dit_time_embedding(model_path, timestep * 1000.0f, e_noise,
                                 error, error_size)) goto cleanup;
    if (n_cond > 0 && !lcat_dit_time_embedding(model_path, 0.0f, e_cond, error, error_size)) goto cleanup;

    /* ---- text embedding: Linear -> GELU(tanh) -> Linear, mask zero rows -- */
    lcat_f32_tensor te0w = {0}, te0b = {0}, te2w = {0}, te2b = {0};
    lcat_f32_tensor t0 = {0}, tg = {0}, ones = {0}, t2 = {0};
    {
        const int64_t ctx_rows = context->shape[0];
        const size_t ctx_elems = (size_t)ctx_rows * (size_t)context->shape[1];
        const uint64_t chash = hash_f32_fnv1a(context->data, ctx_elems);
        if (g_t2_cache.valid &&
            g_t2_cache.ctx == ctx_rows &&
            g_t2_cache.ctx_hash == chash &&
            strcmp(g_t2_cache.model_path, model_path) == 0 &&
            g_t2_cache.t2.data) {
            const size_t t2n = (size_t)ctx_rows * (size_t)LCAT_DIT_DIM;
            t2.ndim = 2; t2.shape[0] = ctx_rows; t2.shape[1] = LCAT_DIT_DIM;
            t2.data = (float *)malloc(t2n * sizeof(float));
            if (!t2.data) { failf(error, error_size, "OOM t2 copy"); goto cleanup; }
            memcpy(t2.data, g_t2_cache.t2.data, t2n * sizeof(float));
        } else {
            if (!load_linear(hp, "text_embedding.0.weight", &te0w, &te0b, error, error_size) ||
                !load_linear(hp, "text_embedding.2.weight", &te2w, &te2b, error, error_size)) goto cleanup;
            if (!linear_fwd(context, &te0w, &te0b, &t0, error, error_size, "text.0")) goto cleanup;
            ones.ndim = 2; ones.shape[0] = t0.shape[0]; ones.shape[1] = t0.shape[1];
            ones.data = (float *)malloc((size_t)t0.shape[0] * t0.shape[1] * sizeof(float));
            if (!ones.data) { failf(error, error_size, "OOM ones"); goto cleanup; }
            for (int64_t i = 0; i < (int64_t)ones.shape[0] * ones.shape[1]; ++i) ones.data[i] = 1.0f;
            if (!lcat_cuda_gelu_mul_f32(&t0, &ones, &tg)) {
                failf(error, error_size, "text gelu: %s", lcat_cuda_last_error()); goto cleanup;
            }
            if (!linear_fwd(&tg, &te2w, &te2b, &t2, error, error_size, "text.2")) goto cleanup;
            for (int64_t r = 0; r < t2.shape[0]; ++r) {
                int zero = 1;
                for (int64_t c = 0; c < context->shape[1]; ++c)
                    if (fabsf(context->data[r * context->shape[1] + c]) > 0.0f) { zero = 0; break; }
                if (zero) memset(t2.data + r * LCAT_DIT_DIM, 0, LCAT_DIT_DIM * sizeof(float));
            }
            lcat_f32_free(&t0); lcat_f32_free(&tg); lcat_f32_free(&ones);
            /* Cache t2 across all denoising steps / segments for this prompt. */
            t2_cache_free();
            const size_t t2n = (size_t)ctx_rows * (size_t)LCAT_DIT_DIM;
            g_t2_cache.t2.ndim = 2;
            g_t2_cache.t2.shape[0] = ctx_rows;
            g_t2_cache.t2.shape[1] = LCAT_DIT_DIM;
            g_t2_cache.t2.data = (float *)malloc(t2n * sizeof(float));
            if (g_t2_cache.t2.data) {
                memcpy(g_t2_cache.t2.data, t2.data, t2n * sizeof(float));
                snprintf(g_t2_cache.model_path, sizeof(g_t2_cache.model_path), "%s", model_path);
                g_t2_cache.ctx = ctx_rows;
                g_t2_cache.ctx_hash = chash;
                g_t2_cache.valid = 1;
            }
        }
    }

    /* ---- 48 blocks, streamed -------------------------------------------- */
    int ref_mask_a = -1, ref_mask_b = -1;
    if (ref_range > 0 && ref_len_frames) {
        int start = ref_index - ref_range - Tc;
        int end = start + 2 * ref_range + 1;
        if (start >= 0 && end <= T_noise) {
            ref_mask_a = start * hw; ref_mask_b = end * hw;
        }
    }
    if (cache) {
        if (cache->num_layers != num_layers || cache->cond_len != cond_len) {
            failf(error, error_size, "cond_cache configured for different shape"); goto cleanup;
        }
        /* `filled` persists across sampling steps: once populated, the cond
         * stream is skipped and its cached K/V are reused. */
    }
    {
        const char *prof = getenv("LCAT_DIT_PROF");
        g_dit_prof = prof && *prof && *prof != '0';
        if (g_dit_prof) { g_dit_load_ms = 0.0; g_dit_wdeq_ms = 0.0; }
        {
            const char *fine = getenv("LCAT_DIT_FINE");
            g_dit_fine = fine && *fine && *fine != '0';
            {
                const char *wp = getenv("LCAT_DIT_WDEQ_PROBE");
                g_dit_wdeq_probe = wp && *wp && *wp != '0';
                wp = getenv("LCAT_DIT_NOLORA");
                g_dit_nolora = wp && *wp && *wp != '0';
            }
            g_dit_self_ms = g_dit_cross_ms = g_dit_ffn_ms = 0.0;
            g_dit_mod_ms = g_dit_cond_ms = g_dit_norm_ms = 0.0;
            g_dit_kv_ms = g_dit_audio_ms = 0.0;
        }
    }
    /* Upload constant text embeddings and noise time embedding ONCE per forward. */
    if (dit_dev_enabled() && t2.data && t2.shape[0] > 0) {
        size_t t2n = (size_t)t2.shape[0] * (size_t)LCAT_DIT_DIM;
        text_kv_cache_prepare(model_path, t2.shape[0], t2.data,
                              opts ? opts->lora : NULL,
                              dit_i8_enabled(), dit_bf16_act_enabled());
        if (dit_bf16_act_enabled()) {
            d_t2_buf = (float *)lcat_cuda_dev_alloc_bytes(t2n * 2);
            if (d_t2_buf && !dev_upload_bf16_from_f32(d_t2_buf, t2.data, t2n)) {
                lcat_cuda_dev_free(d_t2_buf);
                d_t2_buf = NULL;
            }
        } else {
            d_t2_buf = lcat_cuda_dev_alloc(t2n);
            if (d_t2_buf && !lcat_cuda_dev_upload(d_t2_buf, t2.data, t2n)) {
                lcat_cuda_dev_free(d_t2_buf);
                d_t2_buf = NULL;
            }
        }
        d_e_noise_buf = lcat_cuda_dev_alloc((size_t)LCAT_DIT_ADALN);
        if (d_e_noise_buf && !lcat_cuda_dev_upload(d_e_noise_buf, e_noise, (size_t)LCAT_DIT_ADALN)) {
            lcat_cuda_dev_free(d_e_noise_buf);
            d_e_noise_buf = NULL;
        }
    }
    if (g_dit_prof) {
        fprintf(stderr, "dit-prof setup %9.1f ms  rows %d+%d  layers %d\n",
                dit_now_ms() - fwd_t0, noise_len, cond_len, num_layers);
        fflush(stderr);
    }
    const int pf_on = (wpool_p && wpool_p->ready && wpool_p->prefetch.enabled &&
                       dit_i8_enabled());
    const int pf_first = (pf_on && wpool_p->resident.ready)
                         ? wpool_p->resident.count : 0;
    const int pf_count = (audio.data != NULL)
                         ? LCAT_DIT_DEVW_COUNT : LCAT_DIT_DEVW_BASE;
    int pf_kicked_layer = -1, pf_kicked_slot = 0;
    if (pf_on && num_layers > 0 && layer_needs_prefetch(wpool_p, 0, pf_first)) {
        const int to_res0 = (0 < pf_first);
        dev_prefetch_kick(wpool_p, hp, 0, to_res0 ? LCAT_DIT_DEVW_COUNT : pf_count, 0, to_res0);
        pf_kicked_layer = 0;
        pf_kicked_slot = 0;
    }
    for (int layer = 0; layer < num_layers; ++layer) {
        double lt0 = g_dit_prof ? dit_now_ms() : 0.0;
        double l0 = g_dit_load_ms;
        double w0 = g_dit_wdeq_ms;
        double a0 = g_dit_attn_ms;
        double pj0 = g_dit_proj_ms, qv0 = g_dit_qkv_ms, rm0 = g_dit_rms_ms;
        double s0 = g_dit_self_ms, c0 = g_dit_cross_ms, f0 = g_dit_ffn_ms;
        double mo0 = g_dit_mod_ms, co0 = g_dit_cond_ms, no0 = g_dit_norm_ms;
        double kv0 = g_dit_kv_ms, au0 = g_dit_audio_ms;
        int pf_slot_used = -1;
        if (pf_on) {
            if (pf_kicked_layer == layer) {
                if (dev_prefetch_wait_and_bind(wpool_p, layer, pf_kicked_slot)) {
                    if (layer < pf_first) {
                        wpool_p->resident.layers[layer].loaded = 1;
                        wpool_p->prefetch.cur_layer = -1;
                        wpool_p->prefetch.cur_slot = -1;
                    } else {
                        pf_slot_used = pf_kicked_slot;
                    }
                }
                pf_kicked_layer = -1;
            }
            if (layer + 1 < num_layers && pf_kicked_layer < 0 &&
                layer_needs_prefetch(wpool_p, layer + 1, pf_first)) {
                int next_slot = (pf_slot_used >= 0) ? (pf_slot_used ^ 1)
                                                    : ((pf_kicked_slot ^ 1) & 1);
                const int to_res_n = ((layer + 1) < pf_first);
                dev_prefetch_kick(wpool_p, hp, layer + 1,
                                  to_res_n ? LCAT_DIT_DEVW_COUNT : pf_count,
                                  next_slot, to_res_n);
                pf_kicked_layer = layer + 1;
                pf_kicked_slot = next_slot;
            }
        }
        lcat_cuda_xfer_stat_reset();
        if (!block_two_stream(hp, layer,
                              &x_cond, cond_len, pe_cond,
                              &x_noise, noise_len, pe_noise, d_pe_noise,
                              d_pe_cond,
                              &t2, d_t2_buf, e_cond, e_noise, d_e_noise_buf,
                              ref_tokens, ref_mask_a, ref_mask_b,
                              cache, ffn_chunk, T_noise, hw,
                              audio.data ? &audio : NULL,
                              audio_null.data ? &audio_null : NULL,
                              audio_strength,
                              audio_dev, audio_null_dev,
                              opts && opts->speaker_masks ? opts->speaker_masks : NULL,
                              speakers, mask_speakers, timestep,
                              opts ? opts->sol_attn : NULL,
                              opts ? opts->lora : NULL,
                              wpool_p, &noise_act, &cond_act,
                              ((layer + 1 < num_layers) ||
                               (dit_dev_enabled() && dit_bf16_act_enabled() &&
                                !getenv("LCAT_DIT_DUMP"))) ? 1 : 0,
                              (layer + 1 == num_layers) ? 1 : 0,
                              error, error_size)) goto cleanup;
        if (pf_slot_used >= 0) {
            lcat_cuda_compute_record(pf_slot_used);
            wpool_p->prefetch.cur_layer = -1;
            wpool_p->prefetch.cur_slot = -1;
        }
        if (g_dit_prof) {
            double total = dit_now_ms() - lt0;
            double load = (g_dit_load_ms - l0) + (g_dit_wdeq_ms - w0);
            double attn = g_dit_attn_ms - a0;
            double projm = g_dit_proj_ms - pj0;
            double qkvm = g_dit_qkv_ms - qv0, rmsm = g_dit_rms_ms - rm0;
            double selfm = g_dit_self_ms - s0, crossm = g_dit_cross_ms - c0;
            double ffnm = g_dit_ffn_ms - f0;
            double modm = g_dit_mod_ms - mo0, condm = g_dit_cond_ms - co0;
            double normm = g_dit_norm_ms - no0, kvm = g_dit_kv_ms - kv0;
            double audiom = g_dit_audio_ms - au0;
            /* `attn` is a sub-bucket of `self` (the device self-attention
             * chain), so subtracting it here double-counted it and drove
             * `other` negative on every layer.  It is reported alongside
             * `self`, not instead of it. */
            double other = total - load - selfm - crossm - ffnm -
                           modm - condm - normm - kvm - audiom;
            fprintf(stderr,
                    "dit-prof layer %2d  total %9.1f ms  weights %9.1f ms  "
                    "(host %6.1f + devdeq %6.1f)  attn %9.1f ms  rest %9.1f ms\n",
                    layer, total, load, g_dit_load_ms - l0, g_dit_wdeq_ms - w0,
                    attn, total - load - attn);
            if (g_dit_fine) {
                fprintf(stderr,
                        "          self %8.1f  cross %8.1f  ffn %8.1f  "
                        "audio %8.1f  cond %8.1f\n"
                        "          mod  %8.1f  norm %8.1f  kv %8.1f  other %8.1f"
                        "  rows %d+%d  pool %llu/%llu MB\n"
                        "          self split: qkv %8.1f  rms+rope %8.1f  "
                        "oproj %8.1f  attn %8.1f\n",
                        selfm, crossm, ffnm, audiom, condm,
                        modm, normm, kvm, other, noise_len, cond_len,
                        (unsigned long long)(lcat_cuda_pool_live_bytes() >> 20),
                        (unsigned long long)(lcat_cuda_pool_sampling_peak() >> 20),
                        qkvm, rmsm, projm, attn);
                lcat_cuda_xfer_stat_dump("layer");
            }
            fflush(stderr);
        }
    }
    if (pf_on) dev_prefetch_drain(wpool_p);
    if (cache) cache->filled = 1;
    lcat_f32_free(&t2);
    dump_dit("final_tokens", &x_noise);

    /* ---- head: -head(modulated_norm(x, e_noise)) ------------------------- */
    const double head_t0 = g_dit_prof ? dit_now_ms() : 0.0;
    lcat_f32_tensor hmw = {0}, hmb = {0}, hmod = {0}, hev = {0}, hes = {0};
    lcat_f32_tensor hnorm = {0}, hada = {0}, hout = {0};
    if (!load_linear(hp, "head.modulation.1.weight", &hmw, &hmb, error, error_size)) goto cleanup;
    hev.ndim = 2; hev.shape[0] = 1; hev.shape[1] = LCAT_DIT_ADALN;
    hev.data = (float *)malloc(sizeof(float) * LCAT_DIT_ADALN);
    if (!hev.data) { failf(error, error_size, "OOM head ev"); goto cleanup; }
    memcpy(hev.data, e_noise, sizeof(float) * LCAT_DIT_ADALN);
    if (!lcat_cuda_silu_f32(&hev, &hes)) {
        failf(error, error_size, "head silu: %s", lcat_cuda_last_error()); goto cleanup;
    }
    if (!linear_fwd(&hes, &hmw, &hmb, &hmod, error, error_size, "head.modulation")) goto cleanup;
    if (hmod.shape[1] != 2 * LCAT_DIT_DIM) { failf(error, error_size, "head modulation shape"); goto cleanup; }
    if (!load_linear(hp, "head.head.weight", &hmw, &hmb, error, error_size)) goto cleanup;
    if (!head_project_dev(&x_noise, &noise_act, &hmod, &hmw, &hmb, noise_len, &hout,
                          error, error_size)) {
        if (noise_act.ptr)
            dev_act_pull_to_host(x_noise.data, &noise_act,
                                 (size_t)noise_len * LCAT_DIT_DIM);
        /* host fallback: also the LCAT_DIT_HEAD=0 A/B path */
        if (!lcat_cuda_layernorm_f32(&x_noise, NULL, NULL, LCAT_DIT_EPS, &hnorm) ||
            !lcat_cuda_affine_f32(&hnorm, hmod.data + LCAT_DIT_DIM, hmod.data, &hada)) {
            failf(error, error_size, "head norm/adaLN: %s", lcat_cuda_last_error()); goto cleanup;
        }
        if (!linear_fwd(&hada, &hmw, &hmb, &hout, error, error_size, "head.head"))
            goto cleanup;
    }
    dump_dit("head_out", &hout);
    if (hout.shape[1] != 64) { failf(error, error_size, "head output shape"); goto cleanup; }

    /* reshape [n_noise,64] -> [16, T_noise, H, W], pad Tc leading frames */
    out->ndim = 4;
    out->shape[0] = 16; out->shape[1] = T; out->shape[2] = H; out->shape[3] = W;
    out->data = (float *)calloc((size_t)16 * T * H * W, sizeof(float));
    if (!out->data) { failf(error, error_size, "OOM output"); goto cleanup; }
    for (int f = 0; f < T_noise; ++f) {
        for (int hh = 0; hh < gh; ++hh) {
            for (int ww = 0; ww < gw; ++ww) {
                const float *tok = hout.data + ((size_t)f * hw + hh * gw + ww) * 64;
                for (int kh = 0; kh < 2; ++kh) {
                    for (int kw = 0; kw < 2; ++kw) {
                        const float *v = tok + (size_t)(kh * 2 + kw) * 16;
                        for (int c = 0; c < 16; ++c) {
                            /* LongCat predicts x0 - noise: negate the head output.
                             * x/out layout is channel-major [16,T,H,W], so the
                             * channel stride is T*H*W (not 16*H*W). */
                            out->data[(size_t)c * T * H * W +
                                      (size_t)(Tc + f) * H * W +
                                      (2 * hh + kh) * W + (2 * ww + kw)] = -v[c];
                        }
                    }
                }
            }
        }
    }
    if (g_dit_prof) {
        int modcached = 0;
        if (wpool_p && wpool_p->mod_bf16)
            for (int i = 0; i < wpool_p->mod_n; ++i)
                if (wpool_p->mod_bf16[i]) ++modcached;
        fprintf(stderr, "dit-prof head  %9.1f ms  total %9.1f ms  "
                        "modcache %d/%d\n",
                dit_now_ms() - head_t0, dit_now_ms() - fwd_t0,
                modcached, wpool_p ? wpool_p->mod_n : 0);
        fflush(stderr);
    }
    lcat_f32_free(&hmw); lcat_f32_free(&hmb); lcat_f32_free(&hmod);
    lcat_f32_free(&hev); lcat_f32_free(&hes); lcat_f32_free(&hnorm);
    lcat_f32_free(&hada); lcat_f32_free(&hout);
    lcat_f32_free(&pw); lcat_f32_free(&pb); lcat_f32_free(&pwt);
    lcat_f32_free(&patches); lcat_f32_free(&tokens);
    lcat_f32_free(&x_cond); lcat_f32_free(&x_noise);
    lcat_f32_free(&projected); lcat_f32_free(&projected_null);
    lcat_f32_free(&audio); lcat_f32_free(&audio_null);
    lcat_cuda_dev_free(audio_dev_buf); lcat_cuda_dev_free(audio_null_dev_buf);
    lcat_cuda_dev_free(d_t2_buf); lcat_cuda_dev_free(d_e_noise_buf);
    if (noise_act.ptr) lcat_cuda_dev_free(noise_act.ptr);
    if (cond_act.ptr) lcat_cuda_dev_free(cond_act.ptr);
    /* M8u: with the cache on, the segment owns the RoPE tables
     * (rope_cache_free in lcat_dit_release_cache); with it off, they are still
     * per-forward and must be released here or every step leaks 1.44 GB. */
    if (!rope_owned) {
        free(pe_cond); free(pe_noise);
        lcat_cuda_dev_free(d_pe_noise);
        lcat_cuda_dev_free(d_pe_cond);
    }
    free(pos_cond); free(pos_noise);
    if (!using_cached_dit) {
        dev_wpool_free(&wpool_local);
        lcat_st_close(&h_local);
    }
    return 1;

cleanup:
    if (wpool_p) dev_prefetch_drain(wpool_p);
    lcat_f32_free(&pw); lcat_f32_free(&pb); lcat_f32_free(&pwt);
    lcat_f32_free(&patches); lcat_f32_free(&tokens);
    lcat_f32_free(&x_cond); lcat_f32_free(&x_noise);
    lcat_f32_free(&te0w); lcat_f32_free(&te0b); lcat_f32_free(&te2w); lcat_f32_free(&te2b);
    lcat_f32_free(&t0); lcat_f32_free(&tg); lcat_f32_free(&ones); lcat_f32_free(&t2);
    lcat_f32_free(&hmw); lcat_f32_free(&hmb); lcat_f32_free(&hmod);
    lcat_f32_free(&hev); lcat_f32_free(&hes); lcat_f32_free(&hnorm);
    lcat_f32_free(&hada); lcat_f32_free(&hout);
    lcat_f32_free(&projected); lcat_f32_free(&projected_null);
    lcat_f32_free(&audio); lcat_f32_free(&audio_null);
    lcat_cuda_dev_free(audio_dev_buf); lcat_cuda_dev_free(audio_null_dev_buf);
    lcat_cuda_dev_free(d_t2_buf); lcat_cuda_dev_free(d_e_noise_buf);
    if (noise_act.ptr) lcat_cuda_dev_free(noise_act.ptr);
    if (cond_act.ptr) lcat_cuda_dev_free(cond_act.ptr);
    /* M8u: with the cache on, the segment owns the RoPE tables
     * (rope_cache_free in lcat_dit_release_cache); with it off, they are still
     * per-forward and must be released here or every step leaks 1.44 GB. */
    if (!rope_owned) {
        free(pe_cond); free(pe_noise);
        lcat_cuda_dev_free(d_pe_noise);
        lcat_cuda_dev_free(d_pe_cond);
    }
    free(pos_cond); free(pos_noise);
    if (!using_cached_dit) {
        dev_wpool_free(&wpool_local);
        lcat_st_close(&h_local);
    }
    lcat_f32_free(out);
    return 0;
}
