/* J5: rank-128 LoRA module table with ComfyUI bypass semantics. */
#include "lcat_lora.h"
#include "lcat_cuda.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void failf(char *error, size_t size, const char *fmt, ...) {
    if (!error || !size) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
}

static const char * const MODULE_NAMES[LCAT_LORA_MODULE_COUNT] = {
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
    "cross_attn.q", "cross_attn.k", "cross_attn.v",
    "ffn.w1", "ffn.w2", "ffn.w3"
};

const char *lcat_lora_module_name(lcat_lora_module_id module) {
    if (module < 0 || module >= LCAT_LORA_MODULE_COUNT) return "invalid";
    return MODULE_NAMES[module];
}

static int module_from_name(const char *name, lcat_lora_module_id *out) {
    for (int i = 0; i < LCAT_LORA_MODULE_COUNT; ++i)
        if (!strcmp(name, MODULE_NAMES[i])) {
            *out = (lcat_lora_module_id)i;
            return 1;
        }
    return 0;
}

static int ends_with(const char *s, const char *suffix) {
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && !strcmp(s + a - b, suffix);
}

static int load_adapter(lcat_lora_adapter *a, const char *path,
                        char *error, size_t error_size) {
    memset(a, 0, sizeof(*a));
    if (!lcat_st_open(path, &a->header, error, error_size)) return 0;
    a->loaded = 1;
    if (a->header.tensor_count != (size_t)(LCAT_LORA_LAYERS *
                                            LCAT_LORA_MODULE_COUNT * 3)) {
        failf(error, error_size, "LoRA %s: expected 1440 tensors, got %zu",
              path, a->header.tensor_count);
        return 0;
    }

    const size_t total = (size_t)LCAT_LORA_LAYERS * LCAT_LORA_MODULE_COUNT;
    unsigned char *seen = (unsigned char *)calloc(total, 1);
    if (!seen) {
        failf(error, error_size, "LoRA %s: OOM", path);
        return 0;
    }

    const char *prefix = "diffusion_model.blocks.";
    const size_t prefix_len = strlen(prefix);
    for (size_t ti = 0; ti < a->header.tensor_count; ++ti) {
        const lcat_st_tensor *t = &a->header.tensors[ti];
        if (!t->name || strncmp(t->name, prefix, prefix_len)) continue;
        const char *p = t->name + prefix_len;
        char *dot = NULL;
        long layer = strtol(p, &dot, 10);
        if (!dot || *dot != '.' || layer < 0 || layer >= LCAT_LORA_LAYERS)
            continue;
        const char *rest = dot + 1;

        const char *suffix = NULL;
        size_t mod_len = 0;
        int bit = 0;
        if (ends_with(rest, ".alpha")) {
            suffix = ".alpha";
            mod_len = strlen(rest) - strlen(suffix);
            bit = 1;
        } else if (ends_with(rest, ".lora_down.weight")) {
            suffix = ".lora_down.weight";
            mod_len = strlen(rest) - strlen(suffix);
            bit = 2;
        } else if (ends_with(rest, ".lora_up.weight")) {
            suffix = ".lora_up.weight";
            mod_len = strlen(rest) - strlen(suffix);
            bit = 4;
        } else {
            continue;
        }

        char mod[128];
        if (mod_len == 0 || mod_len >= sizeof(mod)) continue;
        memcpy(mod, rest, mod_len);
        mod[mod_len] = 0;
        lcat_lora_module_id mid;
        if (!module_from_name(mod, &mid)) continue;

        size_t idx = (size_t)layer * LCAT_LORA_MODULE_COUNT + (size_t)mid;
        seen[idx] |= (unsigned char)bit;
        lcat_lora_module *m = &a->modules[idx];
        m->layer = (int)layer;
        m->module = mid;
        snprintf(m->name, sizeof(m->name), "diffusion_model.blocks.%ld.%s",
                 layer, mod);

        if (bit == 1) {
            lcat_f32_tensor av = {0};
            if (!lcat_st_read_f32(&a->header, t->name, &av,
                                  error, error_size) || !av.data) {
                free(seen);
                return 0;
            }
            m->alpha = av.data[0];
            lcat_f32_free(&av);
        } else if (bit == 2) {
            if (t->ndim != 2 || t->shape[0] != LCAT_LORA_RANK) {
                failf(error, error_size, "LoRA %s: bad down shape", t->name);
                free(seen);
                return 0;
            }
            m->rank = (int)t->shape[0];
            m->in_dim = t->shape[1];
        } else {
            if (t->ndim != 2 || t->shape[1] != LCAT_LORA_RANK) {
                failf(error, error_size, "LoRA %s: bad up shape", t->name);
                free(seen);
                return 0;
            }
            m->rank = (int)t->shape[1];
            m->out_dim = t->shape[0];
        }
    }

    int present = 0;
    for (size_t i = 0; i < total; ++i) {
        if (seen[i] != 7) {
            failf(error, error_size, "LoRA %s: incomplete module at index %zu",
                  path, i);
            free(seen);
            return 0;
        }
        a->modules[i].rank = LCAT_LORA_RANK;
        a->modules[i].present = 1;
        ++present;
    }
    free(seen);
    if (present != (int)total) {
        failf(error, error_size, "LoRA %s: %d modules, expected %zu",
              path, present, total);
        return 0;
    }
    return 1;
}

int lcat_lora_init(lcat_lora_ctx *ctx, const char *dmd_path,
                   const char *opsd_path, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!ctx || !dmd_path || !opsd_path) {
        failf(error, error_size, "lora_init: bad arguments");
        return 0;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->active = -1;
    if (!load_adapter(&ctx->adapters[LCAT_LORA_DMD], dmd_path,
                      error, error_size) ||
        !load_adapter(&ctx->adapters[LCAT_LORA_OPSD], opsd_path,
                      error, error_size)) {
        lcat_lora_free(ctx);
        return 0;
    }
    return 1;
}

/* P0-3: whole-adapter GPU cache of raw BF16 LoRA weights (~1.1 GB for all 48
 * layers).  It used to hold a single layer, so every layer change freed and
 * re-uploaded ~25 MB synchronously: 1.2 GB of pageable PCIe traffic per
 * forward, which made the lossless bypass delta 14x more expensive than the
 * arithmetic it performs.  Uploading once per (ctx, adapter) removes that
 * entirely and lets the int8 path drop its lossy in-place fold.
 *
 * f32 widened copies back the int8 fold, which works in the [n,k] orientation
 * the ConvRot payload uses and so cannot reuse the bf16 [in,out] fold GEMM.
 * They are filled only when something actually folds into an int8 weight. */
typedef struct {
    const lcat_lora_ctx *ctx;
    int active;
    void *down_dev[LCAT_LORA_LAYERS][LCAT_LORA_MODULE_COUNT];
    void *up_dev[LCAT_LORA_LAYERS][LCAT_LORA_MODULE_COUNT];
    float *down_f32[LCAT_LORA_LAYERS][LCAT_LORA_MODULE_COUNT];
    float *up_f32[LCAT_LORA_LAYERS][LCAT_LORA_MODULE_COUNT];
} lora_all_gpu_cache;
static lora_all_gpu_cache g_lora_gpu_cache;

/* M11j: one bf16 copy of the activation, shared by the deltas of every module
 * that reads it (q/k/v, ffn w1/w3).  The DiT used to cast the same [rows,4096]
 * activation three times per block, which cost more than the two GEMMs it fed. */
typedef struct {
    void   *buf;
    int64_t rows, in_dim;
    int     valid;
} lora_cast;
static void  *g_lora_x_bf16 = NULL;
static size_t g_lora_x_cap = 0;

static void lora_gpu_cache_clear(void) {
    for (int l = 0; l < LCAT_LORA_LAYERS; ++l) {
        for (int i = 0; i < LCAT_LORA_MODULE_COUNT; ++i) {
            if (g_lora_gpu_cache.down_dev[l][i]) {
                lcat_cuda_dev_free((float *)g_lora_gpu_cache.down_dev[l][i]);
                g_lora_gpu_cache.down_dev[l][i] = NULL;
            }
            if (g_lora_gpu_cache.up_dev[l][i]) {
                lcat_cuda_dev_free((float *)g_lora_gpu_cache.up_dev[l][i]);
                g_lora_gpu_cache.up_dev[l][i] = NULL;
            }
            if (g_lora_gpu_cache.down_f32[l][i]) {
                lcat_cuda_dev_free(g_lora_gpu_cache.down_f32[l][i]);
                g_lora_gpu_cache.down_f32[l][i] = NULL;
            }
            if (g_lora_gpu_cache.up_f32[l][i]) {
                lcat_cuda_dev_free(g_lora_gpu_cache.up_f32[l][i]);
                g_lora_gpu_cache.up_f32[l][i] = NULL;
            }
        }
    }
    g_lora_gpu_cache.ctx = NULL;
    g_lora_gpu_cache.active = -1;
    if (g_lora_x_bf16) {
        lcat_cuda_dev_free((float *)g_lora_x_bf16);
        g_lora_x_bf16 = NULL;
        g_lora_x_cap = 0;
    }
}

void lcat_lora_release_gpu_cache(void) {
    lora_gpu_cache_clear();
}

/* Bind the cache to the current (ctx, adapter).  Switching adapters drops the
 * whole set; within one adapter every layer stays resident. */
static void lora_cache_use(const lcat_lora_ctx *ctx) {
    if (g_lora_gpu_cache.ctx != ctx ||
        g_lora_gpu_cache.active != ctx->active) {
        lora_gpu_cache_clear();
        g_lora_gpu_cache.ctx = ctx;
        g_lora_gpu_cache.active = ctx->active;
    }
}

/* M9e: direct accounting of the bypass deltas, so "how much does the LoRA
 * cost" is one number out of one run instead of a cross-run A/B on a box that
 * drifts by 25%.  Printed at teardown under LCAT_DIT_PROF. */
static long g_lora_delta_calls = 0;
static long g_lora_fold_calls = 0;

void lcat_lora_free(lcat_lora_ctx *ctx) {
    if (!ctx) return;
    if (getenv("LCAT_DIT_PROF") &&
        (g_lora_delta_calls || g_lora_fold_calls)) {
        fprintf(stderr, "lora-stat delta calls %ld  fold calls %ld\n",
                g_lora_delta_calls, g_lora_fold_calls);
        fflush(stderr);
    }
    if (g_lora_gpu_cache.ctx == ctx) lora_gpu_cache_clear();
    for (int i = 0; i < LCAT_LORA_ADAPTER_COUNT; ++i)
        if (ctx->adapters[i].loaded) lcat_st_close(&ctx->adapters[i].header);
    memset(ctx, 0, sizeof(*ctx));
    ctx->active = -1;
}

int lcat_lora_set_active(lcat_lora_ctx *ctx, lcat_lora_adapter_id adapter,
                         float strength, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!ctx || adapter < 0 || adapter >= LCAT_LORA_ADAPTER_COUNT ||
        !ctx->adapters[adapter].loaded) {
        failf(error, error_size, "lora_set_active: bad arguments");
        return 0;
    }
    if (g_lora_gpu_cache.ctx == ctx && g_lora_gpu_cache.active != (int)adapter)
        lora_gpu_cache_clear();
    ctx->active = (int)adapter;
    ctx->strength = strength;
    return 1;
}

const lcat_lora_module *lcat_lora_find_module(const lcat_lora_ctx *ctx,
                                              int layer,
                                              lcat_lora_module_id module) {
    if (!ctx || ctx->active < 0 || ctx->active >= LCAT_LORA_ADAPTER_COUNT ||
        layer < 0 || layer >= LCAT_LORA_LAYERS ||
        module < 0 || module >= LCAT_LORA_MODULE_COUNT)
        return NULL;
    const lcat_lora_module *m =
        &ctx->adapters[ctx->active].modules[layer * LCAT_LORA_MODULE_COUNT + module];
    return m->present ? m : NULL;
}

int lcat_lora_delta(const lcat_lora_ctx *ctx, int layer,
                    lcat_lora_module_id module,
                    const lcat_f32_tensor *x, lcat_f32_tensor *delta,
                    char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    const lcat_lora_module *m = lcat_lora_find_module(ctx, layer, module);
    if (!m || !x || !x->data || !delta || x->ndim != 2 ||
        x->shape[1] != (int64_t)m->in_dim) {
        failf(error, error_size, "lora_delta: bad arguments");
        return 0;
    }

    char dn[256], un[256];
    snprintf(dn, sizeof(dn), "%s.lora_down.weight", m->name);
    snprintf(un, sizeof(un), "%s.lora_up.weight", m->name);
    const lcat_lora_adapter *a = &ctx->adapters[ctx->active];
    lcat_f32_tensor down = {0}, up = {0};
    if (!lcat_st_read_f32(&a->header, dn, &down, error, error_size) ||
        !lcat_st_read_f32(&a->header, un, &up, error, error_size)) {
        lcat_f32_free(&down);
        lcat_f32_free(&up);
        return 0;
    }

    size_t n = (size_t)x->shape[0];
    size_t rank = (size_t)m->rank;
    size_t in_dim = (size_t)m->in_dim;
    size_t out_dim = (size_t)m->out_dim;
    float *hidden = (float *)malloc(n * rank * sizeof(float));
    float *out = (float *)malloc(n * out_dim * sizeof(float));
    if (!hidden || !out) {
        free(hidden); free(out);
        lcat_f32_free(&down); lcat_f32_free(&up);
        failf(error, error_size, "lora_delta: OOM");
        return 0;
    }

    /* down: [rank, in], up: [out, rank]; F32 accumulation mirrors ComfyUI's
     * bypass h(x) = up(down(x)) with intermediate_dtype=F32. */
    for (size_t r = 0; r < n; ++r) {
        const float *xr = x->data + r * in_dim;
        float *hr = hidden + r * rank;
        for (size_t k = 0; k < rank; ++k) {
            double sum = 0.0;
            const float *dk = down.data + k * in_dim;
            for (size_t j = 0; j < in_dim; ++j) sum += (double)xr[j] * dk[j];
            hr[k] = (float)sum;
        }
        float *orr = out + r * out_dim;
        for (size_t o = 0; o < out_dim; ++o) {
            double sum = 0.0;
            const float *uo = up.data + o * rank;
            for (size_t k = 0; k < rank; ++k) sum += (double)hr[k] * uo[k];
            orr[o] = (float)sum;
        }
    }

    float scale = ctx->strength * (m->alpha / (float)m->rank);
    for (size_t i = 0; i < n * out_dim; ++i) out[i] *= scale;

    free(hidden);
    lcat_f32_free(&down);
    lcat_f32_free(&up);
    memset(delta, 0, sizeof(*delta));
    delta->ndim = 2;
    delta->shape[0] = (int64_t)n;
    delta->shape[1] = (int64_t)out_dim;
    delta->data = out;
    return 1;
}

int lcat_lora_delta_cuda(const lcat_lora_ctx *ctx, int layer,
                         lcat_lora_module_id module,
                         const lcat_f32_tensor *x, lcat_f32_tensor *delta,
                         char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    const lcat_lora_module *m = lcat_lora_find_module(ctx, layer, module);
    if (!m || !x || !x->data || !delta || x->ndim != 2 ||
        x->shape[1] != (int64_t)m->in_dim) {
        failf(error, error_size, "lora_delta_cuda: bad arguments");
        return 0;
    }

    char dn[256], un[256];
    snprintf(dn, sizeof(dn), "%s.lora_down.weight", m->name);
    snprintf(un, sizeof(un), "%s.lora_up.weight", m->name);
    const lcat_lora_adapter *a = &ctx->adapters[ctx->active];
    lcat_f32_tensor down = {0}, up = {0}, down_t = {0}, up_t = {0};
    lcat_f32_tensor hidden = {0}, prod = {0};
    int ok = 0;
    if (!lcat_st_read_f32(&a->header, dn, &down, error, error_size) ||
        !lcat_st_read_f32(&a->header, un, &up, error, error_size))
        goto cleanup;
    /* PyTorch keeps lora_down as [rank,in] and lora_up as [out,rank]; the
     * GEMM wants [in,rank] and [rank,out]. */
    if (!lcat_f32_transpose(&down, &down_t) ||
        !lcat_f32_transpose(&up, &up_t)) {
        failf(error, error_size, "lora_delta_cuda: transpose failed");
        goto cleanup;
    }
    if (!lcat_cuda_matmul_f32(x, &down_t, &hidden) ||
        !lcat_cuda_matmul_f32(&hidden, &up_t, &prod)) {
        failf(error, error_size, "lora_delta_cuda: %s", lcat_cuda_last_error());
        goto cleanup;
    }
    {
        float scale = ctx->strength * (m->alpha / (float)m->rank);
        size_t n = (size_t)prod.shape[0] * (size_t)prod.shape[1];
        for (size_t i = 0; i < n; ++i) prod.data[i] *= scale;
    }
    *delta = prod;
    memset(&prod, 0, sizeof(prod));
    ok = 1;
cleanup:
    lcat_f32_free(&down); lcat_f32_free(&up);
    lcat_f32_free(&down_t); lcat_f32_free(&up_t);
    lcat_f32_free(&hidden); lcat_f32_free(&prod);
    return ok;
}

/* M8f: device-resident bypass delta.  See lcat_lora.h.  A DiT block running
 * its base linears on the device can add the LoRA contribution without ever
 * bringing the 613 MB activation back to the host: down/up weights are small
 * ([in,rank] / [rank,out], rank=128) so their one-off H2D upload is cheap, and
 * both GEMMs plus the scale-add stay on the device.
 *
 * The two GEMMs use lcat_cuda_dev_linear (F32 SGEMM) to match the accumulation
 * of the host lcat_lora_delta_cuda path -- the DiT alignment test pins cosine
 * at 0.9999 with LoRA on, so the adapter must not introduce bf16 noise. */
static int lora_use_f32_env(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_LORA_F32");
        v = (e && (!strcmp(e, "1") || !strcmp(e, "true"))) ? 1 : 0;
    }
    return v;
}

/* M9c diagnostic: LCAT_DIT_NOLORA=1 removes every delta at once so the
 * caller-side buckets show what the bypass LoRA really costs. */
static int lora_nolora_env(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_DIT_NOLORA");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v;
}

/* Fill the shared bf16 copy of x, or reuse it when the same (rows, in_dim)
 * activation is already there.  Callers hand in a stack-scoped lora_cast, so
 * validity never outlives the group of deltas it was made for. */
static int lora_cast_fill(lora_cast *xc, const float *x_dev, int64_t rows,
                          int64_t in_dim, char *error, size_t error_size) {
    if (xc->valid && xc->rows == rows && xc->in_dim == in_dim) return 1;
    size_t need = (size_t)rows * (size_t)in_dim * sizeof(uint16_t);
    if (need > g_lora_x_cap) {
        if (g_lora_x_bf16) lcat_cuda_dev_free((float *)g_lora_x_bf16);
        g_lora_x_bf16 = lcat_cuda_dev_alloc_bytes(need);
        g_lora_x_cap = g_lora_x_bf16 ? need : 0;
        if (!g_lora_x_bf16) {
            failf(error, error_size, "lora_delta_dev: bf16 scratch OOM");
            return 0;
        }
    }
    if (!lcat_cuda_dev_cast_bf16(g_lora_x_bf16, x_dev, (size_t)rows * (size_t)in_dim)) {
        failf(error, error_size, "lora_delta_dev: bf16 cast: %s",
              lcat_cuda_last_error());
        return 0;
    }
    xc->buf = g_lora_x_bf16;
    xc->rows = rows;
    xc->in_dim = in_dim;
    xc->valid = 1;
    return 1;
}

static int lora_delta_dev_impl(const lcat_lora_ctx *ctx, int layer,
                               lcat_lora_module_id module,
                               const float *x_dev, int64_t rows,
                               float *out_dev, lora_cast *xc,
                               char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    const lcat_lora_module *m = lcat_lora_find_module(ctx, layer, module);
    /* An absent module is not an error: cross_attn.o and some ffn slots have
     * no LoRA entry, and the caller adds deltas for every projection. */
    if (!m) return 1;
    if (!x_dev || !out_dev || rows <= 0 ||
        ((size_t)m->in_dim != 0 && rows > INT64_MAX / (int64_t)m->in_dim)) {
        failf(error, error_size, "lora_delta_dev: bad arguments");
        return 0;
    }
    if (ctx->strength == 0.0f) return 1;
    if (lora_nolora_env()) return 1;

    char dn[256], un[256];
    snprintf(dn, sizeof(dn), "%s.lora_down.weight", m->name);
    snprintf(un, sizeof(un), "%s.lora_up.weight", m->name);
    const lcat_lora_adapter *a = &ctx->adapters[ctx->active];
    const float scale = ctx->strength * (m->alpha / (float)m->rank);

    /* Fast path: raw BF16 Tensor-Core GEMM with 1-layer GPU weight cache and
     * zero-copy mmap upload (no CPU BF16->F32, no CPU transpose, no d_delta). */
    if (!lora_use_f32_env()) {
        const lcat_st_tensor *td = lcat_st_find(&a->header, dn);
        const lcat_st_tensor *tu = lcat_st_find(&a->header, un);
        if (td && tu && td->dtype == LCAT_T_DTYPE_BF16 && tu->dtype == LCAT_T_DTYPE_BF16) {
            lora_cache_use(ctx);
            if (!g_lora_gpu_cache.down_dev[layer][module] || !g_lora_gpu_cache.up_dev[layer][module]) {
                const void *dp = NULL, *up_p = NULL;
                size_t dbytes = 0, ubytes = 0;
                uint8_t *d_alloc = NULL, *u_alloc = NULL;
                int ok_ptr = lcat_st_tensor_ptr(&a->header, dn, &dp, &dbytes) &&
                             lcat_st_tensor_ptr(&a->header, un, &up_p, &ubytes);
                if (!ok_ptr) {
                    if (!lcat_st_read_bytes(&a->header, dn, &d_alloc, &dbytes, error, error_size) ||
                        !lcat_st_read_bytes(&a->header, un, &u_alloc, &ubytes, error, error_size)) {
                        free(d_alloc); free(u_alloc);
                        return 0;
                    }
                    dp = d_alloc; up_p = u_alloc;
                }
                void *d_dn = lcat_cuda_dev_alloc_bytes(dbytes);
                void *d_up = lcat_cuda_dev_alloc_bytes(ubytes);
                int up_ok = d_dn && d_up &&
                            lcat_cuda_dev_upload_bytes(d_dn, dp, dbytes) &&
                            lcat_cuda_dev_upload_bytes(d_up, up_p, ubytes);
                free(d_alloc); free(u_alloc);
                if (!up_ok) {
                    lcat_cuda_dev_free((float *)d_dn);
                    lcat_cuda_dev_free((float *)d_up);
                    failf(error, error_size, "lora_delta_dev: bf16 upload: %s",
                          lcat_cuda_last_error());
                    return 0;
                }
                g_lora_gpu_cache.down_dev[layer][module] = d_dn;
                g_lora_gpu_cache.up_dev[layer][module] = d_up;
            }
            if (!lora_cast_fill(xc, x_dev, rows, (int64_t)m->in_dim,
                                error, error_size)) return 0;
            if (!lcat_cuda_dev_lora_bf16_add_pre(
                    xc->buf, rows, (int64_t)m->in_dim,
                    g_lora_gpu_cache.down_dev[layer][module],
                    (int64_t)m->rank,
                    g_lora_gpu_cache.up_dev[layer][module],
                    (int64_t)m->out_dim, scale, out_dev)) {
                failf(error, error_size, "lora_delta_dev: bf16 GEMM: %s",
                      lcat_cuda_last_error());
                return 0;
            }
            return 1;
        }
    }

    lcat_f32_tensor down = {0}, up = {0}, down_t = {0}, up_t = {0};
    float *d_down = NULL, *d_up = NULL, *d_hidden = NULL, *d_delta = NULL;
    int ok = 0;
    if (!lcat_st_read_f32(&a->header, dn, &down, error, error_size) ||
        !lcat_st_read_f32(&a->header, un, &up, error, error_size))
        goto cleanup;
    /* PyTorch down is [rank,in], up is [out,rank]; the GEMM wants [in,rank]
     * and [rank,out]. */
    if (!lcat_f32_transpose(&down, &down_t) ||
        !lcat_f32_transpose(&up, &up_t)) {
        failf(error, error_size, "lora_delta_dev: transpose failed");
        goto cleanup;
    }
    d_down = lcat_cuda_dev_alloc((size_t)m->in_dim * (size_t)m->rank);
    d_up   = lcat_cuda_dev_alloc((size_t)m->rank * (size_t)m->out_dim);
    d_hidden = lcat_cuda_dev_alloc((size_t)rows * (size_t)m->rank);
    d_delta  = lcat_cuda_dev_alloc((size_t)rows * (size_t)m->out_dim);
    if (!d_down || !d_up || !d_hidden || !d_delta) {
        failf(error, error_size, "lora_delta_dev: device OOM: %s",
              lcat_cuda_last_error());
        goto cleanup;
    }
    if (!lcat_cuda_dev_upload(d_down, down_t.data,
                              (size_t)m->in_dim * (size_t)m->rank) ||
        !lcat_cuda_dev_upload(d_up, up_t.data,
                              (size_t)m->rank * (size_t)m->out_dim)) {
        failf(error, error_size, "lora_delta_dev: weight upload: %s",
              lcat_cuda_last_error());
        goto cleanup;
    }
    /* hidden = x [rows,in] @ down_t [in,rank] -> [rows,rank] */
    if (!lcat_cuda_dev_linear(x_dev, rows, (int64_t)m->in_dim,
                              d_down, (int64_t)m->rank, NULL, d_hidden) ||
        /* delta = hidden [rows,rank] @ up_t [rank,out] -> [rows,out] */
        !lcat_cuda_dev_linear(d_hidden, rows, (int64_t)m->rank,
                              d_up, (int64_t)m->out_dim, NULL, d_delta)) {
        failf(error, error_size, "lora_delta_dev: GEMM: %s",
              lcat_cuda_last_error());
        goto cleanup;
    }
    if (!lcat_cuda_dev_scale_add(out_dev, d_delta, scale,
                                 (size_t)rows * (size_t)m->out_dim)) {
        failf(error, error_size, "lora_delta_dev: scale-add: %s",
              lcat_cuda_last_error());
        goto cleanup;
    }
    ok = 1;
cleanup:
    lcat_cuda_dev_free(d_down); lcat_cuda_dev_free(d_up);
    lcat_cuda_dev_free(d_hidden); lcat_cuda_dev_free(d_delta);
    lcat_f32_free(&down); lcat_f32_free(&up);
    lcat_f32_free(&down_t); lcat_f32_free(&up_t);
    return ok;
}

/* M9e: fold the bypass delta into the bf16 weight instead of adding it to
 * every activation.  The per-chunk deltas cost 23 s per run (measured with
 * LCAT_DIT_NOLORA=1: sampling 361 -> 338 s); the fold is one beta=1 GEMM per
 * module per layer, ~0.4 ms for a whole block.
 *
 * Deliberately self-contained: it repeats the bf16 cache fill from
 * lcat_lora_delta_dev rather than sharing it, so the hot delta path stays
 * byte-for-byte as it was and LCAT_DIT_LORAFOLD=0 restores it exactly. */
static int lora_fold_off_env(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_DIT_LORAFOLD");
        v = (e && (!strcmp(e, "0") || !strcmp(e, "off"))) ? 1 : 0;
    }
    return v;
}

int lcat_lora_fold_ready(const lcat_lora_ctx *ctx, int layer) {
    if (!ctx || ctx->active < 0 || ctx->strength == 0.0f) return 0;
    if (lora_fold_off_env() || lora_nolora_env()) return 0;
    const lcat_lora_adapter *a = &ctx->adapters[ctx->active];
    for (int i = 0; i < LCAT_LORA_MODULE_COUNT; ++i) {
        const lcat_lora_module *m = lcat_lora_find_module(ctx, layer, (lcat_lora_module_id)i);
        if (!m) continue;
        char dn[256], un[256];
        snprintf(dn, sizeof(dn), "%s.lora_down.weight", m->name);
        snprintf(un, sizeof(un), "%s.lora_up.weight", m->name);
        const lcat_st_tensor *td = lcat_st_find(&a->header, dn);
        const lcat_st_tensor *tu = lcat_st_find(&a->header, un);
        if (!td || !tu || td->dtype != LCAT_T_DTYPE_BF16 ||
            tu->dtype != LCAT_T_DTYPE_BF16)
            return 0;   /* leave this layer on the delta path */
    }
    return 1;
}

/* 1 when the weight buffer really has room for the folded delta.  A model
 * whose block dims differ from the adapter's (the reduced-dim unit test is
 * one) must not be folded: the GEMM would write past the buffer. */
int lcat_lora_fold_fits(const lcat_lora_ctx *ctx, int layer,
                        lcat_lora_module_id module, const void *w_bf16) {
    if (!ctx || ctx->active < 0 || !w_bf16) return 0;
    const lcat_lora_module *m = lcat_lora_find_module(ctx, layer, module);
    if (!m) return 1;   /* nothing to fold for this projection */
    const size_t need = (size_t)m->in_dim * (size_t)m->out_dim *
                        sizeof(uint16_t);
    const size_t have = lcat_cuda_dev_block_bytes(w_bf16);
    return have >= need;
}

static int lora_fold_impl(const lcat_lora_ctx *ctx, int layer,
                          lcat_lora_module_id module, void *w_bf16,
                          char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!ctx || ctx->active < 0 || !w_bf16) return 1;
    const lcat_lora_module *m = lcat_lora_find_module(ctx, layer, module);
    if (!m) return 1;   /* no delta for this projection: nothing to fold */
    if (ctx->strength == 0.0f) return 1;

    char dn[256], un[256];
    snprintf(dn, sizeof(dn), "%s.lora_down.weight", m->name);
    snprintf(un, sizeof(un), "%s.lora_up.weight", m->name);
    const lcat_lora_adapter *a = &ctx->adapters[ctx->active];
    const float scale = ctx->strength * (m->alpha / (float)m->rank);

    const lcat_st_tensor *td = lcat_st_find(&a->header, dn);
    const lcat_st_tensor *tu = lcat_st_find(&a->header, un);
    if (!td || !tu || td->dtype != LCAT_T_DTYPE_BF16 ||
        tu->dtype != LCAT_T_DTYPE_BF16) {
        failf(error, error_size, "lora_fold: %s is not bf16", m->name);
        return 0;
    }
    lora_cache_use(ctx);
    if (!g_lora_gpu_cache.down_dev[layer][module] || !g_lora_gpu_cache.up_dev[layer][module]) {
        const void *dp = NULL, *up_p = NULL;
        size_t dbytes = 0, ubytes = 0;
        uint8_t *d_alloc = NULL, *u_alloc = NULL;
        int ok_ptr = lcat_st_tensor_ptr(&a->header, dn, &dp, &dbytes) &&
                     lcat_st_tensor_ptr(&a->header, un, &up_p, &ubytes);
        if (!ok_ptr) {
            if (!lcat_st_read_bytes(&a->header, dn, &d_alloc, &dbytes, error, error_size) ||
                !lcat_st_read_bytes(&a->header, un, &u_alloc, &ubytes, error, error_size)) {
                free(d_alloc); free(u_alloc);
                return 0;
            }
            dp = d_alloc; up_p = u_alloc;
        }
        void *d_dn = lcat_cuda_dev_alloc_bytes(dbytes);
        void *d_up = lcat_cuda_dev_alloc_bytes(ubytes);
        int up_ok = d_dn && d_up &&
                    lcat_cuda_dev_upload_bytes(d_dn, dp, dbytes) &&
                    lcat_cuda_dev_upload_bytes(d_up, up_p, ubytes);
        free(d_alloc); free(u_alloc);
        if (!up_ok) {
            lcat_cuda_dev_free((float *)d_dn);
            lcat_cuda_dev_free((float *)d_up);
            failf(error, error_size, "lora_fold: bf16 upload: %s",
                  lcat_cuda_last_error());
            return 0;
        }
        g_lora_gpu_cache.down_dev[layer][module] = d_dn;
        g_lora_gpu_cache.up_dev[layer][module] = d_up;
    }
    if (!lcat_cuda_dev_lora_fold_bf16(w_bf16, (int64_t)m->in_dim,
                                      (int64_t)m->out_dim,
                                      g_lora_gpu_cache.down_dev[layer][module],
                                      (int64_t)m->rank,
                                      g_lora_gpu_cache.up_dev[layer][module], scale)) {
        failf(error, error_size, "lora_fold: GEMM: %s", lcat_cuda_last_error());
        return 0;
    }
    return 1;
}

int lcat_lora_delta_dev(const lcat_lora_ctx *ctx, int layer,
                        lcat_lora_module_id module, const float *x_dev,
                        int64_t rows, float *out_dev, char *error,
                        size_t error_size) {
    g_lora_delta_calls++;
    lora_cast xc = {0};
    return lora_delta_dev_impl(ctx, layer, module, x_dev, rows, out_dev, &xc,
                               error, error_size);
}

int lcat_lora_delta_dev_bf16(const lcat_lora_ctx *ctx, int layer,
                             lcat_lora_module_id module, const void *x_bf16,
                             int64_t rows, float *out_dev, char *error,
                             size_t error_size) {
    g_lora_delta_calls++;
    if (error && error_size) error[0] = 0;
    const lcat_lora_module *m = lcat_lora_find_module(ctx, layer, module);
    if (!m) return 1;
    lora_cast xc = { (void *)x_bf16, rows, (int64_t)m->in_dim, 1 };
    return lora_delta_dev_impl(ctx, layer, module, (const float *)x_bf16, rows,
                               out_dev, &xc, error, error_size);
}

int lcat_lora_delta_dev_bf16_io(const lcat_lora_ctx *ctx, int layer,
                                lcat_lora_module_id module, const void *x_bf16,
                                int64_t rows, void *out_bf16, char *error,
                                size_t error_size) {
    g_lora_delta_calls++;
    if (error && error_size) error[0] = 0;
    if (!ctx || ctx->active < 0 || !x_bf16 || !out_bf16 || rows <= 0) return 1;
    const lcat_lora_module *m = lcat_lora_find_module(ctx, layer, module);
    if (!m) return 1;
    if (ctx->strength == 0.0f || lora_nolora_env()) return 1;

    const float scale = ctx->strength * (m->alpha / (float)m->rank);
    if (!lora_use_f32_env()) {
        lora_cache_use(ctx);
        if (g_lora_gpu_cache.down_dev[layer][module] &&
            g_lora_gpu_cache.up_dev[layer][module]) {
            if (!lcat_cuda_dev_lora_bf16_add_bf16_out(
                    x_bf16, rows, (int64_t)m->in_dim,
                    g_lora_gpu_cache.down_dev[layer][module], (int64_t)m->rank,
                    g_lora_gpu_cache.up_dev[layer][module], (int64_t)m->out_dim,
                    scale, out_bf16)) {
                failf(error, error_size, "lora_delta_dev_bf16_io: GEMM: %s",
                      lcat_cuda_last_error());
                return 0;
            }
            return 1;
        }
    }
    char dn[256], un[256];
    snprintf(dn, sizeof(dn), "%s.lora_down.weight", m->name);
    snprintf(un, sizeof(un), "%s.lora_up.weight", m->name);
    const lcat_lora_adapter *a = &ctx->adapters[ctx->active];
    const lcat_st_tensor *td = lcat_st_find(&a->header, dn);
    const lcat_st_tensor *tu = lcat_st_find(&a->header, un);
    if (td && tu && td->dtype == LCAT_T_DTYPE_BF16 &&
        tu->dtype == LCAT_T_DTYPE_BF16 && !lora_use_f32_env()) {
        lora_cache_use(ctx);
        if (!g_lora_gpu_cache.down_dev[layer][module] ||
            !g_lora_gpu_cache.up_dev[layer][module]) {
            const void *dp = NULL, *up_p = NULL;
            size_t dbytes = 0, ubytes = 0;
            uint8_t *d_alloc = NULL, *u_alloc = NULL;
            int ok_ptr = lcat_st_tensor_ptr(&a->header, dn, &dp, &dbytes) &&
                         lcat_st_tensor_ptr(&a->header, un, &up_p, &ubytes);
            if (!ok_ptr) {
                if (!lcat_st_read_bytes(&a->header, dn, &d_alloc, &dbytes, error, error_size) ||
                    !lcat_st_read_bytes(&a->header, un, &u_alloc, &ubytes, error, error_size)) {
                    free(d_alloc); free(u_alloc);
                    return 0;
                }
                dp = d_alloc; up_p = u_alloc;
            }
            void *d_dn = lcat_cuda_dev_alloc_bytes(dbytes);
            void *d_up = lcat_cuda_dev_alloc_bytes(ubytes);
            int up_ok = d_dn && d_up &&
                        lcat_cuda_dev_upload_bytes(d_dn, dp, dbytes) &&
                        lcat_cuda_dev_upload_bytes(d_up, up_p, ubytes);
            free(d_alloc); free(u_alloc);
            if (!up_ok) {
                lcat_cuda_dev_free((float *)d_dn);
                lcat_cuda_dev_free((float *)d_up);
                failf(error, error_size, "lora_delta_dev_bf16_io: upload: %s",
                      lcat_cuda_last_error());
                return 0;
            }
            g_lora_gpu_cache.down_dev[layer][module] = d_dn;
            g_lora_gpu_cache.up_dev[layer][module] = d_up;
        }
        if (!lcat_cuda_dev_lora_bf16_add_bf16_out(
                x_bf16, rows, (int64_t)m->in_dim,
                g_lora_gpu_cache.down_dev[layer][module], (int64_t)m->rank,
                g_lora_gpu_cache.up_dev[layer][module], (int64_t)m->out_dim,
                scale, out_bf16)) {
            failf(error, error_size, "lora_delta_dev_bf16_io: GEMM: %s",
                  lcat_cuda_last_error());
            return 0;
        }
        return 1;
    }
    /* Fallback for F32 LoRA adapters: widen out_bf16 -> f32, accumulate, cast back. */
    size_t x_n = (size_t)rows * (size_t)m->in_dim;
    size_t o_n = (size_t)rows * (size_t)m->out_dim;
    float *xf = lcat_cuda_dev_alloc(x_n);
    float *of = lcat_cuda_dev_alloc(o_n);
    int ok = xf && of &&
             lcat_cuda_bf16_to_f32_dev((const uint16_t *)x_bf16, xf, x_n) &&
             lcat_cuda_bf16_to_f32_dev((const uint16_t *)out_bf16, of, o_n);
    if (ok) {
        lora_cast xc = {0};
        ok = lora_delta_dev_impl(ctx, layer, module, xf, rows, of, &xc,
                                 error, error_size);
    }
    if (ok) ok = lcat_cuda_dev_cast_bf16(out_bf16, of, o_n);
    lcat_cuda_dev_free(xf);
    lcat_cuda_dev_free(of);
    return ok;
}

/* M11j: several modules reading one activation (q/k/v, ffn w1/w3).  The cast
 * to bf16 happens once instead of once per module. */
int lcat_lora_delta_dev_shared(const lcat_lora_ctx *ctx, int layer,
                               const lcat_lora_module_id *mods, int nmods,
                               const float *x_dev, int64_t rows,
                               float *const *outs, char *error,
                               size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!mods || !outs || nmods <= 0) {
        failf(error, error_size, "lora_delta_dev_shared: bad arguments");
        return 0;
    }
    g_lora_delta_calls += nmods;
    lora_cast xc = {0};
    for (int i = 0; i < nmods; ++i)
        if (!lora_delta_dev_impl(ctx, layer, mods[i], x_dev, rows, outs[i], &xc,
                                 error, error_size))
            return 0;
    return 1;
}

int lcat_lora_fold_into_dev(const lcat_lora_ctx *ctx, int layer,
                            lcat_lora_module_id module, void *w_bf16,
                            char *error, size_t error_size) {
    g_lora_fold_calls++;
    return lora_fold_impl(ctx, layer, module, w_bf16, error, error_size);
}

/* M11i: the int8 counterpart of lcat_lora_fold_into_dev.
 *
 * The W8A8 path keeps its weights as raw ConvRot int8, so there is no bf16
 * slot to fold into and the bypass adapter used to fall back to per-chunk
 * activation deltas -- 3.69 s per forward, which cancelled the whole int8 win
 * (docs §48).  This folds straight into the quantised payload instead.
 *
 * The adapter is constant for an entire job, so a caller that owns a
 * long-lived weight copy only has to call this once.  Callers that re-upload
 * the payload every layer (the streaming path) call it after each upload;
 * at ~0.15 ms per matrix that is still two orders of magnitude cheaper than
 * the deltas it replaces. */
int lcat_lora_fold_into_i8(const lcat_lora_ctx *ctx, int layer,
                           lcat_lora_module_id module, void *w_i8,
                           float *w_scale, int64_t n, int64_t k,
                           char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!ctx || ctx->active < 0 || !w_i8 || !w_scale) return 1;
    const lcat_lora_module *m = lcat_lora_find_module(ctx, layer, module);
    if (!m) return 1;   /* no delta for this projection: nothing to fold */
    if (ctx->strength == 0.0f) return 1;
    if (lora_nolora_env()) return 1;
    /* n/k <= 0 means "trust the adapter's own dims"; a caller that already
     * knows them passes them and gets the mismatch check. */
    const int64_t want_n = n > 0 ? n : (int64_t)m->out_dim;
    const int64_t want_k = k > 0 ? k : (int64_t)m->in_dim;
    if ((int64_t)m->out_dim != want_n || (int64_t)m->in_dim != want_k) {
        failf(error, error_size, "lora_fold_i8: %s dims %lldx%lld != %lldx%lld",
              m->name, (long long)m->out_dim, (long long)m->in_dim,
              (long long)want_n, (long long)want_k);
        return 0;
    }
    n = want_n; k = want_k;

    char dn[256], un[256];
    snprintf(dn, sizeof(dn), "%s.lora_down.weight", m->name);
    snprintf(un, sizeof(un), "%s.lora_up.weight", m->name);
    const lcat_lora_adapter *a = &ctx->adapters[ctx->active];
    const float alpha = ctx->strength * (m->alpha / (float)m->rank);

    const lcat_st_tensor *td = lcat_st_find(&a->header, dn);
    const lcat_st_tensor *tu = lcat_st_find(&a->header, un);
    if (!td || !tu || td->dtype != LCAT_T_DTYPE_BF16 ||
        tu->dtype != LCAT_T_DTYPE_BF16) {
        failf(error, error_size, "lora_fold_i8: %s is not bf16", m->name);
        return 0;
    }

    lora_cache_use(ctx);
    if (!g_lora_gpu_cache.down_f32[layer][module] || !g_lora_gpu_cache.up_f32[layer][module]) {
        const void *dp = NULL, *up_p = NULL;
        size_t dbytes = 0, ubytes = 0;
        uint8_t *d_alloc = NULL, *u_alloc = NULL;
        int ok_ptr = lcat_st_tensor_ptr(&a->header, dn, &dp, &dbytes) &&
                     lcat_st_tensor_ptr(&a->header, un, &up_p, &ubytes);
        if (!ok_ptr) {
            if (!lcat_st_read_bytes(&a->header, dn, &d_alloc, &dbytes, error,
                                    error_size) ||
                !lcat_st_read_bytes(&a->header, un, &u_alloc, &ubytes, error,
                                    error_size)) {
                free(d_alloc); free(u_alloc);
                return 0;
            }
            dp = d_alloc; up_p = u_alloc;
        }
        const size_t dnum = (size_t)m->rank * (size_t)m->in_dim;
        const size_t unum = (size_t)m->out_dim * (size_t)m->rank;
        void *stage_d = lcat_cuda_dev_alloc_bytes(dbytes);
        void *stage_u = lcat_cuda_dev_alloc_bytes(ubytes);
        float *f_d = lcat_cuda_dev_alloc(dnum);
        float *f_u = lcat_cuda_dev_alloc(unum);
        int up_ok = stage_d && stage_u && f_d && f_u &&
                    lcat_cuda_dev_upload_bytes(stage_d, dp, dbytes) &&
                    lcat_cuda_dev_upload_bytes(stage_u, up_p, ubytes) &&
                    lcat_cuda_bf16_to_f32_dev((const uint16_t *)stage_d, f_d, dnum) &&
                    lcat_cuda_bf16_to_f32_dev((const uint16_t *)stage_u, f_u, unum);
        free(d_alloc); free(u_alloc);
        lcat_cuda_dev_free((float *)stage_d);
        lcat_cuda_dev_free((float *)stage_u);
        if (!up_ok) {
            lcat_cuda_dev_free(f_d);
            lcat_cuda_dev_free(f_u);
            failf(error, error_size, "lora_fold_i8: %s upload: %s", m->name,
                  lcat_cuda_last_error());
            return 0;
        }
        g_lora_gpu_cache.down_f32[layer][module] = f_d;
        g_lora_gpu_cache.up_f32[layer][module] = f_u;
    }

    g_lora_fold_calls++;
    if (!lcat_cuda_convrot_fold_i8(w_i8, w_scale, n, k,
                                   g_lora_gpu_cache.up_f32[layer][module],
                                   g_lora_gpu_cache.down_f32[layer][module],
                                   (int64_t)m->rank, alpha)) {
        failf(error, error_size, "lora_fold_i8: %s: %s", m->name,
              lcat_cuda_last_error());
        return 0;
    }
    return 1;
}
