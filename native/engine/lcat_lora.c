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

void lcat_lora_free(lcat_lora_ctx *ctx) {
    if (!ctx) return;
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
int lcat_lora_delta_dev(const lcat_lora_ctx *ctx, int layer,
                        lcat_lora_module_id module,
                        const float *x_dev, int64_t rows,
                        float *out_dev, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    const lcat_lora_module *m = lcat_lora_find_module(ctx, layer, module);
    /* An absent module is not an error: cross_attn.o and some ffn slots have
     * no LoRA entry, and the caller adds deltas for every projection. */
    if (!m) return 1;
    if (!x_dev || !out_dev || rows <= 0 ||
        (size_t)m->in_dim != 0 && rows > INT64_MAX / (int64_t)m->in_dim) {
        failf(error, error_size, "lora_delta_dev: bad arguments");
        return 0;
    }

    char dn[256], un[256];
    snprintf(dn, sizeof(dn), "%s.lora_down.weight", m->name);
    snprintf(un, sizeof(un), "%s.lora_up.weight", m->name);
    const lcat_lora_adapter *a = &ctx->adapters[ctx->active];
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
    {
        float scale = ctx->strength * (m->alpha / (float)m->rank);
        if (!lcat_cuda_dev_scale_add(out_dev, d_delta, scale,
                                     (size_t)rows * (size_t)m->out_dim)) {
            failf(error, error_size, "lora_delta_dev: scale-add: %s",
                  lcat_cuda_last_error());
            goto cleanup;
        }
    }
    ok = 1;
cleanup:
    lcat_cuda_dev_free(d_down); lcat_cuda_dev_free(d_up);
    lcat_cuda_dev_free(d_hidden); lcat_cuda_dev_free(d_delta);
    lcat_f32_free(&down); lcat_f32_free(&up);
    lcat_f32_free(&down_t); lcat_f32_free(&up_t);
    return ok;
}
