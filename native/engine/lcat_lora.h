/* J5: LongCat DMD/OPSD rank-128 LoRA module table and bypass switching. */
#ifndef LCAT_LORA_H
#define LCAT_LORA_H

#include "lcat_tensor.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LCAT_LORA_RANK   128
#define LCAT_LORA_LAYERS 48

typedef enum {
    LCAT_LORA_SELF_ATTN_Q = 0,
    LCAT_LORA_SELF_ATTN_K,
    LCAT_LORA_SELF_ATTN_V,
    LCAT_LORA_SELF_ATTN_O,
    LCAT_LORA_CROSS_ATTN_Q,
    LCAT_LORA_CROSS_ATTN_K,
    LCAT_LORA_CROSS_ATTN_V,
    LCAT_LORA_FFN_W1,
    LCAT_LORA_FFN_W2,
    LCAT_LORA_FFN_W3,
    LCAT_LORA_MODULE_COUNT
} lcat_lora_module_id;

typedef enum {
    LCAT_LORA_DMD = 0,
    LCAT_LORA_OPSD = 1,
    LCAT_LORA_ADAPTER_COUNT = 2
} lcat_lora_adapter_id;

typedef struct {
    int               layer;
    lcat_lora_module_id module;
    char              name[128];
    float             alpha;
    int               rank;
    uint64_t          in_dim;
    uint64_t          out_dim;
    int               present;
} lcat_lora_module;

typedef struct {
    lcat_st_header header;
    lcat_lora_module modules[LCAT_LORA_LAYERS * LCAT_LORA_MODULE_COUNT];
    int loaded;
} lcat_lora_adapter;

/* Holds both adapters at once. Switching the active adapter changes only a
 * small context field: the base DiT weights are never reloaded, matching
 * ComfyUI's LoraLoaderBypassModelOnly workflow optimisation. */
typedef struct {
    lcat_lora_adapter adapters[LCAT_LORA_ADAPTER_COUNT];
    int   active;    /* -1 for none, otherwise lcat_lora_adapter_id */
    float strength;  /* multiplier applied to alpha/rank */
} lcat_lora_ctx;

int  lcat_lora_init(lcat_lora_ctx *ctx, const char *dmd_path,
                    const char *opsd_path, char *error, size_t error_size);
void lcat_lora_free(lcat_lora_ctx *ctx);
/* A-2: drop GPU-cached LoRA weights & bf16 activation scratch between segments
 * (called by lcat_dit_release_cache so 1.5-2.1 GB does not stay pinned in VRAM
 * while Wan VAE Decoder / Encoder run). */
void lcat_lora_release_gpu_cache(void);
int  lcat_lora_set_active(lcat_lora_ctx *ctx, lcat_lora_adapter_id adapter,
                          float strength, char *error, size_t error_size);

const lcat_lora_module *lcat_lora_find_module(const lcat_lora_ctx *ctx,
                                              int layer,
                                              lcat_lora_module_id module);
const char *lcat_lora_module_name(lcat_lora_module_id module);

/* Bypass forward delta: out += up(down(x)) * (strength * alpha / rank).
 * x is [n, in_dim], delta is [n, out_dim]. Only the active adapter is used. */
int  lcat_lora_delta(const lcat_lora_ctx *ctx, int layer,
                     lcat_lora_module_id module,
                     const lcat_f32_tensor *x, lcat_f32_tensor *delta,
                     char *error, size_t error_size);

/* M8a: same delta, evaluated with F32 GEMM on the device.  The host version
 * above accumulates in double so it stays bit-comparable with the J5
 * reference; the DiT forward needs the throughput instead, and its inputs are
 * already F32 activations.  Both apply the identical
 * strength*alpha/rank scaling. */
int  lcat_lora_delta_cuda(const lcat_lora_ctx *ctx, int layer,
                          lcat_lora_module_id module,
                          const lcat_f32_tensor *x, lcat_f32_tensor *delta,
                          char *error, size_t error_size);

/* M8f: device-resident bypass delta.  x_dev is [rows, in_dim] already on the
 * device, out_dev is [rows, out_dim] already on the device.  Computes
 * out_dev += up(down(x_dev)) * (strength*alpha/rank) fully on the device with
 * F32 GEMMs (same accumulation as the host path), so a DiT block whose base
 * linears stay resident no longer has to download x to add the adapter.
 * Returns 1 on success; a missing/absent module is a successful no-op. */
int  lcat_lora_delta_dev(const lcat_lora_ctx *ctx, int layer,
                         lcat_lora_module_id module,
                         const float *x_dev, int64_t rows,
                         float *out_dev, char *error, size_t error_size);
/* C-4: same bypass delta consuming a pre-cast BF16 activation (e.g. emitted
 * by lcat_cuda_dev_swiglu_rotquant), skipping both F32 d_g and BF16 cast. */
int  lcat_lora_delta_dev_bf16(const lcat_lora_ctx *ctx, int layer,
                              lcat_lora_module_id module,
                              const void *x_bf16, int64_t rows,
                              float *out_dev, char *error, size_t error_size);
/* C-1: bypass delta with BOTH BF16 input and BF16 output accumulation. */
int  lcat_lora_delta_dev_bf16_io(const lcat_lora_ctx *ctx, int layer,
                                 lcat_lora_module_id module,
                                 const void *x_bf16, int64_t rows,
                                 void *out_bf16, char *error,
                                 size_t error_size);
/* Fused I8MMA + BF16 LoRA-Up helper:
 * Ensures the layer's contiguous BF16 LoRA slab is on GPU, runs one batched
 * lora_down GEMM H[rows, nmods * rank] = scale * (x_bf16 @ down_group^T), and
 * returns H, ld_h (= nmods * rank), rank, and per-module up_dev pointers.
 * Returns:
 *   1 : fused path ready (*out_h_bf16 != NULL) OR LoRA is a no-op (*out_h_bf16 == NULL)
 *   0 : cannot fuse (fallback to lcat_lora_delta_dev_bf16_io)
 *  -1 : CUDA / allocation error (error populated) */
int  lcat_lora_prep_group_bf16(const lcat_lora_ctx *ctx, int layer,
                               const lcat_lora_module_id *mods, int nmods,
                               const void *x_bf16, int64_t rows,
                               const void **out_h_bf16, int64_t *out_ld_h,
                               int64_t *out_rank, const void **out_ups,
                               char *error, size_t error_size);
/* M11j: the same delta for several modules that read one activation (q/k/v,
 * ffn w1/w3).  The activation is cast to bf16 once for the whole group.
 * outs[i] receives the delta of mods[i]. */
int  lcat_lora_delta_dev_shared(const lcat_lora_ctx *ctx, int layer,
                                const lcat_lora_module_id *mods, int nmods,
                                const float *x_dev, int64_t rows,
                                float *const *outs, char *error,
                                size_t error_size);

/* M9e: bake the delta into the bf16 weight once per layer.  When
 * lcat_lora_fold_ready() returns 1 every module of that layer has bf16
 * payloads, so the caller may fold them all and then pass lora=NULL to the
 * device chains (the host fallback still needs the real ctx, because the host
 * weights are never folded).  Disable with LCAT_DIT_LORAFOLD=0. */
int  lcat_lora_fold_ready(const lcat_lora_ctx *ctx, int layer);
int  lcat_lora_fold_fits(const lcat_lora_ctx *ctx, int layer,
                         lcat_lora_module_id module, const void *w_bf16);
int  lcat_lora_fold_into_dev(const lcat_lora_ctx *ctx, int layer,
                             lcat_lora_module_id module, void *w_bf16,
                             char *error, size_t error_size);
/* M11i: the int8 counterpart -- folds into a raw ConvRot payload and
 * re-derives its per-output-channel scale, so the W8A8 chains can keep the
 * weights quantised and still avoid per-chunk activation deltas. */
int  lcat_lora_fold_into_i8(const lcat_lora_ctx *ctx, int layer,
                            lcat_lora_module_id module, void *w_i8,
                            float *w_scale, int64_t n, int64_t k,
                            char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_LORA_H */
