/* LongCat 1.6 DiT native block (H2).
 *
 * H2 covers one transformer block of the 48-layer stack, using the real
 * INT8 ConvRot weights, adaLN modulation, per-head RMSNorm+RoPE, text
 * cross-attention and SwiGLU FFN. Audio cross-attention and the full 48-layer
 * two-stream scheduler are later milestones. */
#ifndef LCAT_DIT_H
#define LCAT_DIT_H

#include "lcat_tensor.h"
#include "lcat_sol_attn.h"
#include "lcat_lora.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LCAT_DIT_DIM      4096
#define LCAT_DIT_HEADS    32
#define LCAT_DIT_HEAD_DIM 128
#define LCAT_DIT_FFN      11008
#define LCAT_DIT_ADALN    512

/* Compute the 512-dim time embedding from a scalar timestep.
 * Uses the checkpoint's time_embedding.mlp weights. */
int lcat_dit_time_embedding(const char *model_path, float t,
                            float *out512, char *error, size_t error_size);

/* Run block `layer` on a single stream.
 * x:        [n, 4096] token hidden states
 * context:  [ctx, 4096] text conditioning (zero rows are allowed)
 * e:        512-dim time embedding from lcat_dit_time_embedding
 * positions: n * 3 integers (t, h, w) for 3D RoPE
 * out:      [n, 4096] malloc'd F32 tensor
 * Requires a CUDA build. */
int lcat_dit_block_forward(const char *model_path, int layer,
                           const lcat_f32_tensor *x,
                           const lcat_f32_tensor *context,
                           const float *e, const int32_t *positions,
                           lcat_f32_tensor *out,
                           char *error, size_t error_size);

/* --- H3: full 48-layer two-stream forward ------------------------------- */
/* Cache of condition-stream K/V, reused across sampling steps. The clean
 * condition frames are computed once at t=0 and stay constant, so their
 * self-attention keys/values can be cached for the whole sampling run.
 * All tensors are [cond_len, heads, head_dim] = [cond_len, 32, 128].
 *
 * This is the equivalent of the reference's LongCatCache node
 * (`model_options["transformer_options"]["longcat_cache"]`): the reference
 * caches each block's clean-frame *input* and only re-projects K/V from it,
 * this one caches the post-RoPE K/V directly, which skips both.  Nothing is
 * written to disk on either side -- `device` only chooses where the cache
 * lives and `dtype` its storage precision. */
typedef enum {
    LCAT_DIT_CACHE_F32 = 0,   /* "default": lossless */
    LCAT_DIT_CACHE_I8 = 1,    /* "int8": half the footprint */
    LCAT_DIT_CACHE_I4 = 2,    /* "int4": a quarter */
    LCAT_DIT_CACHE_BF16 = 3   /* "bf16": half the footprint, lossless for the
                               * tensor-core path that consumes it */
} lcat_dit_cache_dtype;

typedef struct {
    lcat_f32_tensor *k;        /* array of num_layers tensors, NULL if unfilled */
    lcat_f32_tensor *v;
    int num_layers;
    int cond_len;
    int filled;                /* 1 once all layers have been written */
    /* M9 quantized storage: 256-element blocks are Hadamard-rotated and scaled
     * by their absmax, which is the same "convrot" trick the reference uses to
     * keep int8/int4 accurate.  One layer is dequantized at a time into
     * `scratch_*`, so the resident cost stays at the quantized size. */
    int dtype;
    int dim;                   /* LCAT_DIT_DIM, 4096 */
    int8_t *qk, *qv;
    float *scale_k, *scale_v;
    lcat_f32_tensor scratch_k, scratch_v;
    int scratch_layer;         /* layer held by scratch_*, -1 when stale */
    int pinned;                /* 1 when qk/qv came from cudaHostAlloc */
} lcat_dit_cond_cache;

int lcat_dit_cache_init(lcat_dit_cond_cache *cache, int num_layers, int cond_len);
/* M9: same, but with a storage precision (the LongCatCache dtype knob). */
int lcat_dit_cache_init_dtype(lcat_dit_cond_cache *cache, int num_layers,
                              int cond_len, int dtype);
void lcat_dit_cache_free(lcat_dit_cond_cache *cache);

/* Release persistent DiT GPU weight pool & scratch caches (call before loading
 * RealESRGAN / MuseTalk or on OOM to preserve the 24 GB VRAM budget). */
void lcat_dit_release_cache(void);
/* Release only sampling activation/scratch caches while keeping resident I8
 * weights + modcache + LoRA hot across Wan2.1 VAE decode and consecutive jobs.
 * Automatically falls back to lcat_dit_release_cache() if free VRAM < 5.5 GB. */
void lcat_dit_release_workspace(void);
/* M9: 1 when `layer` can be read back. */
int lcat_dit_cache_ready(const lcat_dit_cond_cache *cache, int layer);
/* M9: store one layer's post-RoPE K/V, consuming both tensors. */
int lcat_dit_cache_put(lcat_dit_cond_cache *cache, int layer,
                       lcat_f32_tensor *k, lcat_f32_tensor *v);
/* M9: read one layer back; quantized storage dequantizes into scratch. */
int lcat_dit_cache_get(lcat_dit_cond_cache *cache, int layer,
                       lcat_f32_tensor **k, lcat_f32_tensor **v);
/* M7: raw bf16 view of one layer (no conversion, no scratch).  Only valid for
 * a LCAT_DIT_CACHE_BF16 cache; returns 0 otherwise. */
int lcat_dit_cache_get_bf16(const lcat_dit_cond_cache *cache, int layer,
                            const uint16_t **k, const uint16_t **v);

/* Options for lcat_dit_forward. Zero-initialise for sensible defaults. */
typedef struct {
    int num_layers;        /* 1..48, 0 means 48 */
    int ref_len;           /* number of leading reference frames (0 or 1) */
    int ref_frame_index;   /* temporal slot of the reference frame (default 10) */
    int has_ref_frame_index; /* 1 to honour ref_frame_index <= 0 (e.g. -10 or 0) */
    int ref_mask_range;    /* >0 enables ref_mask (start/end around ref slot) */
    int ffn_chunk;         /* token chunk for SwiGLU, 0 means 8192 */
    /* speaker_masks: [speakers, (H/2)*(W/2)] row-major floats (one spatial
     * mask per speaker, as produced by the LongCond node); NULL disables
     * speaker-conditioned RoPE. When non-zero, speaker_masks_count is checked
     * against speakers*(H/2)*(W/2). */
    const float *speaker_masks;
    int num_speakers;
    size_t speaker_masks_count;
    /* H4 audio chain. audio_embed is either raw Whisper features
     * [speakers,frames,5,5*1280] (projected internally with
     * multitalk_audio_proj) or already projected [speakers,frames,32,768].
     * Only the last T_noise frames per speaker are used. NULL disables the
     * audio branch. audio_strength != 1 enables ComfyUI's null-audio guidance
     * (second zeroed audio pass). When has_audio_strength is 0, a value <= 0
     * defaults to 1.0 for backwards compatibility; when 1, 0.0 means pure
     * null-audio state. */
    const lcat_f32_tensor *audio_embed;
    float audio_strength;
    int has_audio_strength;
    /* When non-NULL, condition K/V are read from / written to this cache.
     * Pass the same cache across all 8 sampling steps. */
    lcat_dit_cond_cache *cond_cache;
    /* L1: mode 2 block-sparse noise self-attention. NULL keeps dense
     * attention. The caller owns the options struct for the whole run. */
    const lcat_sol_attn_options *sol_attn;
    /* M8a: rank-128 bypass LoRA (DMD/OPSD). NULL, or a context whose `active`
     * is -1, keeps the base weights. The caller switches the active adapter
     * between the OPSD and DMD sampling stages; nothing is reloaded. */
    const lcat_lora_ctx *lora;
} lcat_dit_options;

/* Full LongCat DiT forward (single batch item, B=1).
 *
 * x:        [16, T, H, W] noisy latent, H/W must be even (patch_size 1,2,2)
 * timestep: flow-matching sigma (condition frames are always t=0)
 * context:  [ctx, 4096] text conditioning from UMT5 + text_embedding
 * cond:     optional [16, Tc, H, W] clean condition latents (replace leading
 *           Tc frames of x); num_cond_latents = cond ? Tc : 0
 * ref:      optional [16, 1, H, W] identity reference frame (prepended)
 * out:      [16, T_out, H, W] malloc'd noise prediction, where
 *           T_out = T - num_cond_latents (LongCat only predicts noisy frames)
 *
 * Implements the complete graph: patch_embedding -> [cond|noise] tokens ->
 * time/text embedding -> 48 blocks (cond stream with per-block K/V cache,
 * noise stream with cond K/V + text cross-attn + FFN) -> head (x0-noise).
 * Requires a CUDA build. */
int lcat_dit_forward(const char *model_path,
                     const lcat_f32_tensor *x,
                     float timestep,
                     const lcat_f32_tensor *context,
                     const lcat_f32_tensor *cond,
                     const lcat_f32_tensor *ref,
                     const lcat_dit_options *opts,
                     lcat_f32_tensor *out,
                     char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_DIT_H */
