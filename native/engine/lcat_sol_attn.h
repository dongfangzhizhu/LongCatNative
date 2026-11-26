/* L1: Sol-Attn block-sparse self-attention for LongCat mode 2.
 *
 * Transcribed from comfy_kitchen's sol_attn (eager F32 reference) and the
 * LongCatSolAttention node in comfy_extras/nodes_wan.py.  Tokens are split
 * into 64-token blocks.  Each query block routes a subset of key blocks
 * exactly (tau-sigma threshold, diagonal +-1 and sink blocks forced), while
 * every unrouted block still contributes one length-weighted pooled term to
 * the same softmax, so the denominator covers the full sequence.
 *
 * token_aug > 0 additionally routes whole unrouted blocks (64 tokens each)
 * with the highest centroid score.  This is a deterministic F32 approximation
 * of the compiled kernel's per-row histogram-bin token selection; it is not
 * bit-identical to that INT8 kernel.
 */
#ifndef LCAT_SOL_ATTN_H
#define LCAT_SOL_ATTN_H

#include "lcat_tensor.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LCAT_SOL_BLOCK     64
#define LCAT_SOL_HEAD_DIM  128
#define LCAT_SOL_MAX_LAYERS 48

typedef struct {
    int enabled;             /* master switch; 0 always selects dense attention */
    float tau;               /* routing threshold (default 1.3 when <= 0) */
    int token_aug;           /* 0, 64, 128 or 256 extra tokens per query block */
    int sink_block0;         /* [sink_block0, sink_block1) key blocks are exact */
    int sink_block1;
    int sink_q0;             /* [sink_q0, sink_q1) query blocks attend all keys */
    int sink_q1;
    uint64_t dense_blocks;   /* bit `layer` forces one layer back to dense */
    /* sigma window from LongCatSolAttention start_percent / end_percent.
     * Negative values disable that bound (ComfyUI uses None). */
    float sigma_start;
    float sigma_end;
    int min_tokens;          /* require at least this many KV tokens (0 = any) */
} lcat_sol_attn_options;

/* Fill with the ComfyUI node defaults for mode 2. */
void lcat_sol_attn_defaults(lcat_sol_attn_options *out);

/* Exact gating from LongCatSelfAttention.forward_noise: device/dtype/head_dim
 * are checked by the caller (native DiT always has head_dim=128 and F32);
 * this function covers sigma, token count, dense_blocks and the master switch. */
int lcat_sol_attn_should_use(const lcat_sol_attn_options *opts,
                             int layer, float sigma, int kv_tokens);

/* Compute Sol-Attn over q/k/v [tokens, heads, 128] F32.  All three tensors
 * must have the same shape; the DiT caller pads its noise queries with zero
 * conditioning rows to satisfy this, as ComfyUI does.  Head count is
 * arbitrary; head_dim must be 128 (compiled kernel contract). */
int lcat_sol_attn_f32(const lcat_f32_tensor *q,
                      const lcat_f32_tensor *k,
                      const lcat_f32_tensor *v,
                      const lcat_sol_attn_options *opts,
                      lcat_f32_tensor *out,
                      char *error, size_t error_size);

/* Explicit paths used by L1 alignment tests: `cpu` is the portable F32
 * reference, `cuda` the F32 GPU kernel.  lcat_sol_attn_f32 prefers CUDA when
 * available and falls back to the CPU path. */
int lcat_sol_attn_cpu_f32(const lcat_f32_tensor *q,
                          const lcat_f32_tensor *k,
                          const lcat_f32_tensor *v,
                          const lcat_sol_attn_options *opts,
                          lcat_f32_tensor *out,
                          char *error, size_t error_size);
int lcat_sol_attn_cuda_f32(const lcat_f32_tensor *q,
                           const lcat_f32_tensor *k,
                           const lcat_f32_tensor *v,
                           const lcat_sol_attn_options *opts,
                           lcat_f32_tensor *out,
                           char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_SOL_ATTN_H */
