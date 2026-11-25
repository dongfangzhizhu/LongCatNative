/* LongCat 1.6 DiT native block (H2).
 *
 * H2 covers one transformer block of the 48-layer stack, using the real
 * INT8 ConvRot weights, adaLN modulation, per-head RMSNorm+RoPE, text
 * cross-attention and SwiGLU FFN. Audio cross-attention and the full 48-layer
 * two-stream scheduler are later milestones. */
#ifndef LCAT_DIT_H
#define LCAT_DIT_H

#include "lcat_tensor.h"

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

#ifdef __cplusplus
}
#endif
#endif /* LCAT_DIT_H */
