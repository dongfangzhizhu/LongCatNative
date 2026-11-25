/* M2: UMT5-XXL text encoder, ported from ComfyUI's T5 stack to the native
 * C/CUDA operator layer. Produces the same [1,512,4096] conditioning tensor
 * that LongCat's DiT consumes. */
#ifndef LCAT_UMT5_H
#define LCAT_UMT5_H

#include "lcat_tensor.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Encode one prompt. Caller supplies ids/mask buffers of at least `max_len`
 * elements; they are filled by the native SentencePiece encoder.
 * `out_emb` receives a malloc'd row-major F32 tensor [1, max_len, 4096].
 * Requires a CUDA build with a working device. */
int lcat_umt5_encode_text(const char *model_path, const char *text,
                          int32_t *ids, uint8_t *mask, int max_len,
                          lcat_f32_tensor *out_emb,
                          char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_UMT5_H */
