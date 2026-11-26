/* L2: Python-free RealESRGAN_x2plus (spandrel RRDBNet) inference.
 *
 * Weight source: RealESRGAN_x2plus.pth params_ema exported to safetensors by
 * work/reference_l2.py.  The graph follows spandrel's RRDBNet:
 * reflect-pad to even -> pixel_unshuffle(2) -> conv_first -> ShortcutBlock
 * (23 RRDB x 3 RDB x 5 convs + conv_body) -> two nearest-upsamples with conv
 * -> conv_hr -> conv_last.  LeakyReLU slope is 0.2 and both residual scalings
 * are 0.2.  Output is F32 in [0,1] before RGB24 clamp/round.
 */
#ifndef LCAT_REALESRGAN_H
#define LCAT_REALESRGAN_H

#include "lcat_tensor.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LCAT_SR_SCALE       2
#define LCAT_SR_BLOCKS      23
#define LCAT_SR_RDBS        3
#define LCAT_SR_CONVS_RDB   5
#define LCAT_SR_FEAT        64
#define LCAT_SR_GROW        32
#define LCAT_SR_CONV_COUNT  (1 + LCAT_SR_BLOCKS * LCAT_SR_RDBS * LCAT_SR_CONVS_RDB + 5)

typedef struct lcat_realesrgan_model lcat_realesrgan_model;

/* Load all F32 convolution weights from the exported safetensors. */
lcat_realesrgan_model *lcat_realesrgan_load(const char *path,
                                            char *error, size_t error_size);
void lcat_realesrgan_free(lcat_realesrgan_model *m);

/* rgb: [frames, 3, height, width] F32, values 0..1 (same convention as
 * spandrel's input).  out: malloc'd [frames, 3, 2*height, 2*width] F32.
 * width/height must be even (spandrel reflect-pads odd inputs; the native
 * video path always produces even dimensions). */
int lcat_realesrgan_forward_f32(lcat_realesrgan_model *m,
                                const float *rgb, int frames, int width, int height,
                                lcat_f32_tensor *out,
                                char *error, size_t error_size);

/* uint8 RGB24 [frames,height,width,3] -> [frames,2h,2w,3], clamped/rounded. */
int lcat_realesrgan_upscale_rgb24(lcat_realesrgan_model *m,
                                  const uint8_t *rgb, int frames, int width, int height,
                                  uint8_t **out,
                                  char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_REALESRGAN_H */
