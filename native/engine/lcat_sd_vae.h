/* L5a: Python-free SD-VAE (AutoencoderKL) decoder for MuseTalk 1.5.
 *
 * Weight source: MuseTalk/sd-vae/diffusion_pytorch_model.safetensors (F32).
 * Graph mirrored from diffusers 0.43 AutoencoderKL decoder:
 *   latent [B,4,32,32] / scaling_factor -> conv_in -> mid (resnet, attn,
 *   resnet) -> 4 up blocks (nearest x2 + 3x3 conv, 128->256->256->256 channels)
 *   -> GroupNorm(32) + SiLU -> conv_out -> [B,3,256,256] F32 in [-1,1].
 */
#ifndef LCAT_SD_VAE_H
#define LCAT_SD_VAE_H

#include "lcat_tensor.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lcat_sd_vae_model lcat_sd_vae_model;

lcat_sd_vae_model *lcat_sd_vae_load(const char *path,
                                    char *error, size_t error_size);
void lcat_sd_vae_free(lcat_sd_vae_model *m);

/* latent: [B,4,32,32] F32 (already scaled by 1/scaling_factor by caller).
 * out:    malloc'd [B,3,256,256] F32 in [-1,1]. */
int lcat_sd_vae_decode(lcat_sd_vae_model *m, const float *latent, int batch,
                       lcat_f32_tensor *out, char *error, size_t error_size);

/* Convert the decoder's F32 [-1,1] output to planar RGB24 bytes:
 * round(clamp(x/2+0.5,0,1)*255), layout [frames, H*W*3]. */
int lcat_sd_vae_to_rgb24(const lcat_f32_tensor *decoded, uint8_t *rgb24,
                         size_t rgb24_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_SD_VAE_H */
