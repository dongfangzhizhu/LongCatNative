/* K3: Wan2.1 VAE latent -> RGB decoder (CPU F32 reference path). */
#ifndef LCAT_VAE_DECODER_H
#define LCAT_VAE_DECODER_H

#include "lcat_segment.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LCAT_VAE_Z_DIM 16
#define LCAT_VAE_RGB_CHANNELS 3

typedef struct lcat_wan21_vae_decoder lcat_wan21_vae_decoder;

/* Loads the decoder half (`conv2.*` + `decoder.*`) of a Wan2.1 VAE
 * safetensors checkpoint and converts BF16 weights to host F32. */
lcat_wan21_vae_decoder *lcat_wan21_vae_decoder_load(const char *path,
                                                    char *error,
                                                    size_t error_size);
void lcat_wan21_vae_decoder_free(lcat_wan21_vae_decoder *decoder);

/* Decode latent [16, T, H, W] into RGB [3, 4T-3, 8H, 8W]. The input is the
 * sampler-space latent; Wan21 process_out (mean/std) is applied internally. */
int lcat_wan21_vae_decode(const lcat_wan21_vae_decoder *decoder,
                          const float *z, int frames, int height, int width,
                          float *out, char *error, size_t error_size);

/* Stitch decoded RGB segments using the J6 schedule: segment 0 is copied in
 * full, later segments drop `trim_frames` from their start before append. */
int lcat_vae_stitch_frames(const float *const *segments,
                           const lcat_segment_schedule *schedule,
                           int channels, int height, int width,
                           float *out, char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_VAE_DECODER_H */
