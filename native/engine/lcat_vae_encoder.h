/* M9: Wan2.1 VAE encoder (Encoder3d + mu head) transcribed from
 * comfy/ldm/wan/vae.py.
 *
 * The reference does not encode a clip in one pass: `WanVAE.encode` splits the
 * input into 1 + 2 + 2 + ... frame chunks and runs the encoder with a
 * per-layer feat_cache, so every causal convolution sees the two frames that
 * preceded the chunk.  `Resample(mode='downsample3d')` additionally defers its
 * own output by one chunk, which makes the first chunk emit one latent frame
 * and every following pair emit two.  This module reproduces that schedule
 * exactly; a whole-clip convolution is NOT equivalent (the first output frame
 * sees two zero pads plus frame 0). */
#ifndef LCAT_VAE_ENCODER_H
#define LCAT_VAE_ENCODER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lcat_wan21_vae_encoder lcat_wan21_vae_encoder;

/* Latent grid for a [3,t,h,w] clip.  The reference keeps 1+4k input frames
 * (t is rounded down) and divides the spatial axes by 8. */
void lcat_wan21_vae_encode_shape(int t, int h, int w,
                                 int *out_t, int *out_h, int *out_w);

/* Loads the encoder half (`encoder.*` + `conv1.*`) of a Wan2.1 VAE
 * safetensors checkpoint and converts the BF16 weights to host F32. */
lcat_wan21_vae_encoder *lcat_wan21_vae_encoder_load(const char *path,
                                                    char *error,
                                                    size_t error_size);
void lcat_wan21_vae_encoder_free(lcat_wan21_vae_encoder *encoder);

/* Encode `x` [3,t,h,w] into a Wan21 sampler-space latent.
 *
 * `x` is RGB already mapped to [-1,1] (WanVAE.process_input); the returned
 * latent has WanVAE.process_in applied, i.e. it is (mu - latents_mean) /
 * latents_std, exactly what `LongCatAvatarToVideo` passes on as cond_latents.
 * `out` must hold 16*out_t*out_h*out_w floats. */
int lcat_wan21_vae_encode(lcat_wan21_vae_encoder *encoder,
                          const float *x, int t, int h, int w,
                          float *out, char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_VAE_ENCODER_H */
