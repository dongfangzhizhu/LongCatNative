/* Wan2.1 VAE weight contract probe (K1). */
#ifndef LCAT_VAE_H
#define LCAT_VAE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LCAT_VAE_WAN21_Z_DIM 16

typedef struct {
    uint32_t tensor_count;
    uint32_t bf16_tensors;
    uint32_t z_dim;
    uint32_t latent_channels;
    uint32_t dim;
    uint32_t image_channels;
    uint32_t conv_out_channels;
    uint32_t upscale_temporal;
    uint32_t upscale_spatial;
    uint32_t wan22_layout;
} lcat_vae_info;

/* Inspect a safetensors VAE checkpoint without loading weights. Returns 1
 * only when it matches the ComfyUI Wan2.1 VAE branch (z_dim=16, dim from
 * decoder.head.0.gamma, temporal x4 / spatial x8, no Wan2.2 layout key). */
int lcat_vae_probe(const char *path, lcat_vae_info *out,
                   char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_VAE_H */
