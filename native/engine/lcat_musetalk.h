/* L3: Python-free MuseTalk 1.5 UNet2DConditionModel inference.
 *
 * Weight source: MuseTalk/musetalkV15/unet.pth exported to safetensors by
 * work/reference_l3.py.  The graph is the exact diffusers UNet2DConditionModel
 * used by musetalk_fast.py: [B,8,32,32] latent + [B,50,384] audio conditioning
 * + one timestep -> [B,4,32,32] predicted latent.
 */
#ifndef LCAT_MUSETALK_H
#define LCAT_MUSETALK_H

#include "lcat_tensor.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LCAT_MT_IN_CHANNELS    8
#define LCAT_MT_OUT_CHANNELS   4
#define LCAT_MT_AUDIO_TOKENS   50
#define LCAT_MT_AUDIO_DIM      384
#define LCAT_MT_LATENT_SIZE    32
#define LCAT_MT_TIME_DIM       1280

typedef struct lcat_musetalk_model lcat_musetalk_model;

lcat_musetalk_model *lcat_musetalk_load(const char *path,
                                        char *error, size_t error_size);
void lcat_musetalk_free(lcat_musetalk_model *m);

/* sample: [frames,8,H,W] planar F32; audio: [frames,50,384] F32;
 * out: malloc'd [frames,4,H,W] F32.  Only square 32x32 latents are used by
 * MuseTalk 1.5, but H/W are passed through for future resolution variants. */
int lcat_musetalk_unet_forward(lcat_musetalk_model *m,
                               const float *sample, const float *audio,
                               int frames, int height, int width,
                               int timestep, lcat_f32_tensor *out,
                               char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_MUSETALK_H */
