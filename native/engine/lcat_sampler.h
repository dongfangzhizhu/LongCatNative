/* Sampling schedule helpers transcribed from ComfyUI nodes_custom_sampler.py. */
#ifndef LCAT_SAMPLER_H
#define LCAT_SAMPLER_H

#include "lcat_tensor.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* BasicScheduler(scheduler="simple", steps=N, denoise=1) for the LongCat
 * flow model: 1000-step shifted sigma table with shift=7.0. Returns N+1
 * F32 sigmas ending in 0. Caller frees with lcat_sigma_free. */
int lcat_sigma_simple(int steps, float **sigmas, int *count,
                      char *error, size_t error_size);

/* SplitSigmas(step): first = [0..step] (step+1 values), second = [step..end]
 * (count-step values); sigma[step] is intentionally present in both. */
int lcat_sigma_split(const float *sigmas, int count, int step,
                     float **first, int *first_count,
                     float **second, int *second_count,
                     char *error, size_t error_size);

void lcat_sigma_free(float *sigmas);

/* Denoiser callback for the sampler. It receives the current noisy tensor and
 * sigma and writes the raw model output (velocity / noise prediction), which
 * is what LongCat's DiT produces and what CONST flow sampling's to_d returns. */
typedef int (*lcat_sigma_predict_fn)(const lcat_f32_tensor *x, float sigma,
                                     lcat_f32_tensor *out, void *user,
                                     char *error, size_t error_size);

/* J2: OPSD stage, 4 Euler steps on sigmas[0..4] with real random noise.
 * x0 = sigma*noise + (1-sigma)*latent, matching CONST.noise_scaling. */
int lcat_sample_opsd4(const lcat_f32_tensor *noise,
                      const lcat_f32_tensor *latent,
                      lcat_sigma_predict_fn predict, void *user,
                      lcat_f32_tensor *out,
                      char *error, size_t error_size);

/* J3: DMD stage, 4 Euler steps on sigmas[4..8] with empty noise.
 * add_noise=False in SamplerCustom, so CONST.noise_scaling at sigma=0.875
 * gives x0 = 0.125*latent; the final sigma is 0, so inverse scaling is a
 * no-op and the result is the final latent. */
int lcat_sample_dmd4(const lcat_f32_tensor *latent,
                     lcat_sigma_predict_fn predict, void *user,
                     lcat_f32_tensor *out,
                     char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_SAMPLER_H */
