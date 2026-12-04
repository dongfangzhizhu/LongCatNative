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

/* J4: optional per-step hook, called after the denoiser and before the Euler
 * update.  It mirrors the dict ComfyUI sample_euler passes to its callback,
 * so J7 can log sigma / noise prediction without a second sampler pass. */
typedef int (*lcat_euler_step_fn)(int step, float sigma, float sigma_next,
                                  const lcat_f32_tensor *x,
                                  const lcat_f32_tensor *velocity,
                                  void *user,
                                  char *error, size_t error_size);

typedef struct lcat_euler_options {
    int add_noise;              /* 1: real noise, 0: zero noise (DMD stage) */
    lcat_euler_step_fn step_cb; /* optional, may be NULL */
    void *step_user;
} lcat_euler_options;

/* J4: generic CONST/FLOW Euler sampler over an arbitrary sigma segment.
 * noise may be NULL when options->add_noise == 0.  The final inverse
 * noise scaling is always applied, matching comfy/samplers.py KSAMPLER. */
int lcat_sample_euler(const float *sigmas, int count,
                      const lcat_f32_tensor *noise,
                      const lcat_f32_tensor *latent,
                      const lcat_euler_options *options,
                      lcat_sigma_predict_fn predict, void *user,
                      lcat_f32_tensor *out,
                      char *error, size_t error_size);

/* Q3: ComfyUI's `res_multistep` sampler (comfy/k_diffusion/sampling.py,
 * sample_res_multistep with eta = 0).  The first step is plain Euler; every
 * later step is the second-order exponential-integrator update from
 * https://arxiv.org/pdf/2308.02157.  Same signature and same CONST/FLOW
 * handling as lcat_sample_euler, so it is a drop-in replacement.  The
 * reference LongCat workflow samples with res_multistep, not euler. */
int lcat_sample_res_multistep(const float *sigmas, int count,
                              const lcat_f32_tensor *noise,
                              const lcat_f32_tensor *latent,
                              const lcat_euler_options *options,
                              lcat_sigma_predict_fn predict, void *user,
                              lcat_f32_tensor *out,
                              char *error, size_t error_size);

/* 1 when the engine should use res_multistep for the two 4-step stages.
 * LCAT_SAMPLER=euler pins the old first-order path; anything else (the
 * default) selects res_multistep. */
int lcat_sampler_use_multistep(void);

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
