/* Sampling schedule helpers transcribed from ComfyUI nodes_custom_sampler.py. */
#ifndef LCAT_SAMPLER_H
#define LCAT_SAMPLER_H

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

#ifdef __cplusplus
}
#endif
#endif /* LCAT_SAMPLER_H */
