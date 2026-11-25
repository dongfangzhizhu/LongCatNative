/* J1: ComfyUI BasicScheduler("simple") + SplitSigmas. */
#include "lcat_sampler.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LCAT_SIGMA_TABLE 1000
#define LCAT_SIGMA_SHIFT 7.0

static void sigma_fail(char *error, size_t size, const char *msg) {
    if (error && size) snprintf(error, size, "%s", msg);
}

/* comfy/model_sampling.py: sigma_i = t*shift / (1 + (shift-1)*t),
 * t = (i+1)/1000 for i = 0..999. */
static float shifted_sigma(int index) {
    double t = (double)(index + 1) / (double)LCAT_SIGMA_TABLE;
    return (float)(t * LCAT_SIGMA_SHIFT /
                   (1.0 + (LCAT_SIGMA_SHIFT - 1.0) * t));
}

int lcat_sigma_simple(int steps, float **sigmas, int *count,
                      char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!sigmas || !count || steps < 1 || steps > LCAT_SIGMA_TABLE) {
        sigma_fail(error, error_size, "sigma_simple: steps must be 1..1000");
        return 0;
    }
    float *out = (float *)malloc((size_t)(steps + 1) * sizeof(float));
    if (!out) {
        sigma_fail(error, error_size, "sigma_simple: OOM");
        return 0;
    }
    double stride = (double)LCAT_SIGMA_TABLE / (double)steps;
    for (int x = 0; x < steps; ++x) {
        int from_end = (int)((double)x * stride);  /* int(x * ss), truncation */
        int index = LCAT_SIGMA_TABLE - 1 - from_end;
        if (index < 0) index = 0;
        out[x] = shifted_sigma(index);
    }
    out[steps] = 0.0f;
    *sigmas = out;
    *count = steps + 1;
    return 1;
}

int lcat_sigma_split(const float *sigmas, int count, int step,
                     float **first, int *first_count,
                     float **second, int *second_count,
                     char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!sigmas || !first || !second || !first_count || !second_count ||
        count < 1 || step < 0 || step >= count) {
        sigma_fail(error, error_size, "sigma_split: bad arguments");
        return 0;
    }
    int n1 = step + 1;
    int n2 = count - step;
    float *a = (float *)malloc((size_t)n1 * sizeof(float));
    float *b = (float *)malloc((size_t)n2 * sizeof(float));
    if (!a || !b) {
        free(a); free(b);
        sigma_fail(error, error_size, "sigma_split: OOM");
        return 0;
    }
    memcpy(a, sigmas, (size_t)n1 * sizeof(float));
    memcpy(b, sigmas + step, (size_t)n2 * sizeof(float));
    *first = a; *first_count = n1;
    *second = b; *second_count = n2;
    return 1;
}

void lcat_sigma_free(float *sigmas) {
    free(sigmas);
}
