/* J1: ComfyUI BasicScheduler("simple") + SplitSigmas. */
#include "lcat_sampler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LCAT_SIGMA_TABLE 1000
#define LCAT_SIGMA_SHIFT 7.0

static void sigma_fail(char *error, size_t size, const char *msg) {
    if (error && size) snprintf(error, size, "%s", msg);
}

/* Diagnostic: LCAT_STEP_DUMP=<dir> writes the per-step sampler input and the
 * denoised estimate as raw float32 so a run can be diffed step by step against
 * the reference (which dumps x_%03d/den_%03d .npy through COMFY_DUMP_STEPS).
 * Off by default and no effect on the computation. */
static int step_dump_seq = 0;
static void step_dump(const float *x, const float *den, size_t n, float sigma,
                      float sigma_down) {
    const char *dir = getenv("LCAT_STEP_DUMP");
    if (!dir || !*dir) return;
    char path[1024];
    int idx = step_dump_seq++;
    snprintf(path, sizeof(path), "%s/x_%03d.bin", dir, idx);
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    fwrite(x, sizeof(float), n, fp);
    fclose(fp);
    snprintf(path, sizeof(path), "%s/den_%03d.bin", dir, idx);
    fp = fopen(path, "wb");
    if (fp) { fwrite(den, sizeof(float), n, fp); fclose(fp); }
    fprintf(stderr, "[lcat] step %03d sigma=%.6f -> %.6f\n", idx,
            (double)sigma, (double)sigma_down);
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

/* ------------------------------------------------------------------------ */
/* J2/J3/J4: CONST-flow Euler sampling                                       */
/* ------------------------------------------------------------------------ */
static size_t tensor_count(const lcat_f32_tensor *t) {
    size_t n = 1;
    for (int i = 0; i < t->ndim && i < 4; ++i) n *= (size_t)t->shape[i];
    return n;
}

int lcat_sample_euler(const float *sigmas, int count,
                      const lcat_f32_tensor *noise,
                      const lcat_f32_tensor *latent,
                      const lcat_euler_options *options,
                      lcat_sigma_predict_fn predict, void *user,
                      lcat_f32_tensor *out,
                      char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!sigmas || count < 2 || !latent || !latent->data || !options ||
        !predict || !out) {
        sigma_fail(error, error_size, "sample_euler: bad arguments");
        return 0;
    }
    size_t n = tensor_count(latent);
    if (n == 0 || (options->add_noise &&
                   (!noise || !noise->data || noise->ndim != latent->ndim ||
                    tensor_count(noise) != n))) {
        sigma_fail(error, error_size, "sample_euler: bad tensor arguments");
        return 0;
    }

    float *x = (float *)malloc(n * sizeof(float));
    float *next = (float *)malloc(n * sizeof(float));
    if (!x || !next) {
        free(x); free(next);
        sigma_fail(error, error_size, "sample_euler: OOM");
        return 0;
    }

    float *noise_zero = NULL;
    const float *noise_data = NULL;
    if (options->add_noise) {
        noise_data = noise->data;
    } else {
        noise_zero = (float *)calloc(n, sizeof(float));
        if (!noise_zero) {
            free(x); free(next);
            sigma_fail(error, error_size, "sample_euler: OOM");
            return 0;
        }
        noise_data = noise_zero;
    }

    /* CONST.noise_scaling(sigma[0], noise, latent).
     *
     * Note this runs even when add_noise == 0, which looks odd but matches
     * ComfyUI exactly: SamplerCustom passes Noise_EmptyNoise() in that case,
     * and comfy/samplers.py still evaluates noise*s + latent*(1-s), i.e. the
     * second (low-sigma) stage starts from (1 - sigmas[0]) * first_stage_out.
     * Do not "simplify" this to a plain copy -- that diverges immediately. */
    {
        float s = sigmas[0];
        for (size_t i = 0; i < n; ++i)
            x[i] = s * noise_data[i] + (1.0f - s) * latent->data[i];
    }

    lcat_f32_tensor xt = *latent;
    xt.data = x;
    for (int step = 0; step < count - 1; ++step) {
        lcat_f32_tensor v = {0};
        xt.data = x;
        if (!predict(&xt, sigmas[step], &v, user, error, error_size) || !v.data) {
            free(v.data);
            free(x); free(next); free(noise_zero);
            if (error && error_size && !error[0])
                sigma_fail(error, error_size, "sample_euler: denoiser failed");
            return 0;
        }
        if (options->step_cb &&
            !options->step_cb(step, sigmas[step], sigmas[step + 1],
                              &xt, &v, options->step_user,
                              error, error_size)) {
            free(v.data);
            free(x); free(next); free(noise_zero);
            if (error && error_size && !error[0])
                sigma_fail(error, error_size, "sample_euler: step callback failed");
            return 0;
        }
        float dt = sigmas[step + 1] - sigmas[step];
        if (getenv("LCAT_STEP_DUMP")) {
            for (size_t i = 0; i < n; ++i) next[i] = x[i] - sigmas[step] * v.data[i];
            step_dump(x, next, n, sigmas[step], sigmas[step + 1]);
        }
        for (size_t i = 0; i < n; ++i)
            next[i] = x[i] + v.data[i] * dt;
        free(v.data);
        float *tmp = x; x = next; next = tmp;
    }

    /* CONST.inverse_noise_scaling(sigmas[-1], samples). */
    float last = sigmas[count - 1];
    if (fabsf(1.0f - last) > 1e-12f)
        for (size_t i = 0; i < n; ++i) x[i] /= (1.0f - last);

    memset(out, 0, sizeof(*out));
    out->ndim = latent->ndim;
    for (int i = 0; i < 4; ++i) out->shape[i] = latent->shape[i];
    out->data = (float *)malloc(n * sizeof(float));
    if (!out->data) {
        free(x); free(next); free(noise_zero);
        sigma_fail(error, error_size, "sample_euler: output OOM");
        return 0;
    }
    memcpy(out->data, x, n * sizeof(float));
    free(x); free(next); free(noise_zero);
    return 1;
}

/* ------------------------------------------------------------------------ */
/* Q3: ComfyUI `res_multistep`                                                */
/* ------------------------------------------------------------------------ */
/* The reference workflow picks KSamplerSelect = "euler"
 * (ComfyUI/user/default/workflows/longcat_avatar_single_speaker.json node 122,
 * and every reference run records `"sampler_name": "euler"` in its embedded
 * prompt).  Parity therefore has to default to euler; res_multistep is the
 * opt-in experiment (`LCAT_SAMPLER=multistep`) because it changes the
 * trajectory and no longer matches what the Python side produces. */
int lcat_sampler_use_multistep(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_SAMPLER");
        v = (e && (!strcmp(e, "multistep") || !strcmp(e, "1"))) ? 1 : 0;
    }
    return v;
}

int lcat_sample_res_multistep(const float *sigmas, int count,
                              const lcat_f32_tensor *noise,
                              const lcat_f32_tensor *latent,
                              const lcat_euler_options *options,
                              lcat_sigma_predict_fn predict, void *user,
                              lcat_f32_tensor *out,
                              char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!sigmas || count < 2 || !latent || !latent->data || !options ||
        !predict || !out) {
        sigma_fail(error, error_size, "sample_res_multistep: bad arguments");
        return 0;
    }
    size_t n = tensor_count(latent);
    if (n == 0 || (options->add_noise &&
                   (!noise || !noise->data || noise->ndim != latent->ndim ||
                    tensor_count(noise) != n))) {
        sigma_fail(error, error_size, "sample_res_multistep: bad tensors");
        return 0;
    }

    float *x = (float *)malloc(n * sizeof(float));
    float *next = (float *)malloc(n * sizeof(float));
    float *den = (float *)malloc(n * sizeof(float));
    float *old_den = (float *)malloc(n * sizeof(float));
    float *noise_zero = NULL;
    if (!x || !next || !den || !old_den) {
        free(x); free(next); free(den); free(old_den);
        sigma_fail(error, error_size, "sample_res_multistep: OOM");
        return 0;
    }

    const float *noise_data = noise ? noise->data : NULL;
    if (!options->add_noise) {
        noise_zero = (float *)calloc(n, sizeof(float));
        if (!noise_zero) {
            free(x); free(next); free(den); free(old_den);
            sigma_fail(error, error_size, "sample_res_multistep: OOM");
            return 0;
        }
        noise_data = noise_zero;
    }

    /* CONST.noise_scaling(sigma[0], noise, latent), same unconditional form as
     * lcat_sample_euler -- ComfyUI feeds an all-zero noise for the second
     * stage rather than skipping the scaling. */
    {
        const float s = sigmas[0];
        for (size_t i = 0; i < n; ++i)
            x[i] = s * noise_data[i] + (1.0f - s) * latent->data[i];
    }

    lcat_f32_tensor xt = *latent;
    int have_old = 0;
    float old_sigma_down = 0.0f;
    for (int step = 0; step < count - 1; ++step) {
        lcat_f32_tensor v = {0};
        xt.data = x;
        if (!predict(&xt, sigmas[step], &v, user, error, error_size) || !v.data) {
            free(v.data);
            free(x); free(next); free(den); free(old_den); free(noise_zero);
            if (error && error_size && !error[0])
                sigma_fail(error, error_size,
                           "sample_res_multistep: denoiser failed");
            return 0;
        }
        if (options->step_cb &&
            !options->step_cb(step, sigmas[step], sigmas[step + 1],
                              &xt, &v, options->step_user,
                              error, error_size)) {
            free(v.data);
            free(x); free(next); free(den); free(old_den); free(noise_zero);
            if (error && error_size && !error[0])
                sigma_fail(error, error_size,
                           "sample_res_multistep: step callback failed");
            return 0;
        }
        /* A flow model returns the velocity, so x0 = x - sigma*v is exactly
         * what to_d()/calculate_denoised give in ComfyUI. */
        const float sigma = sigmas[step];
        const float sigma_down = sigmas[step + 1];
        for (size_t i = 0; i < n; ++i)
            den[i] = x[i] - sigma * v.data[i];
        if (getenv("LCAT_STEP_DUMP"))
            step_dump(x, den, n, sigma, sigma_down);

        if (!have_old || sigma_down <= 0.0f) {
            /* Euler: x + d * dt with d = v and dt = sigma_down - sigma. */
            for (size_t i = 0; i < n; ++i)
                next[i] = x[i] + v.data[i] * (sigma_down - sigma);
        } else {
            const double t = -log((double)sigma);
            const double t_next = -log((double)sigma_down);
            const double t_prev = -log((double)sigmas[step - 1]);
            const double t_old = -log((double)old_sigma_down);
            const double h = t_next - t;
            if (fabs(h) < 1e-12) {
                for (size_t i = 0; i < n; ++i)
                    next[i] = x[i] + v.data[i] * (sigma_down - sigma);
            } else {
                const double c2 = (t_prev - t_old) / h;
                const double phi1 = (exp(-h) - 1.0) / (-h);
                const double phi2 = (phi1 - 1.0) / (-h);
                const double b1 = isfinite(c2) && fabs(c2) > 1e-12
                                      ? phi1 - phi2 / c2 : phi1;
                const double b2 = isfinite(c2) && fabs(c2) > 1e-12
                                      ? phi2 / c2 : 0.0;
                const double eh = exp(-h);
                for (size_t i = 0; i < n; ++i)
                    next[i] = (float)(eh * (double)x[i] +
                                      h * (b1 * (double)den[i] +
                                           b2 * (double)old_den[i]));
            }
        }
        memcpy(old_den, den, n * sizeof(float));
        old_sigma_down = sigma_down;
        have_old = 1;
        free(v.data);
        {
            float *tmp = x; x = next; next = tmp;
        }
    }

    /* CONST.inverse_noise_scaling(sigmas[-1], samples). */
    {
        const float last = sigmas[count - 1];
        if (fabsf(1.0f - last) > 1e-12f)
            for (size_t i = 0; i < n; ++i) x[i] /= (1.0f - last);
    }

    memset(out, 0, sizeof(*out));
    out->ndim = latent->ndim;
    for (int i = 0; i < 4; ++i) out->shape[i] = latent->shape[i];
    out->data = (float *)malloc(n * sizeof(float));
    if (!out->data) {
        free(x); free(next); free(den); free(old_den); free(noise_zero);
        sigma_fail(error, error_size, "sample_res_multistep: output OOM");
        return 0;
    }
    memcpy(out->data, x, n * sizeof(float));
    free(x); free(next); free(den); free(old_den); free(noise_zero);
    return 1;
}

int lcat_sample_opsd4(const lcat_f32_tensor *noise,                      const lcat_f32_tensor *latent,
                      lcat_sigma_predict_fn predict, void *user,
                      lcat_f32_tensor *out,
                      char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!noise || !noise->data || !latent || !latent->data || !predict || !out ||
        noise->ndim != latent->ndim || tensor_count(noise) != tensor_count(latent)) {
        sigma_fail(error, error_size, "sample_opsd4: bad arguments");
        return 0;
    }
    float *all = NULL, *s1 = NULL, *s2 = NULL;
    int count = 0, n1 = 0, n2 = 0;
    if (!lcat_sigma_simple(8, &all, &count, error, error_size) ||
        !lcat_sigma_split(all, count, 4, &s1, &n1, &s2, &n2, error, error_size)) {
        lcat_sigma_free(all); lcat_sigma_free(s1); lcat_sigma_free(s2);
        return 0;
    }
    lcat_euler_options options = {1, NULL, NULL};
    int ok = lcat_sampler_use_multistep()
                 ? lcat_sample_res_multistep(s1, n1, noise, latent, &options,
                                             predict, user, out, error, error_size)
                 : lcat_sample_euler(s1, n1, noise, latent, &options,
                                     predict, user, out, error, error_size);
    lcat_sigma_free(all); lcat_sigma_free(s1); lcat_sigma_free(s2);
    if (!ok) lcat_f32_free(out);
    return ok;
}

int lcat_sample_dmd4(const lcat_f32_tensor *latent,
                     lcat_sigma_predict_fn predict, void *user,
                     lcat_f32_tensor *out,
                     char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!latent || !latent->data || !predict || !out) {
        sigma_fail(error, error_size, "sample_dmd4: bad arguments");
        return 0;
    }
    float *all = NULL, *s1 = NULL, *s2 = NULL;
    int count = 0, n1 = 0, n2 = 0;
    if (!lcat_sigma_simple(8, &all, &count, error, error_size) ||
        !lcat_sigma_split(all, count, 4, &s1, &n1, &s2, &n2, error, error_size)) {
        lcat_sigma_free(all); lcat_sigma_free(s1); lcat_sigma_free(s2);
        return 0;
    }
    lcat_euler_options options = {0, NULL, NULL};
    int ok = lcat_sampler_use_multistep()
                 ? lcat_sample_res_multistep(s2, n2, NULL, latent, &options,
                                             predict, user, out, error, error_size)
                 : lcat_sample_euler(s2, n2, NULL, latent, &options,
                                     predict, user, out, error, error_size);
    lcat_sigma_free(all); lcat_sigma_free(s1); lcat_sigma_free(s2);
    if (!ok) lcat_f32_free(out);
    return ok;
}
