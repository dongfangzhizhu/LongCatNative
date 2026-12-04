/* J2: OPSD 4-step sampling against ComfyUI's k-diffusion samplers.
 *
 * The fixtures pin both integrators on the same inputs:
 *   out_ref.bin     lcat_sample_euler         == comfy sample_euler (eta=0)
 *   out_ref_ms.bin  lcat_sample_res_multistep == comfy res_multistep (eta=0)
 * out_ref_ms.bin is produced by native/tests/tools/gen_j2_multistep_ref.py,
 * which calls ComfyUI's own res_multistep() on the same tensors.  res_multistep
 * is second order, so it deliberately does not reproduce out_ref.bin.
 */
#include "lcat_sampler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 16
#define SIGMA_COUNT 5

static int read_f32(const char *dir, const char *name, float *dst, size_t n) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("MISSING %s\n", path); return 0; }
    size_t got = fread(dst, sizeof(float), n, f);
    fclose(f);
    if (got != n) { printf("SHORT %s\n", path); return 0; }
    return 1;
}

static int predict_velocity(const lcat_f32_tensor *x, float sigma,
                            lcat_f32_tensor *out, void *user,
                            char *error, size_t error_size) {
    (void)user;
    size_t n = (size_t)x->shape[0] * (size_t)x->shape[1];
    memset(out, 0, sizeof(*out));
    out->ndim = x->ndim;
    out->shape[0] = x->shape[0];
    out->shape[1] = x->shape[1];
    out->data = (float *)malloc(n * sizeof(float));
    if (!out->data) {
        if (error && error_size) snprintf(error, error_size, "predict: OOM");
        return 0;
    }
    for (size_t i = 0; i < n; ++i)
        out->data[i] = 0.25f * x->data[i] + 0.01f * sigma;
    return 1;
}

static int compare(const char *label, const float *got, const float *ref,
                   size_t n) {
    double mx = 0.0, ss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        if (fabs(d) > mx) mx = fabs(d);
        ss += d * d;
    }
    printf("%-12s n=%zu max=%.4e rms=%.4e %s\n", label, n, mx,
           sqrt(ss / (double)n), mx <= 2e-5 ? "OK" : "FAIL");
    return mx <= 2e-5;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dir = getenv("LCAT_J2_REF");
    if (!dir || !*dir) dir = "D:/AI/convert/digitalhuman/work/j2";
    float noise_data[N], latent_data[N], sig[SIGMA_COUNT];
    float ref_euler[N], ref_ms[N];
    if (!read_f32(dir, "noise", noise_data, N) ||
        !read_f32(dir, "latent", latent_data, N) ||
        !read_f32(dir, "sigmas1", sig, SIGMA_COUNT) ||
        !read_f32(dir, "out_ref", ref_euler, N) ||
        !read_f32(dir, "out_ref_ms", ref_ms, N)) return 1;

    lcat_f32_tensor noise = {0}, latent = {0}, out = {0};
    noise.ndim = latent.ndim = 2;
    noise.shape[0] = latent.shape[0] = 2;
    noise.shape[1] = latent.shape[1] = 8;
    noise.data = noise_data;
    latent.data = latent_data;

    char error[512] = {0};
    lcat_euler_options opts = {1, NULL, NULL};
    int pass = 1;

    /* 1. First-order path, still bit-identical to the Euler reference. */
    if (!lcat_sample_euler(sig, SIGMA_COUNT, &noise, &latent, &opts,
                           predict_velocity, NULL, &out, error, sizeof(error))) {
        printf("sample_euler failed: %s\n", error);
        return 1;
    }
    if (out.ndim != 2 || out.shape[0] != 2 || out.shape[1] != 8) {
        printf("euler: bad output shape\n");
        pass = 0;
    }
    pass &= compare("euler", out.data, ref_euler, N);
    lcat_f32_free(&out);

    /* 2. Second-order path against ComfyUI's res_multistep. */
    memset(&out, 0, sizeof(out));
    if (!lcat_sample_res_multistep(sig, SIGMA_COUNT, &noise, &latent, &opts,
                                   predict_velocity, NULL, &out,
                                   error, sizeof(error))) {
        printf("sample_res_multistep failed: %s\n", error);
        return 1;
    }
    pass &= compare("multistep", out.data, ref_ms, N);

    /* 3. The dispatcher inside sample_opsd4 must pick the sampler named by
     *    LCAT_SAMPLER (multistep unless pinned to euler) and agree with the
     *    low-level call it forwards to. */
    lcat_f32_tensor opsd = {0};
    memset(error, 0, sizeof(error));
    if (!lcat_sample_opsd4(&noise, &latent, predict_velocity, NULL, &opsd,
                           error, sizeof(error))) {
        printf("sample_opsd4 failed: %s\n", error);
        lcat_f32_free(&out);
        return 1;
    }
    const int want_ms = lcat_sampler_use_multistep();
    pass &= compare(want_ms ? "opsd4->ms" : "opsd4->euler",
                    opsd.data, want_ms ? ref_ms : ref_euler, N);
    printf("dispatcher  LCAT_SAMPLER selects %s\n",
           want_ms ? "res_multistep" : "euler");

    lcat_f32_free(&out);
    lcat_f32_free(&opsd);
    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    return pass ? 0 : 1;
}
