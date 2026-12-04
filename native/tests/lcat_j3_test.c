/* J3: DMD 4-step sampling against ComfyUI's k-diffusion sampler.
 *
 * out_ref.bin    == comfy sample_euler (eta=0)      -> LCAT_SAMPLER=euler
 * out_ref_ms.bin == comfy res_multistep (eta=0)     -> the default path
 * Both are produced by native/tests/tools/gen_j2_multistep_ref.py --stage dmd
 * (or by the older Euler dump for the first one).  The test follows whichever
 * sampler LCAT_SAMPLER selects, so it pins parity for the active integrator
 * instead of assuming Euler.
 */
#include "lcat_sampler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 16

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

static int compare(const float *got, const float *ref, size_t n) {
    double mx = 0.0, ss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        if (fabs(d) > mx) mx = fabs(d);
        ss += d * d;
    }
    printf("dmd4        n=%zu max=%.4e rms=%.4e %s\n", n, mx,
           sqrt(ss / (double)n), mx <= 2e-5 ? "OK" : "FAIL");
    return mx <= 2e-5;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dir = getenv("LCAT_J3_REF");
    if (!dir || !*dir) dir = "D:/AI/convert/digitalhuman/work/j3";
    float latent_data[N], ref[N];
    const int want_ms = lcat_sampler_use_multistep();
    if (!read_f32(dir, "latent", latent_data, N) ||
        !read_f32(dir, want_ms ? "out_ref_ms" : "out_ref", ref, N)) return 1;
    printf("reference   %s (%s)\n", want_ms ? "res_multistep" : "euler",
           want_ms ? "out_ref_ms.bin" : "out_ref.bin");

    lcat_f32_tensor latent = {0}, out = {0};
    latent.ndim = 2;
    latent.shape[0] = 2;
    latent.shape[1] = 8;
    latent.data = latent_data;

    char error[512] = {0};
    int ok = lcat_sample_dmd4(&latent, predict_velocity, NULL,
                              &out, error, sizeof(error));
    if (!ok) { printf("sample_dmd4 failed: %s\n", error); return 1; }
    int shape_ok = out.ndim == 2 && out.shape[0] == 2 && out.shape[1] == 8;
    int pass = shape_ok && compare(out.data, ref, N);
    if (!shape_ok) printf("bad output shape\n");
    lcat_f32_free(&out);
    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    return pass ? 0 : 1;
}
