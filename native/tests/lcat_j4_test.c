/* J4: generic Euler sampler reproduces J2/J3 and exposes per-step logs. */
#include "lcat_sampler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 16

static const float S1[5] = {1.0f, 0.98f, 0.95454544f, 0.92105263f, 0.875f};
static const float S2[5] = {0.875f, 0.80769229f, 0.7f, 0.5f, 0.0f};

typedef struct {
    int count;
    const float *expected;
    int fail;
} step_log;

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

static int record_step(int step, float sigma, float sigma_next,
                       const lcat_f32_tensor *x,
                       const lcat_f32_tensor *velocity,
                       void *user, char *error, size_t error_size) {
    step_log *log = (step_log *)user;
    (void)x;
    (void)sigma_next;
    (void)error;
    (void)error_size;
    if (!velocity || !velocity->data ||
        step != log->count ||
        fabsf(sigma - log->expected[step]) > 1e-6f) {
        log->fail = 1;
        return 0;
    }
    ++log->count;
    return 1;
}

static int compare(const char *label, const float *got, const float *ref, size_t n) {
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
    const char *j2 = getenv("LCAT_J2_REF");
    if (!j2 || !*j2) j2 = "D:/AI/convert/digitalhuman/work/j2";
    const char *j3 = getenv("LCAT_J3_REF");
    if (!j3 || !*j3) j3 = "D:/AI/convert/digitalhuman/work/j3";

    float noise_data[N], latent_data[N], ref2[N], ref3[N];
    if (!read_f32(j2, "noise", noise_data, N) ||
        !read_f32(j2, "latent", latent_data, N) ||
        !read_f32(j2, "out_ref", ref2, N) ||
        !read_f32(j3, "out_ref", ref3, N)) return 1;

    lcat_f32_tensor noise = {0}, latent = {0};
    noise.ndim = latent.ndim = 2;
    noise.shape[0] = latent.shape[0] = 2;
    noise.shape[1] = latent.shape[1] = 8;
    noise.data = noise_data;
    latent.data = latent_data;

    char error[512] = {0};
    lcat_f32_tensor out2 = {0}, out3 = {0};
    step_log log1 = {0, S1, 0}, log2 = {0, S2, 0};
    lcat_euler_options o1 = {1, record_step, &log1};
    lcat_euler_options o2 = {0, record_step, &log2};

    int ok2 = lcat_sample_euler(S1, 5, &noise, &latent, &o1,
                                predict_velocity, NULL, &out2,
                                error, sizeof(error));
    if (!ok2) { printf("opsd generic failed: %s\n", error); return 1; }
    int ok3 = lcat_sample_euler(S2, 5, NULL, &latent, &o2,
                                predict_velocity, NULL, &out3,
                                error, sizeof(error));
    if (!ok3) { printf("dmd generic failed: %s\n", error); return 1; }

    int pass = 1;
    pass &= compare("euler-opsd", out2.data, ref2, N);
    pass &= compare("euler-dmd", out3.data, ref3, N);
    if (log1.fail || log1.count != 4) {
        printf("opsd step log FAIL (count=%d, fail=%d)\n", log1.count, log1.fail);
        pass = 0;
    } else {
        printf("opsd step log  count=4 OK\n");
    }
    if (log2.fail || log2.count != 4) {
        printf("dmd step log FAIL (count=%d, fail=%d)\n", log2.count, log2.fail);
        pass = 0;
    } else {
        printf("dmd step log  count=4 OK\n");
    }

    lcat_f32_free(&out2);
    lcat_f32_free(&out3);
    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    return pass ? 0 : 1;
}
