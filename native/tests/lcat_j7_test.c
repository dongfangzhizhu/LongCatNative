/* J7: compare per-step ComfyUI sampler logs with the native Euler hook. */
#include "lcat_sampler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 16
#define MAX_STEPS 8

typedef struct {
    int count;
    int n;
    float sigma[MAX_STEPS];
    float x[MAX_STEPS][N];
    float v[MAX_STEPS][N];
} ref_log;

typedef struct {
    const char *name;
    const ref_log *ref;
    int steps;
    int fail;
    double max_sigma;
    double max_x;
    double max_v;
} check_ctx;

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

static int read_log(const char *dir, const char *name, ref_log *log) {
    char path[512], tag[16];
    FILE *f;

    memset(log, 0, sizeof(*log));
    snprintf(path, sizeof(path), "%s/%s.txt", dir, name);
    f = fopen(path, "r");
    if (!f) { printf("MISSING %s\n", path); return 0; }
    if (fscanf(f, " STEPS %d %d", &log->count, &log->n) != 2 ||
        log->count < 1 || log->count > MAX_STEPS || log->n != N) {
        printf("BAD HEADER %s\n", path);
        fclose(f);
        return 0;
    }
    for (int s = 0; s < log->count; ++s) {
        int step = -1;
        if (fscanf(f, " STEP %d %f", &step, &log->sigma[s]) != 2 ||
            step != s) {
            printf("BAD STEP %s (%d)\n", path, s);
            fclose(f);
            return 0;
        }
        if (fscanf(f, " %15s", tag) != 1 || strcmp(tag, "X") != 0) {
            printf("BAD X TAG %s (%d)\n", path, s);
            fclose(f);
            return 0;
        }
        for (int i = 0; i < N; ++i) {
            if (fscanf(f, "%f", &log->x[s][i]) != 1) {
                printf("BAD X DATA %s (%d)\n", path, s);
                fclose(f);
                return 0;
            }
        }
        if (fscanf(f, " %15s", tag) != 1 || strcmp(tag, "V") != 0) {
            printf("BAD V TAG %s (%d)\n", path, s);
            fclose(f);
            return 0;
        }
        for (int i = 0; i < N; ++i) {
            if (fscanf(f, "%f", &log->v[s][i]) != 1) {
                printf("BAD V DATA %s (%d)\n", path, s);
                fclose(f);
                return 0;
            }
        }
    }
    fclose(f);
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
    check_ctx *ctx = (check_ctx *)user;
    const ref_log *ref = ctx->ref;
    (void)sigma_next;
    (void)error;
    (void)error_size;

    if (step < 0 || step >= ref->count || !x || !x->data ||
        !velocity || !velocity->data ||
        (size_t)x->shape[0] * (size_t)x->shape[1] != (size_t)N) {
        ctx->fail = 1;
        return 1;
    }

    ++ctx->steps;
    double ds = fabs((double)sigma - (double)ref->sigma[step]);
    if (ds > ctx->max_sigma) ctx->max_sigma = ds;
    for (int i = 0; i < N; ++i) {
        double dx = fabs((double)x->data[i] - (double)ref->x[step][i]);
        double dv = fabs((double)velocity->data[i] - (double)ref->v[step][i]);
        if (dx > ctx->max_x) ctx->max_x = dx;
        if (dv > ctx->max_v) ctx->max_v = dv;
    }
    return 1;
}

static int report(check_ctx *ctx, int observed_steps) {
    int ok = !ctx->fail && observed_steps == ctx->ref->count &&
             ctx->max_sigma <= 1e-5 &&
             ctx->max_x <= 2e-6 && ctx->max_v <= 2e-6;
    printf("%-4s steps=%d/%d sigma=%.4e x=%.4e v=%.4e %s\n",
           ctx->name, observed_steps, ctx->ref->count,
           ctx->max_sigma, ctx->max_x, ctx->max_v, ok ? "OK" : "FAIL");
    return ok;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dir = getenv("LCAT_J7_REF");
    if (!dir || !*dir) dir = "D:/AI/convert/digitalhuman/work/j7";

    float noise_data[N], latent_data[N];
    ref_log opsd_ref, dmd_ref;
    if (!read_f32(dir, "noise", noise_data, N) ||
        !read_f32(dir, "latent", latent_data, N) ||
        !read_log(dir, "opsd", &opsd_ref) ||
        !read_log(dir, "dmd", &dmd_ref)) return 1;

    lcat_f32_tensor noise = {0}, latent = {0};
    noise.ndim = latent.ndim = 2;
    noise.shape[0] = latent.shape[0] = 2;
    noise.shape[1] = latent.shape[1] = 8;
    noise.data = noise_data;
    latent.data = latent_data;

    char error[512] = {0};
    float *all = NULL, *s1 = NULL, *s2 = NULL;
    int count = 0, n1 = 0, n2 = 0;
    if (!lcat_sigma_simple(8, &all, &count, error, sizeof(error)) ||
        !lcat_sigma_split(all, count, 4, &s1, &n1, &s2, &n2,
                          error, sizeof(error))) {
        printf("sigma setup failed: %s\n", error);
        lcat_sigma_free(all); lcat_sigma_free(s1); lcat_sigma_free(s2);
        return 1;
    }

    check_ctx c1 = {"opsd", &opsd_ref, 0, 0.0, 0.0, 0.0};
    check_ctx c2 = {"dmd", &dmd_ref, 0, 0.0, 0.0, 0.0};
    lcat_euler_options o1 = {1, record_step, &c1};
    lcat_euler_options o2 = {0, record_step, &c2};
    lcat_f32_tensor out1 = {0}, out2 = {0};

    int ok1 = lcat_sample_euler(s1, n1, &noise, &latent, &o1,
                                predict_velocity, NULL, &out1,
                                error, sizeof(error));
    if (!ok1) {
        printf("opsd Euler failed: %s\n", error);
        lcat_f32_free(&out1);
    }
    int ok2 = lcat_sample_euler(s2, n2, NULL, &latent, &o2,
                                predict_velocity, NULL, &out2,
                                error, sizeof(error));
    if (!ok2) {
        printf("dmd Euler failed: %s\n", error);
        lcat_f32_free(&out2);
    }

    int pass = 1;
    if (ok1) pass &= report(&c1, c1.steps);
    else pass = 0;
    if (ok2) pass &= report(&c2, c2.steps);
    else pass = 0;

    lcat_sigma_free(all); lcat_sigma_free(s1); lcat_sigma_free(s2);
    lcat_f32_free(&out1);
    lcat_f32_free(&out2);
    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    return pass ? 0 : 1;
}
