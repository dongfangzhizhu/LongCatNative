/* K2: CPU and GPU Wan VAE Conv3d/RMSNorm against PyTorch F32 references. */
#include "lcat_cuda.h"
#include "lcat_vae_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *name;
    lcat_conv3d_desc desc;
    int in_t, in_h, in_w;
    int out_t, out_h, out_w;
} conv_case;

static int read_f32(const char *dir, const char *name, float *dst, size_t n) {
    char path[512];
    FILE *f;
    size_t got;
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    f = fopen(path, "rb");
    if (!f) { printf("MISSING %s\n", path); return 0; }
    got = fread(dst, sizeof(float), n, f);
    fclose(f);
    if (got != n) { printf("SHORT %s\n", path); return 0; }
    return 1;
}

static int compare(const char *label, const float *got, const float *ref,
                   size_t n, double tol) {
    double mx = 0.0, ss = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        if (fabs(d) > mx) mx = fabs(d);
        ss += d * d;
    }
    printf("%-14s n=%zu max=%.4e rms=%.4e %s\n",
           label, n, mx, sqrt(ss / (double)n), mx <= tol ? "OK" : "FAIL");
    return mx <= tol;
}

int main(void) {
    const char *dir = getenv("LCAT_K2_REF");
    if (!dir || !*dir) dir = "D:/AI/convert/digitalhuman/work/k2";
    setvbuf(stdout, NULL, _IONBF, 0);

    static const conv_case cases[3] = {
        {"conv_res",  {3, 4, 3, 3, 3, 1, 1, 1, 2, 1}, 5, 6, 7, 5, 6, 7},
        {"conv_time", {4, 8, 3, 1, 1, 2, 1, 1, 2, 0}, 5, 6, 7, 3, 6, 7},
        {"conv_point",{4, 6, 1, 1, 1, 1, 1, 1, 0, 0}, 5, 6, 7, 5, 6, 7},
    };
    const double tol = 2e-5;
    int pass = 1;
    int gpu = lcat_cuda_build_enabled() && lcat_cuda_runtime_available();
    printf("K2 CUDA build=%d runtime=%d\n",
           lcat_cuda_build_enabled(), lcat_cuda_runtime_available());

    for (int ci = 0; ci < 3; ++ci) {
        const conv_case *c = &cases[ci];
        size_t xn = (size_t)c->desc.in_channels * c->in_t * c->in_h * c->in_w;
        size_t wn = (size_t)c->desc.out_channels * c->desc.in_channels *
                    c->desc.kernel_t * c->desc.kernel_h * c->desc.kernel_w;
        size_t bn = (size_t)c->desc.out_channels;
        size_t on = (size_t)c->out_t * c->out_h * c->out_w * c->desc.out_channels;
        float *x = (float *)malloc(xn * sizeof(float));
        float *w = (float *)malloc(wn * sizeof(float));
        float *b = (float *)malloc(bn * sizeof(float));
        float *ref = (float *)malloc(on * sizeof(float));
        float *cpu = (float *)malloc(on * sizeof(float));
        float *device = gpu ? (float *)malloc(on * sizeof(float)) : NULL;
        char name[64], error[512] = {0};

        if (!x || !w || !b || !ref || !cpu || (gpu && !device)) {
            printf("OOM %s\n", c->name);
            free(x); free(w); free(b); free(ref); free(cpu); free(device);
            return 1;
        }
        snprintf(name, sizeof(name), "%s_x", c->name);
        int ok = read_f32(dir, name, x, xn);
        snprintf(name, sizeof(name), "%s_w", c->name);
        ok = ok && read_f32(dir, name, w, wn);
        snprintf(name, sizeof(name), "%s_b", c->name);
        ok = ok && read_f32(dir, name, b, bn);
        snprintf(name, sizeof(name), "%s_ref", c->name);
        ok = ok && read_f32(dir, name, ref, on);
        if (!ok) {
            free(x); free(w); free(b); free(ref); free(cpu); free(device);
            return 1;
        }

        error[0] = 0;
        int okcpu = lcat_vae_conv3d_f32(&c->desc, c->in_t, c->in_h, c->in_w,
                                          x, w, b, cpu, error, sizeof(error));
        if (!okcpu) {
            printf("%s CPU failed: %s\n", c->name, error);
            pass = 0;
        } else {
            snprintf(name, sizeof(name), "%s cpu", c->name);
            pass &= compare(name, cpu, ref, on, tol);
        }
        if (gpu) {
            int okgpu = lcat_cuda_vae_conv3d_f32(&c->desc, c->in_t, c->in_h,
                                                  c->in_w, x, w, b, device);
            if (!okgpu) {
                printf("%s GPU failed: %s\n", c->name, lcat_cuda_last_error());
                pass = 0;
            } else {
                snprintf(name, sizeof(name), "%s gpu", c->name);
                pass &= compare(name, device, ref, on, tol);
            }
        }
        free(x); free(w); free(b); free(ref); free(cpu); free(device);
    }

    const int channels = 8, frames = 5, height = 6, width = 7;
    const size_t xn = (size_t)channels * frames * height * width;
    float *x = (float *)malloc(xn * sizeof(float));
    float *gamma = (float *)malloc(channels * sizeof(float));
    float *ref = (float *)malloc(xn * sizeof(float));
    float *cpu = (float *)malloc(xn * sizeof(float));
    float *device = gpu ? (float *)malloc(xn * sizeof(float)) : NULL;
    if (!x || !gamma || !ref || !cpu || (gpu && !device)) return 1;
    if (!read_f32(dir, "rms_x", x, xn) ||
        !read_f32(dir, "rms_gamma", gamma, channels) ||
        !read_f32(dir, "rms_ref", ref, xn)) return 1;

    char error[512] = {0};
    if (!lcat_vae_rms_norm_f32(x, gamma, channels, frames, height, width,
                               1e-12f, cpu, error, sizeof(error))) {
        printf("rms CPU failed: %s\n", error);
        pass = 0;
    } else {
        pass &= compare("rms cpu", cpu, ref, xn, tol);
    }
    if (gpu) {
        if (!lcat_cuda_vae_rms_norm_f32(x, gamma, channels, frames, height,
                                        width, 1e-12f, device)) {
            printf("rms GPU failed: %s\n", lcat_cuda_last_error());
            pass = 0;
        } else {
            pass &= compare("rms gpu", device, ref, xn, tol);
        }
    }
    free(x); free(gamma); free(ref); free(cpu); free(device);

    /* M8c: VAE spatial self-attention, host reference vs device. */
    {
        const int ac = 8, at = 3, ah = 2, aw = 2;
        const int atok = ah * aw;
        const size_t qn = (size_t)3 * ac * at * atok;
        const size_t on = (size_t)ac * at * atok;
        float *qkv = (float *)malloc(qn * sizeof(float));
        float *href = (float *)malloc(on * sizeof(float));
        float *hgot = (float *)malloc(on * sizeof(float));
        float *dgot = gpu ? (float *)malloc(on * sizeof(float)) : NULL;
        if (!qkv || !href || !hgot || (gpu && !dgot)) return 1;
        for (size_t i = 0; i < qn; ++i)
            qkv[i] = (float)((int)(i * 37 % 29) - 14) * 0.05f;

        const float sc = 1.0f / sqrtf((float)ac);
        for (int f = 0; f < at; ++f) {
            for (int i = 0; i < atok; ++i) {
                double probs[16], mx = -1e30, sum = 0.0;
                for (int j = 0; j < atok; ++j) {
                    double dot = 0.0;
                    for (int ch = 0; ch < ac; ++ch)
                        dot += (double)qkv[(size_t)ch * at * atok +
                                           (size_t)f * atok + i] *
                               (double)qkv[(size_t)(ac + ch) * at * atok +
                                           (size_t)f * atok + j];
                    probs[j] = dot * sc;
                    if (probs[j] > mx) mx = probs[j];
                }
                for (int j = 0; j < atok; ++j) {
                    probs[j] = exp(probs[j] - mx);
                    sum += probs[j];
                }
                for (int ch = 0; ch < ac; ++ch) {
                    double acc = 0.0;
                    for (int j = 0; j < atok; ++j)
                        acc += probs[j] / sum *
                               (double)qkv[(size_t)(2 * ac + ch) * at * atok +
                                           (size_t)f * atok + j];
                    href[(size_t)ch * at * atok + (size_t)f * atok + i] =
                        (float)acc;
                }
            }
        }
        if (gpu) {
            if (!lcat_cuda_vae_attention_f32(qkv, ac, at, atok, dgot)) {
                printf("attn GPU failed: %s\n", lcat_cuda_last_error());
                pass = 0;
            } else {
                pass &= compare("attn gpu", dgot, href, on, 1e-5);
                /* the host path must reproduce its own reference too, so a
                 * mismatch is attributable to one side only */
                if (!lcat_cuda_vae_attention_f32(qkv, ac, at, atok, hgot)) {
                    pass = 0;
                } else {
                    pass &= compare("attn rerun", hgot, dgot, on, 0.0);
                }
            }
        }
        free(qkv); free(href); free(hgot); free(dgot);
    }

    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    return pass ? 0 : 1;
}
