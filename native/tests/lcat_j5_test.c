/* J5: rank-128 LoRA module table and bypass delta against real weights. */
#include "lcat_lora.h"
#include "lcat_cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROWS 2
#define DIM 4096
#define N (ROWS * DIM)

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

static int compare(const char *label, const float *got, const float *ref, size_t n) {
    double mx = 0.0, ss = 0.0, ref_max = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        double a = fabs((double)ref[i]);
        if (d > mx) mx = d;
        if (a > ref_max) ref_max = a;
        ss += d * d;
    }
    double tol = 2e-4 + 2e-4 * ref_max;
    printf("%-12s n=%zu max=%.4e rms=%.4e tol=%.4e %s\n", label, n, mx,
           sqrt(ss / (double)n), tol, mx <= tol ? "OK" : "FAIL");
    return mx <= tol;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dir = getenv("LCAT_J5_REF");
    if (!dir || !*dir) dir = "D:/AI/convert/digitalhuman/work/j5";
    const char *dmd = getenv("LCAT_J5_DMD");
    if (!dmd || !*dmd)
        dmd = "C:/AI_Models/LongCat/loras/longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors";
    const char *opsd = getenv("LCAT_J5_OPSD");
    if (!opsd || !*opsd)
        opsd = "C:/AI_Models/LongCat/loras/longcat-avatar-1.6_opsd_lora_rank128_bf16.safetensors";

    float *x = (float *)malloc(N * sizeof(float));
    float *ref_dmd = (float *)malloc(N * sizeof(float));
    float *ref_opsd = (float *)malloc(N * sizeof(float));
    if (!x || !ref_dmd || !ref_opsd) return 1;
    if (!read_f32(dir, "x", x, N) ||
        !read_f32(dir, "delta_dmd", ref_dmd, N) ||
        !read_f32(dir, "delta_opsd", ref_opsd, N)) return 1;

    lcat_lora_ctx ctx;
    char error[512] = {0};
    if (!lcat_lora_init(&ctx, dmd, opsd, error, sizeof(error))) {
        printf("lora_init failed: %s\n", error);
        return 1;
    }
    if (!lcat_lora_set_active(&ctx, LCAT_LORA_DMD, 1.0f, error, sizeof(error))) {
        printf("lora_set_active failed: %s\n", error);
        lcat_lora_free(&ctx);
        return 1;
    }

    int pass = 1;
    for (int a = 0; a < LCAT_LORA_ADAPTER_COUNT; ++a) {
        int count = 0;
        for (int l = 0; l < LCAT_LORA_LAYERS; ++l)
            for (int m = 0; m < LCAT_LORA_MODULE_COUNT; ++m)
                count += ctx.adapters[a].modules[l * LCAT_LORA_MODULE_COUNT + m].present;
        printf("adapter%d      modules=%d %s\n", a, count,
               count == LCAT_LORA_LAYERS * LCAT_LORA_MODULE_COUNT ? "OK" : "FAIL");
        pass &= count == LCAT_LORA_LAYERS * LCAT_LORA_MODULE_COUNT;
    }

    const lcat_lora_module *m =
        lcat_lora_find_module(&ctx, 0, LCAT_LORA_SELF_ATTN_Q);
    if (!m) {
        printf("module lookup FAIL\n");
        pass = 0;
    } else {
        printf("module         %s alpha=%.1f rank=%d in=%llu out=%llu %s\n",
               m->name, m->alpha, m->rank,
               (unsigned long long)m->in_dim, (unsigned long long)m->out_dim,
               (m->rank == LCAT_LORA_RANK && m->in_dim == DIM &&
                m->out_dim == DIM && fabsf(m->alpha - 64.0f) < 1e-3f) ? "OK" : "FAIL");
        pass &= m->rank == LCAT_LORA_RANK && m->in_dim == DIM &&
                m->out_dim == DIM && fabsf(m->alpha - 64.0f) < 1e-3f;
    }

    lcat_f32_tensor x_t = {0}, delta = {0};
    x_t.ndim = 2; x_t.shape[0] = ROWS; x_t.shape[1] = DIM; x_t.data = x;

    if (!lcat_lora_set_active(&ctx, LCAT_LORA_DMD, 1.0f, error, sizeof(error)) ||
        !lcat_lora_delta(&ctx, 0, LCAT_LORA_SELF_ATTN_Q, &x_t, &delta,
                         error, sizeof(error))) {
        printf("dmd delta failed: %s\n", error);
        pass = 0;
    } else {
        pass &= compare("lora-dmd", delta.data, ref_dmd, N);
        lcat_f32_free(&delta);
    }

    if (!lcat_lora_set_active(&ctx, LCAT_LORA_OPSD, 0.5f, error, sizeof(error)) ||
        !lcat_lora_delta(&ctx, 0, LCAT_LORA_SELF_ATTN_Q, &x_t, &delta,
                         error, sizeof(error))) {
        printf("opsd delta failed: %s\n", error);
        pass = 0;
    } else {
        pass &= compare("lora-opsd", delta.data, ref_opsd, N);
        lcat_f32_free(&delta);
    }

    /* M8a: the DiT forward uses the device path, so it must agree with the
     * float64 host path that the reference dumps above were validated with. */
    if (lcat_cuda_runtime_available()) {
        lcat_f32_tensor gpu_delta = {0};
        if (!lcat_lora_set_active(&ctx, LCAT_LORA_DMD, 1.0f, error, sizeof(error)) ||
            !lcat_lora_delta_cuda(&ctx, 0, LCAT_LORA_SELF_ATTN_Q, &x_t,
                                  &gpu_delta, error, sizeof(error))) {
            printf("dmd delta_cuda failed: %s\n", error);
            pass = 0;
        } else {
            pass &= compare("lora-dmd-gpu", gpu_delta.data, ref_dmd, N);
            lcat_f32_free(&gpu_delta);
        }
        if (!lcat_lora_set_active(&ctx, LCAT_LORA_OPSD, 0.5f, error, sizeof(error)) ||
            !lcat_lora_delta_cuda(&ctx, 0, LCAT_LORA_SELF_ATTN_Q, &x_t,
                                  &gpu_delta, error, sizeof(error))) {
            printf("opsd delta_cuda failed: %s\n", error);
            pass = 0;
        } else {
            pass &= compare("lora-opsd-gpu", gpu_delta.data, ref_opsd, N);
            lcat_f32_free(&gpu_delta);
        }

        /* M8f: the device-resident delta used by the DiT's fused chains must
         * produce the same numbers as the host-visible delta_cuda path.  x is
         * uploaded once, out_dev starts at zero, and delta_dev accumulates
         * into it -- exactly the call shape block_two_stream uses. */
        float *d_x = lcat_cuda_dev_alloc(N);
        float *d_out = lcat_cuda_dev_alloc(N);
        float *dev_result = (float *)malloc(N * sizeof(float));
        int dev_ok = d_x && d_out && dev_result &&
                     lcat_cuda_dev_upload(d_x, x, N);
        if (dev_ok) {
            /* allocate returns uninitialised memory, so explicitly upload a
             * zero vector to make out_dev start clean. */
            for (size_t i = 0; i < N; ++i) dev_result[i] = 0.0f;
            dev_ok = lcat_cuda_dev_upload(d_out, dev_result, N);
        }
        if (dev_ok && !lcat_lora_set_active(&ctx, LCAT_LORA_DMD, 1.0f,
                                            error, sizeof(error)))
            dev_ok = 0;
        if (dev_ok &&
            !lcat_lora_delta_dev(&ctx, 0, LCAT_LORA_SELF_ATTN_Q,
                                 d_x, ROWS, d_out, error, sizeof(error))) {
            printf("dmd delta_dev failed: %s\n", error);
            dev_ok = 0;
        }
        if (dev_ok &&
            lcat_cuda_dev_download(dev_result, d_out, N))
            pass &= compare("lora-dmd-dev", dev_result, ref_dmd, N);
        else
            pass = 0;
        if (dev_ok && !lcat_lora_set_active(&ctx, LCAT_LORA_OPSD, 0.5f,
                                            error, sizeof(error)))
            dev_ok = 0;
        /* reset out_dev to zero for the second adapter */
        if (dev_ok) {
            for (size_t i = 0; i < N; ++i) dev_result[i] = 0.0f;
            dev_ok = lcat_cuda_dev_upload(d_out, dev_result, N);
        }
        if (dev_ok &&
            !lcat_lora_delta_dev(&ctx, 0, LCAT_LORA_SELF_ATTN_Q,
                                 d_x, ROWS, d_out, error, sizeof(error))) {
            printf("opsd delta_dev failed: %s\n", error);
            dev_ok = 0;
        }
        if (dev_ok &&
            lcat_cuda_dev_download(dev_result, d_out, N))
            pass &= compare("lora-opsd-dev", dev_result, ref_opsd, N);
        else
            pass = 0;
        lcat_cuda_dev_free(d_x);
        lcat_cuda_dev_free(d_out);
        free(dev_result);
    } else {
        printf("lora-*-gpu   SKIP (no CUDA runtime)\n");
    }

    lcat_lora_free(&ctx);
    free(x); free(ref_dmd); free(ref_opsd);
    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    return pass ? 0 : 1;
}
