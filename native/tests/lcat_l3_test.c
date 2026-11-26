/* L3: MuseTalk 1.5 UNet vs diffusers F32 reference. */
#include "lcat_musetalk.h"
#include "lcat_cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int compare(const float *got, const float *ref, size_t n,
                   const char *tag, double max_limit) {
    double dot = 0.0, ng = 0.0, nr = 0.0, se = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - ref[i];
        double a = fabs(d);
        if (a > max_abs) max_abs = a;
        se += d * d;
        dot += (double)got[i] * ref[i];
        ng += (double)got[i] * got[i];
        nr += (double)ref[i] * ref[i];
    }
    double rms = sqrt(se / n);
    double cos = dot / (sqrt(ng) * sqrt(nr) + 1e-30);
    printf("  %s: n=%zu max=%.6e rms=%.6e cos=%.9f\n", tag, n, max_abs, rms, cos);
    int pass = max_abs <= max_limit && cos >= 0.999;
    printf("    %s (max<=%.1e, cos>=0.999)\n", pass ? "OK" : "FAIL", max_limit);
    return pass;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dir = getenv("LCAT_L3_REF");
    if (!dir || !*dir) dir = "D:/AI/convert/digitalhuman/work/l3";
    const char *model = getenv("LCAT_MT_MODEL");
    if (!model || !*model)
        model = "C:/AI_Models/MuseTalk/musetalkV15/unet.safetensors";
    if (!lcat_cuda_runtime_available()) {
        printf("SKIP: L3 UNet F32 test needs a CUDA build; CPU graph is available "
               "but too slow for the 850M-parameter reference frame\n");
        return 0;
    }

    char path[600];
    const size_t sample_n = (size_t)LCAT_MT_IN_CHANNELS *
                            LCAT_MT_LATENT_SIZE * LCAT_MT_LATENT_SIZE;
    const size_t audio_n = (size_t)LCAT_MT_AUDIO_TOKENS * LCAT_MT_AUDIO_DIM;
    const size_t out_n = (size_t)LCAT_MT_OUT_CHANNELS *
                         LCAT_MT_LATENT_SIZE * LCAT_MT_LATENT_SIZE;
    float *sample = (float *)malloc(sample_n * sizeof(float));
    float *audio = (float *)malloc(audio_n * sizeof(float));
    float *ref0 = (float *)malloc(out_n * sizeof(float));
    float *ref100 = (float *)malloc(out_n * sizeof(float));
    if (!sample || !audio || !ref0 || !ref100) { printf("OOM reference buffers\n"); return 1; }
#define LOAD(tag, dst, bytes) do {                                            \
        snprintf(path, sizeof(path), "%s/%s.bin", dir, tag);                  \
        FILE *fp = fopen(path, "rb");                                          \
        if (!fp) { printf("MISSING %s\n", path); return 1; }                   \
        size_t got = fread(dst, 1, bytes, fp);                                 \
        fclose(fp);                                                            \
        if (got != (bytes)) { printf("SHORT %s\n", path); return 1; }          \
    } while (0)
    LOAD("sample", sample, sample_n * sizeof(float));
    LOAD("audio", audio, audio_n * sizeof(float));
    LOAD("ref_t0", ref0, out_n * sizeof(float));
    LOAD("ref_t100", ref100, out_n * sizeof(float));
#undef LOAD

    char error[512];
    lcat_musetalk_model *m = lcat_musetalk_load(model, error, sizeof(error));
    if (!m) { printf("model load failed: %s\n", error); return 1; }
    printf("L3 UNet model loaded: %s\n", model);

    int pass = 1;
    const int timesteps[2] = {0, 100};
    const float *refs[2] = {ref0, ref100};
    for (int i = 0; i < 2; ++i) {
        lcat_f32_tensor out = {0};
        if (!lcat_musetalk_unet_forward(m, sample, audio, 1,
                                        LCAT_MT_LATENT_SIZE, LCAT_MT_LATENT_SIZE,
                                        timesteps[i], &out, error, sizeof(error))) {
            printf("UNet t=%d failed: %s\n", timesteps[i], error);
            pass = 0;
            break;
        }
        if (out.ndim != 4 || out.shape[1] != LCAT_MT_OUT_CHANNELS ||
            out.shape[2] != LCAT_MT_LATENT_SIZE || out.shape[3] != LCAT_MT_LATENT_SIZE) {
            printf("BAD OUTPUT SHAPE t=%d\n", timesteps[i]);
            lcat_f32_free(&out);
            pass = 0;
            break;
        }
        char tag[64];
        snprintf(tag, sizeof(tag), "unet t=%d", timesteps[i]);
        if (!compare(out.data, refs[i], out_n, tag, 5e-3)) pass = 0;
        lcat_f32_free(&out);
    }

    free(sample); free(audio); free(ref0); free(ref100);
    lcat_musetalk_free(m);
    printf("%s\n", pass ? "[OK] musetalk unet suite passed" : "[FAIL] musetalk unet suite failed");
    return pass ? 0 : 1;
}
