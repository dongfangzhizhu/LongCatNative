/* I2: Whisper hidden states -> MultiTalk audio conditioning tokens. */
#include "lcat_dit_audio.h"
#include "lcat_whisper.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WH_TOKENS 1500
#define WH_DIM    1280
#define WH_LAYERS 32

static int read_f32(const char *dir, const char *name, float *dst, size_t n) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("MISSING %s\n", path); return 0; }
    size_t got = fread(dst, sizeof(float), n, f);
    fclose(f);
    if (got != n) { printf("SHORT %s got=%zu want=%zu\n", path, got, n); return 0; }
    return 1;
}

static int compare(const char *name, const float *got, const float *ref,
                   size_t n, double max_abs, double max_rms) {
    double ss = 0.0, dot = 0.0, ng = 0.0, nr = 0.0, mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        double a = fabs(d);
        if (a > mx) mx = a;
        ss += d * d;
        dot += (double)got[i] * ref[i];
        ng += (double)got[i] * got[i];
        nr += (double)ref[i] * ref[i];
    }
    double rms = sqrt(ss / (double)n);
    double cos = dot / (sqrt(ng * nr) + 1e-30);
    int ok = mx <= max_abs && rms <= max_rms && cos >= 0.99999;
    printf("%-14s n=%zu max=%.4e rms=%.4e cos=%.9f %s\n",
           name, n, mx, rms, cos, ok ? "OK" : "FAIL");
    return ok;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("I2 test start\n");
    const char *model =
        "C:/AI_Models/LongCat/diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors";
    const char *whisper_dir = getenv("LCAT_WHISPER_REF");
    if (!whisper_dir || !*whisper_dir)
        whisper_dir = "D:/AI/convert/digitalhuman/work/h7_ref";
    const char *ref_dir = getenv("LCAT_I2_REF");
    if (!ref_dir || !*ref_dir)
        ref_dir = "D:/AI/convert/digitalhuman/work/h7_ref_i2";
    int start = 0, frames = 9;
    const char *env = getenv("LCAT_I2_START");
    if (env && *env) start = atoi(env);
    env = getenv("LCAT_I2_FRAMES");
    if (env && *env) frames = atoi(env);
    if (start < 0 || frames < 1 || start + frames > WH_TOKENS / 2) return 1;

    size_t per_layer = (size_t)WH_TOKENS * WH_DIM;
    size_t n_all = (size_t)(WH_LAYERS + 2) * per_layer;
    float *all_data = (float *)malloc(n_all * sizeof(float));
    if (!all_data) return 1;
    char name[64];
    if (!read_f32(whisper_dir, "x0", all_data, per_layer)) return 1;
    for (int i = 0; i < WH_LAYERS; ++i) {
        snprintf(name, sizeof(name), "l%d_out", i);
        if (!read_f32(whisper_dir, name, all_data + (size_t)(i + 1) * per_layer,
                      per_layer)) return 1;
    }
    if (!read_f32(whisper_dir, "final",
                  all_data + (size_t)(WH_LAYERS + 1) * per_layer, per_layer)) return 1;

    lcat_f32_tensor all = {0};
    all.ndim = 3;
    all.shape[0] = WH_LAYERS + 2;
    all.shape[1] = WH_TOKENS;
    all.shape[2] = WH_DIM;
    all.data = all_data;

    printf("loaded all_layers\n");
    lcat_f32_tensor feat = {0};
    char error[1024] = {0};
    if (!lcat_whisper_audio_features(&all, start, start + frames, &feat,
                                     error, sizeof(error))) {
        printf("audio_features failed: %s\n", error);
        free(all_data);
        return 1;
    }
    printf("features done\n");
    int pass = 1;
    int shape_ok = feat.ndim == 4 && feat.shape[0] == frames &&
                   feat.shape[1] == 5 && feat.shape[2] == 5 &&
                   feat.shape[3] == WH_DIM;
    printf("feature shape [%lld,%lld,%lld,%lld]\n",
           (long long)feat.shape[0], (long long)feat.shape[1],
           (long long)feat.shape[2], (long long)feat.shape[3]);
    size_t n_feat = (size_t)frames * 5 * 5 * WH_DIM;
    float *ref = (float *)malloc(n_feat * sizeof(float));
    if (!ref) return 1;
    if (!shape_ok || !read_f32(ref_dir, "embed_ref", ref, n_feat))
        pass = 0;
    else
        pass &= compare("features", feat.data, ref, n_feat, 1e-2, 1e-3);
    free(ref);

    /* Feed the feature tensor to the H4 projection exactly as the graph does. */
    lcat_f32_tensor raw = feat;
    raw.shape[0] = 1;
    raw.shape[1] = frames;
    raw.shape[2] = 5;
    raw.shape[3] = 5 * WH_DIM;
    printf("calling projection\n");
    lcat_f32_tensor proj = {0};
    if (!lcat_dit_audio_project(model, &raw, 1, &proj, error, sizeof(error))) {
        printf("audio_project failed: %s\n", error);
        pass = 0;
    } else {
        int proj_frames = 1 + (frames - 1) / 4;
        int proj_ok = proj.ndim == 4 && proj.shape[0] == 1 &&
                      proj.shape[1] == proj_frames && proj.shape[2] == 32 &&
                      proj.shape[3] == 768;
        printf("projection shape [%lld,%lld,%lld,%lld]\n",
               (long long)proj.shape[0], (long long)proj.shape[1],
               (long long)proj.shape[2], (long long)proj.shape[3]);
        size_t n_proj = (size_t)proj_frames * 32 * 768;
        ref = (float *)malloc(n_proj * sizeof(float));
        if (!ref || !read_f32(ref_dir, "proj_ref", ref, n_proj) || !proj_ok)
            pass = 0;
        else
            pass &= compare("projection", proj.data, ref, n_proj, 3e-2, 2e-3);
        free(ref);
        lcat_f32_free(&proj);
    }

    lcat_f32_free(&feat);
    free(all_data);
    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    return pass ? 0 : 1;
}
