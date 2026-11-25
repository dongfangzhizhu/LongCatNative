/* I3: two Whisper tracks -> projected audio tokens -> concat after. */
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

static int project_one(const char *model, const lcat_f32_tensor *feat, int frames,
                       const char *ref_dir, const char *tag, int pass) {
    lcat_f32_tensor raw = *feat;
    raw.shape[0] = 1;
    raw.shape[1] = frames;
    raw.shape[2] = 5;
    raw.shape[3] = 5 * WH_DIM;
    lcat_f32_tensor proj = {0};
    char error[1024] = {0};
    if (!lcat_dit_audio_project(model, &raw, 1, &proj, error, sizeof(error))) {
        printf("%s project failed: %s\n", tag, error);
        return 0;
    }
    int proj_frames = 1 + (frames - 1) / 4;
    int shape_ok = proj.ndim == 4 && proj.shape[0] == 1 &&
                   proj.shape[1] == proj_frames && proj.shape[2] == 32 &&
                   proj.shape[3] == 768;
    size_t n = (size_t)proj_frames * 32 * 768;
    float *ref = (float *)malloc(n * sizeof(float));
    char name[64];
    snprintf(name, sizeof(name), "proj_ref_%s", tag);
    int ok = ref && shape_ok && read_f32(ref_dir, name, ref, n) &&
             compare(name, proj.data, ref, n, 3e-2, 2e-3);
    free(ref);
    lcat_f32_free(&proj);
    return pass && ok;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *model =
        "C:/AI_Models/LongCat/diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors";
    const char *whisper_dir = getenv("LCAT_WHISPER_REF");
    if (!whisper_dir || !*whisper_dir)
        whisper_dir = "D:/AI/convert/digitalhuman/work/h7_ref";
    const char *ref_dir = getenv("LCAT_I3_REF");
    if (!ref_dir || !*ref_dir)
        ref_dir = "D:/AI/convert/digitalhuman/work/h7_ref_i3";
    int start = 0, frames = 9;
    const char *env = getenv("LCAT_I3_START");
    if (env && *env) start = atoi(env);
    env = getenv("LCAT_I3_FRAMES");
    if (env && *env) frames = atoi(env);
    if (start < 0 || frames < 1 || start + frames > WH_TOKENS / 2) return 1;

    size_t per_layer = (size_t)WH_TOKENS * WH_DIM;
    size_t n_all = (size_t)(WH_LAYERS + 2) * per_layer;
    float *all = (float *)malloc(n_all * sizeof(float));
    if (!all) return 1;
    char name[64];
    if (!read_f32(whisper_dir, "x0", all, per_layer)) return 1;
    for (int i = 0; i < WH_LAYERS; ++i) {
        snprintf(name, sizeof(name), "l%d_out", i);
        if (!read_f32(whisper_dir, name, all + (size_t)(i + 1) * per_layer,
                      per_layer)) return 1;
    }
    if (!read_f32(whisper_dir, "final",
                  all + (size_t)(WH_LAYERS + 1) * per_layer, per_layer)) return 1;

    lcat_f32_tensor hidden = {0};
    hidden.ndim = 3;
    hidden.shape[0] = WH_LAYERS + 2;
    hidden.shape[1] = WH_TOKENS;
    hidden.shape[2] = WH_DIM;
    hidden.data = all;

    char error[1024] = {0};
    lcat_f32_tensor feat1 = {0}, feat2 = {0};
    if (!lcat_whisper_audio_features(&hidden, start, start + frames, &feat1,
                                     error, sizeof(error))) {
        printf("speaker 1 features failed: %s\n", error);
        free(all);
        return 1;
    }
    for (size_t i = 0; i < n_all; ++i) all[i] *= 0.5f;
    if (!lcat_whisper_audio_features(&hidden, start, start + frames, &feat2,
                                     error, sizeof(error))) {
        printf("speaker 2 features failed: %s\n", error);
        lcat_f32_free(&feat1); free(all);
        return 1;
    }

    int pass = 1;
    size_t n_feat = (size_t)frames * 5 * 5 * WH_DIM;
    for (int s = 1; s <= 2; ++s) {
        float *ref = (float *)malloc(n_feat * sizeof(float));
        snprintf(name, sizeof(name), "embed_ref_s%d", s);
        if (!ref || !read_f32(ref_dir, name, ref, n_feat)) pass = 0;
        else pass &= compare(name, (s == 1 ? feat1.data : feat2.data), ref,
                             n_feat, 1e-2, 1e-3);
        free(ref);
    }

    pass = project_one(model, &feat1, frames, ref_dir, "s1", pass);
    pass = project_one(model, &feat2, frames, ref_dir, "s2", pass);

    lcat_f32_tensor p1 = {0}, p2 = {0}, concat = {0};
    char p1name[512], p2name[512], cname[512];
    snprintf(p1name, sizeof(p1name), "%s/proj_ref_s1.bin", ref_dir);
    snprintf(p2name, sizeof(p2name), "%s/proj_ref_s2.bin", ref_dir);
    snprintf(cname, sizeof(cname), "%s/concat_ref.bin", ref_dir);
    FILE *f1 = fopen(p1name, "rb"), *f2 = fopen(p2name, "rb");
    if (!f1 || !f2) pass = 0;
    else {
        int proj_frames = 1 + (frames - 1) / 4;
        size_t n = (size_t)proj_frames * 32 * 768;
        p1.ndim = p2.ndim = 4;
        p1.shape[0] = p2.shape[0] = 1;
        p1.shape[1] = p2.shape[1] = proj_frames;
        p1.shape[2] = p2.shape[2] = 32;
        p1.shape[3] = p2.shape[3] = 768;
        p1.data = (float *)malloc(n * sizeof(float));
        p2.data = (float *)malloc(n * sizeof(float));
        if (!p1.data || !p2.data ||
            fread(p1.data, sizeof(float), n, f1) != n ||
            fread(p2.data, sizeof(float), n, f2) != n) pass = 0;
    }
    if (f1) fclose(f1);
    if (f2) fclose(f2);

    if (p1.data && p2.data &&
        lcat_audio_concat_after(&p1, &p2, &concat, error, sizeof(error))) {
        int proj_frames = 1 + (frames - 1) / 4;
        int shape_ok = concat.ndim == 4 && concat.shape[0] == 1 &&
                       concat.shape[1] == proj_frames && concat.shape[2] == 64 &&
                       concat.shape[3] == 768;
        printf("concat shape [%lld,%lld,%lld,%lld]\n",
               (long long)concat.shape[0], (long long)concat.shape[1],
               (long long)concat.shape[2], (long long)concat.shape[3]);
        size_t n = (size_t)proj_frames * 64 * 768;
        float *ref = (float *)malloc(n * sizeof(float));
        if (!shape_ok || !ref || !read_f32(ref_dir, "concat_ref", ref, n)) pass = 0;
        else pass &= compare("concat", concat.data, ref, n, 3e-2, 2e-3);
        free(ref);
    } else {
        printf("audio_concat_after failed: %s\n", error);
        pass = 0;
    }

    lcat_f32_free(&concat); lcat_f32_free(&p1); lcat_f32_free(&p2);
    lcat_f32_free(&feat1); lcat_f32_free(&feat2); free(all);
    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    return pass ? 0 : 1;
}
