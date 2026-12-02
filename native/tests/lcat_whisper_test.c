/* I1: Whisper large-v3 encoder smoke + ComfyUI F32 alignment test. */
#include "lcat_whisper.h"
#include "lcat_cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double whisper_test_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int write_f32(const char *dir, const char *name, const float *p, size_t n) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    size_t wrote = fwrite(p, sizeof(float), n, f);
    fclose(f);
    return wrote == n;
}

static void whisper_test_mem(const char *tag, uint64_t *free_bytes,
                             uint64_t *total_bytes) {
    if (!lcat_cuda_mem_info(free_bytes, total_bytes)) {
        printf("MEM %s: %s\n", tag, lcat_cuda_last_error());
        return;
    }
    printf("MEM %s free=%llu MiB total_used=%llu MiB\n",
           tag,
           (unsigned long long)(*free_bytes >> 20),
           (unsigned long long)((*total_bytes - *free_bytes) >> 20));
}

#define WH_TEST_TOKENS 1500
#define WH_TEST_DIM    1280

static int read_f32(const char *dir, const char *name, float **out, size_t n) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("MISSING %s\n", path); return 0; }
    float *p = (float *)malloc(n * sizeof(float));
    if (!p) { fclose(f); return 0; }
    size_t got = fread(p, sizeof(float), n, f);
    fclose(f);
    if (got != n) { printf("SHORT %s got=%zu want=%zu\n", path, got, n); free(p); return 0; }
    *out = p;
    return 1;
}

/* Deep Whisper residual streams have a much larger dynamic range than the
 * final LayerNorm output (layer 20 ref max abs is ~1.1e3 vs ~22 at layer 19).
 * A fixed absolute cap therefore rejects errors that are only 2.5e-4 of the
 * reference magnitude. Scale the cap by 0.1% of ref max abs, keep the RMS cap,
 * and add an explicit cosine floor so the check cannot be weakened silently. */
static int compare(const char *name, const float *got, const float *ref, size_t n,
                   double base_abs, double max_rms, double min_cos) {
    double ss = 0.0, ss_ref = 0.0, dot = 0.0, ng = 0.0, nr = 0.0, mx = 0.0, mref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        double a = fabs(d);
        double r = fabs((double)ref[i]);
        if (a > mx) mx = a;
        if (r > mref) mref = r;
        ss += d * d;
        ss_ref += (double)ref[i] * ref[i];
        dot += (double)got[i] * ref[i];
        ng += (double)got[i] * got[i];
        nr += (double)ref[i] * ref[i];
    }
    double rms = sqrt(ss / (double)n);
    double ref_rms = sqrt(ss_ref / (double)n);
    double cos = dot / (sqrt(ng * nr) + 1e-30);
    double allowed = base_abs + 1e-3 * mref;
    double allowed_rms = max_rms * (ref_rms > 1.0 ? ref_rms : 1.0);
    int ok = mx <= allowed && rms <= allowed_rms && cos >= min_cos;
    printf("%-18s n=%zu max=%.4e tol=%.4e rms=%.4e ref_rms=%.4e cos=%.9f %s\n",
           name, n, mx, allowed, rms, ref_rms, cos,
           ok ? "OK" : "FAIL");
    return ok;
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] :
        "D:/AI/ComfyUI_LongCat-Video-Avatar/ComfyUI/models/audio_encoders/"
        "whisper_large_v3_encoder_int8_convrot.safetensors";
    const char *dir = getenv("LCAT_WHISPER_REF");
    if (!dir) dir = "D:/AI/convert/digitalhuman/work/h7_ref";
    int layers = 1;
    const char *env = getenv("WHISPER_LAYERS");
    if (env) layers = atoi(env);
    if (layers < 1 || layers > 32) layers = 1;

    lcat_f32_tensor audio = {0};
    audio.ndim = 2; audio.shape[0] = 2; audio.shape[1] = 48000;
    if (!read_f32(dir, "audio", &audio.data, 2 * 48000)) return 1;

    printf("model=%s layers=%d LCAT_WHISPER_I8MMA=%s LCAT_WHISPER_WDEQ=%s\n",
           model, layers,
           getenv("LCAT_WHISPER_I8MMA") ? getenv("LCAT_WHISPER_I8MMA") : "0",
           getenv("LCAT_WHISPER_WDEQ") ? getenv("LCAT_WHISPER_WDEQ") : "1");

    uint64_t free_before = 0, total_before = 0;
    uint64_t free_after = 0, total_after = 0;
    lcat_cuda_dev_sync();
    whisper_test_mem("before", &free_before, &total_before);

    lcat_whisper_options opts = { layers };
    lcat_f32_tensor out = {0}, all = {0};
    char error[1024] = {0};
    double t0 = whisper_test_ms();
    int ok = lcat_whisper_encode(model, &audio, 16000, &opts, &out, &all,
                                 error, sizeof(error));
    lcat_cuda_dev_sync();
    double t1 = whisper_test_ms();
    whisper_test_mem("after", &free_after, &total_after);
    int64_t used_delta = (int64_t)((total_after - free_after) -
                                  (total_before - free_before));
    printf("PERF encode_ms=%.1f cuda_used_delta=%lld MiB "
           "pool_live=%llu MiB pool_sampling_peak=%llu MiB\n",
           t1 - t0, (long long)(used_delta >> 20),
           (unsigned long long)(lcat_cuda_pool_live_bytes() >> 20),
           (unsigned long long)(lcat_cuda_pool_sampling_peak() >> 20));
    if (!ok) { printf("encode failed: %s\n", error); free(audio.data); return 1; }

    int pass = 1;
    float *ref = NULL;
    size_t n = (size_t)WH_TEST_TOKENS * WH_TEST_DIM;
    if (read_f32(dir, "x0", &ref, n)) {
        pass &= compare("x0", all.data, ref, n, 3e-2, 2e-3, 0.999999);
        free(ref);
    }
    if (layers == 32 && read_f32(dir, "final", &ref, n)) {
        pass &= compare("final", out.data, ref, n, 0.25, 1e-3, 0.99999);
        free(ref);
    }
    for (int layer = 0; layer < layers; ++layer) {
        char name[32];
        snprintf(name, sizeof(name), "l%d_out", layer);
        if (read_f32(dir, name, &ref, n)) {
            int ok = compare(name, all.data + (size_t)(layer + 1) * n, ref, n,
                             0.25, 1e-3, 0.99999);
            if (!ok) pass = 0;
            free(ref);
        }
    }
    printf("shape final [%lld,%lld,%lld] all [%lld,%lld,%lld]\n",
           (long long)out.shape[0], (long long)out.shape[1], (long long)out.shape[2],
           (long long)all.shape[0], (long long)all.shape[1], (long long)all.shape[2]);
    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    const char *dump = getenv("LCAT_WHISPER_TEST_DUMP");
    if (dump) {
        size_t n_all = 1;
        for (int i = 0; i < all.ndim; ++i) n_all *= (size_t)all.shape[i];
        size_t n_out = 1;
        for (int i = 0; i < out.ndim; ++i) n_out *= (size_t)out.shape[i];
        printf("DUMP %s all=%d out=%d\n", dump,
               write_f32(dump, "all", all.data, n_all),
               write_f32(dump, "out", out.data, n_out));
    }
    lcat_f32_free(&out); lcat_f32_free(&all); free(audio.data);
    return pass ? 0 : 1;
}
