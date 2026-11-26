/* L5b: MuseTalk Whisper tiny hidden states and 50 fps audio prompts.
 * Reference dumps come from work/reference_l5b.py (HF Whisper tiny, F32). */
#include "lcat_whisper_tiny.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WMODEL "C:/AI_Models/MuseTalk/whisper/model.safetensors"
#define REF "D:/AI/convert/digitalhuman/work/l5b"
#define SAMPLES 32000
#define TOKENS 1500
#define DIM 384
#define LAYERS 5
#define FRAMES 50
#define PROMPT 50

static int must(int cond, const char *msg) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", msg); exit(1); }
    return cond;
}

static float *read_f32(const char *path, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    float *a = (float *)malloc(n * sizeof(float));
    if (!a) { fclose(f); return NULL; }
    if (fread(a, sizeof(float), n, f) != n) { free(a); fclose(f); return NULL; }
    fclose(f);
    return a;
}

static void compare(const char *tag, const float *got, const float *ref, size_t n,
                    double cos_min, double max_abs) {
    double dot = 0, gs = 0, rs = 0, err = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        double a = got[i], b = ref[i], d = a - b;
        dot += a * b; gs += a * a; rs += b * b; err += d * d;
        if (fabs(d) > mx) mx = fabs(d);
    }
    double cos = dot / sqrt(gs * rs + 1e-30);
    printf("%-10s n=%zu max=%.6e rms=%.6e cos=%.9f\n",
           tag, n, mx, sqrt(err / n), cos);
    must(isfinite(cos) && cos >= cos_min, tag);
    must(mx <= max_abs, tag);
}

int main(void) {
    char error[1024] = {0};
    FILE *wav = fopen(REF "/audio.wav", "rb");
    must(wav != NULL, "open reference WAV");
    char hdr[44];
    must(fread(hdr, 1, sizeof(hdr), wav) == sizeof(hdr), "WAV header");
    must(!memcmp(hdr, "RIFF", 4) && !memcmp(hdr + 8, "WAVE", 4), "WAV format");
    int16_t *pcm = (int16_t *)malloc(SAMPLES * sizeof(int16_t));
    must(pcm && fread(pcm, sizeof(int16_t), SAMPLES, wav) == SAMPLES, "WAV PCM");
    fclose(wav);

    lcat_f32_tensor audio = {0};
    audio.ndim = 1; audio.shape[0] = SAMPLES;
    audio.data = (float *)malloc((size_t)SAMPLES * sizeof(float));
    must(audio.data != NULL, "audio alloc");
    for (int i = 0; i < SAMPLES; ++i) audio.data[i] = (float)pcm[i] / 32768.0f;

    const size_t n_hidden = (size_t)LAYERS * TOKENS * DIM;
    const size_t n_chunks = (size_t)FRAMES * PROMPT * DIM;
    float *hidden_ref = read_f32(REF "/hidden_ref.bin", n_hidden);
    float *final_ref = read_f32(REF "/final_ref.bin", (size_t)TOKENS * DIM);
    float *chunks_ref = read_f32(REF "/chunks_ref.bin", n_chunks);
    must(hidden_ref && final_ref && chunks_ref, "load reference dumps");

    lcat_f32_tensor out = {0}, hidden = {0};
    if (!lcat_whisper_tiny_encode(WMODEL, &audio, 16000, &out, &hidden,
                                  error, sizeof(error))) {
        fprintf(stderr, "FAIL: encode: %s\n", error);
        return 1;
    }
    must(hidden.ndim == 3 && hidden.shape[0] == LAYERS &&
         hidden.shape[1] == TOKENS && hidden.shape[2] == DIM, "hidden shape [5,1500,384]");
    printf("loaded Whisper tiny encoder\n");
    const char *dump_dir = getenv("LCAT_L5B_DUMP");
    if (dump_dir) {
        char path[512];
        snprintf(path, sizeof(path), "%s/hidden_native.bin", dump_dir);
        FILE *f = fopen(path, "wb");
        if (f) { fwrite(hidden.data, sizeof(float), (size_t)hidden.shape[0] * TOKENS * DIM, f); fclose(f); }
        snprintf(path, sizeof(path), "%s/final_native.bin", dump_dir);
        f = fopen(path, "wb");
        if (f) { fwrite(out.data, sizeof(float), (size_t)TOKENS * DIM, f); fclose(f); }
    }

    compare("hidden", hidden.data, hidden_ref, n_hidden, 0.999999, 0.005);
    compare("final", out.data, final_ref, (size_t)TOKENS * DIM, 0.999999, 0.005);

    lcat_f32_tensor prompts = {0};
    if (!lcat_musetalk_audio_chunks(&hidden, SAMPLES, FRAMES, 25.0f, 2, 2,
                                    &prompts, error, sizeof(error))) {
        fprintf(stderr, "FAIL: chunks: %s\n", error);
        return 1;
    }
    must(prompts.ndim == 3 && prompts.shape[0] == FRAMES &&
         prompts.shape[1] == PROMPT && prompts.shape[2] == DIM, "prompt shape [50,50,384]");
    compare("prompts", prompts.data, chunks_ref, n_chunks, 0.999999, 0.001);

    lcat_f32_free(&audio); lcat_f32_free(&out); lcat_f32_free(&hidden);
    lcat_f32_free(&prompts);
    free(pcm); free(hidden_ref); free(final_ref); free(chunks_ref);
    printf("\nALL PASS\n");
    return 0;
}
