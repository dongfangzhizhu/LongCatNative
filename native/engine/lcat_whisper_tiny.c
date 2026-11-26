/* L5b: compile the audited Whisper encoder from lcat_whisper.c with the MuseTalk
 * tiny geometry, then build MuseTalk's 50 fps / 5-layer audio prompts.
 *
 * Building the same source twice with different macros keeps one numerical
 * implementation for both large-v3 (I1/I2) and tiny (L5b); only the geometry
 * changes. LCAT_WHISPER_TINY_ONLY removes I2's large-v3-only projection.
 */
#include "lcat_whisper_tiny.h"

#define LCAT_WHISPER_TINY_ONLY
#define LCAT_WHISPER_H  /* skip the large-v3 header; supply its option type here */
typedef struct { int layers; } lcat_whisper_options;
#define WH_DIM       384
#define WH_HEADS     6
#define WH_HEAD_DIM  64
#define WH_FF        1536
#define WH_LAYERS    4
#define WH_MELS      80
#define lcat_whisper_encode lcat_whisper_tiny_encode_impl
#include "lcat_whisper.c"
#undef lcat_whisper_encode

int lcat_whisper_tiny_encode(const char *model_path,
                             const lcat_f32_tensor *audio,
                             int sample_rate,
                             lcat_f32_tensor *out,
                             lcat_f32_tensor *hidden,
                             char *error, size_t error_size) {
    lcat_whisper_options options = {WH_LAYERS};
    if (!hidden)
        return lcat_whisper_tiny_encode_impl(model_path, audio, sample_rate,
                                             &options, out, NULL, error, error_size);
    lcat_f32_tensor raw = {0};
    if (!lcat_whisper_tiny_encode_impl(model_path, audio, sample_rate,
                                       &options, out, &raw, error, error_size))
        return 0;
    int src[WH_LAYERS + 1];
    for (int i = 0; i < WH_LAYERS; ++i) src[i] = i;
    /* transformers' capture_outputs keeps layer 0..L-2 plus the final
     * LayerNorm; it drops the last raw layer state. */
    src[WH_LAYERS] = WH_LAYERS + 1;
    int64_t shape[3] = {WH_LAYERS + 1, WH_TOKENS, WH_DIM};
    if (!alloc_tensor(hidden, 3, shape)) {
        lcat_f32_free(&raw);
        failf(error, error_size, "whisper_tiny: hidden OOM");
        return 0;
    }
    size_t plane = (size_t)WH_TOKENS * (size_t)WH_DIM;
    for (int i = 0; i < WH_LAYERS + 1; ++i)
        memcpy(hidden->data + (size_t)i * plane,
               raw.data + (size_t)src[i] * plane, plane * sizeof(float));
    lcat_f32_free(&raw);
    return 1;
}

int lcat_musetalk_audio_chunks(const lcat_f32_tensor *hidden,
                               int audio_samples,
                               int frames, float fps,
                               int pad_left, int pad_right,
                               lcat_f32_tensor *out,
                               char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!hidden || !hidden->data || !out || frames < 0 || fps <= 0.0f ||
        pad_left < 0 || pad_right < 0 || audio_samples < 0) {
        failf(error, error_size, "musetalk_audio_chunks: bad arguments");
        return 0;
    }
    if (hidden->ndim != 3 || hidden->shape[1] != WH_TOKENS ||
        hidden->shape[2] != WH_DIM || hidden->shape[0] < WH_LAYERS + 1) {
        failf(error, error_size,
              "musetalk_audio_chunks: expected [>=%d,%d,%d] hidden",
              WH_LAYERS + 1, WH_TOKENS, WH_DIM);
        return 0;
    }
    int per_frame = 2 * (pad_left + pad_right + 1);
    if (per_frame * (WH_LAYERS + 1) != 50) {
        failf(error, error_size,
              "musetalk_audio_chunks: context gives %d tokens, expected 50",
              per_frame * (WH_LAYERS + 1));
        return 0;
    }
    int actual = (int)floor((double)audio_samples / 16000.0 * 50.0);
    if (actual > WH_TOKENS) actual = WH_TOKENS;
    if (actual < 0) actual = 0;
    double mult = 50.0 / (double)fps;
    int pad_nums = (int)ceil(mult);
    int left = pad_nums * pad_left;
    int right = pad_nums * 3 * pad_right;
    int total = actual + left + right;
    if (total < per_frame) {
        failf(error, error_size, "musetalk_audio_chunks: padded axis too short");
        return 0;
    }

    size_t plane = (size_t)WH_TOKENS * (size_t)WH_DIM;
    int layers = WH_LAYERS + 1;  /* conv+pos, layer0..2, final LayerNorm */
    float *wf = (float *)calloc((size_t)layers * (size_t)total * (size_t)WH_DIM,
                                sizeof(float));
    lcat_f32_tensor result = {0};
    int64_t shape[3] = {frames, 50, WH_DIM};
    if (!wf || !alloc_tensor(&result, 3, shape)) {
        free(wf);
        failf(error, error_size, "musetalk_audio_chunks: OOM");
        return 0;
    }
    for (int l = 0; l < layers; ++l)
        memcpy(wf + (size_t)l * (size_t)total * (size_t)WH_DIM + (size_t)left * WH_DIM,
               hidden->data + (size_t)l * plane,
               (size_t)actual * (size_t)WH_DIM * sizeof(float));

    /* MuseTalk PositionalEncoding(d_model=384, max_len=5000), sizes 0..49. */
    float pe[50][WH_DIM];
    for (int pos = 0; pos < 50; ++pos)
        for (int i = 0; i < WH_DIM / 2; ++i) {
            double angle = (double)pos / pow(10000.0, (double)(2 * i) / (double)WH_DIM);
            pe[pos][2 * i] = (float)sin(angle);
            pe[pos][2 * i + 1] = (float)cos(angle);
        }

    for (int fr = 0; fr < frames; ++fr) {
        int idx = (int)floor((double)fr * mult);
        for (int c = 0; c < per_frame; ++c) {
            int src = idx + c;
            if (src < 0) src = 0;
            if (src >= total) src = total - 1;
            for (int l = 0; l < layers; ++l) {
                float *dst = result.data + ((size_t)fr * 50 + (size_t)c * layers + l) * WH_DIM;
                const float *s = wf + (size_t)l * (size_t)total * (size_t)WH_DIM + (size_t)src * WH_DIM;
                for (int d = 0; d < WH_DIM; ++d) dst[d] = s[d] + pe[c * layers + l][d];
            }
        }
    }
    free(wf);
    *out = result;
    return 1;
}
