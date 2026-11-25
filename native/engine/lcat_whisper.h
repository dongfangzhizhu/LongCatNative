/* Whisper large-v3 audio encoder, Python-free implementation.
 *
 * Mirrors ComfyUI's comfy/audio_encoders/whisper.py for one 30-second window:
 *   waveform -> log-mel [128,3000] -> Conv1d/GELU -> Conv2d/GELU ->
 *   + positional embedding -> 32 encoder layers -> final LayerNorm.
 *
 * The checkpoint may be F16/BF16 or INT8 ConvRot; lcat_tensor transparently
 * dequantises INT8 weights to F32. All computation is F32 so results can be
 * compared element-wise against a ComfyUI F32 reference.
 */
#ifndef LCAT_WHISPER_H
#define LCAT_WHISPER_H

#include "lcat_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int layers;   /* 0..32; 0 means use all 32 layers */
} lcat_whisper_options;

/* audio: [channels, samples] (or [samples]) F32, 16 kHz, at most 480000
 * samples. Mono is the channel mean, matching WhisperFeatureExtractor.
 * out:   [1, 1500, 1280] final encoder hidden.
 * all_layers: optional [layers+2, 1500, 1280] containing the positional-embedded
 *             Conv2d output at index 0, each layer output at 1..layers, and the
 *             final LayerNorm output at layers+1. Pass NULL when not needed. */
int lcat_whisper_encode(const char *model_path,
                        const lcat_f32_tensor *audio,
                        int sample_rate,
                        const lcat_whisper_options *options,
                        lcat_f32_tensor *out,
                        lcat_f32_tensor *all_layers,
                        char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_WHISPER_H */
