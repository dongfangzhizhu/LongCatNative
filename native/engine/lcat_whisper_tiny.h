/* L5b: MuseTalk's Whisper tiny encoder + 50 fps conditioning.
 *
 * The encoder graph is the same audited Whisper implementation used by I1,
 * compiled with the tiny geometry (384 dim, 6 heads, 4 layers, 80 mel bins).
 * MuseTalk consumes the five hidden states returned by the transformers build
 * used in the 1.5 workflow: positional-embedded Conv2d output, layer 0/1/2
 * outputs, then the final LayerNorm state (the 4th layer output is replaced by
 * its LayerNorm).  That exact order is exported here as [5,1500,384].
 */
#ifndef LCAT_WHISPER_TINY_H
#define LCAT_WHISPER_TINY_H

#include "lcat_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* audio: mono F32 16 kHz, at most 480000 samples (one 30 s window).
 * out:   [1,1500,384] final LayerNorm output (kept for compatibility checks).
 * hidden: optional [5,1500,384] MuseTalk states in the exact HF order. */
int lcat_whisper_tiny_encode(const char *model_path,
                             const lcat_f32_tensor *audio,
                             int sample_rate,
                             lcat_f32_tensor *out,
                             lcat_f32_tensor *hidden,
                             char *error, size_t error_size);

/* Turn the first five hidden planes into MuseTalk 50 fps audio prompts.
 * hidden: [5,1500,384] MuseTalk states from lcat_whisper_tiny_encode.
 * audio_samples: original 16 kHz sample count used to trim 30 s padding.
 * frames: number of video frames; fps: video fps (25 in the 1.5 workflow).
 * pad_left/pad_right: MuseTalk's +/-2 frame context (2 and 2).
 * out: [frames,50,384] F32 with sinusoidal PE(384) already added.
 * The current implementation covers one 30 s Whisper window; longer audio
 * needs the multi-segment concat path, which remains a documented gap. */
int lcat_musetalk_audio_chunks(const lcat_f32_tensor *hidden,
                               int audio_samples,
                               int frames, float fps,
                               int pad_left, int pad_right,
                               lcat_f32_tensor *out,
                               char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_WHISPER_TINY_H */
