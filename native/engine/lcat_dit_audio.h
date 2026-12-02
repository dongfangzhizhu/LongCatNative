/* H4: LongCat audio chain — MultiTalk projection, speaker position RoPE,
 * per-frame audio cross-attention and audio adaLN modulation.
 *
 * The graph follows comfy/ldm/wan/model_longcat.py (LongCatAudioAttention,
 * speaker_attn_map / speaker_positions, LongCatBlock.forward_noise) and
 * comfy/ldm/wan/model_multitalk.py (MultiTalkAudioProjModel,
 * project_audio_frames). All tensors are host-side F32 with PyTorch Linear
 * weights transposed once on load, exactly like the H2/H3 DiT code.
 */
#ifndef LCAT_DIT_AUDIO_H
#define LCAT_DIT_AUDIO_H

#include "lcat_dit.h"
#include "lcat_tensor.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* MultiTalkAudioProjModel + project_audio_frames.
 *
 * raw:       [speakers, frames, 5, 5*1280] Whisper layer features (batch=1).
 *            The last two dimensions (layers, channels) are merged because
 *            lcat_f32_tensor holds at most 4 dimensions; the memory layout is
 *            identical to ComfyUI's [speakers,frames,5,5,1280].
 * speakers:  number of speakers (raw.shape[0]).
 * out:       [speakers, frames_proj, 32, 768] context tokens where
 *            frames_proj = 1 + (frames-1)/4; frames must satisfy
 *            (frames - 1) % 4 == 0.
 */
int lcat_dit_audio_project(const char *model_path,
                           const lcat_f32_tensor *raw, int speakers,
                           lcat_f32_tensor *out,
                           char *error, size_t error_size);

/* I3: "concat after" for two speakers. Each input is [frames,32,768] (or
 * [1,frames,32,768]) projected audio tokens. Returns [1,frames,64,768] with
 * speaker 1's 32 tokens followed by speaker 2's, matching
 * project_audio_features' torch.cat(audio_emb.split(1), dim=2). */
int lcat_audio_concat_after(const lcat_f32_tensor *a,
                            const lcat_f32_tensor *b,
                            lcat_f32_tensor *out,
                            char *error, size_t error_size);

/* speaker_attn_map: q [n,32,128] (post 3-D RoPE noise queries),
 * k_ref [hw,32,128] (the first frame of the self-attention K/V stream),
 * masks [speakers,hw] row-major. Returns [speakers,n]: head-averaged
 * attention mass on each speaker's normalised mask. */
int lcat_dit_speaker_attn_map(const lcat_f32_tensor *q,
                              const lcat_f32_tensor *k_ref,
                              const float *masks, int speakers,
                              lcat_f32_tensor *out,
                              char *error, size_t error_size);

/* Compute q_pos [n] and k_pos [audio_tokens] from an attention map.
 * `audio_speakers` is the number of actual speaker audio tracks (used for
 * per_speaker = audio_tokens/audio_speakers); the map also contains a
 * background row, so attn_map.shape[0] is usually audio_speakers+1.
 * Caller frees both arrays. */
int lcat_dit_speaker_positions(const lcat_f32_tensor *attn_map,
                               int audio_tokens, int audio_speakers,
                               float **q_pos, float **k_pos,
                               char *error, size_t error_size);

/* One block's audio cross-attention + audio_modulation, applied in place to
 * x [frames*hw,4096]. `audio` and `audio_null` are [frames,speakers*32,768];
 * audio_null may be NULL. `attn_map` may be NULL (no speaker RoPE). `e512` is
 * the noise time embedding. Weights are streamed from `h` for `blocks.Layer`.
 */
int lcat_dit_audio_block(const lcat_st_header *h, int layer,
                         lcat_f32_tensor *x,
                         const lcat_f32_tensor *audio,
                         const lcat_f32_tensor *audio_null,
                         float strength,
                         const lcat_f32_tensor *attn_map,
                         int frames, int speakers,
                         const float *e512,
                         char *error, size_t error_size);

/* M10: device-resident audio block.
 *
 * The host version above was the single largest cost in a real avatar
 * segment -- 170 ms per block against 18 ms of self-attention -- because it
 * re-read and CPU-dequantised ~184 MB of ConvRot weights per block per
 * sampling step, ran its four linears through the F32 CUDA-core matmul and
 * its cross-attention through the F32 attention kernel, and forced the noise
 * activation off the device twice per block.  This entry point takes the same
 * inputs with every operand already on the device and runs the whole chain
 * there: the four linears go through the bf16 tensor-core GEMM, the attention
 * through lcat_cuda_attention_tc_dev, and the RoPE through a position vector
 * instead of uploaded cos/sin tables.
 *
 * Weights: `w` holds the four ConvRot matrices as device bf16 in the
 * transposed [in,out] layout that lcat_cuda_dev_linear_wbf16 expects.  The
 * small tensors (biases, RMSNorm gains, norm_x affine) are still read from
 * `h` for `blocks.Layer` and uploaded once per call -- 148 KB, against the
 * 184 MB of ConvRot payload the host path streamed.
 *
 * `d_audio`/`d_audio_null` are [frames,tokens,768]; `d_qpos` is [frames*hw] and
 * `d_kpos` is [tokens]; both may be NULL.  `d_x` is [frames*hw,4096] and is
 * updated in place. */
typedef struct {
    const void *q_w;     /* bf16 [4096,4096]   q_linear.weight   */
    const void *kv_w;    /* bf16 [768,8192]    kv_linear.weight  */
    const void *proj_w;  /* bf16 [4096,4096]   proj.weight       */
    const void *mod_w;   /* bf16 [512,12288]   audio_modulation  */
    /* M11h: the same four as raw int8 in the checkpoint's [out,in] layout plus
     * their per-output-channel scales.  Either set may be NULL; each linear
     * picks whichever pair is filled, exactly like the three big chains. */
    const void *q_w8, *kv_w8, *proj_w8, *mod_w8;
    const float *q_s, *kv_s, *proj_s, *mod_s;
} lcat_dit_audio_dev_w;

int lcat_dit_audio_block_dev(const lcat_st_header *h, int layer,
                             const lcat_dit_audio_dev_w *w,
                             float *d_x, int noise_len, int frames, int hw,
                             const float *d_audio, const float *d_audio_null,
                             int tokens, float strength,
                             const float *d_e512,
                             const float *d_qpos, const float *d_kpos,
                             char *error, size_t error_size);
/* C-1: Native BF16 activation audio block (d_x is [frames*hw, 4096] BF16,
 * d_audio/d_audio_null are F32 [frames, tokens, 768] cast once per chunk). */
int lcat_dit_audio_block_bf16_dev(const lcat_st_header *h, int layer,
                                  const lcat_dit_audio_dev_w *w,
                                  void *d_x_bf16, int noise_len, int frames,
                                  int hw, const float *d_audio,
                                  const float *d_audio_null, int tokens,
                                  float strength, const float *d_e512,
                                  const float *d_qpos, const float *d_kpos,
                                  char *error, size_t error_size);
void lcat_dit_audio_release_scratch(void);
void lcat_dit_audio_release_cache(void);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_DIT_AUDIO_H */
