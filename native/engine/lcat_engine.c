/* Engine contract implementation.
 *
 * HONEST STATE: this build ships the full planning/orchestration/media layer
 * and the operator contract in lcat_engine.h. The heavy tensor kernels are
 * NOT implemented. They are listed explicitly below so no caller can mistake
 * a plan for a rendered video. Implementing them is the multi-week port of
 * the 13.6B int8-convrot DiT, UMT5, Whisper, Wan VAE, MuseTalk UNet and
 * RealESRGAN to C/CUDA.
 */
#include "lcat_engine.h"

#include <string.h>

int lcat_engine_available(void) { return 0; }

static const char *kModelTodo =
    "["
    "{\"op\":\"umt5_encode\",\"why\":\"UMT5-XXL int8 text encoder port pending\"},"
    "{\"op\":\"whisper_encode\",\"why\":\"Whisper large-v3 audio encoder port pending\"},"
    "{\"op\":\"wan_vae\",\"why\":\"Wan 2.1 VAE encode/decode port pending\"},"
    "{\"op\":\"dit_forward\",\"why\":\"LongCat 1.6 48-layer int8-convrot DiT + DMD/OPSD 8-step schedule pending\"}"
    "]";

static const char *kMuseTodo =
    "["
    "{\"op\":\"sd_vae_encode\",\"why\":\"MuseTalk base-clip SD-VAE feature cache pending\"},"
    "{\"op\":\"whisper_chunks\",\"why\":\"30s/50fps audio chunk feature extractor pending\"},"
    "{\"op\":\"face_parse_68pt\",\"why\":\"68-point landmark + BiSeNet jaw mask port pending\"},"
    "{\"op\":\"musetalk_unet\",\"why\":\"MuseTalk 1.5 FP16 UNet + forward/backward blend pending\"},"
    "{\"op\":\"nvenc_pipe\",\"why\":\"native BGR24->h264_nvenc frame pipe pending (ffprobe/trim already work)\"}"
    "]";

static const char *kSrTodo =
    "["
    "{\"op\":\"esrgan_forward\",\"why\":\"RealESRGAN x2plus FP16 spandrel port pending\"},"
    "{\"op\":\"rgb24_pipe\",\"why\":\"native decode/batch/encode pipe pending\"}"
    "]";

const char *lcat_engine_todo_json(const char *mode) {
    if (mode && strcmp(mode, "schema_a") == 0) return kMuseTodo;
    if (mode && strcmp(mode, "lowres_sr") == 0) return kSrTodo;
    return kModelTodo;
}

/* Reference implementation notes for whoever ports the kernels:
 *
 * - LongCat workflow: 93-frame segments, overlap 13, 25 fps; 8 steps =
 *   DMD 4 + OPSD 4 via SplitSigmas(step=4), euler sampler, cfg=1.
 *   LoraLoaderBypassModelOnly keeps the 15 GB base model resident.
 * - sol_attn: tau=1.3, token_aug=256, start_percent=0.15, dense_blocks
 *   "0,1,46,47", min_tokens=12288.
 * - MuseTalk: FP16 VAE/UNet/Whisper; base features MD5-cached; audio chunks
 *   [T,10,5,384] -> [T,50,384]; forward+reverse traversal; NVENC p4 cq17.
 * - SR: RealESRGAN_x2plus FP16, scale 2, batch 8, NVENC p4 cq18.
 * See docs/ENGINE_TODO.md for the full porting checklist.
 */
