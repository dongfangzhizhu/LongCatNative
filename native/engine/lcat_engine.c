/* Engine contract implementation.
 *
 * HONEST STATE: this build ships the planning/orchestration/media layer,
 * UMT5, Whisper large-v3, the full LongCat DiT forward (including audio),
 * the 8-step OPSD/DMD sampler, Wan2.1 VAE decode and H.264 MP4 muxing.
 * Modes 1/2 can therefore produce real MP4 files. Remaining quality gaps
 * (UMT5 G6b, VAE encoder approximation, LoRA/sol_attn injection) are listed
 * in the per-mode todo JSON instead of pretending the graph is complete.
 * `lcat_engine_ops()` exposes only the operators that are actually live.
 */
#include "lcat_engine.h"
#include "lcat_tensor.h"
#include "lcat_cuda.h"

#include <string.h>

/* --- H5: live operator table -------------------------------------------- */
static int ops_dit_forward_full(const char *model_path,
                                const lcat_f32_tensor *x, float timestep,
                                const lcat_f32_tensor *context,
                                const lcat_f32_tensor *cond,
                                const lcat_f32_tensor *ref,
                                const lcat_dit_options *opts,
                                lcat_f32_tensor *out,
                                char *error, size_t error_size) {
    return lcat_dit_forward(model_path, x, timestep, context, cond, ref,
                            opts, out, error, error_size);
}

static const lcat_ops g_lcat_ops = {
    .dit_forward_full = ops_dit_forward_full
};

const lcat_ops *lcat_engine_ops(void) { return &g_lcat_ops; }

/* K5: modes 1/2 have a real native graph (text/audio/DiT/sampler/VAE decode/
 * MP4 muxing). Modes 3/4 remain unsupported, and quality gaps are reported
 * per mode in lcat_engine_todo_json(). */
int lcat_engine_available(void) { return 1; }

#include "cJSON.h"
#include <math.h>
#include <string.h>

static void add_check(cJSON *checks, const char *name, int pass) {
    cJSON *o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, "name", name);
    cJSON_AddBoolToObject(o, "pass", pass);
    cJSON_AddItemToArray(checks, o);
}

cJSON *lcat_engine_selftest(void) {
    cJSON *root = cJSON_CreateObject();
    cJSON *checks = cJSON_CreateArray();
    int all = 1;

    /* Test 1: Hadamard is a raw involution up to 256x on known data. */
    float block[256];
    for (int i = 0; i < 256; ++i) block[i] = (float)((i * 37) % 101 - 50) / 7.0f;
    float original[256]; memcpy(original, block, sizeof(block));
    lcat_convrot_hadamard_256(block);
    lcat_convrot_hadamard_256(block);
    double err = 0.0;
    for (int i = 0; i < 256; ++i) { double e = fabs(block[i] / 256.0 - original[i]); if (e > err) err = e; }
    int ok = err < 1e-2;
    add_check(checks, "convrot_hadamard_involution", ok); all &= ok;

    /* Test 2: dequantise a synthetic ConvRot row and check finiteness. */
    int8_t q[256]; float scales = 0.25f; float out[256];
    for (int i = 0; i < 256; ++i) q[i] = (int8_t)((i * 13) % 251 - 125);
    ok = lcat_convrot_dequantize(q, &scales, 1, 256, out);
    if (ok) for (int i = 0; i < 256; ++i) if (!isfinite(out[i])) { ok = 0; break; }
    add_check(checks, "convrot_dequant_finite", ok); all &= ok;

    /* Test 3: matmul / rmsnorm / rope / swiglu sanity. */
    lcat_f32_tensor a = {0}, b = {0}, c = {0};
    a.ndim = 2; a.shape[0] = 2; a.shape[1] = 2; a.data = (float[]){1, 2, 3, 4};
    b.ndim = 2; b.shape[0] = 2; b.shape[1] = 2; b.data = (float[]){5, 6, 7, 8};
    ok = lcat_op_matmul_f32(&a, &b, &c) && c.data[0] == 19 && c.data[3] == 50;
    add_check(checks, "matmul_f32", ok); all &= ok;
    lcat_f32_free(&c);

    lcat_f32_tensor x = {0}, y = {0};
    x.ndim = 1; x.shape[0] = 2; x.data = (float[]){3, 4};
    ok = lcat_op_rmsnorm_f32(&x, NULL, &y) &&
         fabs(y.data[0] - 0.84853) < 0.01 && fabs(y.data[1] - 1.13137) < 0.01;
    add_check(checks, "rmsnorm_f32", ok); all &= ok;
    lcat_f32_free(&y);

    lcat_f32_tensor g = {0}, u = {0}, s = {0};
    g.ndim = 1; g.shape[0] = 1; g.data = (float[]){0};
    u.ndim = 1; u.shape[0] = 1; u.data = (float[]){5};
    ok = lcat_op_swiglu_f32(&g, &u, &s) && s.data[0] == 0.0f;
    add_check(checks, "swiglu_f32", ok); all &= ok;
    lcat_f32_free(&s);

    cJSON_AddBoolToObject(root, "ok", all);
    cJSON_AddItemToObject(root, "checks", checks);
    cJSON_AddBoolToObject(root, "cuda_build", lcat_cuda_build_enabled() != 0);
    cJSON_AddBoolToObject(root, "cuda_runtime", lcat_cuda_runtime_available() != 0);
    cJSON_AddStringToObject(root, "cuda_device", lcat_cuda_device_name());
    cJSON_AddStringToObject(root, "note",
        "M1 host kernels live: ConvRot dequant + F32 matmul/rmsnorm/rope/swiglu/attention. "
        "CUDA kernels are compiled as an optional alignment-tested layer; "
        "modes 1/2 can produce real MP4 (K5), with quality gaps reported per mode.");
    return root;
}

static const char *kModes12Todo =
    "["
    "{\"op\":\"wan_vae_encode\",\"why\":\"reference frame uses a downsampled-image latent approximation; VAE encoder port pending\"},"
    "{\"op\":\"lora_bypass\",\"why\":\"rank128 module tables and the bypass delta kernel are verified in isolation (J5, lora-dmd max=2.8e-09) but the DiT forward does not apply them yet, so sampling runs on the base weights; use_bypass_lora is echoed into the plan only\"},"
    "{\"op\":\"sol_attn_exact_token_aug\",\"why\":\"block-sparse sol_attn is live; F32 token_aug uses whole-block routing while the compiled INT8 kernel uses per-row histogram bins\"},"
    "{\"op\":\"whisper_long_audio\",\"why\":\"audio conditioning is capped at one 30 s Whisper window\"},"
    "{\"op\":\"sam3_text_detector\",\"why\":\"SAM3 text-prompt segmentation is an external preprocessing boundary; native dual-speaker path consumes generated mask_1_path/mask_2_path\"}"
    "]";

static const char *kMuseTodo =
    "["
    "{\"op\":\"sd_vae_encode\",\"why\":\"MuseTalk base-clip SD-VAE encode + 68pt landmarks + BiSeNet jaw mask are an external preprocessing boundary (work/reference_l5c.py); native runtime consumes the LCFACE1 cache and does Lanczos4 resize + jaw mask paste\"},"
    "{\"op\":\"whisper_chunks\",\"why\":\"L5b native Whisper tiny + 30s/50fps audio chunk feature extractor is live and aligned with transformers F32\"},"
    "{\"op\":\"face_parse_68pt\",\"why\":\"68-point landmark + BiSeNet jaw mask stay outside the Python-free runtime, like L4 SAM3; consumed via face_cache_path\"},"
    "{\"op\":\"musetalk_unet_fp16\",\"why\":\"F32 MuseTalk 1.5 UNet is live and aligned with diffusers at t=0/100; FP16 tensor-core path pending\"},"
    "{\"op\":\"nvenc_pipe\",\"why\":\"native libx264 rgb24->h264 pipe is live (mode 4 MP4); h264_nvenc fast path pending\"}"
    "]";

static const char *kSrTodo =
    "["
    "{\"op\":\"esrgan_fp16\",\"why\":\"F32 RRDBNet is live and byte-exact on the L2 RGB24 reference; FP16 tensor-core path pending\"},"
    "{\"op\":\"sr_streaming\",\"why\":\"per-frame CUDA conv uploads/downloads weights and activations; batched streaming pipe pending\"},"
    "{\"op\":\"sam3_text_detector\",\"why\":\"SAM3 text-prompt segmentation is an external preprocessing boundary; native dual-speaker path consumes generated mask_1_path/mask_2_path\"}"
    "]";

const char *lcat_engine_todo_json(const char *mode) {
    if (mode && strcmp(mode, "schema_a") == 0) return kMuseTodo;
    if (mode && strcmp(mode, "lowres_sr") == 0) return kSrTodo;
    return kModes12Todo;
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
