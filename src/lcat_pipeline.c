#include "lcat_internal.h"
#include "lcat_engine.h"

static const char *normalize_mode(const char *m) {
    if (!m || !*m) return "sol";
    if (strstr(m, "premium") || strcmp(m, "1") == 0) return "premium";
    if (strstr(m, "sol") || strcmp(m, "2") == 0) return "sol";
    if (strstr(m, "lowres") || strstr(m, "sr") || strcmp(m, "3") == 0) return "lowres_sr";
    if (strstr(m, "schema") || strstr(m, "scheme") || strstr(m, "a") || strcmp(m, "4") == 0)
        return "schema_a";
    return "sol";
}

static cJSON *stage(const char *phase, const char *label, double weight,
                    const char *engine_call, cJSON *params) {
    cJSON *s = cJSON_CreateObject();
    cJSON_AddStringToObject(s, "phase", phase);
    cJSON_AddStringToObject(s, "label", label);
    cJSON_AddNumberToObject(s, "weight", weight);
    cJSON_AddStringToObject(s, "engine_call", engine_call);
    if (params) cJSON_AddItemToObject(s, "params", params);
    else cJSON_AddObjectToObject(s, "params");
    return s;
}

/* Build a real, deterministic stage plan mirroring webui_fast.py. This is the
 * same structure lcatrt_generate walks when emitting progress callbacks. */
cJSON *lcat_pipeline_plan(cJSON *request, char *mode_out, size_t mode_size,
                          int *width_out, int *height_out) {
    const char *mode_raw = lcat_json_str(request, "mode", "sol");
    const char *mode = normalize_mode(mode_raw);
    if (mode_out) snprintf(mode_out, mode_size, "%s", mode);

    int width  = lcat_json_int(request, "width", 480);
    int height = lcat_json_int(request, "height", 832);
    int dual   = lcat_json_bool(request, "dual", 0);
    int bypass = lcat_json_bool(request, "use_bypass_lora", 1);
    int sr     = lcat_json_bool(request, "enable_sr_after", 0);
    int overlap= lcat_json_int(request, "overlap_frames", 13);
    double tau = lcat_json_double(request, "sol_tau", 1.3);
    double sol_start = lcat_json_double(request, "sol_start_percent", 0.15);
    double base_sec = lcat_json_double(request, "base_clip_sec", 8.0);
    if (base_sec < 4.0) base_sec = 4.0;
    if (base_sec > 20.0) base_sec = 20.0;

    int use_sol = (strcmp(mode, "sol") == 0 || strcmp(mode, "lowres_sr") == 0
                   || strcmp(mode, "schema_a") == 0);
    int do_sr   = (strcmp(mode, "lowres_sr") == 0) || sr;

    /* Mode 3 drops to the fast canvas then upscales 2x (webui_fast.py line 598). */
    if (strcmp(mode, "lowres_sr") == 0 && width * height > 384 * 672) {
        if (height >= width) { width = 384; height = 672; }
        else { width = 672; height = 384; }
    }
    if (width_out) *width_out = width;
    if (height_out) *height_out = height;

    cJSON *stages = cJSON_CreateArray();

    /* ---- Mode 4: schema A (base clip -> optional SR -> MuseTalk) -------- */
    if (strcmp(mode, "schema_a") == 0) {
        const char *base = lcat_json_str(request, "base_video_path", "");
        int reuse = base && *base;
        if (!reuse) {
            cJSON *p = cJSON_CreateObject();
            cJSON_AddNumberToObject(p, "seconds", base_sec);
            cJSON_AddNumberToObject(p, "sample_rate", 24000);
            cJSON_AddNumberToObject(p, "channels", 1);
            cJSON_AddItemToArray(stages, stage("trim_base_audio", "截取底片音频", 0.05,
                                               "lcat_media_trim_audio", p));
            cJSON *g = cJSON_CreateObject();
            cJSON_AddNumberToObject(g, "width", width);
            cJSON_AddNumberToObject(g, "height", height);
            cJSON_AddNumberToObject(g, "steps", 8);
            cJSON_AddNumberToObject(g, "segments_estimate",
                                    (int)((base_sec * 25 + (93 - overlap) - 1) / (93 - overlap)));
            cJSON_AddBoolToObject(g, "sol_attn", 1);
            cJSON_AddBoolToObject(g, "bypass_lora", bypass);
            cJSON_AddItemToArray(stages, stage("longcat_generate", "LongCat 生成动作底片", 0.55,
                                               "dit_forward+wan_vae_decode", g));
        }
        if (do_sr) {
            cJSON *s2 = cJSON_CreateObject();
            cJSON_AddNumberToObject(s2, "scale", 2);
            cJSON_AddNumberToObject(s2, "batch_size", 8);
            cJSON_AddStringToObject(s2, "model", "RealESRGAN_x2plus");
            cJSON_AddItemToArray(stages, stage("upscale_2x", "底片 2× 超分", 0.10,
                                               "esrgan_forward", s2));
        }
        cJSON *mt = cJSON_CreateObject();
        cJSON_AddNumberToObject(mt, "batch_size", 16);
        cJSON_AddStringToObject(mt, "parsing_mode", "jaw");
        cJSON_AddNumberToObject(mt, "extra_margin", 10);
        cJSON_AddBoolToObject(mt, "fp16", 1);
        cJSON_AddBoolToObject(mt, "nvenc", 1);
        /* L5c: landmarks + BiSeNet jaw mask + SD-VAE base latents are produced
         * by work/reference_l5c.py outside the Python-free runtime. */
        cJSON_AddStringToObject(mt, "face_cache_path",
                                lcat_json_str(request, "face_cache_path", ""));
        cJSON_AddStringToObject(mt, "face_preprocess_boundary",
            "68-point landmarks, BiSeNet jaw mask and SD-VAE encode run outside "
            "LongCatNative; native runtime consumes face_cache.bin and performs "
            "Lanczos4 resize + mask_paste blending");
        cJSON_AddItemToArray(stages, stage("musetalk_drive", "MuseTalk 1.5 口型驱动", 0.30,
                                           "musetalk_unet+sd_vae+mask_paste+mp4", mt));
    } else {
        /* ---- Modes 1/2/3: LongCat end-to-end --------------------------- */
        cJSON *g = cJSON_CreateObject();
        cJSON_AddNumberToObject(g, "width", width);
        cJSON_AddNumberToObject(g, "height", height);
        cJSON_AddNumberToObject(g, "steps", 8);
        cJSON_AddNumberToObject(g, "segment_frames", 93);
        cJSON_AddNumberToObject(g, "overlap_frames", overlap);
        cJSON_AddNumberToObject(g, "fps", 25);
        cJSON_AddNumberToObject(g, "seed", lcat_json_int(request, "seed", 42));
        int nsp = lcat_json_int(request, "speakers", 0);
        if (nsp <= 0) nsp = (dual || lcat_json_str(request, "audio2_path", "")[0]) ? 2 : 1;
        if (lcat_json_str(request, "audio3_path", "")[0]) nsp = 3;
        cJSON_AddBoolToObject(g, "dual_speaker", nsp > 1);
        if (nsp > 1) {
            /* L4: the detector itself stays outside the Python-free runtime.
             * These are the exact external artifacts the native path consumes. */
            cJSON_AddNumberToObject(g, "speakers", nsp);
            cJSON_AddStringToObject(g, "audio2_path",
                                    lcat_json_str(request, "audio2_path", ""));
            if (nsp > 2)
                cJSON_AddStringToObject(g, "audio3_path",
                                        lcat_json_str(request, "audio3_path", ""));
            cJSON_AddStringToObject(g, "mask_1_path",
                                    lcat_json_str(request, "mask_1_path", ""));
            cJSON_AddStringToObject(g, "mask_2_path",
                                    lcat_json_str(request, "mask_2_path", ""));
            if (nsp > 2)
                cJSON_AddStringToObject(g, "mask_3_path",
                                        lcat_json_str(request, "mask_3_path", ""));
            cJSON_AddStringToObject(g, "speaker_mask_order",
                                    nsp > 2 ? "speaker1,speaker2,background,speaker3"
                                            : "speaker1,speaker2,background");
            cJSON_AddBoolToObject(g, "dual_audio_concat",
                                  lcat_json_bool(request, "dual_audio_concat", 0));
            cJSON_AddStringToObject(g, "sam3_boundary",
                                    "SAM3 text-prompt segmentation is external; "
                                    "native runtime resizes and validates the masks");
        }
        cJSON_AddBoolToObject(g, "bypass_lora", bypass);
        cJSON_AddBoolToObject(g, "sol_attn", use_sol);
        if (use_sol) {
            cJSON_AddNumberToObject(g, "sol_tau", tau);
            cJSON_AddNumberToObject(g, "sol_start_percent", sol_start);
            cJSON_AddStringToObject(g, "sol_dense_blocks",
                                    lcat_json_str(request, "sol_dense_blocks", "0,1,46,47"));
            cJSON_AddNumberToObject(g, "sol_min_tokens",
                                    lcat_json_int(request, "sol_min_tokens", 16384));
        }
        cJSON_AddItemToArray(stages, stage("longcat_generate", "LongCat 1.6 端到端生成", 0.85,
                                           "umt5+whisper+dit_forward+wan_vae_decode", g));
        if (do_sr) {
            cJSON *s2 = cJSON_CreateObject();
            cJSON_AddNumberToObject(s2, "scale", 2);
            cJSON_AddNumberToObject(s2, "batch_size", 8);
            cJSON_AddNumberToObject(s2, "render_width", width * 2);
            cJSON_AddNumberToObject(s2, "render_height", height * 2);
            cJSON_AddItemToArray(stages, stage("upscale_2x", "2× RealESRGAN 超分", 0.15,
                                               "esrgan_forward", s2));
        }
    }

    /* Wrap into a plan document. */
    cJSON *root = cJSON_CreateObject();
    cJSON_AddStringToObject(root, "status", "ok");
    cJSON_AddStringToObject(root, "mode", mode);
    cJSON_AddNumberToObject(root, "width", width);
    cJSON_AddNumberToObject(root, "height", height);
    cJSON_AddStringToObject(root, "engine", "lcatrt");
    cJSON_AddStringToObject(root, "engine_version", LCATRT_VERSION);
    cJSON_AddBoolToObject(root, "engine_kernels_available", lcat_engine_available() != 0);
    cJSON_AddItemToObject(root, "stages", stages);
    if (dual && strcmp(mode, "schema_a") != 0)
        cJSON_AddStringToObject(root, "dual_speaker_boundary",
            "SAM3 text masks are generated outside LongCatNative; runtime "
            "consumes mask_1_path/mask_2_path plus audio2_path");
    if (strcmp(mode, "schema_a") == 0)
        cJSON_AddStringToObject(root, "face_preprocess_boundary",
            "68-point landmarks, BiSeNet jaw mask and SD-VAE base latents are "
            "generated outside LongCatNative (work/reference_l5c.py); runtime "
            "consumes face_cache.bin and does Lanczos4 resize + mask paste");
    cJSON *todo = cJSON_Parse(lcat_engine_todo_json(mode));
    if (todo) cJSON_AddItemToObject(root, "todo", todo);
    else cJSON_AddArrayToObject(root, "todo");
    return root;
}
