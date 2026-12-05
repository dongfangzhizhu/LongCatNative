#define LCATRT_BUILDING_DLL 1
#include "lcat_internal.h"
#include "lcat_engine.h"
#include "lcat_cuda.h"
#include "lcat_dit_audio.h"
#include "lcat_sol_attn.h"
#include "lcat_sampler.h"
#include "lcat_rng.h"
#include "lcat_segment.h"
#include "lcat_lora.h"
#include "lcat_umt5.h"
#include "lcat_whisper.h"
#include "lcat_vae_decoder.h"
#include "lcat_vae_encoder.h"
#include "lcat_realesrgan.h"
#include "lcat_musetalk.h"
#include "lcat_sd_vae.h"
#include "lcat_whisper_tiny.h"
#include "lcat_face_blend.h"

#include <math.h>
#include <stdarg.h>

#ifdef _WIN32
#  include <windows.h>
#else
#  include <pthread.h>
#  include <unistd.h>
#endif

/* --- exported library metadata ----------------------------------------- */
const char *LCATRT_CALL lcatrt_version(void) { return LCATRT_VERSION; }
int LCATRT_CALL lcatrt_abi_version(void) { return LCATRT_ABI_VERSION; }

const char *LCATRT_CALL lcatrt_status_text(int status) {
    switch (status) {
        case LCATRT_OK:                   return "ok";
        case LCATRT_ERR_INVALID_ARGUMENT: return "invalid argument";
        case LCATRT_ERR_INVALID_JSON:     return "invalid JSON";
        case LCATRT_ERR_MODEL:            return "model error";
        case LCATRT_ERR_DEVICE:           return "device error";
        case LCATRT_ERR_GENERATE:         return "generation error";
        case LCATRT_ERR_BUSY:             return "handle busy";
        case LCATRT_ERR_CANCELLED:        return "cancelled";
        case LCATRT_ERR_OUT_OF_MEMORY:    return "out of memory";
        case LCATRT_ERR_UNSUPPORTED:      return "unsupported operation";
        case LCATRT_ERR_THREAD:           return "thread error";
        case LCATRT_ERR_FFMPEG:           return "ffmpeg error";
        default:                          return "unknown error";
    }
}

void LCATRT_CALL lcatrt_free_string(char *text) { free(text); }

char *LCATRT_CALL lcatrt_build_info(void) {
    cJSON *o = cJSON_CreateObject();
    cJSON_AddStringToObject(o, "runtime", "lcatrt");
    cJSON_AddStringToObject(o, "version", LCATRT_VERSION);
    cJSON_AddNumberToObject(o, "abi_version", LCATRT_ABI_VERSION);
    cJSON_AddStringToObject(o, "target_os",
#ifdef _WIN32
        "windows"
#else
        "linux"
#endif
    );
    cJSON_AddStringToObject(o, "engine", "native-c");
    cJSON_AddBoolToObject(o, "python_free", 1);
    cJSON_AddBoolToObject(o, "kernels_available", lcat_engine_available() != 0);
    cJSON_AddBoolToObject(o, "cuda_build", lcat_cuda_build_enabled() != 0);
    cJSON_AddBoolToObject(o, "cuda_runtime", lcat_cuda_runtime_available() != 0);
    cJSON_AddStringToObject(o, "cuda_device", lcat_cuda_device_name());
    cJSON_AddStringToObject(o, "note",
        "Planning, model discovery, device query, FFmpeg utilities and CPU/CUDA "
        "primitive kernels are live; modes 1/2/3 can produce real MP4 via the native "
        "UMT5/Whisper/DiT/sampler/VAE graph and RRDBNet x2 SR; dual-speaker mode "
        "consumes externally generated SAM3 masks (quality gaps reported per mode).");
    return lcat_json_print(o);
}

/* --- lifecycle ---------------------------------------------------------- */
int LCATRT_CALL lcatrt_create(const char *options_json,
                              lcatrt_handle **out_handle,
                              char *error, size_t error_size) {
    if (!out_handle) return LCATRT_ERR_INVALID_ARGUMENT;
    *out_handle = NULL;
    if (error && error_size) error[0] = 0;

    cJSON *opts = NULL;
    if (options_json && *options_json) {
        opts = cJSON_Parse(options_json);
        if (!opts) {
            if (error && error_size)
                snprintf(error, error_size, "invalid options JSON");
            return LCATRT_ERR_INVALID_JSON;
        }
    }

    lcatrt_handle *h = (lcatrt_handle *)calloc(1, sizeof(lcatrt_handle));
    if (!h) { cJSON_Delete(opts); return LCATRT_ERR_OUT_OF_MEMORY; }

    const char *env_model = getenv("LCATRT_MODEL_DIR");
    const char *md = lcat_json_str(opts, "model_dir",
                       env_model ? env_model : "C:/AI_Models/LongCat");
    /* Fall back to the in-project ComfyUI models tree when the NVMe copy is
     * absent (Linux / relocated installs). */
    if (!lcat_dir_exists(md)) {
        const char *alt = "D:/AI/convert/digitalhuman/ComfyUI_LongCat-Video-Avatar/ComfyUI/models";
        if (lcat_dir_exists(alt)) md = alt;
    }
    snprintf(h->model_dir, sizeof(h->model_dir), "%s", md);

    const char *mt = lcat_json_str(opts, "musetalk_dir", "C:/AI_Models/MuseTalk");
    snprintf(h->musetalk_dir, sizeof(h->musetalk_dir), "%s", mt);

    const char *env_work = getenv("LCATRT_WORK_DIR");
    const char *wd = lcat_json_str(opts, "work_dir", env_work ? env_work : "./work");
    snprintf(h->work_dir, sizeof(h->work_dir), "%s", wd);
    lcat_ensure_dir(h->work_dir);

    snprintf(h->ffmpeg, sizeof(h->ffmpeg), "%s",
             lcat_json_str(opts, "ffmpeg", "ffmpeg"));
    snprintf(h->device, sizeof(h->device), "%s",
             lcat_json_str(opts, "device", "cuda"));
    h->verbose = lcat_json_bool(opts, "verbose", 0);
    h->busy = 0;
    h->cancelled = 0;
    h->last_error[0] = 0;
    cJSON_Delete(opts);

    /* Discovery is best-effort: a missing weight file must not block a dry run. */
    lcat_models_discover(h);
    *out_handle = h;
    return LCATRT_OK;
}

void LCATRT_CALL lcatrt_destroy(lcatrt_handle *handle) {
    if (!handle) return;
    /* A generation owns a DangerousAddRef from the managed side; a direct C
     * caller should not destroy while busy. Wait briefly for the worker. */
    for (int i = 0; handle->busy && i < 200; ++i) {
#ifdef _WIN32
        Sleep(10);
#else
        usleep(10000);
#endif
    }
    if (handle->cached_vae_dec) {
        lcat_wan21_vae_decoder_free((lcat_wan21_vae_decoder *)handle->cached_vae_dec);
        handle->cached_vae_dec = NULL;
        handle->cached_vae_dec_path[0] = 0;
    }
    free(handle);
}

const char *LCATRT_CALL lcatrt_last_error(lcatrt_handle *handle) {
    return handle ? handle->last_error : "null handle";
}

/* --- introspection ------------------------------------------------------ */
char *LCATRT_CALL lcatrt_device_info(lcatrt_handle *handle) {
    if (!handle) return lcat_owned_string("{\"status\":\"error\",\"error\":\"null handle\"}");
    return lcat_json_print(lcat_device_json(handle));
}

char *LCATRT_CALL lcatrt_model_info(lcatrt_handle *handle) {
    if (!handle) return lcat_owned_string("{\"status\":\"error\",\"error\":\"null handle\"}");
    lcat_models_discover(handle);
    return lcat_json_print(lcat_models_to_json(&handle->models));
}

char *LCATRT_CALL lcatrt_pipeline_info(lcatrt_handle *handle) {
    if (!handle) return lcat_owned_string("{\"status\":\"error\",\"error\":\"null handle\"}");
    cJSON *req = cJSON_CreateObject();
    cJSON_AddStringToObject(req, "mode", "sol");
    int w = 0, hgt = 0;
    char mode[32] = {0};
    cJSON *plan = lcat_pipeline_plan(req, mode, sizeof(mode), &w, &hgt);
    cJSON_Delete(req);
    return lcat_json_print(plan);
}

/* --- generation --------------------------------------------------------- */
typedef struct {
    lcatrt_handle *handle;
    char *request;
    lcatrt_callbacks cb;       /* copied by value; delegates stay alive in .NET */
    int dry_run;
    int result_status;
    char *result_json;
    char error[1024];
    char output_path[1400];
    char base_audio_path[1400]; /* schema_a: trimmed audio for short base clip */
    char base_video_path[1400]; /* schema_a: generated or upscaled base clip */
    int64_t bytes;
    int sr_frames;       /* L2: frames written by the mode-3 SR stage */
    cJSON *phases;
    cJSON *vram_plan;     /* K6 residency budget, also emitted in result JSON */
} gen_job;

static double lcat_wall_sec(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static void gen_progress(gen_job *job, const char *phase, int done, int total) {
    if (job->cb.on_progress) {
        int rc = job->cb.on_progress(phase, done, total, job->cb.opaque);
        if (rc != 0) {
            job->handle->cancelled = 1;
            lcat_set_error(job->handle, "cancelled by progress callback");
        }
    }
}

/* --- K5: native modes 1/2 end-to-end generation ------------------------- */
#define K5_DEFAULT_PROMPT \
    "一位专业干练的年轻女主播端坐在演播室主播台前，正对镜头进行播音。" \
    "她面带自然得体的微笑，眼神坚定地注视前方，说话时伴随着自然的眨眼、" \
    "轻微的点头和克制的手势。身穿剪裁得体的深蓝色西装外套和白色内搭，" \
    "发型整洁。背景是现代化的新闻演播厅，带有柔和虚化的蓝白色科技感大屏与灯光。" \
    "中近景镜头，固定机位，柔和的专业演播室布光，画面清晰稳定，真实摄影质感。"

static int k5_fail(gen_job *job, int status, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(job->error, sizeof(job->error), fmt, ap);
    va_end(ap);
    return status;
}

static void k5_phase(gen_job *job, const char *phase, double at_ms) {
    if (!job->phases) return;
    cJSON *p = cJSON_CreateObject();
    cJSON_AddStringToObject(p, "phase", phase);
    cJSON_AddNumberToObject(p, "at_ms", at_ms);
    cJSON_AddItemToArray(job->phases, p);
}

/* --- K6: 24 GB residency plan ------------------------------------------- */
/* The DiT base is the 15-16 GB resident working set. The Wan2.1 VAE expands
 * to roughly 9.5 GB of runtime tensors; ComfyUI also needs activation
 * headroom. Both together cannot fit a 24 GB card, so the VAE decoder is
 * loaded only around decode and released before the next sampling segment. */
#define K6_VAE_RUNTIME_MB 9728.0
#define K6_HEADROOM_MB    2048.0

static cJSON *k6_vram_plan(lcatrt_handle *h, char *error, size_t error_size) {
    cJSON *dev = lcat_device_json(h);
    cJSON *plan = cJSON_CreateObject();
    cJSON *total = dev ? cJSON_GetObjectItemCaseSensitive(dev, "vram_total_mb") : NULL;
    double budget_mb = (dev && cJSON_IsNumber(total)) ? total->valuedouble : 0.0;
    double dit_mb = (double)h->models.diffusion.bytes / 1048576.0;
    double simultaneous_mb = dit_mb + K6_VAE_RUNTIME_MB + K6_HEADROOM_MB;
    double peak_mb = dit_mb + K6_HEADROOM_MB;
    int exclusive = simultaneous_mb > budget_mb;

    cJSON_AddStringToObject(plan, "strategy", "dit_streaming_vae_ephemeral");
    cJSON_AddBoolToObject(plan, "exclusive_required", exclusive);
    cJSON_AddNumberToObject(plan, "budget_mb", budget_mb);
    cJSON_AddNumberToObject(plan, "dit_resident_mb", dit_mb);
    cJSON_AddNumberToObject(plan, "vae_runtime_mb", K6_VAE_RUNTIME_MB);
    cJSON_AddNumberToObject(plan, "simultaneous_mb", simultaneous_mb);
    cJSON_AddNumberToObject(plan, "peak_resident_mb", peak_mb);
    cJSON_AddStringToObject(plan, "vae_lifetime",
        "loaded after sampling, freed before the next segment");
    cJSON_AddStringToObject(plan, "note",
        "DiT layers and UMT5/Whisper weights are streamed from safetensors; "
        "the Wan2.1 VAE decoder never co-resides with the DiT working set.");
    if (budget_mb > 0.0 && peak_mb > budget_mb) {
        if (error && error_size)
            snprintf(error, error_size,
                     "VRAM plan exceeds %0.0f MB budget: peak %.0f MB",
                     budget_mb, peak_mb);
        cJSON_Delete(dev);
        cJSON_Delete(plan);
        return NULL;
    }
    cJSON_Delete(dev);
    return plan;
}

/* Encode `n_frames` interleaved [-1,1] RGB F32 frames [n_frames, H, W, 3]
 * with the Wan2.1 VAE encoder into [16, (n_frames-1)/4+1, lat_h, lat_w].
 * Used for both start_image (n_frames=1) and previous_frames[-trim_image:]
 * during multi-segment continuation (nodes_wan.py:1767). */
static int k5_encode_video_frames(lcat_wan21_vae_encoder *enc,
                                  const float *rgb_interleaved,
                                  int n_frames, int width, int height,
                                  int lat_h, int lat_w,
                                  float **out_lat, int *out_t_ptr,
                                  char *error, size_t error_size) {
    const size_t frame_px = (size_t)width * (size_t)height;
    float *plane = (float *)malloc((size_t)3 * (size_t)n_frames * frame_px * sizeof(float));
    int out_t = 0, out_h = 0, out_w = 0;
    if (!plane) {
        snprintf(error, error_size, "VAE encode plane OOM");
        return 0;
    }
    for (int f = 0; f < n_frames; ++f) {
        const float *src = rgb_interleaved + (size_t)f * frame_px * 3;
        for (int c = 0; c < 3; ++c) {
            float *dst = plane + ((size_t)c * (size_t)n_frames + (size_t)f) * frame_px;
            for (size_t i = 0; i < frame_px; ++i)
                dst[i] = src[i * 3 + (size_t)c];
        }
    }
    lcat_wan21_vae_encode_shape(n_frames, height, width, &out_t, &out_h, &out_w);
    if (out_t < 1 || out_h != lat_h || out_w != lat_w) {
        snprintf(error, error_size,
                 "VAE encoder grid %dx%dx%d != latent %dx%d",
                 out_t, out_h, out_w, lat_h, lat_w);
        free(plane);
        return 0;
    }
    float *lat = (float *)malloc((size_t)16 * (size_t)out_t * (size_t)lat_h * (size_t)lat_w * sizeof(float));
    if (!lat) {
        snprintf(error, error_size, "VAE encode latent OOM");
        free(plane);
        return 0;
    }
    int ok = lcat_wan21_vae_encode(enc, plane, n_frames, height, width, lat,
                                   error, error_size);
    free(plane);
    if (!ok) { free(lat); return 0; }
    *out_lat = lat;
    if (out_t_ptr) *out_t_ptr = out_t;
    return 1;
}

/* Parse ComfyUI LongCatSolAttention dense_blocks string (e.g. "0,1,46,47" or
 * "0-2,45-47") into a 64-bit layer bitmask. */
static uint64_t k5_parse_dense_blocks(const char *spec) {
    if (!spec || !*spec)
        return (1ULL << 0) | (1ULL << 1) | (1ULL << 46) | (1ULL << 47);
    uint64_t mask = 0;
    const char *p = spec;
    while (*p) {
        while (*p && !isdigit((unsigned char)*p)) ++p;
        if (!*p) break;
        char *end = NULL;
        long a = strtol(p, &end, 10);
        p = end;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '-') {
            ++p;
            while (*p == ' ' || *p == '\t') ++p;
            long b = strtol(p, &end, 10);
            p = end;
            if (a > b) { long t = a; a = b; b = t; }
            for (long i = a; i <= b; ++i)
                if (i >= 0 && i < 64) mask |= (1ULL << (unsigned)i);
        } else {
            if (a >= 0 && a < 64) mask |= (1ULL << (unsigned)a);
        }
    }
    return mask;
}

/* ComfyUI ModelSamplingFLOW.percent_to_sigma with LongCat's shift=7:
 * sigma = 7*t / (1 + 6*t), t = 1 - percent. */
static float k5_percent_to_sigma(float percent) {
    if (percent <= 0.0f) return 1.0f;
    if (percent >= 1.0f) return 0.0f;
    float t = 1.0f - percent;
    return 7.0f * t / (1.0f + 6.0f * t);
}

typedef struct {
    const char *model;
    const lcat_f32_tensor *context;
    const lcat_f32_tensor *audio;
    const lcat_sol_attn_options *sol;   /* L1: mode 2 only, NULL for mode 1 */
    const float *speaker_masks;         /* L4: [speakers+1,(H/16)*(W/16)] */
    int speakers;
    size_t speaker_masks_count;
    int layers;
    float audio_strength;
    int ref_frame_index;                /* continuation identity slot */
    int ref_mask_range;                 /* latent frames that skip the ref */
    const lcat_f32_tensor *cond;        /* M9: [16,Tc,H,W] clean cond latents */
    const lcat_f32_tensor *ref;         /* continuation: [16,H,W] identity ref */
    lcat_dit_cond_cache *cond_cache;    /* M9: LongCatCache equivalent */
    const lcat_lora_ctx *lora;          /* M8a: NULL keeps the base weights */
} k5_predict_ctx;

static int k5_predict(const lcat_f32_tensor *x, float sigma,
                      lcat_f32_tensor *out, void *user,
                      char *error, size_t error_size) {
    k5_predict_ctx *p = (k5_predict_ctx *)user;
    lcat_dit_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.num_layers = p->layers;
    opts.ffn_chunk = 8192;
    opts.ref_len = (p->ref && p->ref->data) ? 1 : 0;
    opts.ref_frame_index = p->ref_frame_index;
    opts.has_ref_frame_index = 1;
    opts.ref_mask_range = p->ref_mask_range;
    opts.num_speakers = p->speakers;
    opts.audio_embed = p->audio;
    opts.audio_strength = p->audio_strength;
    opts.has_audio_strength = 1;
    opts.sol_attn = p->sol;
    opts.speaker_masks = p->speaker_masks;
    opts.speaker_masks_count = p->speaker_masks_count;
    opts.lora = p->lora;
    opts.cond_cache = p->cond_cache;
    return lcat_dit_forward(p->model, x, sigma, p->context, p->cond, p->ref,
                            &opts, out, error, error_size);
}

/* L4/L4b: multi-speaker generation needs one voice per speaker.  Speaker masks
 * come from an external SAM3 detector, exactly as in the ComfyUI graph, but
 * they are optional: nodes_wan.py falls back to the left/right halves of the
 * frame when no boxes are supplied, so a request without masks is valid and
 * gets the same default routing here (see lcat_speaker_masks_build_n). */
typedef struct {
    const char *audio[3];   /* audio1..3, [0] always present */
    const char *mask[3];    /* optional SAM3 masks */
    int speakers;
} k5_speakers;

static int k5_resolve_speakers(gen_job *job, cJSON *req, k5_speakers *sp) {
    memset(sp, 0, sizeof(*sp));
    sp->audio[0] = lcat_json_str(req, "audio_path", "");
    sp->audio[1] = lcat_json_str(req, "audio2_path", "");
    sp->audio[2] = lcat_json_str(req, "audio3_path", "");
    sp->mask[0]  = lcat_json_str(req, "mask_1_path", "");
    sp->mask[1]  = lcat_json_str(req, "mask_2_path", "");
    sp->mask[2]  = lcat_json_str(req, "mask_3_path", "");

    /* `dual` is the v1 field; `speakers` is additive and can be 1..3.  A
     * present audio3_path implies three speakers even when the caller only
     * set dual=true. */
    int speakers = lcat_json_int(req, "speakers", 0);
    if (speakers <= 0) {
        if (lcat_json_bool(req, "dual", 0) ||
            (sp->audio[1] && *sp->audio[1])) speakers = 2;
        else speakers = 1;
    }
    if (sp->audio[2] && *sp->audio[2]) {
        if (speakers < 3) speakers = 3;
    }
    if (speakers < 1 || speakers > 3)
        return k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
                       "speakers must be 1..3, got %d", speakers);
    for (int s = 1; s < speakers; ++s) {
        if (!sp->audio[s] || !*sp->audio[s] || !lcat_file_exists(sp->audio[s]))
            return k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
                           "speakers=%d requires an existing audio%d_path; got '%s'",
                           speakers, s + 1,
                           sp->audio[s] ? sp->audio[s] : "");
    }
    /* A mask path that exists is consumed; a missing one falls back to the
     * default region instead of failing the request.  A path that was given
     * but does not exist is still an error: silently ignoring a typo would
     * route the audio to the wrong part of the frame. */
    for (int s = 0; s < speakers; ++s) {
        if (sp->mask[s] && *sp->mask[s] && !lcat_file_exists(sp->mask[s]))
            return k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
                           "mask_%d_path does not exist: '%s'", s + 1,
                           sp->mask[s]);
    }
    sp->speakers = speakers;
    return LCATRT_OK;
}

/* P0-4: process-level cache of the UMT5-XXL prompt embedding.
 *
 * The encoder costs 6-10 s per generate() and the prompt is constant across
 * repeated runs of the same job, so the embedding ([max_len, 4096] F32, ~8 MB)
 * is worth keeping.  Keyed on (model path, prompt, max_len); the token ids and
 * mask the encoder also fills are write-only in this file, so a hit can skip
 * the whole call. */
typedef struct {
    int valid;
    int max_len;
    char *model;
    char *prompt;
    float *data;
} lcat_text_cache;
static lcat_text_cache g_text_cache;

static char *text_cache_dup(const char *s) {
    size_t n = s ? strlen(s) + 1 : 1;
    char *p = (char *)malloc(n);
    if (!p) return NULL;
    if (s) memcpy(p, s, n); else p[0] = 0;
    return p;
}

static int text_cache_get(const char *model, const char *prompt, int max_len,
                          lcat_f32_tensor *out) {
    if (!g_text_cache.valid || g_text_cache.max_len != max_len ||
        !g_text_cache.model || !g_text_cache.prompt ||
        strcmp(g_text_cache.model, model ? model : "") ||
        strcmp(g_text_cache.prompt, prompt ? prompt : ""))
        return 0;
    {
        const size_t n = (size_t)max_len * 4096;
        float *copy = (float *)malloc(n * sizeof(float));
        if (!copy) return 0;
        memcpy(copy, g_text_cache.data, n * sizeof(float));
        memset(out, 0, sizeof(*out));
        out->ndim = 3;
        out->shape[0] = 1;
        out->shape[1] = max_len;
        out->shape[2] = 4096;
        out->data = copy;
    }
    return 1;
}

static void text_cache_put(const char *model, const char *prompt, int max_len,
                           const lcat_f32_tensor *t) {
    const size_t n = (size_t)max_len * 4096;
    float *copy;
    char *m, *p;
    if (!t || !t->data || t->ndim != 3 || t->shape[1] != max_len ||
        t->shape[2] != 4096)
        return;
    copy = (float *)malloc(n * sizeof(float));
    m = text_cache_dup(model);
    p = text_cache_dup(prompt);
    if (!copy || !m || !p) { free(copy); free(m); free(p); return; }
    memcpy(copy, t->data, n * sizeof(float));
    free(g_text_cache.data);
    free(g_text_cache.model);
    free(g_text_cache.prompt);
    g_text_cache.data = copy;
    g_text_cache.model = m;
    g_text_cache.prompt = p;
    g_text_cache.max_len = max_len;
    g_text_cache.valid = 1;
}

static int gen_longcat(gen_job *job, cJSON *req, const char *mode,
                       int width, int height,
                       const char *audio_override, const char *out_override,
                       double *elapsed) {
    lcatrt_handle *h = job->handle;
    const char *image = lcat_json_str(req, "image_path", "");
    const char *prompt = lcat_json_str(req, "prompt", K5_DEFAULT_PROMPT);
    const char *out = (out_override && *out_override) ? out_override
                                                      : lcat_json_str(req, "output_path", "");
    uint64_t seed = (uint64_t)lcat_json_int(req, "seed", 42);
    int max_len = lcat_json_int(req, "text_max_len", 512);
    int layers = lcat_json_int(req, "dit_layers", 48);
    int fps = lcat_json_int(req, "fps", 25);
    /* The default used to be 93 frames (t = 24), then 25.  Neither number was
     * a property of the model -- both came out of bugs that are now fixed:
     *
     *   1. the DiT was fed `sigma` where the reference feeds `sigma * 1000`
     *      (comfy/model_base.py:235), so the AdaLN modulation landed in the
     *      wrong place and any long sequence smeared;
     *   2. the noise came from a hand-rolled RNG instead of torch's, so a
     *      "same seed" A/B was comparing two unrelated trajectories;
     *   3. the sampler default was `res_multistep`, while the reference
     *      workflow's node 122 is `euler`.
     *
     * Re-measured after all three fixes -- 480x832, 2.4 s / 60 frames, seed 42,
     * against the ComfyUI reference at length=61 (QUALITY.md §12):
     *
     *   config              hf     contrast  dContrast   td     wall
     *   reference          5.68      60.2       +1.6     3.64     --
     *   segment 61 (t 16)  5.50      60.7       +1.8     3.72   60-81 s
     *   segment 25 (t 7)   5.86      62.2       +3.4     3.17   96-113 s
     *
     * The long segment wins on every axis that separates the two: the
     * three-segment run drifts +3.4 in contrast across the clip (a brightness
     * step at each seam) and its frame-to-frame delta is 13% below the
     * reference, i.e. the stitched result is flatter.  High-frequency energy is
     * within 4% either side, so it does not decide.  Longer segments are also
     * 1.4-1.5x faster, because every segment re-encodes its predecessor
     * through the VAE and re-extracts its audio features.  Peak VRAM measured
     * the same in both runs (22.4 GiB), so it is set by the weights and the
     * activation arena, not by the segment length.
     *
     * So 61 (t = 16) is the default and matches the reference workflow.  The
     * planner still honours whatever the caller asks for; the CLI only warns
     * above 61 because that is where one segment stops covering the whole
     * clip, not because quality drops. */
    int seg_req = lcat_json_int(req, "segment_frames", 61);
    int overlap = lcat_json_int(req, "overlap_frames", 1);
    float strength = (float)lcat_json_double(req, "audio_strength", 1.0);
    int ref_index = lcat_json_int(req, "ref_frame_index", 10);
    int ref_range = lcat_json_int(req, "ref_mask_frame_range", 0);
    /* M9: nodes_wan.py's video_frame_offset picks the audio window of the full
     * video; each segment adds its own stride to it. */
    int video_frame_offset = lcat_json_int(req, "video_frame_offset", 0);
    int dual_audio_concat = lcat_json_bool(req, "dual_audio_concat", 0);
    float dmd_strength = (float)lcat_json_double(req, "dmd_lora_strength", 1.0);
    float opsd_strength = (float)lcat_json_double(req, "opsd_lora_strength", 1.0);
    int status = LCATRT_ERR_GENERATE;
    int rc = 0, i = 0, segments_ready = 0, write_frames = 0;
    int lat_h = 0, lat_w = 0, seg_frames = 0;
    int mask_w = 0, mask_h = 0, speakers = 1;
    int pcm_samples = 0, audio_frames_total = 0;
    int pcm_samples_sp[3] = {0, 0, 0};
    double duration = 0.0, t0 = 0.0, now = 0.0;
    size_t plane = 0, latent_elems = 0, frame_elems = 0;
    int32_t *ids = NULL;
    uint8_t *mask = NULL;
    unsigned char *mask_bytes[3] = {NULL, NULL, NULL};
    float *speaker_masks = NULL;
    float *pcm_sp[3] = {NULL, NULL, NULL};
    float *pcm = NULL, *image_rgb = NULL, *image_lat = NULL;
    float *prev_cond_lat = NULL;
    float *stitched = NULL;
    const float **segments = NULL;
    k5_speakers spk;
    char combined_audio_path[1400] = {0};
    const char *soundtrack_path = NULL;
    lcat_f32_tensor ctx3 = {0}, ctx2 = {0};
    lcat_f32_tensor all_layers_sp[3] = {{0}, {0}, {0}};
    lcat_f32_tensor raw_audio = {0}, raw_multi = {0};
    lcat_f32_tensor multi_feat[3] = {{0}, {0}, {0}};
    lcat_f32_tensor audio_proj = {0};
    lcat_f32_tensor latent = {0}, noise = {0}, opsd = {0}, final = {0};
    lcat_f32_tensor cond = {0}, ref_t = {0};
    lcat_dit_cond_cache cond_cache;
    int cond_cache_want = 0, cond_cache_dtype = LCAT_DIT_CACHE_F32;
    int cond_cache_inited = 0;
    float *seg_rgb = NULL, *trimmed = NULL;
    lcat_segment_options segopt;
    lcat_segment_schedule sched;
    lcat_whisper_options whisper_opts;
    lcat_wan21_vae_decoder *decoder = NULL;
    lcat_wan21_vae_encoder *encoder = NULL;
    k5_predict_ctx pctx;
    lcat_lora_ctx lora_ctx;
    int lora_loaded = 0;
    lcat_sol_attn_options sol_opts;
    struct stat st;

    memset(&segopt, 0, sizeof(segopt));
    memset(&sched, 0, sizeof(sched));
    memset(&whisper_opts, 0, sizeof(whisper_opts));
    memset(&pctx, 0, sizeof(pctx));
    memset(&lora_ctx, 0, sizeof(lora_ctx));
    memset(&cond_cache, 0, sizeof(cond_cache));
    memset(&spk, 0, sizeof(spk));
    /* L1: LongCatSolAttention node parameters (mode 2 only).  start_percent
     * is 0.15 in the WebUI; ComfyUI converts it to sigma(0.85)=0.975409836,
     * so only the first step (sigma=1.0) stays dense. */
    lcat_sol_attn_defaults(&sol_opts);
    sol_opts.tau = (float)lcat_json_double(req, "sol_tau", 1.3);
    sol_opts.token_aug = lcat_json_int(req, "sol_token_aug", 256);
    sol_opts.sigma_start = k5_percent_to_sigma(
        (float)lcat_json_double(req, "sol_start_percent", 0.15));
    sol_opts.sigma_end = k5_percent_to_sigma(
        (float)lcat_json_double(req, "sol_end_percent", 1.0));
    /* 16384, not 12288: 480x832 is 1560 tokens per latent frame, so t=7 is
     * 10920 (dense) and t=9 is 14040.  At 12288 the t=9 segment silently
     * switched to block-sparse, and a latent-level A/B (same image, audio,
     * seed; dense vs sparse at t=9) shows sparse costs 10% whole-frame HF and
     * up to 50% in the hair blocks, while saving nothing measurable in a
     * cold single-job run (59.5 s vs 60.0 s).  Raising the threshold keeps
     * 480x832 dense through t=9 and still leaves block-sparse active for the
     * resolutions it was designed for (720p t=7 is ~24.6k tokens). */
    sol_opts.min_tokens = lcat_json_int(req, "sol_min_tokens", 16384);
    sol_opts.dense_blocks = k5_parse_dense_blocks(
        lcat_json_str(req, "sol_dense_blocks", "0,1,46,47"));
    if (strcmp(mode, "sol") != 0) sol_opts.enabled = 0;
    t0 = lcat_wall_sec();

    if (audio_override && *audio_override) {
        /* Mode 4 base-clip generation uses the single trimmed audio track. */
        spk.audio[0] = audio_override;
        spk.speakers = 1;
    } else {
        status = k5_resolve_speakers(job, req, &spk);
        if (status != LCATRT_OK) return status;
    }
    speakers = spk.speakers;
    if (!image || !*image || !spk.audio[0] || !*spk.audio[0])
        return k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
                       "modes 1/2 require image_path and audio_path");
    if (width <= 0 || height <= 0 || (width % 8) || (height % 8))
        return k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
                       "width/height must be positive multiples of 8, got %dx%d", width, height);
    if (!h->models.diffusion.present || !h->models.text_encoder.present ||
        !h->models.audio_encoder.present || !h->models.vae.present)
        return k5_fail(job, LCATRT_ERR_MODEL,
                       "modes 1/2 need diffusion/text/audio/VAE weights; run model_info first");
    job->vram_plan = k6_vram_plan(h, job->error, sizeof(job->error));
    if (!job->vram_plan) return LCATRT_ERR_OUT_OF_MEMORY;
    k5_phase(job, "vram_plan", (lcat_wall_sec() - t0) * 1000.0);

    /* The default prompt tokenises to 154 ids; SentencePiece Viterbi needs a
     * buffer at least as long as the tokenised text. */
    if (max_len < 160 || max_len > 512) max_len = 512;
    if (layers < 1 || layers > 48) layers = 48;
    if (fps < 1) fps = 25;
    seg_frames = ((seg_req - 1) / 4) * 4 + 1;
    if (seg_frames < 5) seg_frames = 5;
    else if (seg_frames > 93) seg_frames = 93;
    if (overlap < 1) overlap = 1;
    if (overlap >= seg_frames)
        return k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
                       "overlap_frames (%d) must be smaller than segment_frames (%d)",
                       overlap, seg_frames);
    /* nodes_wan.py: audio_strength >= 0.0 (0.0 = pure null-audio state). */
    if (strength < 0.0f) strength = 0.0f;

    if (out && *out) snprintf(job->output_path, sizeof(job->output_path), "%s", out);
    else snprintf(job->output_path, sizeof(job->output_path),
                  "%s/longcat_%s_%llu.mp4", h->work_dir, mode,
                  (unsigned long long)seed);

    gen_progress(job, "decode_inputs", 0, 100);
    image_rgb = (float *)malloc(3 * (size_t)width * (size_t)height * sizeof(float));
    if (!image_rgb) return k5_fail(job, LCATRT_ERR_OUT_OF_MEMORY, "image buffer OOM");
    rc = lcat_media_decode_image(h, image, width, height, image_rgb,
                                 job->error, sizeof(job->error));
    if (rc != LCATRT_OK) { status = rc; goto cleanup; }

    /* One PCM buffer per speaker.  In dual_audio_concat mode (ComfyUI
     * longcat_avatar_2speakers.json), speakers speak sequentially: speaker s
     * gets [silence(before), audio_s, silence(after)].  In parallel mode,
     * shorter tracks are zero-padded to the longest track. */
    for (int s = 0; s < speakers; ++s) {
        rc = lcat_media_decode_audio(h, spk.audio[s], 16000, &pcm_sp[s],
                                     &pcm_samples_sp[s], job->error,
                                     sizeof(job->error));
        if (rc != LCATRT_OK) { status = rc; goto cleanup; }
        if (pcm_samples_sp[s] <= 0) {
            status = k5_fail(job, LCATRT_ERR_FFMPEG,
                             "audio%d decoded to zero samples", s + 1);
            goto cleanup;
        }
    }
    if (speakers > 1 && dual_audio_concat) {
        int total_n = 0;
        for (int s = 0; s < speakers; ++s) total_n += pcm_samples_sp[s];
        int offset = 0;
        for (int s = 0; s < speakers; ++s) {
            float *buf = (float *)calloc((size_t)total_n, sizeof(float));
            if (!buf) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }
            memcpy(buf + offset, pcm_sp[s], (size_t)pcm_samples_sp[s] * sizeof(float));
            offset += pcm_samples_sp[s];
            free(pcm_sp[s]);
            pcm_sp[s] = buf;
            pcm_samples_sp[s] = total_n;
        }
        pcm_samples = total_n;
    } else {
        pcm_samples = pcm_samples_sp[0];
        for (int s = 1; s < speakers; ++s)
            if (pcm_samples_sp[s] > pcm_samples) pcm_samples = pcm_samples_sp[s];
        for (int s = 0; s < speakers; ++s) {
            if (pcm_samples_sp[s] >= pcm_samples) continue;
            float *grown = (float *)realloc(pcm_sp[s],
                                            (size_t)pcm_samples * sizeof(float));
            if (!grown) {
                status = k5_fail(job, LCATRT_ERR_OUT_OF_MEMORY,
                                 "audio%d padding OOM", s + 1);
                goto cleanup;
            }
            pcm_sp[s] = grown;
            memset(pcm_sp[s] + pcm_samples_sp[s], 0,
                   (size_t)(pcm_samples - pcm_samples_sp[s]) * sizeof(float));
            pcm_samples_sp[s] = pcm_samples;
        }
    }
    soundtrack_path = spk.audio[0];
    if (speakers > 1) {
        snprintf(combined_audio_path, sizeof(combined_audio_path),
                 "%s/lcat_multi_audio_%llu.wav", h->work_dir,
                 (unsigned long long)seed);
        if (lcat_media_combine_audio(h, spk.audio, speakers, dual_audio_concat,
                                     combined_audio_path, job->error,
                                     sizeof(job->error)) == LCATRT_OK) {
            soundtrack_path = combined_audio_path;
        }
    }
    pcm = pcm_sp[0];
    duration = (double)pcm_samples / 16000.0;
    if (speakers > 1) gen_progress(job, "decode_audio2", 100, 100);
    gen_progress(job, "decode_inputs", 100, 100);
    k5_phase(job, "decode_inputs", (lcat_wall_sec() - t0) * 1000.0);

    gen_progress(job, "text_encode", 0, 100);
    ids = (int32_t *)calloc((size_t)max_len, sizeof(int32_t));
    mask = (uint8_t *)calloc((size_t)max_len, 1);
    if (!ids || !mask) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }
    if (!text_cache_get(h->models.text_encoder.path, prompt, (int)max_len,
                        &ctx3)) {
        if (!lcat_umt5_encode_text(h->models.text_encoder.path, prompt,
                                   ids, mask, max_len, &ctx3,
                                   job->error, sizeof(job->error))) {
            status = LCATRT_ERR_GENERATE; goto cleanup;
        }
        text_cache_put(h->models.text_encoder.path, prompt, (int)max_len, &ctx3);
    }
    if (ctx3.ndim != 3 || ctx3.shape[0] != 1 ||
        ctx3.shape[1] != (int64_t)max_len || ctx3.shape[2] != 4096) {
        status = k5_fail(job, LCATRT_ERR_GENERATE,
                         "unexpected UMT5 output shape [%lld,%lld,%lld]",
                         (long long)ctx3.shape[0], (long long)ctx3.shape[1],
                         (long long)ctx3.shape[2]);
        goto cleanup;
    }
    ctx2 = ctx3;
    ctx2.ndim = 2; ctx2.shape[0] = max_len; ctx2.shape[1] = 4096;
    ctx2.shape[2] = ctx2.shape[3] = 0;
    gen_progress(job, "text_encode", 100, 100);
    k5_phase(job, "text_encode", (lcat_wall_sec() - t0) * 1000.0);

    gen_progress(job, "whisper_encode", 0, 100);
    whisper_opts.layers = 32;
    for (int s = 0; s < speakers; ++s) {
        int frames_out = 0;
        if (!lcat_whisper_encode_planes(h->models.audio_encoder.path,
                                        pcm_sp[s], pcm_samples_sp[s],
                                        &all_layers_sp[s], &frames_out,
                                        job->error, sizeof(job->error))) {
            status = LCATRT_ERR_GENERATE; goto cleanup;
        }
        if (frames_out < 1) {
            status = k5_fail(job, LCATRT_ERR_GENERATE,
                             "audio%d produced no 25 Hz frames", s + 1);
            goto cleanup;
        }
        if (s == 0) audio_frames_total = frames_out;
        else if (frames_out != audio_frames_total) {
            status = k5_fail(job, LCATRT_ERR_GENERATE,
                             "audio%d frame count %d != audio1 %d", s + 1,
                             frames_out, audio_frames_total);
            goto cleanup;
        }
    }
    gen_progress(job, "whisper_encode", 100, 100);
    k5_phase(job, "whisper_encode", (lcat_wall_sec() - t0) * 1000.0);

    lat_h = height / 8;
    lat_w = width / 8;
    plane = (size_t)lat_h * (size_t)lat_w;
    /* M9: encode the reference frame with the real Wan2.1 VAE encoder. */
    gen_progress(job, "vae_encode_ref", 0, 100);
    encoder = lcat_wan21_vae_encoder_load(h->models.vae.path,
                                          job->error, sizeof(job->error));
    if (!encoder) { status = LCATRT_ERR_MODEL; goto cleanup; }
    {
        int ref_t_out = 0;
        if (!k5_encode_video_frames(encoder, image_rgb, 1, width, height,
                                    lat_h, lat_w, &image_lat, &ref_t_out,
                                    job->error, sizeof(job->error)) ||
            ref_t_out != 1) {
            status = LCATRT_ERR_GENERATE; goto cleanup;
        }
    }
    lcat_wan21_vae_encoder_free(encoder);
    encoder = NULL;
    gen_progress(job, "vae_encode_ref", 100, 100);
    k5_phase(job, "vae_encode_ref", (lcat_wall_sec() - t0) * 1000.0);

    if (speakers > 1) {
        mask_w = lat_w / 2;
        mask_h = lat_h / 2;
        if (mask_w <= 0 || mask_h <= 0) {
            status = k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
                             "speaker masks need width/height >= 16, got %dx%d",
                             width, height);
            goto cleanup;
        }
        gen_progress(job, "dual_mask_decode", 0, 100);
        speaker_masks = (float *)calloc((size_t)(speakers + 1) * (size_t)mask_w *
                                        (size_t)mask_h, sizeof(float));
        if (!speaker_masks) {
            status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup;
        }
        for (int s = 0; s < speakers; ++s) {
            if (!spk.mask[s] || !*spk.mask[s]) continue;  /* default region */
            mask_bytes[s] = (unsigned char *)malloc((size_t)mask_w * (size_t)mask_h);
            if (!mask_bytes[s]) {
                status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup;
            }
            rc = lcat_media_decode_speaker_mask(h, spk.mask[s], width, height,
                                                mask_w, mask_h, mask_bytes[s],
                                                job->error, sizeof(job->error));
            if (rc != LCATRT_OK) { status = rc; goto cleanup; }
        }
        rc = lcat_speaker_masks_build_n((const unsigned char *const *)mask_bytes,
                                        speakers, mask_w, mask_h, speaker_masks,
                                        job->error, sizeof(job->error));
        if (rc != LCATRT_OK) { status = rc; goto cleanup; }
        gen_progress(job, "dual_mask_decode", 100, 100);
        k5_phase(job, "dual_mask_decode", (lcat_wall_sec() - t0) * 1000.0);
    }
    gen_progress(job, "prepare_sampler", 100, 100);

    segopt.segment_frames = seg_frames;
    segopt.overlap_frames = overlap;
    segopt.fps = fps;
    if (!lcat_segment_plan(duration, seed, &segopt, &sched,
                           job->error, sizeof(job->error))) {
        status = LCATRT_ERR_GENERATE; goto cleanup;
    }
    if (sched.count <= 0 || sched.total_frames <= 0) {
        status = k5_fail(job, LCATRT_ERR_GENERATE, "empty segment schedule");
        goto cleanup;
    }
    segments = (const float **)calloc((size_t)sched.count, sizeof(float *));
    stitched = (float *)malloc((size_t)sched.total_frames * 3 *
                               (size_t)width * (size_t)height * sizeof(float));
    if (!segments || !stitched) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }
    gen_progress(job, "prepare_segments", 100, 100);

    /* ComfyUI's LongCat-Avatar workflow (nodes 2, 3, 120, 121) runs the 4
     * high-noise steps with the DMD rank-128 LoRA and the 4 low-noise steps
     * with the OPSD one, using LoraLoaderBypassModelOnly so the base never reloads. */
    if (lcat_json_bool(req, "use_bypass_lora", 1)) {
        if (!h->models.lora_dmd.present || !h->models.lora_opsd.present) {
            status = k5_fail(job, LCATRT_ERR_MODEL,
                             "use_bypass_lora=true requires the DMD and OPSD "
                             "rank-128 LoRAs (missing: %s%s); pass "
                             "use_bypass_lora=false to sample base weights only",
                             !h->models.lora_opsd.present
                                 ? "opsd_lora_rank128 " : "",
                             !h->models.lora_dmd.present
                                 ? "dmd_lora_rank128" : "");
            goto cleanup;
        }
        if (!lcat_lora_init(&lora_ctx, h->models.lora_dmd.path,
                            h->models.lora_opsd.path,
                            job->error, sizeof(job->error))) {
            status = LCATRT_ERR_MODEL;
            goto cleanup;
        }
        lora_loaded = 1;
    }
    pctx.lora = lora_loaded ? &lora_ctx : NULL;

    pctx.model = h->models.diffusion.path;
    pctx.context = &ctx2;
    pctx.layers = layers;
    pctx.audio_strength = strength;
    pctx.sol = &sol_opts;
    pctx.speakers = speakers;
    pctx.speaker_masks = speakers > 1 ? speaker_masks : NULL;
    pctx.speaker_masks_count = speakers > 1
        ? (size_t)(speakers + 1) * (size_t)mask_w * (size_t)mask_h : 0;
    pctx.ref_frame_index = ref_index;
    pctx.ref_mask_range = ref_range;
    /* Identity reference view of image_lat: [16, lat_h, lat_w]. */
    ref_t.ndim = 3;
    ref_t.shape[0] = 16;
    ref_t.shape[1] = lat_h;
    ref_t.shape[2] = lat_w;
    ref_t.data = image_lat;
    {
        const char *cdev = lcat_json_str(req, "longcat_cache", "auto");
        const char *cdt = lcat_json_str(req, "longcat_cache_dtype", "default");
        /* M7: bf16 is the lossless choice for the device path (it is what the
         * tensor-core GEMM reads anyway) and halves both the host footprint
         * and the per-layer upload.  "f32" keeps the old behaviour, and a
         * CPU-only run stays on f32 because the host path would have to
         * dequantize on every layer. */
        cond_cache_dtype = lcat_cuda_runtime_available()
                               ? LCAT_DIT_CACHE_BF16 : LCAT_DIT_CACHE_F32;
        cond_cache_want = !(cdev && (!strcmp(cdev, "off") || !strcmp(cdev, "0") ||
                                     !strcmp(cdev, "false")));
        if (cdt && !strcmp(cdt, "f32")) cond_cache_dtype = LCAT_DIT_CACHE_F32;
        else if (cdt && !strcmp(cdt, "bf16")) cond_cache_dtype = LCAT_DIT_CACHE_BF16;
        else if (cdt && !strcmp(cdt, "int8")) cond_cache_dtype = LCAT_DIT_CACHE_I8;
        else if (cdt && !strcmp(cdt, "int4")) cond_cache_dtype = LCAT_DIT_CACHE_I4;
    }

    for (i = 0; i < sched.count; ++i) {
        int frames = sched.items[i].frames;
        int start = (int)sched.items[i].frame_offset + video_frame_offset;
        int dec_frames = 0;
        int seg_tc = 1;
        int seg_nref = 0;
        if (h->cancelled) {
            status = LCATRT_ERR_CANCELLED;
            snprintf(job->error, sizeof(job->error), "generation cancelled");
            goto cleanup;
        }
        if (start < 0) start = 0;

        /* Multi-segment continuation (nodes_wan.py:1764-1774):
         * Segment 0 uses start_image (Tc=1, ref=NULL).
         * Segment i>0 re-encodes the last trim_image frames of segment i-1 as
         * cond_latents (Tc = (trim_image-1)/4 + 1) and passes start_image as
         * reference_latent (n_ref=1) to maintain identity and motion continuity. */
        free(prev_cond_lat); prev_cond_lat = NULL;
        if (i > 0 && segments[i - 1]) {
            int prev_frames = sched.items[i - 1].frames;
            int ov = overlap < prev_frames ? overlap : prev_frames;
            int trim_img = ((ov - 1) / 4) * 4 + 1;
            if (trim_img < 1) trim_img = 1;
            const float *prev_tail = segments[i - 1] +
                (size_t)(prev_frames - trim_img) * 3 * (size_t)width * (size_t)height;
            gen_progress(job, "vae_encode_prev", 0, 100);
            encoder = lcat_wan21_vae_encoder_load(h->models.vae.path,
                                                  job->error, sizeof(job->error));
            if (!encoder) { status = LCATRT_ERR_MODEL; goto cleanup; }
            if (!k5_encode_video_frames(encoder, prev_tail, trim_img, width, height,
                                        lat_h, lat_w, &prev_cond_lat, &seg_tc,
                                        job->error, sizeof(job->error))) {
                status = LCATRT_ERR_GENERATE; goto cleanup;
            }
            lcat_wan21_vae_encoder_free(encoder);
            encoder = NULL;
            gen_progress(job, "vae_encode_prev", 100, 100);
            cond.ndim = 4;
            cond.shape[0] = 16; cond.shape[1] = seg_tc;
            cond.shape[2] = lat_h; cond.shape[3] = lat_w;
            cond.data = prev_cond_lat;
            seg_nref = 1;
        } else {
            cond.ndim = 4;
            cond.shape[0] = 16; cond.shape[1] = 1;
            cond.shape[2] = lat_h; cond.shape[3] = lat_w;
            cond.data = image_lat;
            seg_tc = 1;
            seg_nref = 0;
        }

        /* Reset LongCatCache for this segment's condition shape (n_ref + seg_tc). */
        if (cond_cache_inited) {
            lcat_dit_cache_free(&cond_cache);
            cond_cache_inited = 0;
        }
        if (cond_cache_want && lat_h >= 2 && lat_w >= 2) {
            const int dit_hw = (lat_h / 2) * (lat_w / 2);
            const int cache_len = (seg_nref + seg_tc) * dit_hw;
            if (!lcat_dit_cache_init_dtype(&cond_cache, layers, cache_len,
                                           cond_cache_dtype)) {
                status = k5_fail(job, LCATRT_ERR_OUT_OF_MEMORY,
                                 "LongCatCache init failed (layers=%d len=%d)",
                                 layers, cache_len);
                goto cleanup;
            }
            cond_cache_inited = 1;
        }

        /* [frames,5,5,1280] per speaker -> MultiTalk projection. */
        for (int s = 0; s < speakers; ++s) {
            memset(&raw_multi, 0, sizeof(raw_multi));
            if (!lcat_whisper_planes_window(&all_layers_sp[s], start,
                                            start + frames, &raw_multi,
                                            job->error, sizeof(job->error))) {
                status = LCATRT_ERR_GENERATE; goto cleanup;
            }
            if (speakers == 1) {
                raw_audio = raw_multi;
                memset(&raw_multi, 0, sizeof(raw_multi));
            } else {
                multi_feat[s] = raw_multi;
                memset(&raw_multi, 0, sizeof(raw_multi));
            }
        }
        if (speakers == 1) {
            raw_audio.shape[0] = 1;
            raw_audio.shape[1] = frames;
            raw_audio.shape[2] = 5;
            raw_audio.shape[3] = 5 * 1280;
            if (!lcat_dit_audio_project(pctx.model, &raw_audio, 1, &audio_proj,
                                        job->error, sizeof(job->error))) {
                status = LCATRT_ERR_GENERATE; goto cleanup;
            }
        } else {
            size_t per_speaker = (size_t)frames * 5 * 5 * 1280;
            memset(&raw_multi, 0, sizeof(raw_multi));
            raw_multi.ndim = 4;
            raw_multi.shape[0] = speakers;
            raw_multi.shape[1] = frames;
            raw_multi.shape[2] = 5;
            raw_multi.shape[3] = 5 * 1280;
            raw_multi.data = (float *)malloc((size_t)speakers * per_speaker *
                                             sizeof(float));
            if (!raw_multi.data) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }
            for (int s = 0; s < speakers; ++s)
                memcpy(raw_multi.data + (size_t)s * per_speaker,
                       multi_feat[s].data, per_speaker * sizeof(float));
            for (int s = 0; s < speakers; ++s) lcat_f32_free(&multi_feat[s]);
            if (!lcat_dit_audio_project(pctx.model, &raw_multi, speakers,
                                        &audio_proj, job->error,
                                        sizeof(job->error))) {
                status = LCATRT_ERR_GENERATE; goto cleanup;
            }
        }
        lcat_f32_free(&raw_audio);
        lcat_f32_free(&raw_multi);
        pctx.audio = &audio_proj;
        gen_progress(job, "audio_features_segment", 100, 100);

        int t = (frames + 3) / 4;
        dec_frames = 4 * t - 3;
        latent_elems = 16 * (size_t)t * plane;
        latent.ndim = noise.ndim = opsd.ndim = final.ndim = 4;
        latent.shape[0] = noise.shape[0] = opsd.shape[0] = final.shape[0] = 16;
        latent.shape[1] = noise.shape[1] = opsd.shape[1] = final.shape[1] = t;
        latent.shape[2] = noise.shape[2] = opsd.shape[2] = final.shape[2] = lat_h;
        latent.shape[3] = noise.shape[3] = opsd.shape[3] = final.shape[3] = lat_w;
        latent.data = (float *)malloc(latent_elems * sizeof(float));
        noise.data = (float *)malloc(latent_elems * sizeof(float));
        if (!latent.data || !noise.data) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }
        /* ComfyUI's LongCatAvatarToVideo returns
         *   torch.zeros([1, 16, (length-1)//4+1, H//8, W//8])
         * as the sampler's latent_image (nodes_wan.py:1758), and
         * comfy.sample.prepare_noise fills the noise with
         * torch.randn(..., generator=torch.manual_seed(seed), device="cpu").
         * Matching that generator is what makes "same seed" mean "same
         * video"; the first step is x = sigma_max*noise + (1-sigma_max)*latent
         * with sigma_max = 1, so the latent has to be zeros and not a second
         * noise draw. */
        lcat_torch_randn(noise.data, latent_elems, sched.items[i].noise_seed);
        memset(latent.data, 0, latent_elems * sizeof(float));
        /* Diagnostic: replay the reference implementation's noise so the two
         * trajectories can be diffed frame by frame.  LCAT_NOISE_FILE points at
         * a raw float32 [16,t,lat_h,lat_w] dump; LCAT_NOISE_OFFSET picks which
         * segment of a multi-segment run it applies to (default 0). */
        {
            const char *nf = getenv("LCAT_NOISE_FILE");
            const char *no = getenv("LCAT_NOISE_OFFSET");
            const int want_off = no ? atoi(no) : 0;
            if (nf && *nf && i == want_off) {
                FILE *fp = fopen(nf, "rb");
                if (fp) {
                    size_t got = fread(noise.data, sizeof(float), latent_elems, fp);
                    fclose(fp);
                    if (got == latent_elems)
                        fprintf(stderr, "[lcat] noise <- %s (%zu floats)\n",
                                nf, got);
                    else
                        fprintf(stderr, "[lcat] noise file %s short: %zu/%zu\n",
                                nf, got, latent_elems);
                } else {
                    fprintf(stderr, "[lcat] cannot open noise file %s\n", nf);
                }
            }
        }
        if (t > seg_tc) {
            pctx.cond = &cond;
            pctx.ref = seg_nref ? &ref_t : NULL;
            pctx.cond_cache = cond_cache_inited ? &cond_cache : NULL;
        } else {
            pctx.cond = NULL;
            pctx.ref = NULL;
            pctx.cond_cache = NULL;
        }

        /* Parity fix: ComfyUI runs DMD on high sigmas (steps 0..3, add_noise=true)
         * and OPSD on low sigmas (steps 4..7, add_noise=false) — see nodes 2/3/120/121
         * in longcat_avatar_single_speaker.json and nodes_wan.py:1773. */
        if (lora_loaded &&
            !lcat_lora_set_active(&lora_ctx, LCAT_LORA_DMD, dmd_strength,
                                  job->error, sizeof(job->error))) {
            status = LCATRT_ERR_MODEL; goto cleanup;
        }
        if (!lcat_sample_opsd4(&noise, &latent, k5_predict, &pctx, &opsd,
                               job->error, sizeof(job->error))) {
            status = LCATRT_ERR_GENERATE; goto cleanup;
        }
        if (lora_loaded &&
            !lcat_lora_set_active(&lora_ctx, LCAT_LORA_OPSD, opsd_strength,
                                  job->error, sizeof(job->error))) {
            status = LCATRT_ERR_MODEL; goto cleanup;
        }
        /* Q2: the condition K/V cache is only valid while the weights that
         * produced it are the ones being applied.  self_attn k/v carry the
         * adapter deltas, so the high-sigma stage's keys must not be replayed
         * by the low-sigma stage.  The reference recomputes cond_kv from the
         * cached block input on every step, which is adapter-agnostic; keep
         * the faster K/V cache but drop it when the adapter changes. */
        if (cond_cache_inited) {
            lcat_dit_cache_free(&cond_cache);
            cond_cache_inited = 0;
            if (cond_cache_want && lat_h >= 2 && lat_w >= 2) {
                const int dit_hw = (lat_h / 2) * (lat_w / 2);
                const int cache_len = (seg_nref + seg_tc) * dit_hw;
                cond_cache_inited = lcat_dit_cache_init_dtype(
                    &cond_cache, layers, cache_len, cond_cache_dtype);
            }
            pctx.cond_cache = cond_cache_inited ? &cond_cache : NULL;
        }
        /* Diagnostic bisect: LCAT_ONLY_STAGE=opsd stops after the high-sigma
         * stage so the two halves can be decoded and compared separately.
         * Not a user-facing knob; it only exists to localise a regression. */
        const char *only_stage = getenv("LCAT_ONLY_STAGE");
        if (only_stage && strcmp(only_stage, "opsd") == 0) {
            final = opsd;
            memset(&opsd, 0, sizeof(opsd));
        } else if (!lcat_sample_dmd4(&opsd, k5_predict, &pctx, &final,
                                     job->error, sizeof(job->error))) {
            status = LCATRT_ERR_GENERATE; goto cleanup;
        }
        /* Restore all seg_tc clean condition latent frames. */
        if (t > seg_tc && pctx.cond) {
            for (int c = 0; c < 16; ++c)
                memcpy(final.data + (size_t)c * (size_t)t * plane,
                       pctx.cond->data + (size_t)c * (size_t)seg_tc * plane,
                       (size_t)seg_tc * plane * sizeof(float));
        }
        gen_progress(job, "sample_segment", 100, 100);

        /* Release sampling activation/scratch workspace before Wan2.1 VAE decode
         * while keeping resident I8 DiT layers + modcache + LoRA hot in VRAM
         * (falls back to full release automatically when free VRAM < 5.5 GB). */
        lcat_dit_release_workspace();

        /* K6/v7: load Wan2.1 VAE decoder once and reuse across segments & jobs
         * (~312 MB in NDHWC FP16, eliminates ~1 s/seg reload). Set LCAT_VAE_NOCACHE=1
         * to force load/free per segment. */
        gen_progress(job, "vae_load", 0, 100);
        {
            const char *vnc = getenv("LCAT_VAE_NOCACHE");
            const int vae_cache_on = !(vnc && *vnc && *vnc != '0');
            if (vae_cache_on && h->cached_vae_dec &&
                strcmp(h->cached_vae_dec_path, h->models.vae.path) == 0) {
                decoder = (lcat_wan21_vae_decoder *)h->cached_vae_dec;
            } else {
                if (h->cached_vae_dec) {
                    lcat_wan21_vae_decoder_free((lcat_wan21_vae_decoder *)h->cached_vae_dec);
                    h->cached_vae_dec = NULL;
                    h->cached_vae_dec_path[0] = 0;
                }
                decoder = lcat_wan21_vae_decoder_load(h->models.vae.path,
                                                      job->error, sizeof(job->error));
                if (!decoder) { status = LCATRT_ERR_MODEL; goto cleanup; }
                if (vae_cache_on) {
                    h->cached_vae_dec = decoder;
                    snprintf(h->cached_vae_dec_path, sizeof(h->cached_vae_dec_path),
                             "%s", h->models.vae.path);
                }
            }
        }
        gen_progress(job, "vae_load", 100, 100);
        k5_phase(job, "vae_load", (lcat_wall_sec() - t0) * 1000.0);

        frame_elems = 3 * (size_t)width * (size_t)height;
        seg_rgb = (float *)malloc(frame_elems * (size_t)dec_frames * sizeof(float));
        trimmed = (float *)malloc(frame_elems * (size_t)frames * sizeof(float));
        if (!seg_rgb || !trimmed) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }
        gen_progress(job, "vae_decode_enter", 100, 100);
        if (!lcat_wan21_vae_decode(decoder, final.data, t, lat_h, lat_w,
                                   seg_rgb, job->error, sizeof(job->error))) {
            status = LCATRT_ERR_GENERATE; goto cleanup;
        }
        gen_progress(job, "vae_decode_done", 100, 100);
        if (decoder != (lcat_wan21_vae_decoder *)h->cached_vae_dec)
            lcat_wan21_vae_decoder_free(decoder);
        decoder = NULL;
        gen_progress(job, "vae_release", 100, 100);
        k5_phase(job, "vae_release", (lcat_wall_sec() - t0) * 1000.0);

        /* Transpose Wan2.1 VAE output from channel-major [3, dec_frames, H, W]
         * into interleaved per-frame [frames, H, W, 3] for stitching, next-segment
         * re-encoding, and FFmpeg RGB24 output. */
        {
            const size_t px = (size_t)width * (size_t)height;
            const size_t cstride = (size_t)dec_frames * px;
            for (int f = 0; f < frames; ++f) {
                const float *r = seg_rgb + (size_t)f * px;
                const float *g = seg_rgb + cstride + (size_t)f * px;
                const float *b = seg_rgb + 2 * cstride + (size_t)f * px;
                float *dst = trimmed + (size_t)f * px * 3;
                for (size_t p = 0; p < px; ++p) {
                    dst[p * 3 + 0] = r[p];
                    dst[p * 3 + 1] = g[p];
                    dst[p * 3 + 2] = b[p];
                }
            }
        }
        gen_progress(job, "vae_decode_segment", 100, 100);
        ((float **)segments)[i] = trimmed;
        segments_ready++;
        trimmed = NULL;
        free(seg_rgb); seg_rgb = NULL;
        lcat_f32_free(&latent); lcat_f32_free(&noise);
        lcat_f32_free(&opsd); lcat_f32_free(&final);
        lcat_f32_free(&audio_proj);
        gen_progress(job, "longcat_generate", (int)(100 * (i + 1) / sched.count), 100);
    }
    k5_phase(job, "longcat_generate", (lcat_wall_sec() - t0) * 1000.0);

    if (!lcat_vae_stitch_frames(segments, &sched, 3, width, height,
                                stitched, job->error, sizeof(job->error))) {
        status = LCATRT_ERR_GENERATE; goto cleanup;
    }
    write_frames = sched.total_frames < sched.target_frames ?
                   sched.total_frames : sched.target_frames;
    if (write_frames <= 0) {
        status = k5_fail(job, LCATRT_ERR_GENERATE, "no frames to encode");
        goto cleanup;
    }

    gen_progress(job, "write_mp4", 0, 100);
    rc = lcat_media_write_mp4(h, job->output_path, stitched, write_frames,
                              width, height, fps, soundtrack_path,
                              job->error, sizeof(job->error));
    if (rc != LCATRT_OK) { status = rc; goto cleanup; }
    if (stat(job->output_path, &st) == 0) job->bytes = (int64_t)st.st_size;
    gen_progress(job, "write_mp4", 100, 100);
    k5_phase(job, "write_mp4", (lcat_wall_sec() - t0) * 1000.0);
    now = lcat_wall_sec();
    if (elapsed) *elapsed += now - t0;
    status = LCATRT_OK;

cleanup:
    if (status == LCATRT_OK) lcat_dit_release_workspace();
    else lcat_dit_release_cache();
    if (lora_loaded) lcat_lora_free(&lora_ctx);
    for (i = 0; i < segments_ready; ++i) free((void *)segments[i]);
    free(segments);
    free(stitched);
    free(seg_rgb);
    free(trimmed);
    free(image_rgb);
    free(image_lat);
    free(prev_cond_lat);
    for (int s = 0; s < 3; ++s) free(pcm_sp[s]);
    for (int s = 0; s < 3; ++s) free(mask_bytes[s]);
    free(speaker_masks);
    free(ids);
    free(mask);
    lcat_f32_free(&latent);
    lcat_f32_free(&noise);
    lcat_f32_free(&opsd);
    lcat_f32_free(&final);
    lcat_f32_free(&raw_audio);
    lcat_f32_free(&raw_multi);
    for (int s = 0; s < 3; ++s) lcat_f32_free(&multi_feat[s]);
    lcat_f32_free(&audio_proj);
    for (int s = 0; s < 3; ++s) lcat_f32_free(&all_layers_sp[s]);
    lcat_f32_free(&ctx3);
    lcat_segment_plan_free(&sched);
    if (decoder && decoder != (lcat_wan21_vae_decoder *)h->cached_vae_dec)
        lcat_wan21_vae_decoder_free(decoder);
    if (status != LCATRT_OK && h->cached_vae_dec) {
        lcat_wan21_vae_decoder_free((lcat_wan21_vae_decoder *)h->cached_vae_dec);
        h->cached_vae_dec = NULL;
        h->cached_vae_dec_path[0] = 0;
    }
    lcat_wan21_vae_encoder_free(encoder);
    if (cond_cache_inited) lcat_dit_cache_free(&cond_cache);
    if (combined_audio_path[0]) remove(combined_audio_path);
    return status;
}

/* --- L2: RealESRGAN x2 post-processing (modes 1/2/3/4) ------------------ */
static int gen_upscale(gen_job *job, cJSON *req, const char *in_path,
                       const char *audio_override, int *width, int *height,
                       double *elapsed) {
    double t0 = lcat_wall_sec();
    lcatrt_handle *h = job->handle;
    unsigned char *rgb = NULL, *up_rgb = NULL;
    lcat_mp4_writer *mp4 = NULL;
    lcat_realesrgan_model *sr = NULL;
    int frames = 0, w = 0, ht = 0, fps = 0;
    char error[512] = {0}, final_path[1400] = {0};
    int status = LCATRT_OK;
    const char *src_video = (in_path && *in_path) ? in_path : job->output_path;
    const char *audio = (audio_override != NULL)
        ? audio_override
        : lcat_json_str(req, "audio_path", "");

    const char *model = h->models.upscale.present ? h->models.upscale.path
                        : lcat_json_str(req, "sr_model_path",
                            "C:/AI_Models/LongCat/upscale_models/RealESRGAN_x2plus.safetensors");
    if (!model || !*model || !lcat_file_exists(model))
        return k5_fail(job, LCATRT_ERR_MODEL, "RealESRGAN safetensors not found: %s",
                       model ? model : "(none)");

    gen_progress(job, "upscale_decode", 0, 100);
    status = lcat_media_decode_video(h, src_video, &rgb, &frames,
                                     &w, &ht, &fps, error, sizeof(error));
    if (status != LCATRT_OK)
        return k5_fail(job, status, "%s", error);
    gen_progress(job, "upscale_decode", 100, 100);
    k5_phase(job, "upscale_decode", (lcat_wall_sec() - t0) * 1000.0);

    if ((w & 1) || (ht & 1)) {
        status = k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
                         "RealESRGAN requires even input dimensions, got %dx%d", w, ht);
        goto cleanup;
    }

    gen_progress(job, "esrgan_forward", 0, 100);
    lcat_dit_release_cache();
    sr = lcat_realesrgan_load(model, error, sizeof(error));
    if (!sr) { status = LCATRT_ERR_MODEL; goto cleanup; }
    if (!lcat_realesrgan_upscale_rgb24(sr, rgb, frames, w, ht,
                                       &up_rgb, error, sizeof(error))) {
        status = LCATRT_ERR_GENERATE;
        goto cleanup;
    }
    gen_progress(job, "esrgan_forward", 100, 100);
    k5_phase(job, "esrgan_forward", (lcat_wall_sec() - t0) * 1000.0);

    {
        const char *base = src_video;
        const char *dot = strrchr(base, '.');
        size_t stem = dot ? (size_t)(dot - base) : strlen(base);
        if (stem >= sizeof(final_path) - 12) { status = LCATRT_ERR_INVALID_ARGUMENT; goto cleanup; }
        snprintf(final_path, sizeof(final_path), "%.*s_sr2x.mp4", (int)stem, base);
    }

    gen_progress(job, "upscale_encode", 0, 100);
    /* lcat_realesrgan_upscale_rgb24 outputs planar [frames,3,2H,2W] RGB24;
     * stream directly through planar_rgb=1 writer (zero F32 allocation + NVENC). */
    mp4 = lcat_media_mp4_open(h, final_path, frames, w * 2, ht * 2, fps,
                              audio, 1, error, sizeof(error));
    if (!mp4) {
        status = LCATRT_ERR_FFMPEG;
        snprintf(job->error, sizeof(job->error), "%s", error);
        goto cleanup;
    }
    {
        size_t out_frame_bytes = (size_t)3 * (size_t)(w * 2) * (size_t)(ht * 2);
        for (int f = 0; f < frames; ++f) {
            status = lcat_media_mp4_write_frame(mp4, up_rgb + (size_t)f * out_frame_bytes,
                                                error, sizeof(error));
            if (status != LCATRT_OK) {
                snprintf(job->error, sizeof(job->error), "%s", error);
                goto cleanup;
            }
        }
    }
    status = lcat_media_mp4_close(mp4, error, sizeof(error));
    mp4 = NULL;
    if (status != LCATRT_OK) {
        snprintf(job->error, sizeof(job->error), "%s", error);
        goto cleanup;
    }
    gen_progress(job, "upscale_encode", 100, 100);
    k5_phase(job, "upscale_encode", (lcat_wall_sec() - t0) * 1000.0);
    if (elapsed) *elapsed += lcat_wall_sec() - t0;

    snprintf(job->output_path, sizeof(job->output_path), "%s", final_path);
    job->sr_frames = frames;
    *width = w * 2;
    *height = ht * 2;
    {
        struct stat st;
        if (stat(final_path, &st) == 0) job->bytes = (int64_t)st.st_size;
    }

cleanup:
    if (mp4) lcat_media_mp4_close(mp4, NULL, 0);
    lcat_realesrgan_free(sr);
    free(up_rgb); free(rgb);
    if (status != LCATRT_OK && !job->error[0])
        snprintf(job->error, sizeof(job->error), "%s", error);
    return status;
}

/* --- L5c: mode 4 MuseTalk 1.5 end-to-end generation -------------------- */
#define LCAT_SDVAE_SCALING 0.18215f   /* diffusers AutoencoderKL default */

/* Drive the base clip with audio. `base_video` is the reuse clip (or the clip
 * produced by the preceding longcat_generate stage). All model components are
 * real native kernels: Whisper tiny (L5b) -> MuseTalk UNet (L3) -> SD-VAE
 * decoder (L5a) -> Lanczos4 resize + mask paste (L5c) -> streaming NVENC MP4. */
static int gen_musetalk(gen_job *job, cJSON *req, const char *base_video,
                        const char *audio, double *elapsed) {
    double t0 = lcat_wall_sec();
    lcatrt_handle *h = job->handle;
    lcat_dit_release_cache();
    lcat_face_cache cache; memset(&cache, 0, sizeof(cache));
    unsigned char *video_rgb = NULL, *face_rgb = NULL, *blend_out = NULL;
    unsigned char *face_scratch = NULL;
    float *pcm = NULL, *scaled = NULL;
    lcat_mp4_writer *mp4 = NULL;
    lcat_f32_tensor audio_in = {0}, hidden = {0}, prompts = {0}, whisper_out = {0};
    lcat_f32_tensor pred = {0}, decoded = {0};
    lcat_musetalk_model *unet = NULL;
    lcat_sd_vae_model *vae = NULL;
    int pcm_samples = 0, vframes = 0, vw = 0, vh = 0, vfps = 0;
    int frame_n = 0, batch = lcat_json_int(req, "batch_size", 16);
    int status = LCATRT_OK;

    const char *cache_path = lcat_json_str(req, "face_cache_path", "");
    const char *unet_path = lcat_json_str(req, "musetalk_unet_path", "");
    const char *vae_path = lcat_json_str(req, "sd_vae_path", "");
    const char *whisper_path = lcat_json_str(req, "whisper_model_path", "");

    if (!base_video || !*base_video || !lcat_file_exists(base_video))
        return k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
                       "mode 4 requires an existing base_video_path; got '%s'",
                       base_video ? base_video : "");
    if (!audio || !*audio || !lcat_file_exists(audio))
        return k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
                       "mode 4 requires an existing audio_path; got '%s'",
                       audio ? audio : "");
    if (!cache_path || !*cache_path || !lcat_file_exists(cache_path))
        return k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
                       "mode 4 requires face_cache_path from external face preprocessing; got '%s'",
                       cache_path ? cache_path : "");
    if (batch < 1) batch = 16;
    if (batch > 64) batch = 64;
    {
        const char *out = lcat_json_str(req, "output_path", "");
        if (out && *out) snprintf(job->output_path, sizeof(job->output_path), "%s", out);
    }
    if (!job->output_path[0])
        snprintf(job->output_path, sizeof(job->output_path),
                 "%s/musetalk_%llu.mp4", h->work_dir,
                 (unsigned long long)lcat_json_int(req, "seed", 42));

    char u[1400], v[1400], w[1400];
    if (!unet_path || !*unet_path) {
        snprintf(u, sizeof(u), "%s/musetalkV15/unet.safetensors", h->musetalk_dir);
        unet_path = u;
    }
    if (!vae_path || !*vae_path) {
        snprintf(v, sizeof(v), "%s/sd-vae/diffusion_pytorch_model.safetensors", h->musetalk_dir);
        vae_path = v;
    }
    if (!whisper_path || !*whisper_path) {
        snprintf(w, sizeof(w), "%s/whisper/model.safetensors", h->musetalk_dir);
        whisper_path = w;
    }

    /* External face boundary is validated before any model weight is touched. */
    gen_progress(job, "face_cache_load", 0, 100);
    if (!lcat_face_cache_load(cache_path, &cache, job->error, sizeof(job->error))) {
        status = LCATRT_ERR_INVALID_ARGUMENT; goto cleanup;
    }
    gen_progress(job, "face_cache_load", 100, 100);

    gen_progress(job, "base_video_decode", 0, 100);
    status = lcat_media_decode_video(h, base_video, &video_rgb, &vframes,
                                     &vw, &vh, &vfps, job->error, sizeof(job->error));
    if (status != LCATRT_OK) goto cleanup;
    gen_progress(job, "base_video_decode", 100, 100);
    if (cache.frames != vframes || cache.width != vw || cache.height != vh) {
        status = k5_fail(job, LCATRT_ERR_INVALID_ARGUMENT,
            "face cache mismatch: cache %dx%d/%d frames vs video %dx%d/%d frames",
            cache.width, cache.height, cache.frames, vw, vh, vframes);
        goto cleanup;
    }
    if (vfps <= 0) vfps = cache.fps_x1000 / 1000;
    if (vfps <= 0) vfps = 25;

    gen_progress(job, "audio_decode", 0, 100);
    status = lcat_media_decode_audio(h, audio, 16000, &pcm, &pcm_samples,
                                     job->error, sizeof(job->error));
    if (status != LCATRT_OK) goto cleanup;
    if (pcm_samples <= 0) {
        status = k5_fail(job, LCATRT_ERR_FFMPEG, "audio decoded to zero samples");
        goto cleanup;
    }
    gen_progress(job, "audio_decode", 100, 100);
    frame_n = (int)floor((double)pcm_samples / 16000.0 * vfps);
    if (frame_n < 1) frame_n = 1;

    gen_progress(job, "whisper_encode", 0, 100);
    audio_in.ndim = 2; audio_in.shape[0] = 1; audio_in.shape[1] = pcm_samples;
    audio_in.data = pcm;
    if (!lcat_whisper_tiny_encode(whisper_path, &audio_in, 16000, &whisper_out, &hidden,
                                  job->error, sizeof(job->error))) {
        status = LCATRT_ERR_MODEL; goto cleanup;
    }
    lcat_f32_free(&whisper_out);
    gen_progress(job, "whisper_encode", 100, 100);
    k5_phase(job, "whisper_encode", (lcat_wall_sec() - t0) * 1000.0);

    gen_progress(job, "audio_chunks", 0, 100);
    if (!lcat_musetalk_audio_chunks(&hidden, pcm_samples, frame_n, (float)vfps,
                                    2, 2, &prompts, job->error, sizeof(job->error))) {
        status = LCATRT_ERR_GENERATE; goto cleanup;
    }
    gen_progress(job, "audio_chunks", 100, 100);

    gen_progress(job, "model_load", 0, 100);
    unet = lcat_musetalk_load(unet_path, job->error, sizeof(job->error));
    if (!unet) { status = LCATRT_ERR_MODEL; goto cleanup; }
    vae = lcat_sd_vae_load(vae_path, job->error, sizeof(job->error));
    if (!vae) { status = LCATRT_ERR_MODEL; goto cleanup; }
    gen_progress(job, "model_load", 100, 100);
    k5_phase(job, "model_load", (lcat_wall_sec() - t0) * 1000.0);

    /* Forward + reverse traversal, exactly like musetalk_fast.py. */
    int cyc_len = 2 * vframes - 2;
    if (cyc_len < 1) cyc_len = 1;
    size_t frame_bytes = (size_t)3 * vw * vh;
    size_t face_bytes = (size_t)3 * 256 * 256;
    face_rgb = (unsigned char *)malloc(face_bytes * (size_t)batch);
    face_scratch = (unsigned char *)malloc(face_bytes);
    blend_out = (unsigned char *)malloc(frame_bytes);
    scaled = (float *)malloc((size_t)batch * 4 * 32 * 32 * sizeof(float));
    if (!face_rgb || !face_scratch || !blend_out || !scaled) {
        status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup;
    }

    /* Stream blended planar [3,H,W] RGB24 frames directly to FFmpeg/NVENC so
     * 2-minute+ videos never allocate tens of gigabytes of F32 buffers. */
    mp4 = lcat_media_mp4_open(h, job->output_path, frame_n, vw, vh, vfps,
                              audio, 1, job->error, sizeof(job->error));
    if (!mp4) { status = LCATRT_ERR_FFMPEG; goto cleanup; }

    for (int start = 0; start < frame_n; start += batch) {
        if (h->cancelled) {
            status = k5_fail(job, LCATRT_ERR_CANCELLED, "generation cancelled");
            goto cleanup;
        }
        int b = frame_n - start < batch ? frame_n - start : batch;
        /* l_batch: [b,8,32,32] planar F32 from the cached base latents. */
        float *l_batch = (float *)malloc((size_t)b * 8 * 32 * 32 * sizeof(float));
        if (!l_batch) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }
        for (int j = 0; j < b; ++j) {
            int cyc = (start + j) % cyc_len;
            int fi = cyc < vframes ? cyc : cyc_len - cyc;
            memcpy(l_batch + (size_t)j * 8 * 32 * 32,
                   cache.latents + (size_t)fi * 8 * 32 * 32,
                   8 * 32 * 32 * sizeof(float));
        }
        const float *audio_feat = prompts.data + (size_t)start * 50 * LCAT_MT_AUDIO_DIM;
        if (getenv("LCAT_FACE_DUMP")) {
            int nanc = 0;
            for (size_t i = 0; i < (size_t)b * 50 * LCAT_MT_AUDIO_DIM; ++i)
                if (!isfinite(audio_feat[i])) ++nanc;
            fprintf(stderr, "[face] audio_feat nonfinite=%d / %zu\n", nanc,
                    (size_t)b * 50 * LCAT_MT_AUDIO_DIM);
            for (int j = 0; j < b && j < 4; ++j) {
                double s = 0.0, a = 0.0;
                int nf = 0;
                for (int i = 0; i < 50 * LCAT_MT_AUDIO_DIM; ++i) {
                    double v = audio_feat[(size_t)j * 50 * LCAT_MT_AUDIO_DIM + i];
                    if (!isfinite(v)) ++nf; else { s += v; if (fabs(v) > a) a = fabs(v); }
                }
                double ls = 0.0, la = 0.0;
                for (int i = 0; i < 8 * 32 * 32; ++i) {
                    double v = l_batch[(size_t)j * 8 * 32 * 32 + i];
                    ls += v; if (fabs(v) > la) la = fabs(v);
                }
                fprintf(stderr, "[face] j=%d audio mean=%.4f absmax=%.3f nf=%d | "
                        "lat mean=%.4f absmax=%.3f\n", j, s / 38400.0, a, nf,
                        ls / 8192.0, la);
            }
        }
        if (!lcat_musetalk_unet_forward(unet, l_batch, audio_feat, b, 32, 32,
                                        0, &pred, job->error, sizeof(job->error))) {
            free(l_batch); status = LCATRT_ERR_GENERATE; goto cleanup;
        }
        free(l_batch);

        /* UNet latents are VAE-scaled; decode_latents divides by scaling_factor.
         * SD-VAE emits interleaved RGB24; the face blender consumes planar [3,256,256]. */
        if (getenv("LCAT_FACE_DUMP")) {
            double s = 0.0, a = 0.0;
            for (size_t i = 0; i < (size_t)b * 4 * 32 * 32; ++i) {
                double v = ((const float *)pred.data)[i];
                s += v; if (fabs(v) > a) a = fabs(v);
            }
            fprintf(stderr, "[face] pred mean=%.4f absmax=%.3f\n",
                    s / ((double)b * 4 * 32 * 32), a);
        }
        for (int j = 0; j < b; ++j) {
            const float *src = (const float *)pred.data + (size_t)j * 4 * 32 * 32;
            for (size_t i = 0; i < 4 * 32 * 32; ++i)
                scaled[i] = src[i] / LCAT_SDVAE_SCALING;
            if (!lcat_sd_vae_decode(vae, scaled, 1, &decoded,
                                    job->error, sizeof(job->error))) {
                status = LCATRT_ERR_GENERATE; goto cleanup;
            }
            unsigned char *dst = face_rgb + (size_t)j * face_bytes;
            if (!lcat_sd_vae_to_rgb24(&decoded, dst, face_bytes)) {
                status = LCATRT_ERR_GENERATE; goto cleanup;
            }
            if (getenv("LCAT_FACE_DUMP")) {
                double s = 0.0, a = 0.0, sm = 0.0, am = 0.0;
                size_t n = (size_t)4 * 32 * 32;
                for (size_t i = 0; i < n; ++i) {
                    double v = scaled[i];
                    s += v; if (fabs(v) > a) a = fabs(v);
                }
                size_t dn = (size_t)3 * 256 * 256;
                for (size_t i = 0; i < dn; ++i) {
                    double v = decoded.data[i];
                    sm += v; if (fabs(v) > am) am = fabs(v);
                }
                fprintf(stderr, "[face] j=%d vae_in mean=%.4f absmax=%.3f | "
                        "decoded mean=%.4f absmax=%.3f\n",
                        j, s / (double)n, a, sm / (double)dn, am);
            }
            memcpy(face_scratch, dst, face_bytes);
            for (int p = 0; p < 256 * 256; ++p)
                for (int c = 0; c < 3; ++c)
                    dst[(size_t)c * 256 * 256 + p] = face_scratch[(size_t)p * 3 + c];
            /* Diagnostic: LCAT_FACE_DUMP=<dir> writes the decoded 256x256 face
             * for the first frames as PPM so it can be eyeballed next to the
             * reference's MuseTalk output.  No effect when unset. */
            {
                const char *fd = getenv("LCAT_FACE_DUMP");
                if (fd && *fd && (start + j) < 8) {
                    char pth[1024];
                    snprintf(pth, sizeof(pth), "%s/face_%03d.ppm", fd, start + j);
                    FILE *fp = fopen(pth, "wb");
                    if (fp) {
                        fprintf(fp, "P6\n256 256\n255\n");
                        for (int p = 0; p < 256 * 256; ++p) {
                            unsigned char px[3];
                            for (int c = 0; c < 3; ++c)
                                px[c] = dst[(size_t)c * 256 * 256 + p];
                            fwrite(px, 1, 3, fp);
                        }
                        fclose(fp);
                    }
                }
            }
            lcat_f32_free(&decoded);
        }

        for (int j = 0; j < b; ++j) {
            int cyc = (start + j) % cyc_len;
            int fi = cyc < vframes ? cyc : cyc_len - cyc;
            const unsigned char *body = video_rgb + (size_t)fi * frame_bytes;
            const int *box = cache.boxes + 4 * fi;
            const int *crop = cache.crop_boxes + 4 * fi;
            const uint8_t *mask = cache.masks + cache.mask_offsets[fi];
            if (!lcat_face_blend(body, vw, vh, face_rgb + (size_t)j * face_bytes,
                                 box, crop, mask, cache.mask_w[fi], cache.mask_h[fi],
                                 blend_out, job->error, sizeof(job->error))) {
                status = LCATRT_ERR_GENERATE; goto cleanup;
            }
            status = lcat_media_mp4_write_frame(mp4, blend_out,
                                                job->error, sizeof(job->error));
            if (status != LCATRT_OK) goto cleanup;
        }
        lcat_f32_free(&pred); lcat_f32_free(&decoded);
        gen_progress(job, "musetalk_drive", (int)(100 * (start + b) / frame_n), 100);
    }

    gen_progress(job, "write_mp4", 0, 100);
    status = lcat_media_mp4_close(mp4, job->error, sizeof(job->error));
    mp4 = NULL;
    if (status != LCATRT_OK) goto cleanup;
    {
        struct stat st;
        if (stat(job->output_path, &st) == 0) job->bytes = (int64_t)st.st_size;
    }
    job->sr_frames = frame_n;
    gen_progress(job, "write_mp4", 100, 100);
    k5_phase(job, "write_mp4", (lcat_wall_sec() - t0) * 1000.0);
    if (elapsed) *elapsed += lcat_wall_sec() - t0;
    status = LCATRT_OK;

cleanup:
    if (mp4) lcat_media_mp4_close(mp4, NULL, 0);
    lcat_musetalk_free(unet);
    lcat_sd_vae_free(vae);
    lcat_face_cache_free(&cache);
    free(video_rgb); free(face_rgb); free(face_scratch); free(blend_out);
    free(pcm); free(scaled);  /* audio_in.data aliases pcm: do not f32_free it */
    lcat_f32_free(&hidden); lcat_f32_free(&prompts);
    lcat_f32_free(&whisper_out); lcat_f32_free(&pred); lcat_f32_free(&decoded);
    if (status != LCATRT_OK && !job->error[0])
        snprintf(job->error, sizeof(job->error), "mode 4 MuseTalk generation failed");
    return status;
}

/* The generation worker walks the real stage plan, emitting monotonic
 * progress. When kernels are unavailable it fails explicitly at the first
 * engine-backed stage instead of silently returning a fake video. */
static void gen_run(gen_job *job) {
    cJSON *req = cJSON_Parse(job->request);
    if (!req) {
        job->result_status = LCATRT_ERR_INVALID_JSON;
        snprintf(job->error, sizeof(job->error), "invalid request JSON");
        return;
    }

    char mode[32] = {0};
    int width = 0, height = 0;
    cJSON *plan = lcat_pipeline_plan(req, mode, sizeof(mode), &width, &height);
    job->dry_run = lcat_json_bool(req, "dry_run", 0);
    cJSON *stages = cJSON_GetObjectItemCaseSensitive(plan, "stages");
    job->phases = cJSON_CreateArray();

    double elapsed = 0.0;
    int idx = 0;
    cJSON *it = stages ? stages->child : NULL;

    while (it) {
        if (job->handle->cancelled) {
            job->result_status = LCATRT_ERR_CANCELLED;
            snprintf(job->error, sizeof(job->error), "generation cancelled");
            break;
        }
        const char *phase = lcat_json_str(it, "phase", "stage");
        const char *call  = lcat_json_str(it, "engine_call", "");
        gen_progress(job, phase, 0, 100);

        if (job->dry_run) {
            /* No kernel needed: just advance the plan so UI/tests can walk it. */
#ifdef _WIN32
            Sleep(20);
#else
            usleep(20000);
#endif
            elapsed += 0.02;
        } else if (call && *call && strstr(call, "lcat_media_") == call) {
            /* Media stages backed by FFmpeg are live. */
            const char *audio = lcat_json_str(req, "audio_path", "");
            char work[1400];
            double t_trim = lcat_wall_sec();
            snprintf(work, sizeof(work), "%s/lcat_base_audio.wav", job->handle->work_dir);
            double sec = lcat_json_double(req, "base_clip_sec", 8.0);
            int rc = lcat_media_trim_audio(job->handle, audio, work, sec,
                                           job->error, sizeof(job->error));
            if (rc != LCATRT_OK) {
                job->result_status = rc;
                break;
            }
            snprintf(job->base_audio_path, sizeof(job->base_audio_path), "%s", work);
            elapsed += lcat_wall_sec() - t_trim;
        } else if ((strcmp(mode, "premium") == 0 || strcmp(mode, "sol") == 0 ||
                    strcmp(mode, "lowres_sr") == 0) &&
                   strstr(call, "umt5+whisper+dit_forward+wan_vae_decode") != NULL) {
            /* K5: real mode-1/2/3 inference graph.  Mode 3 uses the same sol
             * attention fast path as mode 2 before the 2x SR stage. */
            const char *gen_mode = (strcmp(mode, "lowres_sr") == 0) ? "sol" : mode;
            int rc = gen_longcat(job, req, gen_mode, width, height, NULL, NULL, &elapsed);
            if (rc != LCATRT_OK) { job->result_status = rc; break; }
        } else if (strstr(call, "esrgan_forward") != NULL) {
            /* L2: RRDBNet 2x post-processing supported across all modes (1/2/3/4). */
            if (strcmp(mode, "schema_a") == 0) {
                const char *src_base = job->base_video_path[0]
                    ? job->base_video_path
                    : lcat_json_str(req, "base_video_path", "");
                const char *base_aud = job->base_audio_path[0] ? job->base_audio_path : "";
                int rc = gen_upscale(job, req, src_base, base_aud, &width, &height, &elapsed);
                if (rc != LCATRT_OK) { job->result_status = rc; break; }
                snprintf(job->base_video_path, sizeof(job->base_video_path), "%s", job->output_path);
            } else {
                int rc = gen_upscale(job, req, job->output_path, NULL, &width, &height, &elapsed);
                if (rc != LCATRT_OK) { job->result_status = rc; break; }
            }
        } else if (strcmp(mode, "schema_a") == 0 &&
                   strstr(call, "musetalk_unet+sd_vae+mask_paste+mp4") != NULL) {
            /* L5c: mode 4 real MuseTalk lip-sync drive.  Base clip is either
             * produced/upscaled earlier in this run or reused via base_video_path. */
            const char *base = job->base_video_path[0]
                ? job->base_video_path
                : lcat_json_str(req, "base_video_path", "");
            if (!base || !*base) base = job->output_path;
            int rc = gen_musetalk(job, req, base,
                                  lcat_json_str(req, "audio_path", ""), &elapsed);
            if (rc != LCATRT_OK) { job->result_status = rc; break; }
        } else if (strcmp(mode, "schema_a") == 0 &&
                   strstr(call, "dit_forward+wan_vae_decode") != NULL) {
            /* Mode 4 base clip generation uses the trimmed audio and saves the
             * reusable base clip under <work_dir>/base_clips/ (webui_fast.py parity). */
            char base_dir[1300], base_out[1400];
            snprintf(base_dir, sizeof(base_dir), "%s/base_clips", job->handle->work_dir);
            lcat_ensure_dir(base_dir);
            snprintf(base_out, sizeof(base_out), "%s/longcat_base_%lld_%dx%d.mp4",
                     base_dir, (long long)lcat_json_int(req, "seed", 42), width, height);
            int rc = gen_longcat(job, req, "sol", width, height,
                                 job->base_audio_path[0] ? job->base_audio_path : NULL,
                                 base_out, &elapsed);
            if (rc != LCATRT_OK) { job->result_status = rc; break; }
            snprintf(job->base_video_path, sizeof(job->base_video_path), "%s", job->output_path);
        } else {
            /* Engine-backed stage: be explicit that inference is not shipped. */
            job->result_status = LCATRT_ERR_UNSUPPORTED;
            snprintf(job->error, sizeof(job->error),
                     "stage '%s' requires native kernel '%s' which is not implemented "
                     "in this build; use dry_run=true to inspect the full plan",
                     phase, call);
            break;
        }
        gen_progress(job, phase, 100, 100);
        it = it->next;
        idx++;
    }
    (void)idx;

    if (job->result_status == 0) {
        cJSON *result = cJSON_CreateObject();
        cJSON_AddStringToObject(result, "status", "ok");
        cJSON_AddStringToObject(result, "mode", mode);
        cJSON_AddNumberToObject(result, "width", width);
        cJSON_AddNumberToObject(result, "height", height);
        cJSON_AddNumberToObject(result, "seed", lcat_json_int(req, "seed", 42));
        const char *out = job->output_path[0] ? job->output_path
                                              : lcat_json_str(req, "output_path", "");
        cJSON_AddStringToObject(result, "output", out ? out : "");
        cJSON_AddBoolToObject(result, "dry_run", job->dry_run);
        cJSON_AddNumberToObject(result, "elapsed_ms", elapsed * 1000.0);
        cJSON_AddNumberToObject(result, "bytes", (double)job->bytes);
        cJSON_AddStringToObject(result, "content_type", "video/mp4");
        if (!job->dry_run) {
            if (strcmp(mode, "sol") == 0) {
                cJSON *sol = cJSON_CreateObject();
                cJSON_AddStringToObject(sol, "backend",
                    "comfy_kitchen sol_attn block-sparse self-attention");
                cJSON_AddNumberToObject(sol, "tau",
                    lcat_json_double(req, "sol_tau", 1.3));
                cJSON_AddNumberToObject(sol, "token_aug",
                    lcat_json_int(req, "sol_token_aug", 256));
                cJSON_AddNumberToObject(sol, "start_percent",
                    lcat_json_double(req, "sol_start_percent", 0.15));
                cJSON_AddNumberToObject(sol, "sigma_start",
                    k5_percent_to_sigma(
                        (float)lcat_json_double(req, "sol_start_percent", 0.15)));
                cJSON_AddStringToObject(sol, "dense_blocks",
                    lcat_json_str(req, "sol_dense_blocks", "0,1,46,47"));
                cJSON_AddNumberToObject(sol, "min_tokens",
                    lcat_json_int(req, "sol_min_tokens", 16384));
                cJSON_AddStringToObject(sol, "token_aug_note",
                    "block-sparse routing (64 tokens per block)");
                cJSON_AddItemToObject(result, "sol_attn", sol);
                cJSON_AddStringToObject(result, "conditioning_note",
                    "mode 2 native path: sol_attn enabled on noise self-attention "
                    "within the sigma window; bypass LoRA delta (DMD high-4 -> OPSD low-4) "
                    "injected on the device-resident DiT chains; reference image encoded "
                    "with Wan2.1 VAE encoder and multi-segment continuation via previous_frames");
            } else if (strcmp(mode, "schema_a") == 0) {
                cJSON *mt = cJSON_CreateObject();
                cJSON_AddStringToObject(mt, "backend",
                    "native Whisper tiny (L5b) -> MuseTalk 1.5 UNet (L3) -> "
                    "SD-VAE decoder (L5a) -> Lanczos4 resize + jaw mask paste (L5c)");
                cJSON_AddStringToObject(mt, "face_cache_path",
                    lcat_json_str(req, "face_cache_path", ""));
                if (job->base_video_path[0])
                    cJSON_AddStringToObject(mt, "base_video_path", job->base_video_path);
                cJSON_AddNumberToObject(mt, "frames", job->sr_frames);
                cJSON_AddStringToObject(mt, "face_preprocess_boundary",
                    "68-point landmarks, BiSeNet jaw mask and SD-VAE base latents "
                    "are produced outside LongCatNative; native runtime validates "
                    "and consumes face_cache.bin");
                cJSON_AddStringToObject(mt, "status", "consumed_by_musetalk_drive");
                cJSON_AddItemToObject(result, "musetalk", mt);
            } else if (strcmp(mode, "lowres_sr") == 0) {
                cJSON *sr = cJSON_CreateObject();
                cJSON_AddStringToObject(sr, "backend",
                    "native RRDBNet 23 blocks, 3 RDB/block, 5 conv/RDB");
                cJSON_AddNumberToObject(sr, "scale", 2);
                cJSON_AddStringToObject(sr, "model",
                    job->handle->models.upscale.present
                        ? job->handle->models.upscale.path
                        : lcat_json_str(req, "sr_model_path", ""));
                cJSON_AddNumberToObject(sr, "frames", job->sr_frames);
                cJSON_AddItemToObject(result, "super_resolution", sr);
                cJSON_AddStringToObject(result, "conditioning_note",
                    "mode 3 native path: LongCat fast canvas with sol_attn and "
                    "bypass LoRA (DMD high-4 -> OPSD low-4), then RealESRGAN x2 "
                    "RRDBNet upscale");
            } else {
                cJSON_AddStringToObject(result, "conditioning_note",
                    "mode 1 native path: reference image encoded with Wan2.1 VAE "
                    "encoder and multi-segment continuation via previous_frames; "
                    "bypass LoRA (DMD high-4 -> OPSD low-4) on device-resident DiT");
            }
        }
        {
            int nsp = lcat_json_int(req, "speakers", 0);
            if (nsp <= 0) {
                if (lcat_json_bool(req, "dual", 0) ||
                    (lcat_json_str(req, "audio2_path", "")[0] != '\0')) nsp = 2;
                else nsp = 1;
            }
            if (lcat_json_str(req, "audio3_path", "")[0] != '\0') nsp = 3;
            if (nsp > 1 && strcmp(mode, "schema_a") != 0) {
                cJSON *multi = cJSON_CreateObject();
                cJSON_AddNumberToObject(multi, "speakers", nsp);
                cJSON_AddStringToObject(multi, "audio2_path",
                                        lcat_json_str(req, "audio2_path", ""));
                if (nsp > 2)
                    cJSON_AddStringToObject(multi, "audio3_path",
                                            lcat_json_str(req, "audio3_path", ""));
                cJSON_AddStringToObject(multi, "mask_1_path",
                                        lcat_json_str(req, "mask_1_path", ""));
                cJSON_AddStringToObject(multi, "mask_2_path",
                                        lcat_json_str(req, "mask_2_path", ""));
                if (nsp > 2)
                    cJSON_AddStringToObject(multi, "mask_3_path",
                                            lcat_json_str(req, "mask_3_path", ""));
                cJSON_AddNumberToObject(multi, "mask_grid_width", width / 16);
                cJSON_AddNumberToObject(multi, "mask_grid_height", height / 16);
                cJSON_AddStringToObject(multi, "mask_channel_order",
                                        nsp > 2 ? "speaker1,speaker2,background,speaker3"
                                                : "speaker1,speaker2,background");
                cJSON_AddStringToObject(multi, "sam3_boundary",
                    "SAM3 text-prompt detection runs outside LongCatNative; "
                    "native runtime decodes and consumes the supplied masks, "
                    "and falls back to nodes_wan.py's default regions when a "
                    "mask is absent");
                if (!job->dry_run)
                    cJSON_AddStringToObject(multi, "status",
                                            "consumed_by_dit_audio_attention");
                else
                    cJSON_AddStringToObject(multi, "status",
                                            "planned_external_mask_boundary");
                cJSON_AddItemToObject(result, "dual_speaker", multi);
            }
        }
        cJSON_AddItemToObject(result, "stages", stages ? cJSON_Duplicate(stages, 1) : cJSON_CreateArray());
        cJSON_AddItemToObject(result, "phases", job->phases ? cJSON_Duplicate(job->phases, 1)
                                                           : cJSON_CreateArray());
        if (job->vram_plan)
            cJSON_AddItemToObject(result, "vram_plan", cJSON_Duplicate(job->vram_plan, 1));
        job->result_json = lcat_json_print(result);
        cJSON_Delete(result);
    }
    cJSON_Delete(plan);
    cJSON_Delete(req);
    cJSON_Delete(job->phases);
    job->phases = NULL;
    cJSON_Delete(job->vram_plan);
    job->vram_plan = NULL;

    /* M0/A4: allocation accounting is only useful if it lands where the
     * benchmark can read it, i.e. at the end of a real generation rather than
     * only from a unit test.  Gated by LCAT_ALLOC_STAT, so it is free when the
     * env var is unset (and a no-op in CPU-only builds). */
    lcat_cuda_alloc_stat_dump();
}

#ifdef _WIN32
static DWORD WINAPI gen_thread(LPVOID arg) {
    gen_job *job = (gen_job *)arg;
    gen_run(job);
    lcat_clear_busy(job->handle);
    return 0;
}
#else
static void *gen_thread(void *arg) {
    gen_job *job = (gen_job *)arg;
    gen_run(job);
    lcat_clear_busy(job->handle);
    return NULL;
}
#endif

int LCATRT_CALL lcatrt_generate(lcatrt_handle *handle,
                                const char *request_json,
                                const lcatrt_callbacks *callbacks,
                                char **out_json) {
    if (!handle || !request_json || !out_json) return LCATRT_ERR_INVALID_ARGUMENT;
    *out_json = NULL;
    if (!lcat_try_busy(handle)) {
        lcat_set_error(handle, "another generation is already running on this handle");
        return LCATRT_ERR_BUSY;
    }

    gen_job *job = (gen_job *)calloc(1, sizeof(gen_job));
    if (!job) { lcat_clear_busy(handle); return LCATRT_ERR_OUT_OF_MEMORY; }
    job->handle = handle;
    job->request = lcat_strdup(request_json);
    if (callbacks) job->cb = *callbacks;
    job->result_status = 0;

#ifdef _WIN32
    HANDLE t = CreateThread(NULL, 8 * 1024 * 1024, gen_thread, job, 0, NULL);
    if (!t) { free(job->request); free(job); lcat_clear_busy(handle); return LCATRT_ERR_THREAD; }
    WaitForSingleObject(t, INFINITE);
    CloseHandle(t);
#else
    pthread_t t;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8 * 1024 * 1024);
    int rc = pthread_create(&t, &attr, gen_thread, job);
    pthread_attr_destroy(&attr);
    if (rc != 0) { free(job->request); free(job); lcat_clear_busy(handle); return LCATRT_ERR_THREAD; }
    pthread_join(t, NULL);
#endif

    if (job->result_status != 0) {
        if (job->error[0]) lcat_set_error(handle, "%s", job->error);
        else lcat_set_error(handle, "%s", lcatrt_status_text(job->result_status));
    } else {
        *out_json = job->result_json;
        job->result_json = NULL;
    }
    int status = job->result_status;
    free(job->request);
    free(job->result_json);
    free(job);
    return status;
}

int LCATRT_CALL lcatrt_cancel(lcatrt_handle *handle) {
    if (!handle) return LCATRT_ERR_INVALID_ARGUMENT;
    handle->cancelled = 1;
    return LCATRT_OK;
}

int LCATRT_CALL lcatrt_is_cancelled(lcatrt_handle *handle) {
    return handle ? handle->cancelled : 0;
}

/* --- media utilities ---------------------------------------------------- */
int LCATRT_CALL lcatrt_probe_media(lcatrt_handle *handle,
                                   const char *path, char **out_json) {
    if (!handle || !path || !out_json) return LCATRT_ERR_INVALID_ARGUMENT;
    return lcat_media_probe(handle, path, out_json);
}

int LCATRT_CALL lcatrt_trim_audio(lcatrt_handle *handle, const char *input,
                                  const char *output, double seconds,
                                  char *error, size_t error_size) {
    if (!handle) return LCATRT_ERR_INVALID_ARGUMENT;
    return lcat_media_trim_audio(handle, input, output, seconds, error, error_size);
}

int LCATRT_CALL lcatrt_write_mp4(lcatrt_handle *handle,
                                 const char *output_path,
                                 const float *rgb_f32,
                                 int frames, int width, int height, int fps,
                                 const char *audio_path,
                                 char *error, size_t error_size) {
    if (!handle) return LCATRT_ERR_INVALID_ARGUMENT;
    return lcat_media_write_mp4(handle, output_path, rgb_f32, frames,
                                width, height, fps, audio_path,
                                error, error_size);
}

/* --- M1 kernel diagnostics ---------------------------------------------- */
#include "lcat_tensor.h"

char *LCATRT_CALL lcatrt_kernel_selftest(void) {
    cJSON *root = lcat_engine_selftest();
    return lcat_json_print(root);
}

char *LCATRT_CALL lcatrt_cuda_info(void) {
    cJSON *o = cJSON_CreateObject();
    cJSON_AddBoolToObject(o, "compiled", lcat_cuda_build_enabled() != 0);
    cJSON_AddBoolToObject(o, "runtime", lcat_cuda_runtime_available() != 0);
    cJSON_AddNumberToObject(o, "device_count", (double)lcat_cuda_device_count());
    cJSON_AddStringToObject(o, "device", lcat_cuda_device_name());
    cJSON_AddStringToObject(o, "last_error", lcat_cuda_last_error());
    return lcat_json_print(o);
}

int LCATRT_CALL lcatrt_tensor_info(const char *path, const char *tensor_name,
                                   char **out_json) {
    if (!path || !out_json) return LCATRT_ERR_INVALID_ARGUMENT;
    *out_json = NULL;
    char err[512];
    lcat_st_header h;
    if (!lcat_st_open(path, &h, err, sizeof(err))) {
        return LCATRT_ERR_MODEL;
    }
    cJSON *root = cJSON_CreateObject();
    cJSON_AddStringToObject(root, "path", path);
    cJSON_AddStringToObject(root, "status", "ok");
    cJSON_AddNumberToObject(root, "tensor_count", (double)h.tensor_count);
    cJSON_AddNumberToObject(root, "header_bytes", (double)h.header_size);
    cJSON_AddNumberToObject(root, "file_bytes", (double)h.file_size);

    if (tensor_name && *tensor_name) {
        const lcat_st_tensor *t = lcat_st_find(&h, tensor_name);
        if (!t) {
            cJSON_AddStringToObject(root, "tensor_status", "not found");
        } else {
            cJSON_AddStringToObject(root, "tensor_status", "found");
            cJSON_AddStringToObject(root, "tensor_name", t->name);
            cJSON_AddStringToObject(root, "dtype", lcat_st_dtype_name(t->dtype));
            cJSON_AddNumberToObject(root, "elements", (double)lcat_st_elements(t));
            cJSON_AddNumberToObject(root, "bytes", (double)(t->data_end - t->data_begin));
            /* Attempt an F32 read to prove ConvRot dequant works on this tensor. */
            lcat_f32_tensor w = {0};
            if (lcat_st_read_f32(&h, tensor_name, &w, err, sizeof(err))) {
                double ss = 0.0; int finite = 1;
                uint64_t n = 1; for (int i = 0; i < w.ndim; ++i) n *= (uint64_t)w.shape[i];
                for (uint64_t i = 0; i < n; ++i) {
                    if (!isfinite(w.data[i])) { finite = 0; break; }
                    ss += (double)w.data[i] * w.data[i];
                }
                cJSON_AddBoolToObject(root, "f32_readable", 1);
                cJSON_AddBoolToObject(root, "all_finite", finite);
                cJSON_AddNumberToObject(root, "rms", sqrt(ss / (double)n));
                lcat_f32_free(&w);
            } else {
                cJSON_AddBoolToObject(root, "f32_readable", 0);
                cJSON_AddStringToObject(root, "read_error", err);
            }
        }
    }
    *out_json = lcat_json_print(root);
    cJSON_Delete(root);
    lcat_st_close(&h);
    return LCATRT_OK;
}

/* --- M2 UMT5 text encoder (additive; ABI version remains 1) ------------- */
#include "lcat_umt5.h"

int LCATRT_CALL lcatrt_encode_text(const char *model_path, const char *text,
                                   int max_len, float *out_floats,
                                   char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!model_path || !text || !out_floats || max_len < 2)
        return LCATRT_ERR_INVALID_ARGUMENT;
    if (!lcat_cuda_runtime_available()) {
        if (error && error_size)
            snprintf(error, error_size, "%s", lcat_cuda_last_error());
        return LCATRT_ERR_UNSUPPORTED;
    }
    int32_t *ids = (int32_t *)malloc((size_t)max_len * sizeof(int32_t));
    uint8_t *mask = (uint8_t *)malloc((size_t)max_len);
    lcat_f32_tensor emb = {0};
    if (!ids || !mask) {
        free(ids); free(mask);
        if (error && error_size)
            snprintf(error, error_size, "out of memory for UMT5 token buffers");
        return LCATRT_ERR_OUT_OF_MEMORY;
    }
    if (!lcat_umt5_encode_text(model_path, text, ids, mask, max_len,
                               &emb, error, error_size)) {
        free(ids); free(mask);
        return LCATRT_ERR_MODEL;
    }
    size_t count = (size_t)max_len * (size_t)4096;
    if (emb.ndim != 3 || emb.shape[0] != 1 || emb.shape[1] != max_len ||
        emb.shape[2] != 4096 || (size_t)emb.shape[1] * (size_t)emb.shape[2] != count) {
        lcat_f32_free(&emb); free(ids); free(mask);
        if (error && error_size)
            snprintf(error, error_size, "unexpected UMT5 output shape");
        return LCATRT_ERR_MODEL;
    }
    memcpy(out_floats, emb.data, count * sizeof(float));
    lcat_f32_free(&emb); free(ids); free(mask);
    return LCATRT_OK;
}
