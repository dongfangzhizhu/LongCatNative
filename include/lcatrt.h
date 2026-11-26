/* lcatrt - Python-free native runtime for the LongCat 1.6 Avatar pipeline.
 *
 * Stable C ABI consumed by .NET through P/Invoke.  Pure C contract: no C++
 * types, no STL, no Python objects.  Strings are UTF-8; complex values are
 * JSON documents so the ABI does not change when a new knob is added.
 *
 * Ownership rules
 *   - handles: created by lcatrt_create(), released by lcatrt_destroy()
 *   - strings returned via char** / char*: caller frees with lcatrt_free_string()
 *   - const char* from lcatrt_last_error()/version(): borrowed, do not free
 *   - callback pointers: valid only for the duration of the call
 */
#ifndef LCATRT_H
#define LCATRT_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(LCATRT_BUILDING_DLL)
#    define LCATRT_API __declspec(dllexport)
#  else
#    define LCATRT_API __declspec(dllimport)
#  endif
#  define LCATRT_CALL __cdecl
#else
#  if defined(__GNUC__)
#    define LCATRT_API __attribute__((visibility("default")))
#  else
#    define LCATRT_API
#  endif
#  define LCATRT_CALL
#endif

#define LCATRT_VERSION "0.1.0"
#define LCATRT_ABI_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lcatrt_handle lcatrt_handle;

enum lcatrt_status {
    LCATRT_OK                  = 0,
    LCATRT_ERR_INVALID_ARGUMENT= -1,
    LCATRT_ERR_INVALID_JSON    = -2,
    LCATRT_ERR_MODEL           = -3,
    LCATRT_ERR_DEVICE          = -4,
    LCATRT_ERR_GENERATE        = -5,
    LCATRT_ERR_BUSY            = -6,
    LCATRT_ERR_CANCELLED       = -7,
    LCATRT_ERR_OUT_OF_MEMORY   = -8,
    LCATRT_ERR_UNSUPPORTED     = -9,
    LCATRT_ERR_THREAD          = -10,
    LCATRT_ERR_FFMPEG          = -11
};

/* One decoded RGB video frame (used for live preview of decoded base clips). */
typedef struct {
    int width;
    int height;
    int stride;
    const uint8_t *rgb;
    int frame_index;
    int frame_count;
    int stage_index;       /* index into the pipeline plan */
    int stage_count;
} lcatrt_frame;

/* Return non-zero from a callback to abort generation cooperatively. */
typedef int (LCATRT_CALL *lcatrt_progress_cb)(const char *phase_utf8,
                                              int completed, int total,
                                              void *opaque);
typedef int (LCATRT_CALL *lcatrt_frame_cb)(const lcatrt_frame *frame,
                                           void *opaque);

typedef struct {
    lcatrt_progress_cb on_progress;
    lcatrt_frame_cb    on_frame;
    void              *opaque;
} lcatrt_callbacks;

/* --- library ----------------------------------------------------------- */
LCATRT_API const char *LCATRT_CALL lcatrt_version(void);
LCATRT_API int         LCATRT_CALL lcatrt_abi_version(void);
LCATRT_API const char *LCATRT_CALL lcatrt_status_text(int status);
/* JSON with runtime/engine/build details. Free with lcatrt_free_string(). */
LCATRT_API char *LCATRT_CALL lcatrt_build_info(void);
LCATRT_API void  LCATRT_CALL lcatrt_free_string(char *text);

/* --- lifecycle --------------------------------------------------------- */
/* options_json (UTF-8, may be NULL):
 * {
 *   "model_dir":     "C:/AI_Models/LongCat/ComfyUI/models",  // safetensors
 *   "musetalk_dir":  "C:/AI_Models/MuseTalk",
 *   "work_dir":      "D:/.../LongCatNative/work",
 *   "ffmpeg":        "ffmpeg",       // path or name on PATH
 *   "device":        "cuda",         // cuda | cpu
 *   "verbose":       false
 * }
 * Model directory precedence: options.model_dir -> LCATRT_MODEL_DIR ->
 *   "C:/AI_Models/LongCat/ComfyUI/models" -> "<exe>/models".
 * `error` optional; receives a UTF-8 message when no handle is produced.
 */
LCATRT_API int LCATRT_CALL lcatrt_create(const char *options_json,
                                         lcatrt_handle **out_handle,
                                         char *error, size_t error_size);
LCATRT_API void        LCATRT_CALL lcatrt_destroy(lcatrt_handle *handle);
LCATRT_API const char *LCATRT_CALL lcatrt_last_error(lcatrt_handle *handle);

/* --- introspection ----------------------------------------------------- */
/* All return malloc'd JSON; free with lcatrt_free_string(). */
LCATRT_API char *LCATRT_CALL lcatrt_device_info(lcatrt_handle *handle);
LCATRT_API char *LCATRT_CALL lcatrt_model_info(lcatrt_handle *handle);
/* Four-mode pipeline plan with stages/weights/params (no inference needed). */
LCATRT_API char *LCATRT_CALL lcatrt_pipeline_info(lcatrt_handle *handle);

/* --- generation -------------------------------------------------------- */
/* request_json (UTF-8) fields (mirrors webui_fast.py):
 * {
 *   "mode": "sol",                 // premium | sol | lowres_sr | schema_a
 *   "image_path": "...",           // person reference image (modes 1/2/3)
 *   "audio_path": "...",           // full speech audio
 *   "audio2_path": "...",          // dual-speaker second voice
 *   "mask_1_path": "...",          // external SAM3 text mask for speaker 1
 *   "mask_2_path": "...",          // external SAM3 text mask for speaker 2
 *   "base_video_path": "...",      // schema A: reuse an existing base clip
 *   "base_clip_sec": 8.0,          // schema A: base clip seconds (4..20)
 *   "width": 480, "height": 832,
 *   "seed": 42,
 *   "dual": false,
 *   "use_bypass_lora": true,
 *   "enable_sr_after": false,
 *   "overlap_frames": 13,
 *   "sol_tau": 1.3,
 *   "sol_start_percent": 0.15,
 *   "output_path": "...",          // optional destination mp4
 *   "dry_run": false               // true: build full plan, no inference
 * }
 *
 * For dual=true modes 1/2/3, audio2_path plus both mask paths are required.
 * SAM3 text-prompt segmentation itself is an external preprocessing boundary:
 * the Python-free runtime decodes and validates the generated masks, resizes
 * them to (height/16, width/16) with nearest sampling, and feeds speaker 1,
 * speaker 2 and the derived background rows to the DiT audio attention.
 *
 * On success *out_json receives malloc'd JSON:
 *   { "status":"ok", "mode":"sol", "output":"...mp4", "width":480,
 *     "height":832, "seed":42, "elapsed_ms":123.4, "bytes":0,
 *     "dry_run":false,
 *     "stages":[{"phase":"longcat_generate","weight":0.62,...}],
 *     "phases":[{"phase":"...","at_ms":12.3}],
 *     "todo":[ "C/CUDA DiT forward is not implemented ..." ] }
 * On failure *out_json is NULL and lcatrt_last_error() holds the message.
 *
 * One generation per handle at a time (LCATRT_ERR_BUSY otherwise).  The work
 * runs on an internal thread so a .NET thread-pool thread can call safely.
 */
LCATRT_API int LCATRT_CALL lcatrt_generate(lcatrt_handle *handle,
                                           const char *request_json,
                                           const lcatrt_callbacks *callbacks,
                                           char **out_json);
LCATRT_API int LCATRT_CALL lcatrt_cancel(lcatrt_handle *handle);
LCATRT_API int LCATRT_CALL lcatrt_is_cancelled(lcatrt_handle *handle);

/* --- media utilities backed by FFmpeg ---------------------------------- */
/* ffprobe JSON for an audio/video file. Free with lcatrt_free_string(). */
LCATRT_API int LCATRT_CALL lcatrt_probe_media(lcatrt_handle *handle,
                                              const char *path, char **out_json);
/* Trim audio to N seconds at 24 kHz mono (used for schema-A base clips). */
LCATRT_API int LCATRT_CALL lcatrt_trim_audio(lcatrt_handle *handle,
                                             const char *input, const char *output,
                                             double seconds, char *error,
                                             size_t error_size);
/* Encode decoded frames into an MP4 with libx264 (+ optional AAC audio).
 * `rgb_f32` is row-major [frames,3,height,width] in [-1,1], matching the
 * Wan2.1 VAE decoder output; values are clamped and converted to RGB24.
 * `audio_path` may be NULL/"" for a silent video. When supplied, audio is
 * padded or truncated to exactly frames/fps seconds. Width/height must be
 * even (yuv420p). This is an additive ABI; LCATRT_ABI_VERSION stays 1. */
LCATRT_API int LCATRT_CALL lcatrt_write_mp4(lcatrt_handle *handle,
                                            const char *output_path,
                                            const float *rgb_f32,
                                            int frames, int width, int height,
                                            int fps, const char *audio_path,
                                            char *error, size_t error_size);

/* --- M1 engine diagnostics (additive; ABI version remains 1) ------------ */
/* Self-test the ConvRot dequantiser + CPU reference operators. Returns JSON:
 *   { "ok":true, "checks":[{"name":"...","pass":true},...], "note":"..." }
 * Useful for verifying the native kernel layer on a new machine without a
 * Python toolchain. */
LCATRT_API char *LCATRT_CALL lcatrt_kernel_selftest(void);
/* CUDA capability of this build:
 *   { "compiled":true, "runtime":true, "device_count":1,
 *     "device":"NVIDIA GeForce RTX 4090 ...", "last_error":"..." }
 * Free with lcatrt_free_string(). */
LCATRT_API char *LCATRT_CALL lcatrt_cuda_info(void);
/* Inspect a safetensors file: tensor count, dtypes, and (optionally) read one
 * tensor as F32 with ConvRot dequant, returning summary statistics so callers
 * can verify a weight is loadable without transferring it. Free the result
 * with lcatrt_free_string(). */
LCATRT_API int LCATRT_CALL lcatrt_tensor_info(const char *path,
                                              const char *tensor_name,
                                              char **out_json);
/* M2: encode a prompt with the native UMT5-XXL text encoder. `out_floats`
 * must hold max_len * 4096 floats and receives a row-major [1,max_len,4096]
 * tensor. Requires a CUDA build. Returns LCATRT_ERR_UNSUPPORTED otherwise. */
LCATRT_API int LCATRT_CALL lcatrt_encode_text(const char *model_path,
                                              const char *text, int max_len,
                                              float *out_floats,
                                              char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCATRT_H */
