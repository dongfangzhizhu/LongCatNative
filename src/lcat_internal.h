/* Internal shared definitions for lcatrt. Not part of the public ABI. */
#ifndef LCAT_INTERNAL_H
#define LCAT_INTERNAL_H

#include "lcatrt.h"
#include "cJSON.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <time.h>
#include <sys/stat.h>

#ifdef _WIN32
#  include <direct.h>
#  define LCAT_MKDIR(p) _mkdir(p)
#  define LCAT_PATH_SEP '\\'
#  ifdef _MSC_VER
#    define LCAT_POPEN  _popen
#    define LCAT_PCLOSE _pclose
#    /* MSVC's sys/stat.h defines _S_IFREG/_S_IFDIR but not the POSIX macros. */
#    ifndef S_ISREG
#      define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#    endif
#    ifndef S_ISDIR
#      define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#    endif
#  else
#    define LCAT_POPEN  popen
#    define LCAT_PCLOSE pclose
#  endif
#  define LCAT_POPEN_RB "rb"
#  define LCAT_POPEN_WB "wb"
#else
#  include <unistd.h>
#  include <sys/types.h>
#  define LCAT_MKDIR(p) mkdir((p), 0775)
#  define LCAT_PATH_SEP '/'
#  define LCAT_POPEN  popen
#  define LCAT_PCLOSE pclose
/* POSIX/glibc popen() rejects "rb"/"wb" with EINVAL; pipes are always binary. */
#  define LCAT_POPEN_RB "r"
#  define LCAT_POPEN_WB "w"
#endif

/* --- small utilities (lcat_util.c) ------------------------------------- */
char *lcat_strdup(const char *s);
char *lcat_strndup(const char *s, size_t n);
void  lcat_free(void *p);

/* Join two path components with the platform separator. */
char *lcat_path_join(const char *a, const char *b);
/* True when p names an existing regular file. */
int   lcat_file_exists(const char *p);
/* True when p names an existing directory. */
int   lcat_dir_exists(const char *p);
/* Ensure a directory exists (single level creation is enough for work dirs). */
void  lcat_ensure_dir(const char *p);

/* Read a whole file into a malloc'd buffer; *size receives the byte count. */
unsigned char *lcat_read_file(const char *path, size_t *size);
/* Read a little-endian 64-bit unsigned from a buffer. */
uint64_t lcat_read_u64le(const unsigned char *p);

/* Set the handle's last error (thread-local style: best effort). */
void lcat_set_error(lcatrt_handle *h, const char *fmt, ...);
/* Duplicate a string into native-owned memory for returning through the ABI. */
char *lcat_owned_string(const char *s);
/* JSON helpers: compact print (owned string) and safe string get. */
char *lcat_json_print(cJSON *root);
const char *lcat_json_str(cJSON *obj, const char *name, const char *fallback);
int  lcat_json_int(cJSON *obj, const char *name, int fallback);
double lcat_json_double(cJSON *obj, const char *name, double fallback);
int  lcat_json_bool(cJSON *obj, const char *name, int fallback);

/* Run a command via popen capturing stdout into a malloc'd string; the caller
 * frees the result. Returns the process exit code, or -1 when popen failed.
 * `out` may be NULL. Never interpolates untrusted JSON without quoting. */
int lcat_run_capture(const char *cmd, char **out);

/* Quote a path for the platform shell (returns malloc'd string). */
char *lcat_shell_quote(const char *path);

/* --- model catalogue (lcat_model.c) ------------------------------------ */
typedef struct {
    char name[128];
    char path[1200];
    int64_t bytes;   /* int64_t, not long long: LLP64 Windows keeps long long 32-bit in MinGW ABIs */
    int present;
} lcat_weight_entry;

typedef struct {
    lcat_weight_entry diffusion;
    lcat_weight_entry text_encoder;
    lcat_weight_entry audio_encoder;
    lcat_weight_entry lora_dmd;
    lcat_weight_entry lora_opsd;
    lcat_weight_entry vae;
    lcat_weight_entry upscale;
    lcat_weight_entry musetalk_unet;
    int  tensor_count_diffusion;
    char diffusion_dtype[32];
    char text_dtype[32];
} lcat_model_catalog;

int lcat_models_discover(lcatrt_handle *h);
cJSON *lcat_models_to_json(const lcat_model_catalog *c);

/* --- device (lcat_device.c) -------------------------------------------- */
cJSON *lcat_device_json(lcatrt_handle *h);

/* --- media (lcat_media.c) ---------------------------------------------- */
int lcat_media_probe(lcatrt_handle *h, const char *path, char **out_json);
int lcat_media_trim_audio(lcatrt_handle *h, const char *input,
                          const char *output, double seconds,
                          char *error, size_t error_size);
int lcat_media_write_mp4(lcatrt_handle *h, const char *output,
                         const float *rgb_f32, int frames,
                         int width, int height, int fps,
                         const char *audio_path,
                         char *error, size_t error_size);
/* Streaming RGB24 MP4 writer (NVENC when available, fallback libx264).
 * Avoids allocating multi-gigabyte F32 frame buffers in gen_upscale / gen_musetalk. */
typedef struct lcat_mp4_writer lcat_mp4_writer;
lcat_mp4_writer *lcat_media_mp4_open(lcatrt_handle *h, const char *output,
                                     int frames, int width, int height, int fps,
                                     const char *audio_path, int planar_rgb,
                                     char *error, size_t error_size);
int lcat_media_mp4_write_frame(lcat_mp4_writer *w, const unsigned char *rgb,
                               char *error, size_t error_size);
int lcat_media_mp4_close(lcat_mp4_writer *w, char *error, size_t error_size);
/* Combine 2..3 speaker audio files into one soundtrack WAV:
 * concat_mode=1 concatenates sequentially (ComfyUI 2-speaker AudioConcat(after));
 * concat_mode=0 mixes tracks in parallel (amix duration=longest). */
int lcat_media_combine_audio(lcatrt_handle *h, const char *const *paths,
                             int count, int concat_mode, const char *output,
                             char *error, size_t error_size);
/* Decode one image into [-1,1] RGB F32 at the requested size. */
int lcat_media_decode_image(lcatrt_handle *h, const char *path,
                            int width, int height, float *out,
                            char *error, size_t error_size);
/* Decode audio to mono F32 at `sample_rate`. Caller frees *out. */
int lcat_media_decode_audio(lcatrt_handle *h, const char *path,
                            int sample_rate, float **out, int *samples,
                            char *error, size_t error_size);
/* Decode a video to planar RGB24 [frames,3,H,W] bytes. Caller frees *rgb. */
int lcat_media_decode_video(lcatrt_handle *h, const char *path,
                            unsigned char **rgb, int *frames,
                            int *width, int *height, int *fps,
                            char *error, size_t error_size);
/* L4: decode one external SAM3 mask image to the DiT speaker-mask grid.
 * `out` receives grid_w*grid_h bytes (0 or 255) using nearest sampling. */
int lcat_media_decode_speaker_mask(lcatrt_handle *h, const char *path,
                                   int width, int height, int grid_w, int grid_h,
                                   unsigned char *out,
                                   char *error, size_t error_size);
/* L4: build [3,grid_w*grid_h] F32 rows: speaker1, speaker2, background. */
int lcat_speaker_masks_build(const unsigned char *mask1,
                             const unsigned char *mask2,
                             int grid_w, int grid_h, float *out,
                             char *error, size_t error_size);
/* L4b: same as above for 2..3 speakers. `masks[i]` is the binary mask of
 * speaker i+1 and may be NULL, in which case ComfyUI's default region for that
 * slot is synthesised (see lcat_speaker_masks_default). Row `n` is the
 * background: every cell no speaker claims. */
int lcat_speaker_masks_build_n(const unsigned char *const *masks, int n,
                               int grid_w, int grid_h, float *out,
                               char *error, size_t error_size);
/* L4b: fill `out` (grid_w*grid_h bytes, 0 or 255) with the default region for
 * speaker `index` of `n`. nodes_wan.py uses the left/right halves inset by 10%
 * when no SAM3 boxes are supplied; the third slot (an extension of the
 * reference graph, which requires an explicit mask there) uses the vertical
 * thirds so all three speakers stay disjoint. */
void lcat_speaker_masks_default(unsigned char *out, int grid_w, int grid_h,
                                int index, int n);

/* --- pipeline planner (lcat_pipeline.c) -------------------------------- */
/* Build the deterministic stage plan for a request. Sets width/height on
 * lowres_sr as the real UI does, and appends TODO markers for kernels. */
cJSON *lcat_pipeline_plan(cJSON *request, char *mode_out, size_t mode_size,
                          int *width_out, int *height_out);

/* --- inference engine contract (native/engine/lcat_engine.c) ----------- */
/* Returns a JSON array of not-yet-implemented kernels for this mode. */
cJSON *lcat_engine_todo(const char *mode);

/* --- M1 kernel diagnostics (native/engine/lcat_engine.c) --------------- */
/* Self-test ConvRot + CPU reference operators, returning a JSON document. */
cJSON *lcat_engine_selftest(void);

/* Handle struct ---------------------------------------------------------- */
struct lcatrt_handle {
    char model_dir[1200];
    char musetalk_dir[1200];
    char work_dir[1200];
    char ffmpeg[512];
    char device[32];
    int  verbose;
    int  cancelled;
    int  busy;
    char last_error[2048];
    lcat_model_catalog models;
    void *cached_vae_dec;
    char cached_vae_dec_path[1200];
};

/* Acquire/release the single generation slot on a handle. */
int  lcat_try_busy(lcatrt_handle *h);
void lcat_clear_busy(lcatrt_handle *h);

#endif /* LCAT_INTERNAL_H */
