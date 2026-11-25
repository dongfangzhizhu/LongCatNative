#define LCATRT_BUILDING_DLL 1
#include "lcat_internal.h"
#include "lcat_engine.h"
#include "lcat_cuda.h"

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
        "primitive kernels are live; the full DiT/VAE/encoder inference graph "
        "is declared in lcat_engine.h and still pending.");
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
} gen_job;

static void gen_progress(gen_job *job, const char *phase, int done, int total) {
    if (job->cb.on_progress) {
        int rc = job->cb.on_progress(phase, done, total, job->cb.opaque);
        if (rc != 0) {
            job->handle->cancelled = 1;
            lcat_set_error(job->handle, "cancelled by progress callback");
        }
    }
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
            snprintf(work, sizeof(work), "%s/lcat_base_audio.wav", job->handle->work_dir);
            double sec = lcat_json_double(req, "base_clip_sec", 8.0);
            int rc = lcat_media_trim_audio(job->handle, audio, work, sec,
                                           job->error, sizeof(job->error));
            if (rc != LCATRT_OK) {
                job->result_status = rc;
                break;
            }
            elapsed += 0.5;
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
        const char *out = lcat_json_str(req, "output_path", "");
        cJSON_AddStringToObject(result, "output", out);
        cJSON_AddBoolToObject(result, "dry_run", job->dry_run);
        cJSON_AddNumberToObject(result, "elapsed_ms", elapsed * 1000.0);
        cJSON_AddNumberToObject(result, "bytes", 0);
        cJSON_AddStringToObject(result, "content_type", "video/mp4");
        cJSON_AddItemToObject(result, "stages", stages ? cJSON_Duplicate(stages, 1) : cJSON_CreateArray());
        cJSON_AddArrayToObject(result, "phases");
        job->result_json = lcat_json_print(result);
        cJSON_Delete(result);
    }
    cJSON_Delete(plan);
    cJSON_Delete(req);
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
#include <math.h>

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
        snprintf(err, sizeof(err), "cannot open safetensors: %s", err);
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
