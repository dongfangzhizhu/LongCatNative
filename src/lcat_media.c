#include "lcat_internal.h"

#include <math.h>
#ifndef _WIN32
#  include <signal.h>
#  include <sys/wait.h>
#endif

/* FFmpeg/ffprobe are found on PATH or via the handle's configured path.
 * These helpers mirror webui_fast.py: ffprobe for media info and the exact
 * ffmpeg trim used for schema-A base clips (-t N -ar 24000 -ac 1). */

static char *ff_path(lcatrt_handle *h, const char *tool) {
    if (h && strcmp(h->ffmpeg, "ffmpeg") != 0 && h->ffmpeg[0]) {
        /* configured value points to ffmpeg; derive sibling ffprobe */
        if (strcmp(tool, "ffprobe") == 0) {
            const char *base = h->ffmpeg;
            const char *slash = strrchr(base, '/');
            if (!slash) slash = strrchr(base, '\\');
            if (slash) {
                size_t n = (size_t)(slash - base);
                char *dir = lcat_strndup(base, n);
                char *probe = lcat_path_join(dir, "ffprobe");
                free(dir);
#ifdef _WIN32
                char *with_ext = (char *)malloc(strlen(probe) + 5);
                sprintf(with_ext, "%s.exe", probe);
                if (lcat_file_exists(with_ext)) { free(probe); return with_ext; }
                free(with_ext);
#endif
                if (lcat_file_exists(probe)) return probe;
                free(probe);
            }
        } else if (lcat_file_exists(h->ffmpeg)) {
            return lcat_strdup(h->ffmpeg);
        }
    }
    return lcat_strdup(tool);
}

int lcat_media_probe(lcatrt_handle *h, const char *path, char **out_json) {
    if (out_json) *out_json = NULL;
    if (!path || !*path) return LCATRT_ERR_INVALID_ARGUMENT;
    if (!lcat_file_exists(path)) {
        lcat_set_error(h, "media file not found: %s", path);
        return LCATRT_ERR_INVALID_ARGUMENT;
    }
    char *probe = ff_path(h, "ffprobe");
    char *qprobe = lcat_shell_quote(probe);
    char *qpath = lcat_shell_quote(path);
    char cmd[4096];
    snprintf(cmd, sizeof(cmd),
#ifdef _WIN32
        "%s -v error -show_entries format=duration,size:stream=index,codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels -of json %s 2>NUL",
#else
        "%s -v error -show_entries format=duration,size:stream=index,codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels -of json %s 2>/dev/null",
#endif
        qprobe, qpath);
    char *out = NULL;
    int rc = lcat_run_capture(cmd, &out);
    free(qprobe); free(qpath); free(probe);
    if (rc != 0 || !out || !*out) {
        free(out);
        lcat_set_error(h, "ffprobe failed for %s (is ffmpeg on PATH?)", path);
        return LCATRT_ERR_FFMPEG;
    }
    *out_json = out;
    return LCATRT_OK;
}

int lcat_media_trim_audio(lcatrt_handle *h, const char *input,
                          const char *output, double seconds,
                          char *error, size_t error_size) {
    if (!input || !output || seconds <= 0) return LCATRT_ERR_INVALID_ARGUMENT;
    char *ff = ff_path(h, "ffmpeg");
    char *qff = lcat_shell_quote(ff);
    char *qin = lcat_shell_quote(input);
    char *qout = lcat_shell_quote(output);
    char cmd[4096];
    snprintf(cmd, sizeof(cmd),
#ifdef _WIN32
        "%s -y -hide_banner -loglevel error -i %s -t %.3f -ar 24000 -ac 1 %s 2>NUL",
#else
        "%s -y -hide_banner -loglevel error -i %s -t %.3f -ar 24000 -ac 1 %s 2>/dev/null",
#endif
        qff, qin, seconds, qout);
    int rc = lcat_run_capture(cmd, NULL);
    free(qff); free(qin); free(qout); free(ff);
    if (rc != 0) {
        if (error && error_size) snprintf(error, error_size, "ffmpeg trim failed (exit %d)", rc);
        lcat_set_error(h, "ffmpeg trim failed: %s -> %s", input, output);
        return LCATRT_ERR_FFMPEG;
    }
    if (!lcat_file_exists(output)) {
        if (error && error_size) snprintf(error, error_size, "ffmpeg produced no output file");
        return LCATRT_ERR_FFMPEG;
    }
    return LCATRT_OK;
}

/* Cached NVENC availability probe (-1=unknown, 0=no, 1=yes). */
static int ff_has_nvenc(lcatrt_handle *h) {
    static int cached = -1;
    const char *force_cpu = getenv("LCAT_FFMPEG_CPU");
    if (force_cpu && *force_cpu && *force_cpu != '0') return 0;
    if (cached >= 0) return cached;
    char *ff = ff_path(h, "ffmpeg");
    if (!ff) { cached = 0; return 0; }
    char *qff = lcat_shell_quote(ff);
    free(ff);
    if (!qff) { cached = 0; return 0; }
    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
#ifdef _WIN32
        "%s -hide_banner -encoders 2>NUL",
#else
        "%s -hide_banner -encoders 2>/dev/null",
#endif
        qff);
    free(qff);
    char *out = NULL;
    int rc = lcat_run_capture(cmd, &out);
    cached = (rc == 0 && out && strstr(out, "h264_nvenc") != NULL) ? 1 : 0;
    free(out);
    return cached;
}

static const char *ff_vcodec_args(lcatrt_handle *h, int width, int height) {
    /* NVIDIA NVENC H.264 requires minimum dimensions (~145x49); keep libx264
     * for tiny synthetic unit-test canvases (e.g. 32x24, 32x32, 64x64). */
    if (width >= 160 && height >= 160 && ff_has_nvenc(h))
        return "-c:v h264_nvenc -preset p4 -cq 18";
    return "-c:v libx264 -preset fast -crf 18";
}

struct lcat_mp4_writer {
    lcatrt_handle *h;
    FILE *pipe;
    char output[1400];
    int width, height, planar_rgb;
    size_t frame_bytes;
    unsigned char *interleaved;
    int write_ok;
#ifndef _WIN32
    void (*old_sigpipe)(int);
#endif
};

lcat_mp4_writer *lcat_media_mp4_open(lcatrt_handle *h, const char *output,
                                     int frames, int width, int height, int fps,
                                     const char *audio_path, int planar_rgb,
                                     char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!h || !output || !*output || width <= 0 || height <= 0 || fps <= 0) {
        if (error && error_size)
            snprintf(error, error_size, "invalid mp4 writer arguments (%dx%d fps=%d)",
                     width, height, fps);
        return NULL;
    }
    if ((width & 1) || (height & 1)) {
        if (error && error_size)
            snprintf(error, error_size,
                     "h264 yuv420p requires even dimensions, got %dx%d", width, height);
        return NULL;
    }
    if (audio_path && *audio_path && !lcat_file_exists(audio_path)) {
        if (error && error_size)
            snprintf(error, error_size, "audio file not found: %s", audio_path);
        return NULL;
    }
    char *ff = ff_path(h, "ffmpeg");
    char *qff = ff ? lcat_shell_quote(ff) : NULL;
    char *qout = lcat_shell_quote(output);
    char *qaudio = (audio_path && *audio_path) ? lcat_shell_quote(audio_path) : NULL;
    if (!qff || !qout || ((audio_path && *audio_path) && !qaudio)) {
        free(ff); free(qff); free(qout); free(qaudio);
        if (error && error_size) snprintf(error, error_size, "OOM quoting ffmpeg");
        return NULL;
    }
    char audio_in[1200] = {0}, audio_out[1200] = {0}, frames_arg[64] = {0};
    if (frames > 0) snprintf(frames_arg, sizeof(frames_arg), " -frames:v %d", frames);
    if (qaudio) {
        snprintf(audio_in, sizeof(audio_in), " -i %s", qaudio);
        if (frames > 0) {
            double duration = (double)frames / (double)fps;
            snprintf(audio_out, sizeof(audio_out),
                     " -map 1:a:0 -c:a aac -b:a 192k -af apad -t %.6f", duration);
        } else {
            snprintf(audio_out, sizeof(audio_out),
                     " -map 1:a:0 -c:a aac -b:a 192k -shortest");
        }
    } else {
        snprintf(audio_out, sizeof(audio_out), " -an");
    }
    char cmd[4096];
    int n = snprintf(cmd, sizeof(cmd),
#ifdef _WIN32
        "%s -y -hide_banner -loglevel error"
        " -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i pipe:0%s"
        " -map 0:v:0 %s"
        " -pix_fmt yuv420p -movflags +faststart%s%s %s 2>NUL",
#else
        "%s -y -hide_banner -loglevel error"
        " -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i pipe:0%s"
        " -map 0:v:0 %s"
        " -pix_fmt yuv420p -movflags +faststart%s%s %s 2>/dev/null",
#endif
        qff, width, height, fps, audio_in, ff_vcodec_args(h, width, height),
        frames_arg, audio_out, qout);
    free(ff); free(qff); free(qout); free(qaudio);
    if (n < 0 || (size_t)n >= sizeof(cmd)) {
        if (error && error_size) snprintf(error, error_size, "ffmpeg command too long");
        return NULL;
    }
    lcat_mp4_writer *w = (lcat_mp4_writer *)calloc(1, sizeof(*w));
    if (!w) {
        if (error && error_size) snprintf(error, error_size, "mp4 writer OOM");
        return NULL;
    }
    w->h = h;
    snprintf(w->output, sizeof(w->output), "%s", output);
    w->width = width;
    w->height = height;
    w->planar_rgb = planar_rgb;
    w->frame_bytes = 3 * (size_t)width * (size_t)height;
    w->write_ok = 1;
    if (planar_rgb) {
        w->interleaved = (unsigned char *)malloc(w->frame_bytes);
        if (!w->interleaved) {
            free(w);
            if (error && error_size) snprintf(error, error_size, "mp4 writer frame OOM");
            return NULL;
        }
    }
    w->pipe = LCAT_POPEN(cmd, LCAT_POPEN_WB);
    if (!w->pipe) {
        free(w->interleaved); free(w);
        if (error && error_size) snprintf(error, error_size, "failed to start ffmpeg encoder");
        return NULL;
    }
#ifndef _WIN32
    w->old_sigpipe = signal(SIGPIPE, SIG_IGN);
#endif
    return w;
}

int lcat_media_mp4_write_frame(lcat_mp4_writer *w, const unsigned char *rgb,
                               char *error, size_t error_size) {
    if (!w || !w->pipe || !rgb) return LCATRT_ERR_INVALID_ARGUMENT;
    const unsigned char *buf = rgb;
    if (w->planar_rgb) {
        size_t plane = (size_t)w->width * (size_t)w->height;
        const unsigned char *r = rgb;
        const unsigned char *g = rgb + plane;
        const unsigned char *b = rgb + 2 * plane;
        unsigned char *dst = w->interleaved;
        for (size_t i = 0; i < plane; ++i) {
            dst[i * 3 + 0] = r[i];
            dst[i * 3 + 1] = g[i];
            dst[i * 3 + 2] = b[i];
        }
        buf = w->interleaved;
    }
    if (fwrite(buf, 1, w->frame_bytes, w->pipe) != w->frame_bytes) {
        w->write_ok = 0;
        if (error && error_size) snprintf(error, error_size, "ffmpeg pipe write failed");
        return LCATRT_ERR_FFMPEG;
    }
    return LCATRT_OK;
}

int lcat_media_mp4_close(lcat_mp4_writer *w, char *error, size_t error_size) {
    if (!w) return LCATRT_OK;
    int rc = -1;
    if (w->pipe) {
        rc = LCAT_PCLOSE(w->pipe);
        w->pipe = NULL;
    }
#ifndef _WIN32
    signal(SIGPIPE, w->old_sigpipe);
    if (WIFEXITED(rc)) rc = WEXITSTATUS(rc);
    else if (WIFSIGNALED(rc)) rc = 128 + WTERMSIG(rc);
#endif
    int ok = w->write_ok && rc == 0 && lcat_file_exists(w->output);
    if (!ok) {
        if (error && error_size && !error[0])
            snprintf(error, error_size,
                     "ffmpeg encode failed (write=%d exit=%d output=%s)",
                     w->write_ok, rc, lcat_file_exists(w->output) ? "present" : "missing");
        lcat_set_error(w->h, "ffmpeg encode failed for %s (exit %d)", w->output, rc);
    }
    free(w->interleaved);
    free(w);
    return ok ? LCATRT_OK : LCATRT_ERR_FFMPEG;
}

int lcat_media_combine_audio(lcatrt_handle *h, const char *const *paths,
                             int count, int concat_mode, const char *output,
                             char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!h || !paths || count < 2 || count > 3 || !output || !*output)
        return LCATRT_ERR_INVALID_ARGUMENT;
    char *ff = ff_path(h, "ffmpeg");
    char *qff = ff ? lcat_shell_quote(ff) : NULL;
    char *qout = lcat_shell_quote(output);
    char *qin[3] = {NULL, NULL, NULL};
    int ok = (qff != NULL && qout != NULL);
    for (int i = 0; i < count && ok; ++i) {
        if (!paths[i] || !lcat_file_exists(paths[i])) { ok = 0; break; }
        qin[i] = lcat_shell_quote(paths[i]);
        if (!qin[i]) ok = 0;
    }
    if (!ok) {
        free(ff); free(qff); free(qout);
        for (int i = 0; i < count; ++i) free(qin[i]);
        if (error && error_size) snprintf(error, error_size, "combine_audio: missing input");
        return LCATRT_ERR_INVALID_ARGUMENT;
    }
    char inputs[3072] = {0};
    char filt[512] = {0};
    size_t pos = 0;
    for (int i = 0; i < count; ++i)
        pos += (size_t)snprintf(inputs + pos, sizeof(inputs) - pos, " -i %s", qin[i]);
    if (concat_mode) {
        if (count == 2)
            snprintf(filt, sizeof(filt), "[0:a:0][1:a:0]concat=n=2:v=0:a=1[aout]");
        else
            snprintf(filt, sizeof(filt), "[0:a:0][1:a:0][2:a:0]concat=n=3:v=0:a=1[aout]");
    } else {
        if (count == 2)
            snprintf(filt, sizeof(filt), "[0:a:0][1:a:0]amix=inputs=2:duration=longest:normalize=0[aout]");
        else
            snprintf(filt, sizeof(filt), "[0:a:0][1:a:0][2:a:0]amix=inputs=3:duration=longest:normalize=0[aout]");
    }
    char cmd[4096];
    snprintf(cmd, sizeof(cmd),
#ifdef _WIN32
        "%s -y -hide_banner -loglevel error%s -filter_complex \"%s\" -map \"[aout]\" -ar 24000 -ac 1 %s 2>NUL",
#else
        "%s -y -hide_banner -loglevel error%s -filter_complex \"%s\" -map \"[aout]\" -ar 24000 -ac 1 %s 2>/dev/null",
#endif
        qff, inputs, filt, qout);
    int rc = lcat_run_capture(cmd, NULL);
    free(ff); free(qff); free(qout);
    for (int i = 0; i < count; ++i) free(qin[i]);
    if (rc != 0 || !lcat_file_exists(output)) {
        if (error && error_size)
            snprintf(error, error_size, "ffmpeg combine_audio failed (exit %d)", rc);
        return LCATRT_ERR_FFMPEG;
    }
    return LCATRT_OK;
}

int lcat_media_write_mp4(lcatrt_handle *h, const char *output,
                         const float *rgb_f32, int frames,
                         int width, int height, int fps,
                         const char *audio_path,
                         char *error, size_t error_size) {
    char *ff = NULL, *qff = NULL, *qout = NULL, *qaudio = NULL;
    unsigned char *frame = NULL;
    FILE *pipe = NULL;
    char cmd[4096], audio_in[1200], audio_out[1200];
    size_t frame_elems = 0;
    double duration = 0.0;
    int status = LCATRT_ERR_INVALID_ARGUMENT;
    int n = 0, rc = -1, ok = 1;
#ifndef _WIN32
    void (*old_sigpipe)(int) = SIG_DFL;
#endif

    if (error && error_size) error[0] = '\0';
    audio_in[0] = audio_out[0] = '\0';

    if (!h || !output || !*output || !rgb_f32 || frames <= 0 ||
        width <= 0 || height <= 0 || fps <= 0) {
        if (error && error_size)
            snprintf(error, error_size,
                     "invalid mp4 arguments (frames=%d size=%dx%d fps=%d)",
                     frames, width, height, fps);
        lcat_set_error(h, "invalid mp4 arguments");
        goto cleanup;
    }
    if ((width & 1) || (height & 1)) {
        if (error && error_size)
            snprintf(error, error_size,
                     "h264 yuv420p requires even dimensions, got %dx%d", width, height);
        lcat_set_error(h, "mp4 dimensions must be even: %dx%d", width, height);
        goto cleanup;
    }
    if (audio_path && *audio_path && !lcat_file_exists(audio_path)) {
        if (error && error_size)
            snprintf(error, error_size, "audio file not found: %s", audio_path);
        lcat_set_error(h, "audio file not found: %s", audio_path);
        goto cleanup;
    }

    ff = ff_path(h, "ffmpeg");
    if (!ff) {
        status = LCATRT_ERR_OUT_OF_MEMORY;
        if (error && error_size) snprintf(error, error_size, "out of memory resolving ffmpeg path");
        goto cleanup;
    }
    qff = lcat_shell_quote(ff);
    qout = lcat_shell_quote(output);
    qaudio = (audio_path && *audio_path) ? lcat_shell_quote(audio_path) : NULL;
    if (!qff || !qout || ((audio_path && *audio_path) && !qaudio)) {
        status = LCATRT_ERR_OUT_OF_MEMORY;
        if (error && error_size) snprintf(error, error_size, "out of memory quoting ffmpeg arguments");
        goto cleanup;
    }

    duration = (double)frames / (double)fps;
    if (qaudio) {
        snprintf(audio_in, sizeof(audio_in), " -i %s", qaudio);
        /* Pad short audio and trim long audio so the muxed stream matches
         * the generated video exactly, instead of ending on the shorter one. */
        snprintf(audio_out, sizeof(audio_out),
                 " -map 1:a:0 -c:a aac -b:a 192k -af apad -t %.6f", duration);
    } else {
        snprintf(audio_out, sizeof(audio_out), " -an");
    }

#ifdef _WIN32
    n = snprintf(cmd, sizeof(cmd),
        "%s -y -hide_banner -loglevel error"
        " -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i pipe:0%s"
        " -map 0:v:0 %s"
        " -pix_fmt yuv420p -movflags +faststart -frames:v %d%s %s 2>NUL",
        qff, width, height, fps, audio_in, ff_vcodec_args(h, width, height), frames, audio_out, qout);
#else
    n = snprintf(cmd, sizeof(cmd),
        "%s -y -hide_banner -loglevel error"
        " -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i pipe:0%s"
        " -map 0:v:0 %s"
        " -pix_fmt yuv420p -movflags +faststart -frames:v %d%s %s 2>/dev/null",
        qff, width, height, fps, audio_in, ff_vcodec_args(h, width, height), frames, audio_out, qout);
#endif
    if (n < 0 || (size_t)n >= sizeof(cmd)) {
        if (error && error_size) snprintf(error, error_size, "ffmpeg command too long");
        lcat_set_error(h, "ffmpeg command too long");
        goto cleanup;
    }

    frame_elems = 3 * (size_t)width * (size_t)height;
    frame = (unsigned char *)malloc(frame_elems);
    if (!frame) {
        status = LCATRT_ERR_OUT_OF_MEMORY;
        if (error && error_size) snprintf(error, error_size, "out of memory allocating video frame");
        goto cleanup;
    }

    pipe = LCAT_POPEN(cmd, LCAT_POPEN_WB);
    if (!pipe) {
        if (error && error_size) snprintf(error, error_size, "failed to start ffmpeg encoder");
        lcat_set_error(h, "failed to start ffmpeg encoder: %s", output);
        goto cleanup;
    }
#ifndef _WIN32
    old_sigpipe = signal(SIGPIPE, SIG_IGN);
#endif

    for (int f = 0; f < frames && ok; ++f) {
        const float *src = rgb_f32 + (size_t)f * frame_elems;
        for (size_t i = 0; i < frame_elems; ++i) {
            float v = src[i] * 0.5f + 0.5f;
            if (v < 0.0f) v = 0.0f;
            else if (v > 1.0f) v = 1.0f;
            frame[i] = (unsigned char)(v * 255.0f + 0.5f);
        }
        if (fwrite(frame, 1, frame_elems, pipe) != frame_elems) ok = 0;
    }

    rc = LCAT_PCLOSE(pipe);
    pipe = NULL;
#ifndef _WIN32
    signal(SIGPIPE, old_sigpipe);
    if (WIFEXITED(rc)) rc = WEXITSTATUS(rc);
    else if (WIFSIGNALED(rc)) rc = 128 + WTERMSIG(rc);
#endif

    if (!ok || rc != 0 || !lcat_file_exists(output)) {
        if (error && error_size)
            snprintf(error, error_size,
                     "ffmpeg encode failed (write=%d exit=%d output=%s)",
                     ok, rc, lcat_file_exists(output) ? "present" : "missing");
        lcat_set_error(h, "ffmpeg encode failed for %s (exit %d)", output, rc);
        goto cleanup;
    }
    status = LCATRT_OK;

cleanup:
    if (pipe) LCAT_PCLOSE(pipe);
    free(frame);
    free(qaudio);
    free(qout);
    free(qff);
    free(ff);
    return status;
}

static unsigned char *read_binary_pipe(const char *cmd, size_t *out_size,
                                       int *out_rc) {
    FILE *pipe = LCAT_POPEN(cmd, LCAT_POPEN_RB);
    unsigned char *buf = NULL;
    size_t cap = 65536, len = 0;
    int rc = -1;
    if (out_size) *out_size = 0;
    if (out_rc) *out_rc = -1;
    if (!pipe) return NULL;
    buf = (unsigned char *)malloc(cap);
    if (!buf) { LCAT_PCLOSE(pipe); return NULL; }
    for (;;) {
        size_t got;
        if (len == cap) {
            size_t next = cap * 2;
            unsigned char *tmp = (unsigned char *)realloc(buf, next);
            if (!tmp) { free(buf); LCAT_PCLOSE(pipe); return NULL; }
            buf = tmp; cap = next;
        }
        got = fread(buf + len, 1, cap - len, pipe);
        if (got == 0) break;
        len += got;
    }
    if (ferror(pipe)) { free(buf); LCAT_PCLOSE(pipe); return NULL; }
    rc = LCAT_PCLOSE(pipe);
#ifndef _WIN32
    if (WIFEXITED(rc)) rc = WEXITSTATUS(rc);
    else if (WIFSIGNALED(rc)) rc = 128 + WTERMSIG(rc);
#endif
    if (out_rc) *out_rc = rc;
    if (out_size) *out_size = len;
    return buf;
}

int lcat_media_decode_video(lcatrt_handle *h, const char *path,
                            unsigned char **rgb, int *frames,
                            int *width, int *height, int *fps,
                            char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (rgb) *rgb = NULL;
    if (frames) *frames = 0;
    if (width) *width = 0;
    if (height) *height = 0;
    if (fps) *fps = 0;
    if (!h || !path || !*path || !rgb || !frames || !width || !height || !fps)
        return LCATRT_ERR_INVALID_ARGUMENT;

    char *json = NULL;
    int rc = lcat_media_probe(h, path, &json);
    if (rc != LCATRT_OK) {
        if (error && error_size && !error[0]) snprintf(error, error_size, "ffprobe failed for %s", path);
        return rc;
    }
    cJSON *root = cJSON_Parse(json);
    free(json);
    if (!root) {
        if (error && error_size) snprintf(error, error_size, "invalid ffprobe JSON for %s", path);
        return LCATRT_ERR_FFMPEG;
    }
    cJSON *streams = cJSON_GetObjectItemCaseSensitive(root, "streams");
    cJSON *video = NULL;
    if (streams) {
        cJSON *it = streams->child;
        while (it) {
            const char *type = lcat_json_str(it, "codec_type", "");
            if (strcmp(type, "video") == 0) { video = it; break; }
            it = it->next;
        }
    }
    int w = video ? lcat_json_int(video, "width", 0) : 0;
    int ht = video ? lcat_json_int(video, "height", 0) : 0;
    int nframes = video ? lcat_json_int(video, "nb_frames", 0) : 0;
    const char *rate = video ? lcat_json_str(video, "r_frame_rate", "25/1") : "25/1";
    double num = atof(rate), den = 1.0;
    const char *slash = strchr(rate, '/');
    if (slash && atof(slash + 1) > 0.0) den = atof(slash + 1);
    int rate_i = (int)(num / den + 0.5);
    if (w <= 0 || ht <= 0 || rate_i <= 0) {
        cJSON_Delete(root);
        if (error && error_size) snprintf(error, error_size, "ffprobe did not report video geometry/fps: %s", path);
        return LCATRT_ERR_FFMPEG;
    }

    char *ff = ff_path(h, "ffmpeg");
    char *qff = ff ? lcat_shell_quote(ff) : NULL;
    char *qin = lcat_shell_quote(path);
    if (!qff || !qin) {
        free(ff); free(qff); free(qin); cJSON_Delete(root);
        if (error && error_size) snprintf(error, error_size, "out of memory quoting ffmpeg arguments");
        return LCATRT_ERR_OUT_OF_MEMORY;
    }
    char cmd[4096];
#ifdef _WIN32
    snprintf(cmd, sizeof(cmd),
             "%s -v error -i %s -map 0:v:0 -an -f rawvideo -pix_fmt rgb24 pipe:1 2>NUL",
             qff, qin);
#else
    snprintf(cmd, sizeof(cmd),
             "%s -v error -i %s -map 0:v:0 -an -f rawvideo -pix_fmt rgb24 pipe:1 2>/dev/null",
             qff, qin);
#endif
    size_t bytes = 0;
    int decode_rc = -1;
    unsigned char *raw = read_binary_pipe(cmd, &bytes, &decode_rc);
    free(ff); free(qff); free(qin); cJSON_Delete(root);
    if (!raw || decode_rc != 0) {
        free(raw);
        if (error && error_size) snprintf(error, error_size, "ffmpeg decode failed for %s (exit %d)", path, decode_rc);
        return LCATRT_ERR_FFMPEG;
    }
    size_t frame_bytes = (size_t)3 * w * ht;
    if (frame_bytes == 0 || bytes < frame_bytes || (bytes % frame_bytes) != 0) {
        free(raw);
        if (error && error_size) snprintf(error, error_size, "unexpected raw video size %zu for %dx%d", bytes, w, ht);
        return LCATRT_ERR_FFMPEG;
    }
    int actual = (int)(bytes / frame_bytes);
    if (nframes > 0 && actual != nframes) {
        free(raw);
        if (error && error_size) snprintf(error, error_size, "frame count mismatch: ffprobe=%d decoded=%d", nframes, actual);
        return LCATRT_ERR_FFMPEG;
    }
    unsigned char *planar = (unsigned char *)malloc(bytes);
    if (!planar) {
        free(raw);
        if (error && error_size) snprintf(error, error_size, "video frame buffer OOM");
        return LCATRT_ERR_OUT_OF_MEMORY;
    }
    for (int f = 0; f < actual; ++f)
        for (int y = 0; y < ht; ++y)
            for (int x = 0; x < w; ++x) {
                const unsigned char *src = raw + ((size_t)f * ht + y) * w * 3 + x * 3;
                for (int c = 0; c < 3; ++c)
                    planar[((size_t)f * 3 + c) * ht * w + (size_t)y * w + x] = src[c];
            }
    free(raw);
    *rgb = planar;
    *frames = actual;
    *width = w;
    *height = ht;
    *fps = rate_i;
    return LCATRT_OK;
}

int lcat_media_decode_image(lcatrt_handle *h, const char *path,
                            int width, int height, float *out,
                            char *error, size_t error_size) {
    char *ff = NULL, *qff = NULL, *qin = NULL;
    char cmd[4096];
    unsigned char *raw = NULL;
    size_t size = 0, want = 0;
    int n = 0, rc = -1, status = LCATRT_ERR_INVALID_ARGUMENT;

    if (error && error_size) error[0] = '\0';
    if (!h || !path || !*path || !out || width <= 0 || height <= 0) {
        if (error && error_size) snprintf(error, error_size, "invalid image decode arguments");
        goto cleanup;
    }
    if (!lcat_file_exists(path)) {
        if (error && error_size) snprintf(error, error_size, "image file not found: %s", path);
        lcat_set_error(h, "image file not found: %s", path);
        goto cleanup;
    }
    ff = ff_path(h, "ffmpeg");
    if (!ff) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }
    qff = lcat_shell_quote(ff);
    qin = lcat_shell_quote(path);
    if (!qff || !qin) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }

#ifdef _WIN32
    n = snprintf(cmd, sizeof(cmd),
        "%s -y -hide_banner -loglevel error -i %s -frames:v 1"
        " -vf scale=%d:%d:force_original_aspect_ratio=increase:flags=bilinear,crop=%d:%d"
        " -f rawvideo -pix_fmt rgb24 pipe:1 2>NUL",
        qff, qin, width, height, width, height);
#else
    n = snprintf(cmd, sizeof(cmd),
        "%s -y -hide_banner -loglevel error -i %s -frames:v 1"
        " -vf scale=%d:%d:force_original_aspect_ratio=increase:flags=bilinear,crop=%d:%d"
        " -f rawvideo -pix_fmt rgb24 pipe:1 2>/dev/null",
        qff, qin, width, height, width, height);
#endif
    if (n < 0 || (size_t)n >= sizeof(cmd)) {
        if (error && error_size) snprintf(error, error_size, "ffmpeg image command too long");
        goto cleanup;
    }
    raw = read_binary_pipe(cmd, &size, &rc);
    want = 3 * (size_t)width * (size_t)height;
    if (!raw || rc != 0 || size < want) {
        if (error && error_size)
            snprintf(error, error_size,
                     "ffmpeg image decode failed (exit=%d bytes=%zu want=%zu)",
                     rc, size, want);
        lcat_set_error(h, "ffmpeg image decode failed for %s (exit %d)", path, rc);
        status = LCATRT_ERR_FFMPEG;
        goto cleanup;
    }
    for (size_t i = 0; i < want; ++i)
        out[i] = (float)raw[i] / 127.5f - 1.0f;
    status = LCATRT_OK;

cleanup:
    free(raw);
    free(qin);
    free(qff);
    free(ff);
    return status;
}

int lcat_media_decode_audio(lcatrt_handle *h, const char *path,
                            int sample_rate, float **out, int *samples,
                            char *error, size_t error_size) {
    char *ff = NULL, *qff = NULL, *qin = NULL;
    char cmd[4096];
    unsigned char *raw = NULL;
    size_t size = 0;
    int n = 0, rc = -1, status = LCATRT_ERR_INVALID_ARGUMENT;

    if (error && error_size) error[0] = '\0';
    if (out) *out = NULL;
    if (samples) *samples = 0;
    if (!h || !path || !*path || !out || !samples || sample_rate <= 0) {
        if (error && error_size) snprintf(error, error_size, "invalid audio decode arguments");
        goto cleanup;
    }
    if (!lcat_file_exists(path)) {
        if (error && error_size) snprintf(error, error_size, "audio file not found: %s", path);
        lcat_set_error(h, "audio file not found: %s", path);
        goto cleanup;
    }
    ff = ff_path(h, "ffmpeg");
    if (!ff) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }
    qff = lcat_shell_quote(ff);
    qin = lcat_shell_quote(path);
    if (!qff || !qin) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }

#ifdef _WIN32
    n = snprintf(cmd, sizeof(cmd),
        "%s -y -hide_banner -loglevel error -i %s -vn -map 0:a:0"
        " -ac 1 -ar %d -f f32le -acodec pcm_f32le pipe:1 2>NUL",
        qff, qin, sample_rate);
#else
    n = snprintf(cmd, sizeof(cmd),
        "%s -y -hide_banner -loglevel error -i %s -vn -map 0:a:0"
        " -ac 1 -ar %d -f f32le -acodec pcm_f32le pipe:1 2>/dev/null",
        qff, qin, sample_rate);
#endif
    if (n < 0 || (size_t)n >= sizeof(cmd)) {
        if (error && error_size) snprintf(error, error_size, "ffmpeg audio command too long");
        goto cleanup;
    }
    raw = read_binary_pipe(cmd, &size, &rc);
    if (!raw || rc != 0 || size == 0 || (size % 4) != 0) {
        if (error && error_size)
            snprintf(error, error_size,
                     "ffmpeg audio decode failed (exit=%d bytes=%zu)", rc, size);
        lcat_set_error(h, "ffmpeg audio decode failed for %s (exit %d)", path, rc);
        status = LCATRT_ERR_FFMPEG;
        goto cleanup;
    }
    *out = (float *)malloc(size);
    if (!*out) {
        status = LCATRT_ERR_OUT_OF_MEMORY;
        if (error && error_size) snprintf(error, error_size, "out of memory decoding audio");
        goto cleanup;
    }
    memcpy(*out, raw, size);
    *samples = (int)(size / 4);
    status = LCATRT_OK;

cleanup:
    if (status != LCATRT_OK) {
        free(*out);
        if (out) *out = NULL;
        if (samples) *samples = 0;
    }
    free(raw);
    free(qin);
    free(qff);
    free(ff);
    return status;
}

/* ------------------------------------------------------------------------- */
/* L4: external SAM3 masks                                                    */
/* ------------------------------------------------------------------------- */
int lcat_media_decode_speaker_mask(lcatrt_handle *h, const char *path,
                                   int width, int height, int grid_w, int grid_h,
                                   unsigned char *out,
                                   char *error, size_t error_size) {
    char *ff = NULL, *qff = NULL, *qin = NULL;
    char cmd[4096];
    unsigned char *raw = NULL;
    size_t size = 0, want = 0;
    int n = 0, rc = -1, status = LCATRT_ERR_INVALID_ARGUMENT;

    if (error && error_size) error[0] = '\0';
    if (!h || !path || !*path || !out || width <= 0 || height <= 0 ||
        grid_w <= 0 || grid_h <= 0 || grid_w > width || grid_h > height) {
        if (error && error_size)
            snprintf(error, error_size, "invalid speaker mask decode arguments");
        goto cleanup;
    }
    if (!lcat_file_exists(path)) {
        if (error && error_size) snprintf(error, error_size, "speaker mask not found: %s", path);
        lcat_set_error(h, "speaker mask not found: %s", path);
        goto cleanup;
    }

    ff = ff_path(h, "ffmpeg");
    if (!ff) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }
    qff = lcat_shell_quote(ff);
    qin = lcat_shell_quote(path);
    if (!qff || !qin) { status = LCATRT_ERR_OUT_OF_MEMORY; goto cleanup; }

    /* ComfyUI first resizes the SAM3 mask to the render size with
     * nearest-exact, then samples it at (height//16, width//16) with nearest.
     * We do the same in two explicit steps so the second mapping matches
     * torch.nn.functional.interpolate(..., mode="nearest"). */
#ifdef _WIN32
    n = snprintf(cmd, sizeof(cmd),
        "%s -y -hide_banner -loglevel error -i %s -frames:v 1"
        " -vf scale=%d:%d:flags=neighbor -f rawvideo -pix_fmt gray pipe:1 2>NUL",
        qff, qin, width, height);
#else
    n = snprintf(cmd, sizeof(cmd),
        "%s -y -hide_banner -loglevel error -i %s -frames:v 1"
        " -vf scale=%d:%d:flags=neighbor -f rawvideo -pix_fmt gray pipe:1 2>/dev/null",
        qff, qin, width, height);
#endif
    if (n < 0 || (size_t)n >= sizeof(cmd)) {
        if (error && error_size) snprintf(error, error_size, "ffmpeg mask command too long");
        goto cleanup;
    }
    raw = read_binary_pipe(cmd, &size, &rc);
    want = (size_t)width * (size_t)height;
    if (!raw || rc != 0 || size < want) {
        if (error && error_size)
            snprintf(error, error_size,
                     "ffmpeg speaker mask decode failed (exit=%d bytes=%zu want=%zu)",
                     rc, size, want);
        lcat_set_error(h, "ffmpeg speaker mask decode failed for %s (exit %d)", path, rc);
        status = LCATRT_ERR_FFMPEG;
        goto cleanup;
    }

    for (int gy = 0; gy < grid_h; ++gy) {
        int sy = ( gy * height) / grid_h;
        if (sy >= height) sy = height - 1;
        for (int gx = 0; gx < grid_w; ++gx) {
            int sx = (gx * width) / grid_w;
            if (sx >= width) sx = width - 1;
            out[(size_t)gy * (size_t)grid_w + (size_t)gx] =
                raw[(size_t)sy * (size_t)width + (size_t)sx] > 0 ? 255 : 0;
        }
    }
    status = LCATRT_OK;

cleanup:
    free(raw);
    free(qin);
    free(qff);
    free(ff);
    return status;
}

int lcat_speaker_masks_build(const unsigned char *mask1,
                             const unsigned char *mask2,
                             int grid_w, int grid_h, float *out,
                             char *error, size_t error_size) {
    const unsigned char *masks[2];
    masks[0] = mask1;
    masks[1] = mask2;
    return lcat_speaker_masks_build_n(masks, 2, grid_w, grid_h, out,
                                      error, error_size);
}

/* L4b: nodes_wan.py's fallback when no SAM3 boxes exist.  With two speakers it
 * is the left and right half of the frame inset by 10% on every side; the
 * three-speaker slot is an extension that splits the frame into vertical
 * thirds so the regions stay disjoint. */
void lcat_speaker_masks_default(unsigned char *out, int grid_w, int grid_h,
                                int index, int n) {
    if (!out || grid_w <= 0 || grid_h <= 0 || index < 0 || n <= 0) return;
    int y0 = (int)(grid_h * 0.1), y1 = grid_h - (int)(grid_h * 0.1);
    int x0, x1;
    if (n <= 2) {
        int half = grid_w / 2;
        int inset = (int)(half * 0.1);
        x0 = index * half + inset;
        x1 = (index + 1) * half - inset;
    } else {
        int third = grid_w / 3;
        int inset = (int)(third * 0.1);
        x0 = index * third + inset;
        x1 = (index + 1) * third - inset;
    }
    if (y1 <= y0) { y0 = 0; y1 = grid_h; }
    if (x1 <= x0) { x0 = 0; x1 = grid_w; }
    memset(out, 0, (size_t)grid_w * (size_t)grid_h);
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x)
            out[(size_t)y * (size_t)grid_w + (size_t)x] = 255;
}

int lcat_speaker_masks_build_n(const unsigned char *const *masks, int n,
                               int grid_w, int grid_h, float *out,
                               char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!masks || !out || grid_w <= 0 || grid_h <= 0 || n < 2 || n > 3) {
        if (error && error_size)
            snprintf(error, error_size, "invalid speaker mask build arguments");
        return LCATRT_ERR_INVALID_ARGUMENT;
    }
    size_t plane = (size_t)grid_w * (size_t)grid_h;
    /* ComfyUI nodes_wan.py:1809 order:
     *   masks = torch.cat([masks[:2], ~masks[:2].any(dim=0, keepdim=True), masks[2:]])
     * So row 0 = speaker1, row 1 = speaker2, row 2 = background (~(s1|s2)),
     * and (for 3 speakers) row 3 = speaker3.  model_longcat.py clamps argmax
     * to max=2 so both background (row 2) and speaker3 (row 3) map to back_pos. */
    unsigned char *scratch = (unsigned char *)malloc(plane);
    if (!scratch) {
        if (error && error_size) snprintf(error, error_size, "speaker mask OOM");
        return LCATRT_ERR_OUT_OF_MEMORY;
    }
    memset(out, 0, (size_t)(n + 1) * plane * sizeof(float));
    memset(scratch, 0, plane);
    for (int s = 0; s < n; ++s) {
        int dst_row = (s < 2) ? s : (s + 1);  /* row 2 reserved for background */
        float *row = out + (size_t)dst_row * plane;
        if (masks[s]) {
            for (size_t i = 0; i < plane; ++i) {
                if (masks[s][i]) {
                    row[i] = 1.0f;
                    if (s < 2) scratch[i] = 1;
                }
            }
        } else {
            /* Missing mask: synthesise the default region directly into the
             * float row so a partially specified request still routes audio. */
            unsigned char *tmp = (unsigned char *)malloc(plane);
            if (!tmp) { free(scratch); return LCATRT_ERR_OUT_OF_MEMORY; }
            lcat_speaker_masks_default(tmp, grid_w, grid_h, s, n);
            for (size_t i = 0; i < plane; ++i) {
                if (tmp[i]) {
                    row[i] = 1.0f;
                    if (s < 2) scratch[i] = 1;
                }
            }
            free(tmp);
        }
    }
    {
        float *bg = out + (size_t)2 * plane;
        for (size_t i = 0; i < plane; ++i) bg[i] = scratch[i] ? 0.0f : 1.0f;
    }
    free(scratch);
    return LCATRT_OK;
}
