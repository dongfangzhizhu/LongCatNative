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
        " -map 0:v:0 -c:v libx264 -preset medium -crf 18"
        " -pix_fmt yuv420p -movflags +faststart -frames:v %d%s %s 2>NUL",
        qff, width, height, fps, audio_in, frames, audio_out, qout);
#else
    n = snprintf(cmd, sizeof(cmd),
        "%s -y -hide_banner -loglevel error"
        " -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i pipe:0%s"
        " -map 0:v:0 -c:v libx264 -preset medium -crf 18"
        " -pix_fmt yuv420p -movflags +faststart -frames:v %d%s %s 2>/dev/null",
        qff, width, height, fps, audio_in, frames, audio_out, qout);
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

    pipe = LCAT_POPEN(cmd, "wb");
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
