#include "lcat_internal.h"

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
        "%s -v error -show_entries format=duration,size:stream=index,codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels -of json %s 2>NUL",
#else
        "%s -v error -show_entries format=duration,size:stream=index,codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels -of json %s 2>/dev/null",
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
