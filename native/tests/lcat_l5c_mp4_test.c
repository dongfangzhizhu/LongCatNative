/* L5c real mode-4 end-to-end: external face cache + audio -> H.264 MP4.
 *
 * Uses the artifacts produced by work/reference_l5c.py (512x512, 12-frame
 * base clip with a real face, 2 s / 16 kHz driving audio, LCFACE1 cache).
 * The full native graph runs: Whisper tiny -> MuseTalk UNet -> SD-VAE
 * decoder -> Lanczos4 resize + jaw mask paste -> FFmpeg.  Whisper tiny needs
 * the CUDA kernel build, like L5b.
 */
#include "lcatrt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REF "D:/AI/convert/digitalhuman/work/l5c"
#define OUT REF "/musetalk_native.mp4"
#define WANT_W 512
#define WANT_H 512
/* 0.4 s of driving audio at 25 fps = 10 frames. A full 50-frame native F32
 * decode is real but takes ~30 min; this keeps the end-to-end proof practical
 * while still exercising UNet -> SD-VAE -> blend -> FFmpeg on real weights. */
#define WANT_FRAMES 10

static int has(const char *text, const char *needle) {
    return text && strstr(text, needle) != NULL;
}

static const char *after_colon(const char *json, const char *name) {
    const char *p = strstr(json, name);
    if (!p) return NULL;
    p = strchr(p, ':');
    if (!p) return NULL;
    ++p;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
    if (*p == '"') ++p;
    return p;
}

static int int_field(const char *json, const char *name, int *out) {
    const char *p = after_colon(json, name);
    char *end = NULL;
    if (!p) return 0;
    *out = (int)strtol(p, &end, 10);
    return end != p;
}

static int cb_progress(const char *phase, int done, int total, void *opaque) {
    (void)opaque;
    return 0;
}

static int main_real(lcatrt_handle *h) {
    char request[4096], *json = NULL;
    int rc, frames = 0, w = 0, ht = 0, pass = 1;
    char *probe = NULL;
    lcatrt_callbacks cb = { cb_progress, NULL, NULL };

    snprintf(request, sizeof(request),
        "{\"mode\":\"4\",\"width\":%d,\"height\":%d,"
        "\"base_video_path\":\"" REF "/base.mp4\","
        "\"audio_path\":\"" REF "/audio_short.wav\","
        "\"face_cache_path\":\"" REF "/face_cache.bin\","
        "\"batch_size\":16,\"dry_run\":false,\"output_path\":\"" OUT "\"}",
        WANT_W, WANT_H);
    rc = lcatrt_generate(h, request, &cb, &json);
    if (rc != LCATRT_OK || !json) {
        printf("mode 4 generate failed rc=%d: %s\n", rc, lcatrt_last_error(h));
        free(json);
        return 0;
    }
    if (!has(json, "\"status\":\"ok\"") || !has(json, "\"dry_run\":false") ||
        !has(json, "\"content_type\":\"video/mp4\"") ||
        !has(json, "\"mode\":\"schema_a\"") ||
        !has(json, "consumed_by_musetalk_drive") ||
        !has(json, "face_preprocess_boundary")) {
        printf("unexpected mode 4 result: %s\n", json);
        pass = 0;
    }
    free(json);
    if (!pass) return 0;

    rc = lcatrt_probe_media(h, OUT, &probe);
    if (rc != LCATRT_OK || !probe) {
        printf("probe failed rc=%d: %s\n", rc, lcatrt_last_error(h));
        return 0;
    }
    if (!has(probe, "h264") || !has(probe, "aac")) { printf("missing h264/aac\n"); pass = 0; }
    if (!int_field(probe, "\"width\"", &w) || w != WANT_W) { printf("width=%d want=%d\n", w, WANT_W); pass = 0; }
    if (!int_field(probe, "\"height\"", &ht) || ht != WANT_H) { printf("height=%d want=%d\n", ht, WANT_H); pass = 0; }
    if (!int_field(probe, "\"nb_frames\"", &frames) || frames != WANT_FRAMES) {
        printf("nb_frames=%d want=%d\n", frames, WANT_FRAMES); pass = 0;
    }
    printf("mode 4 MP4: %dx%d frames=%d\n", w, ht, frames);
    free(probe);
    return pass;
}

static int main_errors(lcatrt_handle *h) {
    char *json = NULL;
    int rc;
    /* Missing face cache must fail before weight loading with an actionable
     * error naming the external boundary, just like L4's SAM3 masks. */
    rc = lcatrt_generate(h,
        "{\"mode\":\"4\",\"width\":512,\"height\":512,"
        "\"base_video_path\":\"" REF "/base.mp4\","
        "\"audio_path\":\"" REF "/audio.wav\","
        "\"dry_run\":false}", NULL, &json);
    if (rc != LCATRT_ERR_INVALID_ARGUMENT ||
        !has(lcatrt_last_error(h), "face_cache_path")) {
        printf("missing face_cache_path not rejected: rc=%d err=%s\n",
               rc, lcatrt_last_error(h));
        free(json);
        return 0;
    }
    free(json);
    return 1;
}

int main(void) {
    char error[1024] = {0};
    int ok = 1;
    lcatrt_handle *h = NULL;
    int rc = lcatrt_create("{\"work_dir\":\"" REF "\",\"device\":\"cuda\"}",
                           &h, error, sizeof(error));
    if (rc != LCATRT_OK || !h) {
        printf("lcatrt_create failed: %d %s\n", rc, error);
        return 1;
    }
    if (!main_errors(h)) ok = 0;
    if (ok && !main_real(h)) ok = 0;
    lcatrt_destroy(h);
    if (!ok) { printf("[FAIL] L5c real mode-4 MP4 suite failed\n"); return 1; }
    printf("[OK] L5c real mode-4 MP4 suite passed\n");
    return 0;
}
