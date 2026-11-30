/* M3: single-process regression for all four real generation modes.
 *
 * Every mode is executed with dry_run=false and the resulting MP4 is probed
 * with ffprobe through the public C ABI.  Modes 1-3 use generated PPM/WAV
 * inputs; mode 4 consumes the versioned LCFACE1 cache produced outside the
 * repo by work/reference_l5c.py (same external boundary as L4/L5c).
 *
 *   LCAT_M3_OUT_DIR   directory for generated inputs / MP4s (default "work/m3")
 *   LCAT_M3_FACE_DIR  directory with base.mp4, audio_short.wav, face_cache.bin
 *   LCAT_M3_ONLY      optional substring mask, e.g. "4" or "12"
 */
#include "lcatrt.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#define lcat_mkdir(p) _mkdir(p)
#else
#include <sys/stat.h>
#define lcat_mkdir(p) mkdir((p), 0755)
#endif

/* Geometry is overridable so the same harness can drive a production-size
 * job for profiling (LCAT_M3_W/H/SEG/OVL/LAYERS); the defaults are the small
 * regression shape. */
static int g_w = 32, g_h = 32, g_seg = 9, g_ovl = 1, g_layers = 2;
static const char *g_mode = "1";
#define W g_w
#define H g_h
#define FPS 25
#define DURATION 0.4
#define TARGET_FRAMES 10
#define M4_W 512
#define M4_H 512

static int saw_upscale = 0;

static void must(int cond, const char *msg) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", msg); exit(1); }
}

static int on_progress(const char *phase, int done, int total, void *opaque) {
    (void)opaque;
    if (phase && strcmp(phase, "esrgan_forward") == 0) saw_upscale = 1;
    (void)done; (void)total;
    return 0;
}

static void slashify(char *s) {
    for (; *s; ++s) if (*s == '\\') *s = '/';
}

static void put_u16(unsigned char *p, uint16_t v) {
    p[0] = (unsigned char)(v & 0xff);
    p[1] = (unsigned char)((v >> 8) & 0xff);
}

static void put_u32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)(v & 0xff);
    p[1] = (unsigned char)((v >> 8) & 0xff);
    p[2] = (unsigned char)((v >> 16) & 0xff);
    p[3] = (unsigned char)((v >> 24) & 0xff);
}

static int write_ppm(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            unsigned char rgb[3];
            rgb[0] = (unsigned char)(x * 255 / (W - 1));
            rgb[1] = (unsigned char)(y * 255 / (H - 1));
            rgb[2] = (unsigned char)(((x + y) * 255) / (2 * (W - 1)));
            if (fwrite(rgb, 1, 3, f) != 3) { fclose(f); return 0; }
        }
    }
    return fclose(f) == 0;
}

static int write_wav(const char *path) {
    const uint32_t rate = 16000;
    const uint32_t samples = (uint32_t)(rate * DURATION);
    unsigned char header[44];
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    memset(header, 0, sizeof(header));
    memcpy(header, "RIFF", 4);
    put_u32(header + 4, 36 + samples * 2);
    memcpy(header + 8, "WAVE", 4);
    memcpy(header + 12, "fmt ", 4);
    put_u32(header + 16, 16);
    put_u16(header + 20, 1);
    put_u16(header + 22, 1);
    put_u32(header + 24, rate);
    put_u32(header + 28, rate * 2);
    put_u16(header + 32, 2);
    put_u16(header + 34, 16);
    memcpy(header + 36, "data", 4);
    put_u32(header + 40, samples * 2);
    if (fwrite(header, 1, sizeof(header), f) != sizeof(header)) { fclose(f); return 0; }
    for (uint32_t i = 0; i < samples; ++i) {
        double t = (double)i / (double)rate;
        short s = (short)(sin(2.0 * 3.14159265358979323846 * 220.0 * t) * 12000.0);
        if (fwrite(&s, 2, 1, f) != 1) { fclose(f); return 0; }
    }
    return fclose(f) == 0;
}

static int has(const char *text, const char *needle) {
    return text && strstr(text, needle) != NULL;
}

static const char *after_colon(const char *json, const char *name) {
    const char *p, *q;
    if (!json) return NULL;
    p = strstr(json, name);
    if (!p) return NULL;
    q = strchr(p, ':');
    if (!q) return NULL;
    ++q;
    while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r') ++q;
    if (*q == '"') ++q;
    return q;
}

static int int_field(const char *json, const char *name, int *out) {
    const char *p = after_colon(json, name);
    char *end = NULL;
    if (!p) return 0;
    *out = (int)strtol(p, &end, 10);
    return end != p;
}

static int double_field(const char *json, const char *name, double *out) {
    const char *p = after_colon(json, name);
    char *end = NULL;
    if (!p) return 0;
    *out = strtod(p, &end);
    return end != p;
}

static int probe_ok(lcatrt_handle *h, const char *label, const char *path,
                    int want_w, int want_h, double want_duration) {
    char *json = NULL;
    int w = 0, ht = 0, frames = 0, pass = 1;
    double duration = 0.0;
    int rc = lcatrt_probe_media(h, path, &json);
    if (rc != LCATRT_OK || !json) {
        printf("M3 %s: probe failed rc=%d (%s)\n", label, rc, lcatrt_last_error(h));
        free(json);
        return 0;
    }
    if (!has(json, "h264") || !has(json, "aac")) {
        printf("M3 %s: missing h264/aac stream\n", label); pass = 0;
    }
    if (!int_field(json, "\"width\"", &w) || w != want_w) {
        printf("M3 %s: width=%d want=%d\n", label, w, want_w); pass = 0;
    }
    if (!int_field(json, "\"height\"", &ht) || ht != want_h) {
        printf("M3 %s: height=%d want=%d\n", label, ht, want_h); pass = 0;
    }
    if (!int_field(json, "\"nb_frames\"", &frames) || frames != TARGET_FRAMES) {
        printf("M3 %s: nb_frames=%d want=%d\n", label, frames, TARGET_FRAMES); pass = 0;
    }
    if (!double_field(json, "\"duration\"", &duration) ||
        fabs(duration - want_duration) > 0.12) {
        printf("M3 %s: duration=%.6f want=%.6f\n", label, duration, want_duration);
        pass = 0;
    }
    if (pass) printf("M3 %s MP4: %dx%d %d frames %.6fs h264/aac OK\n",
                     label, w, ht, frames, duration);
    free(json);
    return pass;
}

static int generate_ok(lcatrt_handle *h, const char *label, const char *request,
                       const char *path, int want_w, int want_h,
                       const lcatrt_callbacks *cb) {
    char *json = NULL;
    int pass = 1;
    int rc = lcatrt_generate(h, request, cb, &json);
    if (rc != LCATRT_OK || !json) {
        printf("M3 %s: generate failed rc=%d (%s)\n", label, rc, lcatrt_last_error(h));
        free(json);
        return 0;
    }
    if (!has(json, "\"status\":\"ok\"") || !has(json, "\"dry_run\":false") ||
        !has(json, "\"content_type\":\"video/mp4\"")) {
        printf("M3 %s: unexpected result %s\n", label, json);
        pass = 0;
    }
    free(json);
    if (!pass) return 0;
    return probe_ok(h, label, path, want_w, want_h, DURATION);
}

static int run_longcat_modes(lcatrt_handle *h, const char *image, const char *audio,
                             const char *dir, int mode) {
    char request[4096], output[600], final[600], label[16];
    lcatrt_callbacks cb = { on_progress, NULL, NULL };
    saw_upscale = 0;
    snprintf(label, sizeof(label), "mode %d", mode);
    snprintf(output, sizeof(output), "%s/m3_mode%d.mp4", dir, mode);
    slashify(output);
    if (mode == 3) {
        snprintf(request, sizeof(request),
            "{\"mode\":\"3\",\"image_path\":\"%s\",\"audio_path\":\"%s\","
            "\"width\":%d,\"height\":%d,\"fps\":%d,\"seed\":42,"
            "\"segment_frames\":%d,\"overlap_frames\":%d,\"dit_layers\":%d,"
            "\"text_max_len\":160,\"dry_run\":false,\"output_path\":\"%s\"}",
            image, audio, W, H, FPS, g_seg, g_ovl, g_layers, output);
        snprintf(final, sizeof(final), "%s/m3_mode3_sr2x.mp4", dir);
        slashify(final);
        {
            char *json = NULL;
            int rc = lcatrt_generate(h, request, &cb, &json);
            int pass = 1;
            if (rc == LCATRT_OK && json) {
                if (!has(json, "\"super_resolution\"") || !has(json, "\"scale\":2"))
                    pass = 0;
                if (!saw_upscale) {
                    printf("M3 mode 3: RRDBNet upscale stage did not run\n"); pass = 0;
                }
                free(json);
            } else {
                printf("M3 mode 3: generate failed rc=%d (%s)\n", rc, lcatrt_last_error(h));
                free(json);
                return 0;
            }
            if (!pass) return 0;
        }
        return probe_ok(h, "mode 3 sr2x", final, W * 2, H * 2, DURATION);
    }
    snprintf(request, sizeof(request),
        "{\"mode\":\"%s\",\"image_path\":\"%s\",\"audio_path\":\"%s\","
        "\"width\":%d,\"height\":%d,\"fps\":%d,\"seed\":42,"
        "\"segment_frames\":%d,\"overlap_frames\":%d,\"dit_layers\":%d,"
        "\"text_max_len\":160,\"dry_run\":false,\"output_path\":\"%s\"}",
        g_mode, image, audio, W, H, FPS, g_seg, g_ovl, g_layers, output);
    return generate_ok(h, label, request, output, W, H, &cb);
}

static int run_musetalk_mode(lcatrt_handle *h, const char *face_dir) {
    char request[4096], output[600];
    char base[600], audio[600], cache[600];
    char *json = NULL;
    int pass = 1, rc;
    snprintf(base, sizeof(base), "%s/base.mp4", face_dir);
    snprintf(audio, sizeof(audio), "%s/audio_short.wav", face_dir);
    snprintf(cache, sizeof(cache), "%s/face_cache.bin", face_dir);
    slashify(base); slashify(audio); slashify(cache);
    snprintf(output, sizeof(output), "%s/m3_mode4.mp4", face_dir);
    slashify(output);
    snprintf(request, sizeof(request),
        "{\"mode\":\"4\",\"width\":%d,\"height\":%d,"
        "\"base_video_path\":\"%s\",\"audio_path\":\"%s\","
        "\"face_cache_path\":\"%s\",\"batch_size\":16,"
        "\"dry_run\":false,\"output_path\":\"%s\"}",
        M4_W, M4_H, base, audio, cache, output);
    rc = lcatrt_generate(h, request, NULL, &json);
    if (rc != LCATRT_OK || !json) {
        printf("M3 mode 4: generate failed rc=%d (%s)\n", rc, lcatrt_last_error(h));
        free(json);
        return 0;
    }
    if (!has(json, "\"status\":\"ok\"") || !has(json, "\"dry_run\":false") ||
        !has(json, "\"content_type\":\"video/mp4\"") ||
        !has(json, "\"mode\":\"schema_a\"") ||
        !has(json, "consumed_by_musetalk_drive") ||
        !has(json, "face_preprocess_boundary")) {
        printf("M3 mode 4: unexpected result %s\n", json);
        pass = 0;
    }
    free(json);
    if (!pass) return 0;
    return probe_ok(h, "mode 4", output, M4_W, M4_H, DURATION);
}

int main(void) {
    const char *dir = getenv("LCAT_M3_OUT_DIR");
    const char *face_dir = getenv("LCAT_M3_FACE_DIR");
    const char *only = getenv("LCAT_M3_ONLY");
    {
        const char *e = getenv("LCAT_M3_W");      if (e && *e) g_w = atoi(e);
        e = getenv("LCAT_M3_H");                  if (e && *e) g_h = atoi(e);
        e = getenv("LCAT_M3_SEG");                if (e && *e) g_seg = atoi(e);
        e = getenv("LCAT_M3_OVL");                if (e && *e) g_ovl = atoi(e);
        e = getenv("LCAT_M3_LAYERS");             if (e && *e) g_layers = atoi(e);
        e = getenv("LCAT_M3_MODE");               if (e && *e) g_mode = e;
    }
    char image[600], audio[600], error[1024] = {0};
    lcatrt_handle *h = NULL;
    int rc, pass = 1;

    if (!dir || !*dir) dir = "work/m3";
    if (!face_dir || !*face_dir) face_dir = "D:/AI/convert/digitalhuman/work/l5c";
    lcat_mkdir(dir);
    snprintf(image, sizeof(image), "%s/m3_input.ppm", dir);
    snprintf(audio, sizeof(audio), "%s/m3_input.wav", dir);
    slashify(image); slashify(audio);
    setvbuf(stdout, NULL, _IONBF, 0);

    must(write_ppm(image), "write test image");
    must(write_wav(audio), "write test audio");

    rc = lcatrt_create("{\"work_dir\":\"./work\",\"verbose\":false}", &h,
                       error, sizeof(error));
    if (rc != LCATRT_OK || !h) {
        fprintf(stderr, "M3 create failed: %s\n", error);
        return 1;
    }
    if (!only || strchr(only, '1')) {
        if (!run_longcat_modes(h, image, audio, dir, 1)) pass = 0;
    }
    if (!only || strchr(only, '2')) {
        if (!run_longcat_modes(h, image, audio, dir, 2)) pass = 0;
    }
    if (!only || strchr(only, '3')) {
        if (!run_longcat_modes(h, image, audio, dir, 3)) pass = 0;
    }
    if (!only || strchr(only, '4')) {
        if (!run_musetalk_mode(h, face_dir)) pass = 0;
    }
    lcatrt_destroy(h);
    printf("%s\n", pass ? "ALL PASS" : "SOME CHECKS FAILED");
    return pass ? 0 : 1;
}
