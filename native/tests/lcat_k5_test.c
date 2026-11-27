/* K5: real modes 1/2 Generate(dry_run=false) -> H.264 MP4. */
#include "lcatrt.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Small but non-trivial: 32x32 exercises all four VAE upsample blocks and
 * keeps the pure-CPU reference decoder fast enough for a repeatable test. */
#define W 32
#define H 32
#define FPS 25
#define DURATION 0.4
#define TARGET_FRAMES 10

static int saw_vae_load = 0;
static int saw_vae_release = 0;
static int saw_upscale = 0;

/* M8b: full-depth end-to-end probe.  Defaults preserve the small, fast K5
 * regression; LCAT_K5_LAYERS/SEGMENT/TEXTMAX override the request fields so
 * the 48-layer / 93-frame / 512-token default pipeline can be measured. */
static int k5_layers(void) {
    const char *v = getenv("LCAT_K5_LAYERS");
    return v && *v ? atoi(v) : 2;
}
static int k5_segment(void) {
    const char *v = getenv("LCAT_K5_SEGMENT");
    return v && *v ? atoi(v) : 9;
}
static int k5_textmax(void) {
    const char *v = getenv("LCAT_K5_TEXTMAX");
    return v && *v ? atoi(v) : 160;
}

static void must(int cond, const char *msg) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", msg); exit(1); }
}

static int on_progress(const char *phase, int done, int total, void *opaque) {
    (void)opaque;
    if (phase && strcmp(phase, "vae_load") == 0) saw_vae_load = 1;
    if (phase && strcmp(phase, "vae_release") == 0) saw_vae_release = 1;
    if (phase && strcmp(phase, "esrgan_forward") == 0) saw_upscale = 1;
    printf("  progress %s %d/%d\n", phase, done, total);
    return 0;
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

static void slashify(char *s) {
    for (; *s; ++s) if (*s == '\\') *s = '/';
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

static int has(const char *text, const char *needle) {
    return text && strstr(text, needle) != NULL;
}

static int int_field(const char *json, const char *name, int *out) {
    const char *p = after_colon(json, name);
    char *end = NULL;
    long v;
    if (!p) return 0;
    v = strtol(p, &end, 10);
    if (end == p) return 0;
    *out = (int)v;
    return 1;
}

static int double_field(const char *json, const char *name, double *out) {
    const char *p = after_colon(json, name);
    char *end = NULL;
    double v;
    if (!p) return 0;
    v = strtod(p, &end);
    if (end == p) return 0;
    *out = v;
    return 1;
}

static int probe_ok(lcatrt_handle *h, const char *path, int want_w, int want_h) {
    char *json = NULL;
    int w = 0, ht = 0, frames = 0, pass = 1;
    double duration = 0.0;
    int rc = lcatrt_probe_media(h, path, &json);
    if (rc != LCATRT_OK || !json) {
        printf("  probe failed: %s (rc=%d)\n", path, rc);
        free(json);
        return 0;
    }
    if (!has(json, "h264") || !has(json, "aac")) { printf("  missing h264/aac\n"); pass = 0; }
    if (!int_field(json, "\"width\"", &w) || w != want_w) { printf("  width=%d want=%d\n", w, want_w); pass = 0; }
    if (!int_field(json, "\"height\"", &ht) || ht != want_h) { printf("  height=%d want=%d\n", ht, want_h); pass = 0; }
    if (!int_field(json, "\"nb_frames\"", &frames) || frames != TARGET_FRAMES) {
        printf("  nb_frames=%d want=%d\n", frames, TARGET_FRAMES); pass = 0;
    }
    if (!double_field(json, "\"duration\"", &duration) || fabs(duration - DURATION) > 0.12) {
        printf("  duration=%.6f want=%.6f\n", duration, DURATION); pass = 0;
    }
    free(json);
    return pass;
}

static int run_mode(lcatrt_handle *h, const char *mode, const char *image,
                    const char *audio, const char *output) {
    char request[4096];
    char *json = NULL;
    char err[1024] = {0};
    lcatrt_callbacks cb = { on_progress, NULL, NULL };
    int rc;
    int pass = 1;
    saw_vae_load = saw_vae_release = saw_upscale = 0;
    snprintf(request, sizeof(request),
        "{\"mode\":\"%s\",\"image_path\":\"%s\",\"audio_path\":\"%s\","
        "\"width\":%d,\"height\":%d,\"fps\":%d,\"seed\":42,"
        "\"segment_frames\":%d,\"overlap_frames\":1,\"dit_layers\":%d,"
        "\"text_max_len\":%d,\"dry_run\":false,\"output_path\":\"%s\"}",
        mode, image, audio, W, H, FPS, k5_segment(), k5_layers(),
        k5_textmax(), output);
    rc = lcatrt_generate(h, request, &cb, &json);
    if (rc != LCATRT_OK || !json) {
        printf("  %s generate failed rc=%d: %s\n", mode, rc, lcatrt_last_error(h));
        free(json);
        return 0;
    }
    if (!has(json, "\"status\":\"ok\"") || !has(json, "\"dry_run\":false") ||
        !has(json, "\"content_type\":\"video/mp4\"")) {
        printf("  unexpected result: %s\n", json);
        pass = 0;
    }
    if (!has(json, "\"vram_plan\"") ||
        !has(json, "dit_streaming_vae_ephemeral")) {
        printf("  missing K6 VRAM residency plan\n");
        pass = 0;
    }
    if (!saw_vae_load || !saw_vae_release) {
        printf("  VAE was not loaded/released per segment: load=%d release=%d\n",
               saw_vae_load, saw_vae_release);
        pass = 0;
    }
    printf("K5 %s result: %s\n", mode, json);
    lcatrt_free_string(json);
    if (!probe_ok(h, output, W, H)) pass = 0;
    return pass;
}

static int run_mode3(lcatrt_handle *h, const char *image,
                     const char *audio, const char *output, const char *final) {
    char request[4096];
    char *json = NULL;
    lcatrt_callbacks cb = { on_progress, NULL, NULL };
    int rc;
    int pass = 1;
    saw_vae_load = saw_vae_release = saw_upscale = 0;
    snprintf(request, sizeof(request),
        "{\"mode\":\"3\",\"image_path\":\"%s\",\"audio_path\":\"%s\","
        "\"width\":%d,\"height\":%d,\"fps\":%d,\"seed\":42,"
        "\"segment_frames\":%d,\"overlap_frames\":1,\"dit_layers\":%d,"
        "\"text_max_len\":%d,\"dry_run\":false,\"output_path\":\"%s\"}",
        image, audio, W, H, FPS, k5_segment(), k5_layers(),
        k5_textmax(), output);
    rc = lcatrt_generate(h, request, &cb, &json);
    if (rc != LCATRT_OK || !json) {
        printf("  mode 3 generate failed rc=%d: %s\n", rc, lcatrt_last_error(h));
        free(json);
        return 0;
    }
    if (!has(json, "\"status\":\"ok\"") || !has(json, "\"dry_run\":false") ||
        !has(json, "\"content_type\":\"video/mp4\"") ||
        !has(json, "\"super_resolution\"") || !has(json, "\"scale\":2")) {
        printf("  unexpected mode-3 result: %s\n", json);
        pass = 0;
    }
    if (!saw_vae_load || !saw_vae_release) {
        printf("  VAE was not loaded/released per segment: load=%d release=%d\n",
               saw_vae_load, saw_vae_release);
        pass = 0;
    }
    if (!saw_upscale) { printf("  RRDBNet upscale stage did not run\n"); pass = 0; }
    printf("K5 mode 3 result: %s\n", json);
    lcatrt_free_string(json);
    if (!probe_ok(h, final, W * 2, H * 2)) pass = 0;
    return pass;
}

int main(void) {
    const char *dir = getenv("LCAT_K5_OUT_DIR");
    char image[600], audio[600], out1[600], out2[600], out3[600], out3_sr[600];
    char err[1024] = {0};
    lcatrt_handle *h = NULL;
    const char *only = getenv("LCAT_K5_ONLY");
    int rc, pass = 1;

    if (!dir || !*dir) dir = ".";
    snprintf(image, sizeof(image), "%s/k5_input.ppm", dir);
    snprintf(audio, sizeof(audio), "%s/k5_input.wav", dir);
    snprintf(out1, sizeof(out1), "%s/k5_premium.mp4", dir);
    snprintf(out2, sizeof(out2), "%s/k5_sol.mp4", dir);
    snprintf(out3, sizeof(out3), "%s/k5_lowres_sr.mp4", dir);
    snprintf(out3_sr, sizeof(out3_sr), "%s/k5_lowres_sr_sr2x.mp4", dir);
    slashify(image); slashify(audio); slashify(out1); slashify(out2);
    slashify(out3); slashify(out3_sr);
    setvbuf(stdout, NULL, _IONBF, 0);

    must(write_ppm(image), "write test image");
    must(write_wav(audio), "write test audio");

    rc = lcatrt_create("{\"work_dir\":\"./work\",\"verbose\":false}", &h, err, sizeof(err));
    if (rc != LCATRT_OK || !h) {
        fprintf(stderr, "FAIL create: %s\n", err);
        return 1;
    }
    if (!only || strstr(only, "1")) { if (!run_mode(h, "1", image, audio, out1)) pass = 0; }
    if (!only || strstr(only, "2")) { if (!run_mode(h, "2", image, audio, out2)) pass = 0; }
    if (!only || strstr(only, "3")) { if (!run_mode3(h, image, audio, out3, out3_sr)) pass = 0; }
    lcatrt_destroy(h);
    printf("%s\n", pass ? "ALL PASS" : "SOME CHECKS FAILED");
    return pass ? 0 : 1;
}
