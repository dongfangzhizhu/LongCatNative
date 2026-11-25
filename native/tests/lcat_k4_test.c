/* K4: native FFmpeg H.264 MP4 writer, with and without an audio track. */
#include "lcatrt.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W 32
#define H 24
#define FRAMES 10
#define FPS 25
#define LCAT_PI 3.14159265358979323846

static void must(int cond, const char *msg) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", msg); exit(1); }
}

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
    return p;
}

static const char *number_start(const char *json, const char *name) {
    const char *p = after_colon(json, name);
    if (!p) return NULL;
    /* ffprobe prints numeric strings for duration/nb_frames and bare numbers
     * for width/height; accept both forms. */
    if (*p == '"') ++p;
    return p;
}

static int int_field(const char *json, const char *name, int *out) {
    const char *p = number_start(json, name);
    char *end = NULL;
    long v;
    if (!p) return 0;
    v = strtol(p, &end, 10);
    if (end == p) return 0;
    *out = (int)v;
    return 1;
}

static int double_field(const char *json, const char *name, double *out) {
    const char *p = number_start(json, name);
    char *end = NULL;
    double v;
    if (!p) return 0;
    v = strtod(p, &end);
    if (end == p) return 0;
    *out = v;
    return 1;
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

/* Generate a 24 kHz mono PCM WAV longer than the video, so the writer must
 * truncate it to the exact video duration. */
static int write_test_wav(const char *path, double seconds) {
    const uint32_t rate = 24000;
    const uint32_t samples = (uint32_t)(rate * seconds);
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
        short s = (short)(sin(2.0 * LCAT_PI * 220.0 * t) * 12000.0);
        if (fwrite(&s, 2, 1, f) != 1) { fclose(f); return 0; }
    }
    return fclose(f) == 0;
}

static int check_probe(lcatrt_handle *h, const char *path, int want_audio) {
    char *json = NULL;
    int w = 0, ht = 0, frames = 0;
    double duration = 0.0;
    int pass = 1;
    int rc = lcatrt_probe_media(h, path, &json);
    if (rc != LCATRT_OK || !json) {
        printf("  probe failed for %s (rc=%d)\n", path, rc);
        free(json);
        return 0;
    }
    if (!has(json, "h264")) { printf("  missing h264 stream\n"); pass = 0; }
    if (!int_field(json, "\"width\"", &w) || w != W) {
        printf("  width got=%d want=%d\n", w, W); pass = 0;
    }
    if (!int_field(json, "\"height\"", &ht) || ht != H) {
        printf("  height got=%d want=%d\n", ht, H); pass = 0;
    }
    if (!int_field(json, "\"nb_frames\"", &frames) || frames != FRAMES) {
        printf("  nb_frames got=%d want=%d\n", frames, FRAMES); pass = 0;
    }
    if (!double_field(json, "\"duration\"", &duration) ||
        fabs(duration - (double)FRAMES / (double)FPS) > 0.08) {
        printf("  duration got=%.6f want=%.6f\n",
               duration, (double)FRAMES / (double)FPS);
        pass = 0;
    }
    if (want_audio) {
        if (!has(json, "aac") || !has(json, "\"codec_type\": \"audio\"")) {
            printf("  missing AAC audio stream\n"); pass = 0;
        }
    } else if (has(json, "aac")) {
        printf("  unexpected audio stream in video-only file\n"); pass = 0;
    }
    free(json);
    return pass;
}

int main(void) {
    const char *dir = getenv("LCAT_K4_OUT_DIR");
    char video_only[512], with_audio[512], wav[512];
    char err[1024] = {0};
    lcatrt_handle *h = NULL;
    float *rgb = NULL;
    int rc;
    int pass = 1;

    if (!dir || !*dir) dir = ".";
    snprintf(video_only, sizeof(video_only), "%s/k4_video_only.mp4", dir);
    snprintf(with_audio, sizeof(with_audio), "%s/k4_with_audio.mp4", dir);
    snprintf(wav, sizeof(wav), "%s/k4_input.wav", dir);
    setvbuf(stdout, NULL, _IONBF, 0);

    rgb = (float *)malloc((size_t)FRAMES * W * H * 3 * sizeof(float));
    must(rgb != NULL, "allocate RGB frames");
    for (int f = 0; f < FRAMES; ++f) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                for (int c = 0; c < 3; ++c) {
                    size_t i = ((size_t)f * H * W + (size_t)y * W + (size_t)x) * 3 + (size_t)c;
                    int q = (x * 3 + y * 5 + f * 2 + c * 7) % 64;
                    rgb[i] = (float)q / 31.5f - 1.0f;
                }
            }
        }
    }
    must(write_test_wav(wav, 0.8), "write test WAV");

    rc = lcatrt_create("{\"work_dir\":\"./work\",\"verbose\":false}", &h, err, sizeof(err));
    if (rc != LCATRT_OK || !h) {
        fprintf(stderr, "FAIL create: %s\n", err);
        return 1;
    }

    rc = lcatrt_write_mp4(h, video_only, rgb, FRAMES, W, H, FPS,
                          NULL, err, sizeof(err));
    if (rc != LCATRT_OK) {
        printf("  video-only write failed: rc=%d %s\n", rc, err);
        pass = 0;
    } else {
        printf("K4 video-only: %s\n", video_only);
        if (!check_probe(h, video_only, 0)) pass = 0;
    }

    rc = lcatrt_write_mp4(h, with_audio, rgb, FRAMES, W, H, FPS,
                          wav, err, sizeof(err));
    if (rc != LCATRT_OK) {
        printf("  audio write failed: rc=%d %s\n", rc, err);
        pass = 0;
    } else {
        printf("K4 with audio: %s\n", with_audio);
        if (!check_probe(h, with_audio, 1)) pass = 0;
    }

    rc = lcatrt_write_mp4(h, video_only, rgb, 0, W, H, FPS,
                          NULL, err, sizeof(err));
    if (rc != LCATRT_ERR_INVALID_ARGUMENT) {
        printf("  invalid frames should fail, got %d\n", rc); pass = 0;
    }
    rc = lcatrt_write_mp4(h, video_only, rgb, FRAMES, W + 1, H, FPS,
                          NULL, err, sizeof(err));
    if (rc != LCATRT_ERR_INVALID_ARGUMENT) {
        printf("  odd width should fail, got %d\n", rc); pass = 0;
    }
    rc = lcatrt_write_mp4(h, video_only, rgb, FRAMES, W, H, FPS,
                          "missing-k4-audio.wav", err, sizeof(err));
    if (rc != LCATRT_ERR_INVALID_ARGUMENT) {
        printf("  missing audio should fail, got %d\n", rc); pass = 0;
    }

    lcatrt_destroy(h);
    free(rgb);
    printf("%s\n", pass ? "ALL PASS" : "SOME CHECKS FAILED");
    return pass ? 0 : 1;
}
