/* L4: external SAM3 dual-speaker mask boundary.
 *
 * The SAM3 text-prompt detector is not part of this Python-free build. This
 * test verifies the native side of that boundary:
 *   1. a pre-generated grayscale mask is decoded to the DiT speaker grid with
 *      nearest sampling,
 *   2. speaker1/speaker2/background rows match ComfyUI's mask ordering,
 *   3. dry-run advertises the external boundary,
 *   4. real generation rejects missing dual-audio / mask inputs with an
 *      actionable error before touching model weights.
 */
#include "lcat_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int write_pgm_stripes(const char *path, int width, int height,
                             int white_from, int white_to) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    if (fprintf(fp, "P5\n%d %d\n255\n", width, height) < 0) {
        fclose(fp);
        return 0;
    }
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            unsigned char v = (x >= white_from && x < white_to) ? 255 : 0;
            fputc(v, fp);
        }
    }
    return fclose(fp) == 0;
}

static int has(const char *json, const char *needle) {
    return json && strstr(json, needle) != NULL;
}

static int check_mask_rows(const float *out, int grid_w, int grid_h) {
    size_t plane = (size_t)grid_w * (size_t)grid_h;
    for (int gy = 0; gy < grid_h; ++gy) {
        for (int gx = 0; gx < grid_w; ++gx) {
            size_t i = (size_t)gy * (size_t)grid_w + (size_t)gx;
            float e1 = gx < 2 ? 1.0f : 0.0f;
            float e2 = gx >= 3 ? 1.0f : 0.0f;
            float eb = (gx == 2) ? 1.0f : 0.0f;
            if (out[i] != e1 || out[plane + i] != e2 || out[2 * plane + i] != eb) {
                printf("BAD mask row at (%d,%d): got %.1f/%.1f/%.1f want %.1f/%.1f/%.1f\n",
                       gx, gy, out[i], out[plane + i], out[2 * plane + i],
                       e1, e2, eb);
                return 0;
            }
        }
    }
    return 1;
}

int main(void) {
    const int width = 32, height = 32, grid_w = 4, grid_h = 4;
    const char *dir = "./work/l4";
    char mask1[1400], mask2[1400], audio2[1400];
    unsigned char m1[16], m2[16];
    float rows[3 * 16];
    char error[1024];
    int ok = 1;

    lcatrt_handle *handle = NULL;
    int rc = lcatrt_create("{\"work_dir\":\"./work/l4\",\"device\":\"cpu\"}",
                           &handle, error, sizeof(error));
    if (rc != LCATRT_OK || !handle) {
        printf("lcatrt_create failed: %d %s\n", rc, error);
        return 1;
    }
    lcat_ensure_dir("./work");
    lcat_ensure_dir(dir);

    snprintf(mask1, sizeof(mask1), "%s/speaker1.pgm", dir);
    snprintf(mask2, sizeof(mask2), "%s/speaker2.pgm", dir);
    snprintf(audio2, sizeof(audio2), "%s/dummy_audio2.wav", dir);
    if (!write_pgm_stripes(mask1, width, height, 0, 16) ||
        !write_pgm_stripes(mask2, width, height, 24, 32)) {
        printf("failed to write test masks\n");
        lcatrt_destroy(handle);
        return 1;
    }
    {
        FILE *fp = fopen(audio2, "wb");
        if (fp) fclose(fp);
    }

    /* The decoder is internal, but its object sources are compiled into this
     * test so the exact native mask path can be verified without CUDA. */
    lcatrt_handle local;
    memset(&local, 0, sizeof(local));
    snprintf(local.work_dir, sizeof(local.work_dir), "%s", dir);
    snprintf(local.ffmpeg, sizeof(local.ffmpeg), "ffmpeg");

    rc = lcat_media_decode_speaker_mask(&local, mask1, width, height,
                                         grid_w, grid_h, m1, error, sizeof(error));
    if (rc != LCATRT_OK) { printf("decode mask1 failed: %s\n", error); ok = 0; }
    rc = lcat_media_decode_speaker_mask(&local, mask2, width, height,
                                         grid_w, grid_h, m2, error, sizeof(error));
    if (rc != LCATRT_OK) { printf("decode mask2 failed: %s\n", error); ok = 0; }
    if (ok) {
        for (int gy = 0; gy < grid_h && ok; ++gy) {
            for (int gx = 0; gx < grid_w; ++gx) {
                size_t i = (size_t)gy * (size_t)grid_w + (size_t)gx;
                unsigned char e1 = gx < 2 ? 255 : 0;
                unsigned char e2 = gx >= 3 ? 255 : 0;
                if (m1[i] != e1 || m2[i] != e2) {
                    printf("BAD decoded mask at (%d,%d): %u/%u want %u/%u\n",
                           gx, gy, m1[i], m2[i], e1, e2);
                    ok = 0;
                    break;
                }
            }
        }
    }
    if (ok) {
        rc = lcat_speaker_masks_build(m1, m2, grid_w, grid_h, rows,
                                      error, sizeof(error));
        if (rc != LCATRT_OK || !check_mask_rows(rows, grid_w, grid_h)) {
            printf("speaker mask rows failed: %s\n", error);
            ok = 0;
        }
    }

    /* Dry run must expose the external boundary in both the result and plan. */
    if (ok) {
        char req[2048], *json = NULL;
        snprintf(req, sizeof(req),
                 "{\"mode\":\"sol\",\"width\":32,\"height\":32,\"dual\":true,"
                 "\"audio2_path\":\"%s\",\"mask_1_path\":\"%s\","
                 "\"mask_2_path\":\"%s\",\"dry_run\":true}",
                 audio2, mask1, mask2);
        rc = lcatrt_generate(handle, req, NULL, &json);
        if (rc != LCATRT_OK || !json) {
            printf("dry-run dual request failed: %d %s\n", rc, lcatrt_last_error(handle));
            ok = 0;
        } else {
            if (!has(json, "\"dual_speaker\"") ||
                !has(json, "sam3_boundary") ||
                !has(json, "mask_1_path") ||
                !has(json, "speaker1,speaker2,background")) {
                printf("dry-run result missing dual SAM3 boundary metadata\n");
                ok = 0;
            }
            lcatrt_free_string(json);
        }
    }

    /* Missing second voice and missing masks fail explicitly before inference. */
    if (ok) {
        char *json = NULL;
        rc = lcatrt_generate(handle,
            "{\"mode\":\"sol\",\"width\":32,\"height\":32,\"dual\":true,"
            "\"image_path\":\"unused.png\",\"audio_path\":\"unused.wav\","
            "\"dry_run\":false}", NULL, &json);
        if (rc != LCATRT_ERR_INVALID_ARGUMENT ||
            !strstr(lcatrt_last_error(handle), "audio2_path")) {
            printf("missing audio2_path was not rejected: rc=%d err=%s\n",
                   rc, lcatrt_last_error(handle));
            ok = 0;
        }
        lcatrt_free_string(json);
    }
    if (ok) {
        /* 3-speaker mask row order must match nodes_wan.py:1809:
         * [speaker1, speaker2, background (~(s1|s2)), speaker3]. */
        unsigned char m3[16];
        float rows3[4 * 16];
        for (int i = 0; i < 16; ++i) m3[i] = ((i % 4) == 2) ? 255 : 0;
        const unsigned char *ptrs[3] = { m1, m2, m3 };
        rc = lcat_speaker_masks_build_n(ptrs, 3, grid_w, grid_h, rows3,
                                        error, sizeof(error));
        if (rc != LCATRT_OK) {
            printf("3-speaker mask rows failed: %s\n", error);
            ok = 0;
        } else {
            for (int gy = 0; gy < grid_h && ok; ++gy) {
                for (int gx = 0; gx < grid_w; ++gx) {
                    size_t i = (size_t)gy * (size_t)grid_w + (size_t)gx;
                    float e1 = gx < 2 ? 1.0f : 0.0f;
                    float e2 = gx >= 3 ? 1.0f : 0.0f;
                    float eb = (gx == 2) ? 1.0f : 0.0f; /* ~(s1|s2) */
                    float e3 = (gx == 2) ? 1.0f : 0.0f;
                    if (rows3[i] != e1 || rows3[16 + i] != e2 ||
                        rows3[32 + i] != eb || rows3[48 + i] != e3) {
                        printf("BAD 3-speaker row at (%d,%d): %.0f/%.0f/%.0f/%.0f\n",
                               gx, gy, rows3[i], rows3[16 + i], rows3[32 + i], rows3[48 + i]);
                        ok = 0; break;
                    }
                }
            }
        }
    }
    if (ok) {
        /* Non-existent explicit mask_2_path must fail explicitly before inference
         * (while omitted mask_2_path falls back to nodes_wan.py default regions). */
        char req[2048], *json = NULL;
        snprintf(req, sizeof(req),
                 "{\"mode\":\"sol\",\"width\":32,\"height\":32,\"dual\":true,"
                 "\"image_path\":\"unused.png\",\"audio_path\":\"unused.wav\","
                 "\"audio2_path\":\"%s\",\"mask_1_path\":\"%s\","
                 "\"mask_2_path\":\"%s/nonexistent_mask2.png\","
                 "\"dry_run\":false}",
                 audio2, mask1, dir);
        rc = lcatrt_generate(handle, req, NULL, &json);
        if (rc != LCATRT_ERR_INVALID_ARGUMENT ||
            !strstr(lcatrt_last_error(handle), "mask_2_path")) {
            printf("nonexistent mask_2_path was not rejected: rc=%d err=%s\n",
                   rc, lcatrt_last_error(handle));
            ok = 0;
        }
        lcatrt_free_string(json);
    }

    lcatrt_destroy(handle);
    if (!ok) {
        printf("[FAIL] dual SAM3 mask boundary suite failed\n");
        return 1;
    }
    printf("[OK] dual SAM3 mask boundary suite passed\n");
    return 0;
}
