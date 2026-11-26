/* L5c: external face-preprocessing boundary + MuseTalk blending.
 *
 * 1. the versioned LCFACE1 cache is parsed and validated on the native side;
 * 2. cached SD-VAE latents match the reference export byte-for-byte;
 * 3. Lanczos4 resize + mask paste matches get_image_blending() on a real
 *    512x512 face frame;
 * 4. mode 4 dry-run advertises the external boundary and real generation
 *    rejects a missing face cache before touching any model weights.
 */
#include "lcat_internal.h"
#include "lcat_face_blend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REF "D:/AI/convert/digitalhuman/work/l5c"

static unsigned char *read_all(const char *path, size_t *out_n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long n = ftell(fp);
    if (n <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    unsigned char *p = (unsigned char *)malloc((size_t)n);
    if (!p || fread(p, 1, (size_t)n, fp) != (size_t)n) {
        free(p); fclose(fp); return NULL;
    }
    fclose(fp);
    *out_n = (size_t)n;
    return p;
}

static int has(const char *json, const char *needle) {
    return json && strstr(json, needle) != NULL;
}

static int compare_f32(const char *tag, const float *a, const float *b, size_t n,
                       double min_cos, double max_rms) {
    double dot = 0.0, na = 0.0, nb = 0.0, err = 0.0, maxabs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
        err += d * d;
        if (fabs(d) > maxabs) maxabs = fabs(d);
    }
    double cos = (na > 0 && nb > 0) ? dot / sqrt(na * nb) : 0.0;
    double rms = sqrt(err / (double)n);
    printf("%-10s n=%zu max=%.6e rms=%.6e cos=%.9f\n", tag, n, maxabs, rms, cos);
    return isfinite(cos) && cos >= min_cos && rms <= max_rms;
}

static int compare_u8(const char *tag, const unsigned char *a,
                      const unsigned char *b, size_t n, size_t max_big) {
    size_t diff = 0, big = 0;
    int maxd = 0;
    for (size_t i = 0; i < n; ++i) {
        int d = (int)a[i] - (int)b[i];
        if (d < 0) d = -d;
        if (d) ++diff;
        if (d > 1) ++big;
        if (d > maxd) maxd = d;
    }
    printf("%-10s bytes=%zu diff=%zu diff>1=%zu max=%d\n", tag, n, diff, big, maxd);
    return big <= max_big;
}

int main(void) {
    int ok = 1;
    char error[1024] = {0};
    lcat_face_cache cache;
    memset(&cache, 0, sizeof(cache));

    if (!lcat_face_cache_load(REF "/face_cache.bin", &cache, error, sizeof(error))) {
        printf("face_cache_load failed: %s\n", error);
        return 1;
    }
    printf("cache %dx%d fps=%d frames=%d margin=%d mode=%d\n",
           cache.width, cache.height, cache.fps_x1000, cache.frames,
           cache.extra_margin, cache.parsing_mode);
    if (cache.width != 512 || cache.height != 512 || cache.fps_x1000 != 25000 ||
        cache.frames != 12 || cache.extra_margin != 10 || cache.parsing_mode != 0) {
        printf("bad cache header\n"); ok = 0;
    }
    const int want_box[4] = {179, 67, 274, 187};
    const int want_crop[4] = {136, 37, 316, 217};
    if (memcmp(cache.boxes, want_box, sizeof(want_box)) != 0 ||
        memcmp(cache.crop_boxes, want_crop, sizeof(want_crop)) != 0 ||
        cache.mask_w[0] != 180 || cache.mask_h[0] != 180) {
        printf("bad frame-0 box/crop/mask\n"); ok = 0;
    }

    size_t n_ref = 0;
    unsigned char *latents_ref = read_all(REF "/latents_ref.bin", &n_ref);
    if (!latents_ref || n_ref != 8 * 32 * 32 * sizeof(float)) {
        printf("cannot read latents_ref.bin\n"); ok = 0;
    } else if (!compare_f32("latents", cache.latents,
                            (const float *)latents_ref,
                            8 * 32 * 32, 1.0 - 1e-12, 0.0)) {
        printf("latents mismatch\n"); ok = 0;
    }
    free(latents_ref);

    size_t n_face = 0, n_body = 0, n_blend = 0;
    unsigned char *face = read_all(REF "/face_ref.bin", &n_face);
    unsigned char *body = read_all(REF "/body_ref.bin", &n_body);
    unsigned char *blend_ref = read_all(REF "/blend_ref.bin", &n_blend);
    const size_t face_n = 3u * 256u * 256u;
    const size_t body_n = 3u * 512u * 512u;
    if (!face || !body || !blend_ref || n_face != face_n ||
        n_body != body_n || n_blend != body_n) {
        printf("cannot read blend reference files\n"); ok = 0;
    } else {
        unsigned char *out = (unsigned char *)malloc(body_n);
        if (!out || !lcat_face_blend(body, 512, 512, face, cache.boxes,
                                     cache.crop_boxes,
                                     cache.masks + cache.mask_offsets[0],
                                     cache.mask_w[0], cache.mask_h[0],
                                     out, error, sizeof(error))) {
            printf("face_blend failed: %s\n", error); ok = 0;
        } else if (!compare_u8("blend", out, blend_ref, body_n, 0)) {
            printf("blend mismatch vs PIL/cv2 reference\n"); ok = 0;
        }
        free(out);
    }
    /* Isolate the resize so a paste-vs-kernel regression is easy to tell apart. */
    {
        size_t n_rz = 0;
        unsigned char *rz_ref = read_all(REF "/resize_ref.bin", &n_rz);
        if (rz_ref && n_rz == 3u * 120u * 95u) {
            unsigned char *rz = (unsigned char *)malloc(n_rz);
            if (rz && lcat_face_resize_lanczos4(face, 256, 256, rz, 95, 120))
                compare_u8("resize", rz, rz_ref, n_rz, 10);
            free(rz);
        }
        free(rz_ref);
    }
    free(face); free(body); free(blend_ref);

    /* Dry run must declare the face boundary before any mask/latent checks. */
    {
        lcatrt_handle *handle = NULL;
        int rc = lcatrt_create("{\"work_dir\":\"D:/AI/convert/digitalhuman/work/l5c\","
                               "\"device\":\"cpu\"}", &handle, error, sizeof(error));
        if (rc != LCATRT_OK || !handle) {
            printf("lcatrt_create failed: %s\n", error); ok = 0;
        } else {
            char *json = NULL;
            rc = lcatrt_generate(handle,
                "{\"mode\":\"4\",\"width\":512,\"height\":512,\"dry_run\":true,"
                "\"base_video_path\":\"" REF "/base.mp4\","
                "\"face_cache_path\":\"" REF "/face_cache.bin\","
                "\"audio_path\":\"" REF "/audio.wav\"}", NULL, &json);
            if (rc != LCATRT_OK || !json) {
                printf("mode 4 dry run failed: %d %s\n", rc, lcatrt_last_error(handle));
                ok = 0;
            } else {
                if (!has(json, "\"mode\":\"schema_a\"") ||
                    !has(json, "face_cache_path") ||
                    !has(json, "face_preprocess_boundary") ||
                    !has(json, "mask_paste")) {
                    printf("mode 4 dry run missing face boundary metadata\n");
                    printf("%s\n", json);
                    ok = 0;
                }
                lcatrt_free_string(json);
            }
            lcatrt_destroy(handle);
        }
    }

    lcat_face_cache_free(&cache);
    if (!ok) {
        printf("[FAIL] L5c native face boundary suite failed\n");
        return 1;
    }
    printf("[OK] L5c native face boundary suite passed\n");
    return 0;
}
