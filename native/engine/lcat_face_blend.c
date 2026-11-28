/* L5c: external face-preprocessing cache + MuseTalk blending, native side. */
#include "lcat_face_blend.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FACE_LATENT_PLANE (LCAT_FACE_LATENT_SIZE * LCAT_FACE_LATENT_SIZE)
#define FACE_LATENT_BYTES (LCAT_FACE_LATENT_CHANNELS * FACE_LATENT_PLANE * 4)
#define HEADER_BYTES      40
#define RECORD_INT_BYTES  (10 * 4)

static int face_fail(char *error, size_t size, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    if (error && size) vsnprintf(error, size, fmt, ap);
    va_end(ap);
    if (error && size) error[size - 1] = 0;
    return 0;
}

static int64_t rd_i32(const unsigned char *p) {
    uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                 ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return (int64_t)(int32_t)u;
}

void lcat_face_cache_free(lcat_face_cache *c) {
    if (!c) return;
    free(c->latents); free(c->boxes); free(c->crop_boxes);
    free(c->masks); free(c->mask_offsets); free(c->mask_w); free(c->mask_h);
    memset(c, 0, sizeof(*c));
}

int lcat_face_cache_load(const char *path, lcat_face_cache *out,
                         char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!path || !out) return face_fail(error, error_size, "face_cache: bad arguments");
    memset(out, 0, sizeof(*out));

    FILE *fp = fopen(path, "rb");
    if (!fp) return face_fail(error, error_size, "face_cache: cannot open '%s'", path);
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return face_fail(error, error_size, "face_cache: seek failed"); }
    long file_len = ftell(fp);
    if (file_len < HEADER_BYTES) { fclose(fp); return face_fail(error, error_size, "face_cache: truncated header"); }
    rewind(fp);

    unsigned char h[HEADER_BYTES];
    if (fread(h, 1, sizeof(h), fp) != sizeof(h)) { fclose(fp); return face_fail(error, error_size, "face_cache: header read failed"); }
    if (memcmp(h, LCAT_FACE_CACHE_MAGIC, 8) != 0) { fclose(fp); return face_fail(error, error_size, "face_cache: bad magic"); }
    int version  = (int)rd_i32(h + 8);
    int width    = (int)rd_i32(h + 12);
    int height   = (int)rd_i32(h + 16);
    int fps      = (int)rd_i32(h + 20);
    int frames   = (int)rd_i32(h + 24);
    int margin   = (int)rd_i32(h + 28);
    int mode     = (int)rd_i32(h + 32);
    if (version != LCAT_FACE_CACHE_VERSION) { fclose(fp); return face_fail(error, error_size, "face_cache: unsupported version %d", version); }
    if (width <= 0 || height <= 0 || frames <= 0 || frames > 100000 ||
        fps <= 0 || margin < 0 || mode < 0 || mode > 2) {
        fclose(fp); return face_fail(error, error_size,
            "face_cache: invalid header %dx%d frames=%d fps=%d margin=%d mode=%d",
            width, height, frames, fps, margin, mode);
    }

    out->latents = (float *)malloc((size_t)frames * FACE_LATENT_BYTES);
    out->boxes = (int *)malloc((size_t)frames * 4 * sizeof(int));
    out->crop_boxes = (int *)malloc((size_t)frames * 4 * sizeof(int));
    out->mask_offsets = (int *)malloc((size_t)frames * sizeof(int));
    out->mask_w = (int *)malloc((size_t)frames * sizeof(int));
    out->mask_h = (int *)malloc((size_t)frames * sizeof(int));
    if (!out->latents || !out->boxes || !out->crop_boxes || !out->mask_offsets ||
        !out->mask_w || !out->mask_h) {
        fclose(fp); lcat_face_cache_free(out);
        return face_fail(error, error_size, "face_cache: OOM");
    }

    /* Records are laid out as [10 ints][latents][mask] per frame, so remember
     * each mask's file offset while walking headers instead of assuming the
     * masks form a contiguous tail block. */
    long *mask_file_offsets = (long *)malloc((size_t)frames * sizeof(long));
    if (!mask_file_offsets) {
        fclose(fp); lcat_face_cache_free(out);
        return face_fail(error, error_size, "face_cache: OOM (offsets)");
    }
    size_t mask_bytes = 0;
    for (int i = 0; i < frames; ++i) {
        unsigned char rec[RECORD_INT_BYTES];
        if (fread(rec, 1, sizeof(rec), fp) != sizeof(rec)) {
            free(mask_file_offsets); fclose(fp); lcat_face_cache_free(out);
            return face_fail(error, error_size, "face_cache: truncated record %d", i);
        }
        int v[10];
        for (int k = 0; k < 10; ++k) v[k] = (int)rd_i32(rec + 4 * k);
        int x1 = v[0], y1 = v[1], x2 = v[2], y2 = v[3];
        int cx1 = v[4], cy1 = v[5], cx2 = v[6], cy2 = v[7];
        int mw = v[8], mh = v[9];
        if (x1 < 0 || y1 < 0 || x2 <= x1 || y2 <= y1 || x2 > width || y2 > height ||
            cx1 < 0 || cy1 < 0 || cx2 <= cx1 || cy2 <= cy1 ||
            cx2 > width || cy2 > height ||
            cx1 > x1 || cy1 > y1 || cx2 < x2 || cy2 < y2 ||
            mw != cx2 - cx1 || mh != cy2 - cy1 || mw <= 0 || mh <= 0 ||
            mw > 8192 || mh > 8192) {
            free(mask_file_offsets); fclose(fp); lcat_face_cache_free(out);
            return face_fail(error, error_size,
                "face_cache: bad frame %d box/crop/mask %d,%d,%d,%d %d,%d,%d,%d %dx%d",
                i, x1, y1, x2, y2, cx1, cy1, cx2, cy2, mw, mh);
        }
        memcpy(out->boxes + 4 * i, v, 4 * sizeof(int));
        memcpy(out->crop_boxes + 4 * i, v + 4, 4 * sizeof(int));
        out->mask_w[i] = mw; out->mask_h[i] = mh;
        out->mask_offsets[i] = (int)mask_bytes;
        mask_bytes += (size_t)mw * (size_t)mh;

        size_t got = fread(out->latents + (size_t)i * LCAT_FACE_LATENT_CHANNELS * FACE_LATENT_PLANE,
                           1, FACE_LATENT_BYTES, fp);
        if (got != FACE_LATENT_BYTES) {
            free(mask_file_offsets); fclose(fp); lcat_face_cache_free(out);
            return face_fail(error, error_size, "face_cache: truncated latents at frame %d", i);
        }
        mask_file_offsets[i] = ftell(fp);
        size_t frame_mask = (size_t)mw * (size_t)mh;
        if (mask_file_offsets[i] < 0 ||
            (size_t)mask_file_offsets[i] + frame_mask > (size_t)file_len) {
            free(mask_file_offsets); fclose(fp); lcat_face_cache_free(out);
            return face_fail(error, error_size, "face_cache: file shorter than declared mask %d", i);
        }
        if (fseek(fp, (long)frame_mask, SEEK_CUR) != 0) {
            free(mask_file_offsets); fclose(fp); lcat_face_cache_free(out);
            return face_fail(error, error_size, "face_cache: seek past mask %d failed", i);
        }
        mask_bytes += frame_mask;
    }

    out->masks = (uint8_t *)malloc(mask_bytes ? mask_bytes : 1);
    if (!out->masks) {
        free(mask_file_offsets); fclose(fp); lcat_face_cache_free(out);
        return face_fail(error, error_size, "face_cache: mask OOM");
    }
    for (int i = 0; i < frames; ++i) {
        size_t n = (size_t)out->mask_w[i] * (size_t)out->mask_h[i];
        if (fseek(fp, mask_file_offsets[i], SEEK_SET) != 0 ||
            fread(out->masks + out->mask_offsets[i], 1, n, fp) != n) {
            free(mask_file_offsets); fclose(fp); lcat_face_cache_free(out);
            return face_fail(error, error_size, "face_cache: truncated mask at frame %d", i);
        }
    }
    free(mask_file_offsets);
    fclose(fp);

    out->width = width; out->height = height; out->fps_x1000 = fps;
    out->frames = frames; out->extra_margin = margin; out->parsing_mode = mode;
    return 1;
}

/* --- Lanczos4 ---------------------------------------------------------- */

static double face_sinc(double x) {
    if (fabs(x) < 1e-12) return 1.0;
    return sin(3.14159265358979323846 * x) / (3.14159265358979323846 * x);
}

static double face_lanczos4(double x) {
    double ax = fabs(x);
    if (ax >= 4.0) return 0.0;
    return face_sinc(x) * face_sinc(x / 4.0);
}

static int face_reflect101(int i, int n) {
    if (n <= 1) return 0;
    int period = 2 * n - 2;
    i %= period;
    if (i < 0) i += period;
    return i < n ? i : period - i;
}

/* Build 8 taps per destination sample. OpenCV scales the kernel on
 * downscale, which keeps the 4-lobe support antialiased in source pixels. */
static void face_axis_coeffs(int dst_n, int src_n, int *idx, float *wgt) {
    double scale = (double)src_n / (double)dst_n;
    /* OpenCV's INTER_LANCZOS4 keeps a fixed 4-tap radius in *source* pixels
     * (no antialias stretch on downscale); match that convention. */
    double antialias = 1.0;
    for (int d = 0; d < dst_n; ++d) {
        double center = (d + 0.5) * scale - 0.5;
        if (center < 0.0) center = 0.0;
        int i0 = (int)floor(center);
        double frac = center - i0;
        double sum = 0.0;
        for (int k = -3; k <= 4; ++k) {
            double w = face_lanczos4(((double)k - frac) / antialias);
            idx[d * 8 + (k + 3)] = face_reflect101(i0 + k, src_n);
            wgt[d * 8 + (k + 3)] = (float)w;
            sum += w;
        }
        if (fabs(sum) > 1e-12)
            for (int k = 0; k < 8; ++k) wgt[d * 8 + k] = (float)(wgt[d * 8 + k] / sum);
    }
}

int lcat_face_resize_lanczos4(const uint8_t *src, int sw, int sh,
                              uint8_t *dst, int dw, int dh) {
    if (!src || !dst || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return 0;
    int *xi = (int *)malloc((size_t)dw * 8 * sizeof(int));
    int *yi = (int *)malloc((size_t)dh * 8 * sizeof(int));
    float *xw = (float *)malloc((size_t)dw * 8 * sizeof(float));
    float *yw = (float *)malloc((size_t)dh * 8 * sizeof(float));
    float *tmp = (float *)malloc((size_t)3 * (size_t)sh * (size_t)dw * sizeof(float));
    if (!xi || !yi || !xw || !yw || !tmp) {
        free(xi); free(yi); free(xw); free(yw); free(tmp); return 0;
    }
    face_axis_coeffs(dw, sw, xi, xw);
    face_axis_coeffs(dh, sh, yi, yw);

    /* Horizontal pass: [3,sh,sw] -> [3,sh,dw] float (vectorisable F32 FMA). */
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < sh; ++y) {
            const uint8_t *srow = src + ((size_t)c * sh + y) * sw;
            float *trow = tmp + ((size_t)c * sh + y) * dw;
            for (int x = 0; x < dw; ++x) {
                const int *ix = xi + x * 8;
                const float *wx = xw + x * 8;
                float acc = (float)srow[ix[0]] * wx[0] + (float)srow[ix[1]] * wx[1] +
                            (float)srow[ix[2]] * wx[2] + (float)srow[ix[3]] * wx[3] +
                            (float)srow[ix[4]] * wx[4] + (float)srow[ix[5]] * wx[5] +
                            (float)srow[ix[6]] * wx[6] + (float)srow[ix[7]] * wx[7];
                trow[x] = acc;
            }
        }
    }
    /* Vertical pass -> planar RGB24 (8 contiguous row pointers per output y). */
    for (int c = 0; c < 3; ++c) {
        const float *cplane = tmp + (size_t)c * sh * dw;
        for (int y = 0; y < dh; ++y) {
            uint8_t *drow = dst + ((size_t)c * dh + y) * dw;
            const int *iy = yi + y * 8;
            const float *wy = yw + y * 8;
            const float *r0 = cplane + (size_t)iy[0] * dw;
            const float *r1 = cplane + (size_t)iy[1] * dw;
            const float *r2 = cplane + (size_t)iy[2] * dw;
            const float *r3 = cplane + (size_t)iy[3] * dw;
            const float *r4 = cplane + (size_t)iy[4] * dw;
            const float *r5 = cplane + (size_t)iy[5] * dw;
            const float *r6 = cplane + (size_t)iy[6] * dw;
            const float *r7 = cplane + (size_t)iy[7] * dw;
            const float w0 = wy[0], w1 = wy[1], w2 = wy[2], w3 = wy[3];
            const float w4 = wy[4], w5 = wy[5], w6 = wy[6], w7 = wy[7];
            for (int x = 0; x < dw; ++x) {
                float acc = r0[x] * w0 + r1[x] * w1 + r2[x] * w2 + r3[x] * w3 +
                            r4[x] * w4 + r5[x] * w5 + r6[x] * w6 + r7[x] * w7;
                int v = (int)floorf(acc + 0.5f);
                drow[x] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
            }
        }
    }
    free(xi); free(yi); free(xw); free(yw); free(tmp);
    return 1;
}

int lcat_face_blend(const uint8_t *body, int width, int height,
                    const uint8_t *face,
                    const int box[4], const int crop[4],
                    const uint8_t *mask, int mask_w, int mask_h,
                    uint8_t *out, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!body || !face || !out || !box || !crop || !mask || width <= 0 ||
        height <= 0 || mask_w <= 0 || mask_h <= 0)
        return face_fail(error, error_size, "face_blend: bad arguments");
    int x1 = box[0], y1 = box[1], x2 = box[2], y2 = box[3];
    int cx1 = crop[0], cy1 = crop[1], cx2 = crop[2], cy2 = crop[3];
    if (x1 < cx1 || y1 < cy1 || x2 > cx2 || y2 > cy2 ||
        cx1 < 0 || cy1 < 0 || cx2 > width || cy2 > height ||
        mask_w != cx2 - cx1 || mask_h != cy2 - cy1)
        return face_fail(error, error_size, "face_blend: box/crop/mask mismatch");
    int fw = x2 - x1, fh = y2 - y1;
    uint8_t *resized = (uint8_t *)malloc((size_t)3 * fw * fh);
    if (!resized) return face_fail(error, error_size, "face_blend: OOM");
    if (!lcat_face_resize_lanczos4(face, LCAT_FACE_CROP_PIXELS,
                                   LCAT_FACE_CROP_PIXELS, resized, fw, fh)) {
        free(resized);
        return face_fail(error, error_size, "face_blend: resize failed");
    }

    const size_t plane = (size_t)width * height;
    memcpy(out, body, 3 * plane);
    for (int y = cy1; y < cy2; ++y) {
        for (int x = cx1; x < cx2; ++x) {
            int m = mask[(y - cy1) * mask_w + (x - cx1)];
            if (!m) continue;
            int fx = x - x1, fy = y - y1;
            if (fx < 0 || fy < 0 || fx >= fw || fy >= fh) continue;
            size_t di = (size_t)y * width + x;
            size_t si = (size_t)fy * fw + fx;
            for (int c = 0; c < 3; ++c) {
                int dst = body[c * plane + di];
                int src = resized[c * (size_t)fw * fh + si];
                out[c * plane + di] =
                    (uint8_t)((dst * (255 - m) + src * m + 127) / 255);
            }
        }
    }
    free(resized);
    return 1;
}
