/* L2: RealESRGAN_x2plus RRDBNet inference from exported safetensors. */
#include "lcat_realesrgan.h"
#include "lcat_cuda.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SR_BODY_CONV (1 + LCAT_SR_BLOCKS * LCAT_SR_RDBS * LCAT_SR_CONVS_RDB)

struct lcat_realesrgan_model {
    lcat_f32_tensor w[LCAT_SR_CONV_COUNT];
    lcat_f32_tensor b[LCAT_SR_CONV_COUNT];
    /* Device-resident weights uploaded once on first GPU forward (~67 MB). */
    float *dw[LCAT_SR_CONV_COUNT];
    float *db[LCAT_SR_CONV_COUNT];
    int gpu_ready;
};

static void sr_fail(char *error, size_t size, const char *fmt, ...) {
    if (!error || !size) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
}

static size_t tensor_n(const lcat_f32_tensor *t) {
    size_t n = 1;
    for (int i = 0; i < t->ndim; ++i) n *= (size_t)t->shape[i];
    return n;
}

static void clone_tensor(const lcat_f32_tensor *src, lcat_f32_tensor *dst) {
    memset(dst, 0, sizeof(*dst));
    size_t n = tensor_n(src);
    *dst = *src;
    dst->data = (float *)malloc(n * sizeof(float));
    if (dst->data) memcpy(dst->data, src->data, n * sizeof(float));
}

static void lrelu_inplace(lcat_f32_tensor *t, float slope) {
    size_t n = tensor_n(t);
    for (size_t i = 0; i < n; ++i)
        if (t->data[i] < 0.0f) t->data[i] *= slope;
}

static void add_scaled(lcat_f32_tensor *dst, const lcat_f32_tensor *src, float scale) {
    size_t n = tensor_n(src);
    for (size_t i = 0; i < n; ++i) dst->data[i] += scale * src->data[i];
}

static void pixel_unshuffle(const lcat_f32_tensor *img, lcat_f32_tensor *out) {
    int C = (int)img->shape[0], H = (int)img->shape[1], W = (int)img->shape[2];
    memset(out, 0, sizeof(*out));
    out->ndim = 3;
    out->shape[0] = C * 4;
    out->shape[1] = H / 2;
    out->shape[2] = W / 2;
    out->data = (float *)malloc((size_t)C * 4 * (H / 2) * (W / 2) * sizeof(float));
    if (!out->data) return;
    for (int c = 0; c < C; ++c)
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx)
                for (int y = 0; y < H / 2; ++y)
                    for (int x = 0; x < W / 2; ++x)
                        out->data[(((size_t)(c * 4 + dy * 2 + dx) * (H / 2) + y) *
                                   (W / 2)) + x] =
                            img->data[((size_t)c * H + 2 * y + dy) * W + 2 * x + dx];
}

static void nearest_up2(const lcat_f32_tensor *in, lcat_f32_tensor *out) {
    int C = (int)in->shape[0], H = (int)in->shape[1], W = (int)in->shape[2];
    memset(out, 0, sizeof(*out));
    out->ndim = 3;
    out->shape[0] = C;
    out->shape[1] = H * 2;
    out->shape[2] = W * 2;
    out->data = (float *)malloc((size_t)C * H * 2 * W * 2 * sizeof(float));
    if (!out->data) return;
    for (int c = 0; c < C; ++c)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                float v = in->data[((size_t)c * H + y) * W + x];
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        out->data[(((size_t)c * H * 2 + y * 2 + dy) * W * 2) +
                                  x * 2 + dx] = v;
            }
}

static lcat_f32_tensor cat_planes(const lcat_f32_tensor **parts, int n) {
    lcat_f32_tensor out;
    int C = 0, H = (int)parts[0]->shape[1], W = (int)parts[0]->shape[2];
    memset(&out, 0, sizeof(out));
    for (int i = 0; i < n; ++i) {
        C += (int)parts[i]->shape[0];
        if (parts[i]->shape[1] != H || parts[i]->shape[2] != W) return out;
    }
    out.ndim = 3;
    out.shape[0] = C; out.shape[1] = H; out.shape[2] = W;
    out.data = (float *)malloc((size_t)C * H * W * sizeof(float));
    if (!out.data) return out;
    int off = 0;
    for (int i = 0; i < n; ++i) {
        size_t planes = (size_t)parts[i]->shape[0] * H * W;
        memcpy(out.data + (size_t)off * H * W, parts[i]->data, planes * sizeof(float));
        off += (int)parts[i]->shape[0];
    }
    return out;
}

static int conv2d_cpu(const lcat_f32_tensor *x, const lcat_f32_tensor *w,
                      const float *bias, lcat_f32_tensor *out) {
    int C = (int)x->shape[0], H = (int)x->shape[1], W = (int)x->shape[2];
    int O = (int)w->shape[0];
    memset(out, 0, sizeof(*out));
    out->ndim = 3;
    out->shape[0] = O; out->shape[1] = H; out->shape[2] = W;
    out->data = (float *)calloc((size_t)O * H * W, sizeof(float));
    if (!out->data) return 0;
    for (int o = 0; o < O; ++o)
        for (int y = 0; y < H; ++y)
            for (int x0 = 0; x0 < W; ++x0) {
                double acc = bias ? bias[o] : 0.0;
                for (int c = 0; c < C; ++c)
                    for (int kh = 0; kh < 3; ++kh) {
                        int iy = y + kh - 1;
                        if (iy < 0 || iy >= H) continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            int ix = x0 + kw - 1;
                            if (ix < 0 || ix >= W) continue;
                            acc += (double)w->data[(((size_t)o * C + c) * 3 + kh) * 3 + kw] *
                                   x->data[((size_t)c * H + iy) * W + ix];
                        }
                    }
                out->data[((size_t)o * H + y) * W + x0] = (float)acc;
            }
    return 1;
}

static int conv2d(const lcat_realesrgan_model *m, int idx,
                  const lcat_f32_tensor *x, lcat_f32_tensor *out,
                  char *error, size_t size) {
    if (lcat_cuda_runtime_available()) {
        if (lcat_cuda_conv2d_f32(x, &m->w[idx], m->b[idx].data, 1, out)) return 1;
        sr_fail(error, size, "SR conv%d: %s", idx, lcat_cuda_last_error());
        return 0;
    }
    if (!conv2d_cpu(x, &m->w[idx], m->b[idx].data, out)) {
        sr_fail(error, size, "SR conv%d CPU OOM", idx);
        return 0;
    }
    return 1;
}

static int load_conv(lcat_st_header *h, const char *base, int idx,
                     lcat_realesrgan_model *m, char *error, size_t size) {
    char name[160], local[512];
    snprintf(name, sizeof(name), "%s.weight", base);
    if (!lcat_st_read_f32(h, name, &m->w[idx], local, sizeof(local))) {
        sr_fail(error, size, "%s: %s", name, local);
        return 0;
    }
    if (m->w[idx].ndim != 4 || m->w[idx].shape[2] != 3 || m->w[idx].shape[3] != 3) {
        sr_fail(error, size, "%s: bad conv shape", name);
        return 0;
    }
    snprintf(name, sizeof(name), "%s.bias", base);
    if (!lcat_st_read_f32(h, name, &m->b[idx], local, sizeof(local))) {
        sr_fail(error, size, "%s: %s", name, local);
        return 0;
    }
    if (m->b[idx].ndim != 1 || m->b[idx].shape[0] != m->w[idx].shape[0]) {
        sr_fail(error, size, "%s: bad bias shape", name);
        return 0;
    }
    return 1;
}

lcat_realesrgan_model *lcat_realesrgan_load(const char *path,
                                            char *error, size_t error_size) {
    lcat_st_header h;
    lcat_realesrgan_model *m = NULL;
    char name[160];
    int idx = 0;
    if (error && error_size) error[0] = 0;
    if (!path || !*path) {
        sr_fail(error, error_size, "SR: null model path");
        return NULL;
    }
    m = (lcat_realesrgan_model *)calloc(1, sizeof(*m));
    if (!m) {
        sr_fail(error, error_size, "SR: model OOM");
        return NULL;
    }
    memset(&h, 0, sizeof(h));
    if (!lcat_st_open(path, &h, error, error_size)) goto fail;
    if (!load_conv(&h, "conv_first", idx++, m, error, error_size)) goto fail;
    for (int b = 0; b < LCAT_SR_BLOCKS; ++b)
        for (int r = 1; r <= LCAT_SR_RDBS; ++r)
            for (int c = 1; c <= LCAT_SR_CONVS_RDB; ++c) {
                snprintf(name, sizeof(name), "body.%d.rdb%d.conv%d", b, r, c);
                if (!load_conv(&h, name, idx++, m, error, error_size)) goto fail;
            }
    if (!load_conv(&h, "conv_body", idx++, m, error, error_size) ||
        !load_conv(&h, "conv_up1", idx++, m, error, error_size) ||
        !load_conv(&h, "conv_up2", idx++, m, error, error_size) ||
        !load_conv(&h, "conv_hr", idx++, m, error, error_size) ||
        !load_conv(&h, "conv_last", idx++, m, error, error_size)) goto fail;
    if (idx != LCAT_SR_CONV_COUNT) {
        sr_fail(error, error_size, "SR: unexpected conv count %d", idx);
        goto fail;
    }
    lcat_st_close(&h);
    return m;
fail:
    lcat_st_close(&h);
    lcat_realesrgan_free(m);
    return NULL;
}

void lcat_realesrgan_free(lcat_realesrgan_model *m) {
    if (!m) return;
    for (int i = 0; i < LCAT_SR_CONV_COUNT; ++i) {
        lcat_f32_free(&m->w[i]);
        lcat_f32_free(&m->b[i]);
        if (m->dw[i]) lcat_cuda_vae_dev_free(m->dw[i]);
        if (m->db[i]) lcat_cuda_vae_dev_free(m->db[i]);
    }
    lcat_cuda_release_scratch();
    free(m);
}

/* Repack [out_c, in_c, 3, 3] into the shift-GEMM layout [in_c, 9*out_c]:
 *   w9[(t*out_c + o)*in_c + ic] = w[o][ic][t/3][t%3],  t = (dy+1)*3 + (dx+1)
 * This is a column-major [in_c, 9*out_c] matrix, i.e. exactly the B operand of
 * one cuBLAS GEMM whose A operand is the untouched NCHW activation. */
static float *sr_pack_shift_weights(const lcat_f32_tensor *w) {
    const int out_c = (int)w->shape[0];
    const int in_c = (int)w->shape[1];
    float *packed = (float *)malloc((size_t)9 * in_c * out_c * sizeof(float));
    if (!packed) return NULL;
    for (int o = 0; o < out_c; ++o)
        for (int ic = 0; ic < in_c; ++ic)
            for (int t = 0; t < 9; ++t)
                packed[(size_t)(t * out_c + o) * in_c + ic] =
                    w->data[((size_t)o * in_c + ic) * 9 + t];
    return packed;
}

static int sr_ensure_gpu_weights(lcat_realesrgan_model *m) {
    if (m->gpu_ready) return 1;
    if (!lcat_cuda_runtime_available()) return 0;
    for (int i = 0; i < LCAT_SR_CONV_COUNT; ++i) {
        size_t wn = tensor_n(&m->w[i]);
        size_t bn = tensor_n(&m->b[i]);
        float *packed = sr_pack_shift_weights(&m->w[i]);
        if (!packed) return 0;
        m->dw[i] = (float *)lcat_cuda_vae_dev_alloc(wn * sizeof(float));
        m->db[i] = (float *)lcat_cuda_vae_dev_alloc(bn * sizeof(float));
        int up_ok = m->dw[i] && m->db[i] &&
                    lcat_cuda_vae_upload(packed, wn * sizeof(float), m->dw[i]) &&
                    lcat_cuda_vae_upload(m->b[i].data, bn * sizeof(float), m->db[i]);
        free(packed);
        if (!up_ok) {
            for (int j = 0; j <= i; ++j) {
                if (m->dw[j]) { lcat_cuda_vae_dev_free(m->dw[j]); m->dw[j] = NULL; }
                if (m->db[j]) { lcat_cuda_vae_dev_free(m->db[j]); m->db[j] = NULL; }
            }
            return 0;
        }
    }
    m->gpu_ready = 1;
    return 1;
}

/* Diagnostic: LCAT_SR_DUMP=<dir> writes frame 0's intermediate activations as
 * raw F32 so they can be diffed stage-by-stage against spandrel. */
static void sr_dump_dev(const char *tag, const float *d_src, size_t n) {
    const char *dir = getenv("LCAT_SR_DUMP");
    if (!dir || !*dir || !d_src || !n) return;
    float *host = (float *)malloc(n * sizeof(float));
    if (!host) return;
    if (lcat_cuda_vae_download(d_src, host, n * sizeof(float))) {
        char path[600];
        snprintf(path, sizeof(path), "%s/%s.bin", dir, tag);
        FILE *fp = fopen(path, "wb");
        if (fp) { fwrite(host, sizeof(float), n, fp); fclose(fp); }
    }
    free(host);
}

/* Full device-resident RRDBNet forward pass:
 * - Zero PCIe round-trips between all 351 convs (1 H2D + 1 D2H per frame)
 * - Zero cat_planes copies (single contiguous [192, H/2, W/2] RDB buffer)
 * - TF32 Tensor-Core im2col+cuBLAS with fused bias + LeakyReLU / residual add. */
static int sr_forward_gpu(lcat_realesrgan_model *m,
                          const float *rgb, int frames, int width, int height,
                          lcat_f32_tensor *out,
                          char *error, size_t error_size) {
    int H2 = height / 2, W2 = width / 2;
    int OH = height * 2, OW = width * 2;
    size_t p_in = (size_t)height * (size_t)width;
    size_t p_h2 = (size_t)H2 * (size_t)W2;
    size_t p_out = (size_t)OH * (size_t)OW;
    size_t frame_out = (size_t)3 * p_out;

    float *d_img = (float *)lcat_cuda_vae_dev_alloc(3 * p_in * sizeof(float));
    float *d_unshuf = (float *)lcat_cuda_vae_dev_alloc(12 * p_h2 * sizeof(float));
    /* Contiguous [192, H/2, W/2] RDB dense buffer:
     *   [0..63] = feat, [64..95] = x1, [96..127] = x2,
     *   [128..159] = x3, [160..191] = x4 -> ZERO cat_planes copies! */
    float *d_rdb = (float *)lcat_cuda_vae_dev_alloc(192 * p_h2 * sizeof(float));
    /* RDB x5 output lives in its own buffer: writing it back into the feat slice
     * of d_rdb would alias the conv input once the im2col is chunked. */
    float *d_x5 = (float *)lcat_cuda_vae_dev_alloc(64 * p_h2 * sizeof(float));
    float *d_skip = (float *)lcat_cuda_vae_dev_alloc(64 * p_h2 * sizeof(float));
    float *d_rrdb = (float *)lcat_cuda_vae_dev_alloc(64 * p_h2 * sizeof(float));
    float *d_up1 = (float *)lcat_cuda_vae_dev_alloc(64 * p_in * sizeof(float));
    float *d_c1 = (float *)lcat_cuda_vae_dev_alloc(64 * p_in * sizeof(float));
    float *d_up2 = (float *)lcat_cuda_vae_dev_alloc(64 * p_out * sizeof(float));
    float *d_hr = (float *)lcat_cuda_vae_dev_alloc(64 * p_out * sizeof(float));
    float *d_last = (float *)lcat_cuda_vae_dev_alloc(3 * p_out * sizeof(float));
    int ok = 0;

    if (!d_img || !d_unshuf || !d_rdb || !d_x5 || !d_skip || !d_rrdb ||
        !d_up1 || !d_c1 || !d_up2 || !d_hr || !d_last) {
        sr_fail(error, error_size, "SR GPU: device OOM");
        goto cleanup;
    }

    for (int f = 0; f < frames; ++f) {
        const float *src = rgb + (size_t)f * 3 * p_in;
        float *dst = out->data + (size_t)f * frame_out;
        const int dbg = (f == 0 && getenv("LCAT_SR_DUMP") != NULL);
        if (!lcat_cuda_vae_upload(src, 3 * p_in * sizeof(float), d_img) ||
            !lcat_cuda_sr_pixel_unshuffle2_dev(d_img, d_unshuf, 3, height, width) ||
            !lcat_cuda_sr_conv3x3_shift_dev(d_unshuf, m->dw[0], m->db[0], d_rdb,
                                         12, 64, H2, W2, 0.0f, 0.0f) ||
            !lcat_cuda_vae_copy_dev(d_skip, d_rdb, 64 * p_h2)) {
            sr_fail(error, error_size, "SR GPU frame %d stem: %s", f, lcat_cuda_last_error());
            goto cleanup;
        }
        if (dbg) {
            sr_dump_dev("00_in", d_img, 3 * p_in);
            sr_dump_dev("01_unshuf", d_unshuf, 12 * p_h2);
            sr_dump_dev("02_feat", d_rdb, 64 * p_h2);
        }
        for (int b = 0; b < LCAT_SR_BLOCKS; ++b) {
            if (!lcat_cuda_vae_copy_dev(d_rrdb, d_rdb, 64 * p_h2)) {
                sr_fail(error, error_size, "SR GPU copy: %s", lcat_cuda_last_error());
                goto cleanup;
            }
            for (int r = 0; r < LCAT_SR_RDBS; ++r) {
                int base = 1 + ((b * LCAT_SR_RDBS + r) * LCAT_SR_CONVS_RDB);
                /* RDB: x1..x4 dense-concat into the [192] buffer, x5 folds back
                 * into the feat slice with the 0.2 residual scale. */
                const int rdb_dbg = dbg && b == 0 && r == 0;
                if (!lcat_cuda_sr_conv3x3_shift_dev(d_rdb, m->dw[base + 0], m->db[base + 0],
                                                 d_rdb + 64 * p_h2, 64, 32, H2, W2, 0.2f, 0.0f) ||
                    !lcat_cuda_sr_conv3x3_shift_dev(d_rdb, m->dw[base + 1], m->db[base + 1],
                                                 d_rdb + 96 * p_h2, 96, 32, H2, W2, 0.2f, 0.0f) ||
                    !lcat_cuda_sr_conv3x3_shift_dev(d_rdb, m->dw[base + 2], m->db[base + 2],
                                                 d_rdb + 128 * p_h2, 128, 32, H2, W2, 0.2f, 0.0f) ||
                    !lcat_cuda_sr_conv3x3_shift_dev(d_rdb, m->dw[base + 3], m->db[base + 3],
                                                 d_rdb + 160 * p_h2, 160, 32, H2, W2, 0.2f, 0.0f)) {
                    sr_fail(error, error_size, "SR GPU RRDB %d.%d: %s", b, r, lcat_cuda_last_error());
                    goto cleanup;
                }
                if (rdb_dbg) {
                    sr_dump_dev("r0c1", d_rdb + 64 * p_h2, 32 * p_h2);
                    sr_dump_dev("r0c2", d_rdb + 96 * p_h2, 32 * p_h2);
                    sr_dump_dev("r0c3", d_rdb + 128 * p_h2, 32 * p_h2);
                    sr_dump_dev("r0c4", d_rdb + 160 * p_h2, 32 * p_h2);
                }
                if (!lcat_cuda_sr_conv3x3_shift_dev(d_rdb, m->dw[base + 4], m->db[base + 4],
                                                 d_x5, 192, 64, H2, W2, 0.0f, 0.0f) ||
                    !lcat_cuda_sr_rrdb_res_dev(d_x5, d_rdb, 0.2f, 64 * p_h2) ||
                    !lcat_cuda_vae_copy_dev(d_rdb, d_x5, 64 * p_h2)) {
                    sr_fail(error, error_size, "SR GPU RRDB %d.%d: %s", b, r, lcat_cuda_last_error());
                    goto cleanup;
                }
                if (rdb_dbg) sr_dump_dev("r0c5", d_rdb, 64 * p_h2);
            }
            if (!lcat_cuda_sr_rrdb_res_dev(d_rdb, d_rrdb, 0.2f, 64 * p_h2)) {
                sr_fail(error, error_size, "SR GPU RRDB res: %s", lcat_cuda_last_error());
                goto cleanup;
            }
        }
        /* ShortcutBlock: d_skip += conv_body(d_rdb[0..63]) */
        if (!lcat_cuda_sr_conv3x3_shift_dev(d_rdb, m->dw[SR_BODY_CONV], m->db[SR_BODY_CONV],
                                         d_skip, 64, 64, H2, W2, 0.0f, 1.0f) ||
            /* Upsample 1: H/2 -> H */
            !lcat_cuda_vae_nearest2x_dev(d_skip, p_h2, d_up1, 64, H2, W2) ||
            !lcat_cuda_sr_conv3x3_shift_dev(d_up1, m->dw[LCAT_SR_CONV_COUNT - 4],
                                         m->db[LCAT_SR_CONV_COUNT - 4],
                                         d_c1, 64, 64, height, width, 0.2f, 0.0f) ||
            /* Upsample 2: H -> 2H */
            !lcat_cuda_vae_nearest2x_dev(d_c1, p_in, d_up2, 64, height, width) ||
            !lcat_cuda_sr_conv3x3_shift_dev(d_up2, m->dw[LCAT_SR_CONV_COUNT - 3],
                                         m->db[LCAT_SR_CONV_COUNT - 3],
                                         d_hr, 64, 64, OH, OW, 0.2f, 0.0f) ||
            /* conv_hr + LeakyReLU(0.2) -> conv_last */
            !lcat_cuda_sr_conv3x3_shift_dev(d_hr, m->dw[LCAT_SR_CONV_COUNT - 2],
                                         m->db[LCAT_SR_CONV_COUNT - 2],
                                         d_up2, 64, 64, OH, OW, 0.2f, 0.0f) ||
            !lcat_cuda_sr_conv3x3_shift_dev(d_up2, m->dw[LCAT_SR_CONV_COUNT - 1],
                                         m->db[LCAT_SR_CONV_COUNT - 1],
                                         d_last, 64, 3, OH, OW, 0.0f, 0.0f) ||
            !lcat_cuda_vae_download(d_last, dst, frame_out * sizeof(float))) {
            sr_fail(error, error_size, "SR GPU tail frame %d: %s", f, lcat_cuda_last_error());
            goto cleanup;
        }
        if (dbg) {
            sr_dump_dev("03_body", d_skip, 64 * p_h2);
            sr_dump_dev("04_up1", d_up1, 64 * p_in);
            sr_dump_dev("05_c1", d_c1, 64 * p_in);
            sr_dump_dev("06_hr", d_hr, 64 * p_out);
            sr_dump_dev("07_out", d_last, 3 * p_out);
        }
    }
    ok = 1;
cleanup:
    lcat_cuda_vae_dev_free(d_img); lcat_cuda_vae_dev_free(d_unshuf);
    lcat_cuda_vae_dev_free(d_rdb); lcat_cuda_vae_dev_free(d_x5);
    lcat_cuda_vae_dev_free(d_skip);
    lcat_cuda_vae_dev_free(d_rrdb); lcat_cuda_vae_dev_free(d_up1);
    lcat_cuda_vae_dev_free(d_c1); lcat_cuda_vae_dev_free(d_up2);
    lcat_cuda_vae_dev_free(d_hr); lcat_cuda_vae_dev_free(d_last);
    return ok;
}

#define SR_FAILURE() do {                                                     \
    if (error && error_size && !error[0])                                     \
        sr_fail(error, error_size, "SR: allocation failed at frame %d", f);    \
    goto fail;                                                                \
} while (0)

int lcat_realesrgan_forward_f32(lcat_realesrgan_model *m,
                                const float *rgb, int frames, int width, int height,
                                lcat_f32_tensor *out,
                                char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!m || !rgb || !out || frames <= 0 || width <= 0 || height <= 0 ||
        (width % 2) || (height % 2)) {
        sr_fail(error, error_size, "SR: expect even [3,H,W] F32 frames");
        return 0;
    }
    memset(out, 0, sizeof(*out));
    int OW = width * LCAT_SR_SCALE, OH = height * LCAT_SR_SCALE;
    size_t frame_out = (size_t)3 * OH * OW;
    out->ndim = 4;
    out->shape[0] = frames; out->shape[1] = 3;
    out->shape[2] = OH; out->shape[3] = OW;
    out->data = (float *)calloc((size_t)frames * frame_out, sizeof(float));
    if (!out->data) { sr_fail(error, error_size, "SR: output OOM"); return 0; }

    /* Fast path: full device-resident TF32 Tensor-Core RRDBNet (~100x faster). */
    {
        const char *ge = getenv("LCAT_SR_LEGACY");
        if (!(ge && !strcmp(ge, "1")) && sr_ensure_gpu_weights(m)) {
            if (!sr_forward_gpu(m, rgb, frames, width, height, out, error, error_size)) {
                lcat_f32_free(out);
                return 0;
            }
            return 1;
        }
    }

    for (int f = 0; f < frames; ++f) {
        lcat_f32_tensor img = {0}, unshuf = {0}, feat = {0}, skip = {0};
        lcat_f32_tensor body = {0}, tmp = {0}, up = {0}, hr = {0}, last = {0};
        img.ndim = 3; img.shape[0] = 3; img.shape[1] = height; img.shape[2] = width;
        img.data = (float *)rgb + (size_t)f * 3 * height * width;
        pixel_unshuffle(&img, &unshuf);
        if (!unshuf.data || !conv2d(m, 0, &unshuf, &feat, error, error_size)) SR_FAILURE();
        lcat_f32_free(&unshuf);
        clone_tensor(&feat, &skip);
        if (!skip.data) SR_FAILURE();

        for (int b = 0; b < LCAT_SR_BLOCKS; ++b) {
            lcat_f32_tensor rrdb_in = {0};
            clone_tensor(&feat, &rrdb_in);
            if (!rrdb_in.data) {
                sr_fail(error, error_size, "SR: RRDB clone OOM");
                goto fail_block;
            }
            for (int r = 1; r <= LCAT_SR_RDBS; ++r) {
                lcat_f32_tensor in_rdb = {0}, x1 = {0}, x2 = {0}, x3 = {0};
                lcat_f32_tensor x4 = {0}, x5 = {0}, c2 = {0}, c3 = {0};
                lcat_f32_tensor c4 = {0}, c5 = {0}, next = {0};
                int base = 1 + ((b * LCAT_SR_RDBS + (r - 1)) * LCAT_SR_CONVS_RDB);
                clone_tensor(&feat, &in_rdb);
                if (!in_rdb.data) goto fail_rdb;
                if (!conv2d(m, base + 0, &feat, &x1, error, error_size)) goto fail_rdb;
                lrelu_inplace(&x1, 0.2f);
                {
                    const lcat_f32_tensor *p[2] = {&feat, &x1};
                    c2 = cat_planes(p, 2);
                }
                if (!c2.data || !conv2d(m, base + 1, &c2, &x2, error, error_size)) goto fail_rdb;
                lrelu_inplace(&x2, 0.2f);
                {
                    const lcat_f32_tensor *p[3] = {&feat, &x1, &x2};
                    c3 = cat_planes(p, 3);
                }
                if (!c3.data || !conv2d(m, base + 2, &c3, &x3, error, error_size)) goto fail_rdb;
                lrelu_inplace(&x3, 0.2f);
                {
                    const lcat_f32_tensor *p[4] = {&feat, &x1, &x2, &x3};
                    c4 = cat_planes(p, 4);
                }
                if (!c4.data || !conv2d(m, base + 3, &c4, &x4, error, error_size)) goto fail_rdb;
                lrelu_inplace(&x4, 0.2f);
                {
                    const lcat_f32_tensor *p[5] = {&feat, &x1, &x2, &x3, &x4};
                    c5 = cat_planes(p, 5);
                }
                if (!c5.data || !conv2d(m, base + 4, &c5, &x5, error, error_size)) goto fail_rdb;
                /* conv5 has no activation in CNA mode: x5 * 0.2 + x. */
                clone_tensor(&in_rdb, &next);
                if (!next.data) goto fail_rdb;
                add_scaled(&next, &x5, 0.2f);
                lcat_f32_free(&feat);
                feat = next; memset(&next, 0, sizeof(next));
            fail_rdb:
                lcat_f32_free(&in_rdb); lcat_f32_free(&x1); lcat_f32_free(&x2);
                lcat_f32_free(&x3); lcat_f32_free(&x4); lcat_f32_free(&x5);
                lcat_f32_free(&c2); lcat_f32_free(&c3); lcat_f32_free(&c4);
                lcat_f32_free(&c5); lcat_f32_free(&next);
                if (error && error[0]) goto fail_block;
            }
            /* RRDB adds one more scaled residual after all three RDBs. */
            {
                size_t n = tensor_n(&feat);
                for (size_t i = 0; i < n; ++i)
                    feat.data[i] = rrdb_in.data[i] + 0.2f * feat.data[i];
            }
            lcat_f32_free(&rrdb_in);
            continue;
        fail_block:
            lcat_f32_free(&rrdb_in);
            goto fail;
        }
        /* ShortcutBlock: conv_first output + conv_body(23 RRDBs output),
         * applied once after the whole body (not per RRDB block). */
        if (!conv2d(m, SR_BODY_CONV, &feat, &body, error, error_size)) SR_FAILURE();
        add_scaled(&skip, &body, 1.0f);
        lcat_f32_free(&feat); lcat_f32_free(&body);
        feat = skip; memset(&skip, 0, sizeof(skip));
        nearest_up2(&feat, &up);
        if (!up.data || !conv2d(m, LCAT_SR_CONV_COUNT - 4, &up, &tmp,
                                error, error_size)) SR_FAILURE();
        lcat_f32_free(&up);
        lrelu_inplace(&tmp, 0.2f);
        nearest_up2(&tmp, &up);
        lcat_f32_free(&tmp);
        if (!up.data || !conv2d(m, LCAT_SR_CONV_COUNT - 3, &up, &tmp,
                                error, error_size)) SR_FAILURE();
        lcat_f32_free(&up);
        lrelu_inplace(&tmp, 0.2f);
        if (!conv2d(m, LCAT_SR_CONV_COUNT - 2, &tmp, &hr, error, error_size)) SR_FAILURE();
        lrelu_inplace(&hr, 0.2f);
        if (!conv2d(m, LCAT_SR_CONV_COUNT - 1, &hr, &last, error, error_size)) SR_FAILURE();
        memcpy(out->data + (size_t)f * frame_out, last.data, frame_out * sizeof(float));
        lcat_f32_free(&feat); lcat_f32_free(&hr); lcat_f32_free(&last);
        continue;
    fail:
        lcat_f32_free(&unshuf); lcat_f32_free(&feat); lcat_f32_free(&skip);
        lcat_f32_free(&body); lcat_f32_free(&tmp); lcat_f32_free(&up);
        lcat_f32_free(&hr); lcat_f32_free(&last);
        lcat_f32_free(out);
        return 0;
    }
    return 1;
}
#undef SR_FAILURE

int lcat_realesrgan_upscale_rgb24(lcat_realesrgan_model *m,
                                  const uint8_t *rgb, int frames, int width, int height,
                                  uint8_t **out, char *error, size_t error_size) {
    if (!m || !rgb || !out || frames <= 0 || width <= 0 || height <= 0 ||
        (width % 2) || (height % 2)) {
        sr_fail(error, error_size, "SR: bad RGB24 arguments");
        return 0;
    }
    size_t in_frame = (size_t)3 * width * height;
    float *src = (float *)malloc((size_t)frames * in_frame * sizeof(float));
    if (!src) { sr_fail(error, error_size, "SR: input OOM"); return 0; }
    for (size_t i = 0; i < (size_t)frames * in_frame; ++i)
        src[i] = (float)rgb[i] / 255.0f;
    lcat_f32_tensor f32 = {0};
    int ok = lcat_realesrgan_forward_f32(m, src, frames, width, height,
                                         &f32, error, error_size);
    free(src);
    if (!ok) return 0;
    size_t out_frame = (size_t)3 * (height * 2) * (width * 2);
    uint8_t *dst = (uint8_t *)malloc((size_t)frames * out_frame);
    if (!dst) {
        sr_fail(error, error_size, "SR: output OOM");
        lcat_f32_free(&f32);
        return 0;
    }
    for (size_t i = 0; i < (size_t)frames * out_frame; ++i) {
        float v = f32.data[i];
        if (v < 0.0f) v = 0.0f;
        else if (v > 1.0f) v = 1.0f;
        dst[i] = (uint8_t)floorf(v * 255.0f + 0.5f);
    }
    lcat_f32_free(&f32);
    *out = dst;
    return 1;
}
