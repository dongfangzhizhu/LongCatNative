/* K2: CPU F32 reference kernels transcribed from comfy.ldm.wan.vae. */
#include "lcat_vae_ops.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int ops_fail(char *error, size_t error_size, const char *msg) {
    if (error && error_size) snprintf(error, error_size, "%s", msg);
    return 0;
}

void lcat_vae_conv3d_shape(const lcat_conv3d_desc *desc,
                           int t, int h, int w,
                           int *out_t, int *out_h, int *out_w) {
    *out_t = (t + desc->pad_front - desc->kernel_t) / desc->stride_t + 1;
    *out_h = (h + 2 * desc->pad_spatial - desc->kernel_h) / desc->stride_h + 1;
    *out_w = (w + 2 * desc->pad_spatial - desc->kernel_w) / desc->stride_w + 1;
}

int lcat_vae_conv3d_f32(const lcat_conv3d_desc *desc,
                        int in_t, int in_h, int in_w,
                        const float *x, const float *weight, const float *bias,
                        float *out, char *error, size_t error_size) {
    if (!desc || !x || !weight || !out || in_t < 1 || in_h < 1 || in_w < 1) {
        return ops_fail(error, error_size, "vae_conv3d: bad arguments");
    }
    if (desc->in_channels < 1 || desc->out_channels < 1 ||
        desc->kernel_t < 1 || desc->kernel_h < 1 || desc->kernel_w < 1 ||
        desc->stride_t < 1 || desc->stride_h < 1 || desc->stride_w < 1 ||
        desc->pad_front < 0 || desc->pad_spatial < 0) {
        return ops_fail(error, error_size, "vae_conv3d: invalid descriptor");
    }
    (void)bias; /* caller supplies a zero-filled bias when the layer has none */

    int out_t, out_h, out_w;
    lcat_vae_conv3d_shape(desc, in_t, in_h, in_w, &out_t, &out_h, &out_w);
    if (out_t < 1 || out_h < 1 || out_w < 1) {
        return ops_fail(error, error_size, "vae_conv3d: output shape invalid");
    }

    const size_t in_plane = (size_t)in_h * (size_t)in_w;
    const size_t in_frames = in_plane * (size_t)in_t;
    const size_t out_plane = (size_t)out_h * (size_t)out_w;
    const size_t filter_plane = (size_t)desc->kernel_h * (size_t)desc->kernel_w;
    const size_t filter = (size_t)desc->in_channels *
                          (size_t)desc->kernel_t * filter_plane;
    if (error && error_size) error[0] = 0;

    for (int o = 0; o < desc->out_channels; ++o) {
        const float *wo = weight + (size_t)o * filter;
        float b = bias ? bias[o] : 0.0f;
        for (int ot = 0; ot < out_t; ++ot) {
            for (int oy = 0; oy < out_h; ++oy) {
                for (int ox = 0; ox < out_w; ++ox) {
                    size_t oi = ((size_t)o * (size_t)out_t + (size_t)ot) *
                                out_plane + (size_t)oy * (size_t)out_w + (size_t)ox;
                    float acc = b;
                    for (int ic = 0; ic < desc->in_channels; ++ic) {
                        for (int kt = 0; kt < desc->kernel_t; ++kt) {
                            int it = ot * desc->stride_t + kt - desc->pad_front;
                            if (it < 0 || it >= in_t) continue;
                            for (int kh = 0; kh < desc->kernel_h; ++kh) {
                                int iy = oy * desc->stride_h + kh -
                                         desc->pad_spatial;
                                if (iy < 0 || iy >= in_h) continue;
                                for (int kw = 0; kw < desc->kernel_w; ++kw) {
                                    int ix = ox * desc->stride_w + kw -
                                             desc->pad_spatial;
                                    if (ix < 0 || ix >= in_w) continue;
                                    size_t wi = ((size_t)ic * (size_t)desc->kernel_t +
                                                 (size_t)kt) * filter_plane +
                                                (size_t)kh * (size_t)desc->kernel_w +
                                                (size_t)kw;
                                    size_t xi = (size_t)ic * in_frames +
                                                (size_t)it * in_plane +
                                                (size_t)iy * (size_t)in_w +
                                                (size_t)ix;
                                    acc += wo[wi] * x[xi];
                                }
                            }
                        }
                    }
                    out[oi] = acc;
                }
            }
        }
    }
    return 1;
}

int lcat_vae_rms_norm_f32(const float *x, const float *gamma, int channels,
                          int frames, int height, int width, float eps,
                          float *out, char *error, size_t error_size) {
    if (!x || !gamma || !out || channels < 1 || frames < 1 ||
        height < 1 || width < 1 || eps <= 0.0f) {
        return ops_fail(error, error_size, "vae_rms_norm: bad arguments");
    }
    const size_t plane = (size_t)height * (size_t)width;
    const size_t pixels = (size_t)frames * plane;
    const float channel_scale = sqrtf((float)channels);
    for (size_t p = 0; p < pixels; ++p) {
        float ss = 0.0f;
        for (int c = 0; c < channels; ++c) {
            float v = x[(size_t)c * pixels + p];
            ss += v * v;
        }
        float norm = sqrtf(ss);
        if (norm < eps) norm = eps;
        float scale = channel_scale / norm;
        for (int c = 0; c < channels; ++c) {
            size_t i = (size_t)c * pixels + p;
            out[i] = x[i] * scale * gamma[c];
        }
    }
    return 1;
}
