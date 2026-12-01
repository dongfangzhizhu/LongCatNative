/* K2: CPU reference kernels for the Wan VAE decoder. */
#ifndef LCAT_VAE_OPS_H
#define LCAT_VAE_OPS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Channel-major [C,T,H,W] causal Conv3d. Temporal padding is front-only
 * (`pad_front` zero frames before t=0); spatial padding is symmetric. The
 * weight layout is PyTorch Conv3d [O,I,KT,KH,KW]. */
typedef struct {
    int in_channels;
    int out_channels;
    int kernel_t, kernel_h, kernel_w;
    int stride_t, stride_h, stride_w;
    int pad_front;
    int pad_spatial;
} lcat_conv3d_desc;

void lcat_vae_conv3d_shape(const lcat_conv3d_desc *desc,
                           int t, int h, int w,
                           int *out_t, int *out_h, int *out_w);

int lcat_vae_conv3d_f32(const lcat_conv3d_desc *desc,
                        int in_t, int in_h, int in_w,
                        const float *x, const float *weight, const float *bias,
                        float *out, char *error, size_t error_size);

/* Channel-first RMS_norm: normalise over channels at every (t,h,w), then
 * multiply by sqrt(channels)*gamma. `x`/`out` are [C,T,H,W] and gamma is
 * [C]. This matches comfy.ldm.wan.vae.RMS_norm with images=True. */
int lcat_vae_rms_norm_f32(const float *x, const float *gamma, int channels,
                          int frames, int height, int width, float eps,
                          float *out, char *error, size_t error_size);

/* M9k: split a per-element pass over [0,n) across cores.
 *
 * `fn(ctx, begin, end)` must treat its range independently, i.e. no element may
 * depend on a value another range writes; then the result is bit-identical to
 * the sequential loop.  Thread count is LCAT_EW_THREADS (default 16) and the
 * call stays single-threaded below 1M elements, where spawn cost dominates. */
typedef void (*lcat_ew_fn)(void *ctx, size_t begin, size_t end);
void lcat_vae_parallel_ew(size_t n, lcat_ew_fn fn, void *ctx);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_VAE_OPS_H */
