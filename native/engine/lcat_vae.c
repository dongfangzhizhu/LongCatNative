/* K1: identify and validate the ComfyUI Wan2.1 VAE checkpoint contract. */
#include "lcat_vae.h"

#include "lcat_tensor.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define LCAT_VAE_WAN21_TENSORS 194u

static int vae_fail(char *error, size_t error_size, const char *fmt, ...) {
    va_list ap;
    if (error && error_size) {
        va_start(ap, fmt);
        vsnprintf(error, error_size, fmt, ap);
        va_end(ap);
    }
    return 0;
}

static const lcat_st_tensor *require(const lcat_st_header *h, const char *name,
                                     int ndim, char *error, size_t error_size) {
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t) {
        vae_fail(error, error_size, "missing VAE tensor %s", name);
        return NULL;
    }
    if (t->ndim != ndim) {
        vae_fail(error, error_size, "VAE tensor %s has ndim=%d, want %d",
                 name, t->ndim, ndim);
        return NULL;
    }
    return t;
}

int lcat_vae_probe(const char *path, lcat_vae_info *out,
                   char *error, size_t error_size) {
    lcat_st_header h;
    lcat_vae_info info;
    uint32_t z_dim;

    if (error && error_size) error[0] = 0;
    if (!path || !out) {
        vae_fail(error, error_size, "vae_probe: bad arguments");
        return 0;
    }
    memset(out, 0, sizeof(*out));
    if (!lcat_st_open(path, &h, error, error_size)) return 0;

    memset(&info, 0, sizeof(info));
    const lcat_st_tensor *gamma =
        require(&h, "decoder.head.0.gamma", 4, error, error_size);
    const lcat_st_tensor *conv2 =
        require(&h, "conv2.weight", 5, error, error_size);
    const lcat_st_tensor *dec_conv1 =
        require(&h, "decoder.conv1.weight", 5, error, error_size);
    const lcat_st_tensor *enc_conv1 =
        require(&h, "encoder.conv1.weight", 5, error, error_size);
    const lcat_st_tensor *enc_head =
        require(&h, "encoder.head.2.weight", 5, error, error_size);
    const lcat_st_tensor *dec_head =
        require(&h, "decoder.head.2.weight", 5, error, error_size);
    const lcat_st_tensor *attn_norm =
        require(&h, "decoder.middle.1.norm.gamma", 3, error, error_size);
    const lcat_st_tensor *qkv =
        require(&h, "decoder.middle.1.to_qkv.weight", 4, error, error_size);
    if (!gamma || !conv2 || !dec_conv1 || !enc_conv1 || !enc_head ||
        !dec_head || !attn_norm || !qkv) {
        lcat_st_close(&h);
        return 0;
    }

    if (lcat_st_find(&h, "decoder.upsamples.0.upsamples.0.residual.2.weight")) {
        lcat_st_close(&h);
        vae_fail(error, error_size,
                 "not Wan2.1: Wan2.2 upsample layout key is present");
        return 0;
    }

    z_dim = (uint32_t)conv2->shape[0];
    if (z_dim != LCAT_VAE_WAN21_Z_DIM || conv2->shape[1] != z_dim ||
        conv2->shape[2] != 1 || conv2->shape[3] != 1 ||
        conv2->shape[4] != 1) {
        lcat_st_close(&h);
        vae_fail(error, error_size,
                 "not Wan2.1: conv2.weight implies z_dim=%llu, want %d",
                 (unsigned long long)conv2->shape[0], LCAT_VAE_WAN21_Z_DIM);
        return 0;
    }
    if (dec_conv1->shape[1] != z_dim ||
        enc_head->shape[0] != 2u * (uint64_t)z_dim) {
        lcat_st_close(&h);
        vae_fail(error, error_size, "inconsistent latent channel count");
        return 0;
    }
    if (gamma->shape[1] != 1 || gamma->shape[2] != 1 ||
        gamma->shape[3] != 1 || attn_norm->shape[1] != 1 ||
        attn_norm->shape[2] != 1 ||
        qkv->shape[0] != 3u * attn_norm->shape[0] ||
        qkv->shape[1] != attn_norm->shape[0]) {
        lcat_st_close(&h);
        vae_fail(error, error_size, "inconsistent Wan2.1 decoder dim");
        return 0;
    }

    info.tensor_count = (uint32_t)h.tensor_count;
    if (info.tensor_count != LCAT_VAE_WAN21_TENSORS) {
        lcat_st_close(&h);
        vae_fail(error, error_size,
                 "VAE has %u tensors, want %u", info.tensor_count,
                 LCAT_VAE_WAN21_TENSORS);
        return 0;
    }
    for (size_t i = 0; i < h.tensor_count; ++i) {
        if (h.tensors[i].dtype != LCAT_T_DTYPE_BF16) {
            lcat_st_close(&h);
            vae_fail(error, error_size, "VAE tensor %s is %s, want BF16",
                     h.tensors[i].name ? h.tensors[i].name : "(unknown)",
                     lcat_st_dtype_name(h.tensors[i].dtype));
            return 0;
        }
        ++info.bf16_tensors;
    }

    info.z_dim = z_dim;
    info.latent_channels = z_dim;
    info.dim = (uint32_t)gamma->shape[0];
    info.image_channels = (uint32_t)enc_conv1->shape[1];
    info.conv_out_channels = (uint32_t)dec_head->shape[0];
    info.upscale_temporal = 4;
    info.upscale_spatial = 8;
    info.wan22_layout = 0;

    lcat_st_close(&h);
    *out = info;
    return 1;
}
