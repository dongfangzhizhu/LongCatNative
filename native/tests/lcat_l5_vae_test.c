/* L5a: SD-VAE decoder alignment against diffusers F32 reference.
 * work/reference_l5_vae.py exports latent.bin and dec_ref.bin/rgb_ref.bin. */
#include "lcat_sd_vae.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WMODEL "C:/AI_Models/MuseTalk/sd-vae/diffusion_pytorch_model.safetensors"
#define REF "D:/AI/convert/digitalhuman/work/l5"

static int must(int cond, const char *msg) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", msg); exit(1); }
    return cond;
}

static float *read_f32(const char *path, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    float *a = (float *)malloc(n * sizeof(float));
    if (!a) { fclose(f); return NULL; }
    if (fread(a, sizeof(float), n, f) != n) { free(a); fclose(f); return NULL; }
    fclose(f);
    return a;
}

int main(void) {
    char error[1024] = {0};
    const size_t nlat = 4 * 32 * 32;
    const size_t nout = 3 * 256 * 256;
    float *latent = read_f32(REF "/latent.bin", nlat);
    float *ref = read_f32(REF "/dec_ref.bin", nout);
    uint8_t *rgb_ref = (uint8_t *)malloc(256 * 256 * 3);
    FILE *f = fopen(REF "/rgb_ref.bin", "rb");
    if (f) { must(fread(rgb_ref, 1, 256 * 256 * 3, f) == 256 * 256 * 3, "read rgb_ref"); fclose(f); }
    must(latent && ref && rgb_ref, "load reference data");

    lcat_sd_vae_model *m = lcat_sd_vae_load(WMODEL, error, sizeof(error));
    if (!m) { fprintf(stderr, "FAIL: load SD-VAE: %s\n", error); return 1; }
    printf("loaded SD-VAE decoder\n");

    /* diffusers divides the latent by scaling_factor before the decoder. */
    for (size_t i = 0; i < nlat; ++i) latent[i] /= 0.18215f;

    lcat_f32_tensor out = {0};
    if (!lcat_sd_vae_decode(m, latent, 1, &out, error, sizeof(error))) {
        fprintf(stderr, "FAIL: decode: %s\n", error);
        return 1;
    }
    must(out.ndim == 4 && out.shape[1] == 3 && out.shape[2] == 256 && out.shape[3] == 256,
         "output shape [1,3,256,256]");

    double dot = 0, refsq = 0, errsq = 0, maxabs = 0, outsum = 0;
    for (size_t i = 0; i < nout; ++i) {
        double a = out.data[i], b = ref[i], d = a - b;
        dot += a * b; refsq += b * b; errsq += d * d; outsum += a * a;
        if (fabs(d) > maxabs) maxabs = fabs(d);
    }
    double cos = dot / sqrt(outsum * refsq);
    printf("dec n=%zu max=%.6e rms_err=%.6e ref_rms=%.6e cosine=%.9f\n",
           nout, maxabs, sqrt(errsq / nout), sqrt(refsq / nout), cos);
    must(isfinite(cos) && cos > 0.999, "decoder cosine > 0.999");
    must(maxabs < 0.05, "decoder max abs < 0.05");

    uint8_t *rgb = (uint8_t *)malloc(256 * 256 * 3);
    must(lcat_sd_vae_to_rgb24(&out, rgb, 256 * 256 * 3), "rgb24 conversion");
    size_t mismatch = 0, big = 0;
    for (size_t i = 0; i < 256 * 256 * 3; ++i) {
        int d = (int)rgb[i] - (int)rgb_ref[i];
        if (d != 0) mismatch++;
        if (abs(d) > 1) big++;
    }
    printf("rgb24 bytes=%zu mismatch=%zu mismatch>1=%zu first=%d,%d,%d ref=%d,%d,%d\n",
           (size_t)256 * 256 * 3, mismatch, big,
           rgb[0], rgb[1], rgb[2], rgb_ref[0], rgb_ref[1], rgb_ref[2]);
    must(big == 0, "RGB24 byte match within 1");

    lcat_f32_free(&out);
    lcat_sd_vae_free(m);
    free(latent); free(ref); free(rgb_ref); free(rgb);
    printf("\nALL PASS\n");
    return 0;
}
