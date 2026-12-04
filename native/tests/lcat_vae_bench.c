/* M8c: Wan2.1 VAE decode benchmark at a caller-chosen latent resolution.
 *
 * The K3 test is pinned to a 2x2 latent so it can compare against the
 * reference dump.  This one takes the real shapes and only measures time, so
 * the CPU reference path and the device path can be compared at 480x832
 * (60x104 latent) without a reference file.
 *
 *   VAE_BENCH_H=60 VAE_BENCH_W=104 VAE_BENCH_T=93 lcat_vae_bench.exe
 *   LCAT_VAE_CPU=1 ... (host reference path)
 */
#include "lcat_vae_decoder.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int main(void) {
    const char *vae = getenv("LCAT_VAE_PATH");
    if (!vae || !*vae) vae = "C:/AI_Models/LongCat/vae/wan_2.1_vae.safetensors";
    int h = getenv("VAE_BENCH_H") ? atoi(getenv("VAE_BENCH_H")) : 60;
    int w = getenv("VAE_BENCH_W") ? atoi(getenv("VAE_BENCH_W")) : 104;
    int frames = getenv("VAE_BENCH_T") ? atoi(getenv("VAE_BENCH_T")) : 93;
    setvbuf(stdout, NULL, _IONBF, 0);
    if (h < 1 || w < 1 || frames < 1) {
        printf("bad VAE_BENCH_* values\n");
        return 1;
    }

    const size_t zn = (size_t)16 * frames * h * w;
    const int out_t = 4 * frames - 3;
    const int out_h = 8 * h, out_w = 8 * w;
    const size_t on = (size_t)3 * out_t * out_h * out_w;
    printf("latent [16,%d,%d,%d] -> rgb [3,%d,%d,%d]  (%.1f MB in, %.1f MB out)\n",
           frames, h, w, out_t, out_h, out_w,
           (double)zn * 4.0 / (1024.0 * 1024.0),
           (double)on * 4.0 / (1024.0 * 1024.0));

    float *z = (float *)malloc(zn * sizeof(float));
    float *rgb = (float *)malloc(on * sizeof(float));
    if (!z || !rgb) { printf("host OOM\n"); return 1; }
    /* VAE_BENCH_IN=<raw float32 latent>: decode a real latent instead of the
     * synthetic sine.  This is what makes the decoder A/B cheap -- a full
     * pipeline run is ~40 s, this is one decode of the same input, so any HF
     * difference between two switch settings is purely the decoder.  The file
     * is sampler-space (pre mean/std), matching what the engine feeds in. */
    const char *in_path = getenv("VAE_BENCH_IN");
    if (in_path && *in_path) {
        FILE *f = fopen(in_path, "rb");
        if (!f) { printf("could not open %s\n", in_path); return 1; }
        size_t got = fread(z, sizeof(float), zn, f);
        fclose(f);
        if (got != zn) {
            printf("%s has %zu floats, need %zu (16*%d*%d*%d)\n",
                   in_path, got, zn, frames, h, w);
            return 1;
        }
        printf("input %s\n", in_path);
    } else {
        for (size_t i = 0; i < zn; ++i)
            z[i] = sinf((float)(i % 997) * 0.031f) * 0.5f;
    }

    char error[1024] = {0};
    lcat_wan21_vae_decoder *decoder =
        lcat_wan21_vae_decoder_load(vae, error, sizeof(error));
    if (!decoder) { printf("decoder load failed: %s\n", error); return 1; }

    time_t wall0 = time(NULL);
    clock_t cpu0 = clock();
    int ok = lcat_wan21_vae_decode(decoder, z, frames, h, w, rgb,
                                   error, sizeof(error));
    double cpu_s = (double)(clock() - cpu0) / (double)CLOCKS_PER_SEC;
    double wall_s = (double)(time(NULL) - wall0);
    lcat_wan21_vae_decoder_free(decoder);

    if (!ok) {
        printf("decode FAILED: %s\n", error);
        free(z); free(rgb);
        return 1;
    }
    double ss = 0.0, mx = 0.0;
    int finite = 1;
    for (size_t i = 0; i < on; ++i) {
        double v = rgb[i];
        if (!isfinite(v)) finite = 0;
        if (fabs(v) > mx) mx = fabs(v);
        ss += v * v;
    }
    /* M9o: byte-level output hash so transport-only changes can be proven
     * bit-exact instead of relying on rms/max. */
    unsigned long long fnv = 1469598103934665603ull;
    const unsigned char *bytes = (const unsigned char *)rgb;
    for (size_t i = 0; i < on * sizeof(float); ++i) {
        fnv ^= bytes[i];
        fnv *= 1099511628211ull;
    }
    printf("decode ok  cpu=%.1f s  wall=%.0f s  rms=%.4f  max=%.4f  %s  fnv=%016llx\n",
           cpu_s, wall_s, sqrt(ss / (double)on), mx,
           finite ? "finite" : "NON-FINITE", fnv);
    const char *out_path = getenv("VAE_BENCH_OUT");
    if (out_path && *out_path) {
        FILE *f = fopen(out_path, "wb");
        if (f) { fwrite(rgb, sizeof(float), on, f); fclose(f); }
        else printf("could not write %s\n", out_path);
    }
    free(z); free(rgb);
    return finite ? 0 : 1;
}
