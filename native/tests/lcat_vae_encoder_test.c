/* M9: Wan2.1 VAE encoder against the ComfyUI F32 reference.
 *
 * The golden files come from work/vae_encoder_reference.py, which runs the
 * real `WanVAE.encode` on the same checkpoint and applies process_in.  Three
 * cases cover the three chunk-schedule shapes: a single frame, 13 frames
 * (1 + 2*6, the avatar default) and 5 frames at a non-square size. */
#include "lcat_vae_encoder.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *tag;
    int t, h, w;
} enc_case;

static const enc_case CASES[] = {
    {"t1_h32_w32", 1, 32, 32},
    {"t13_h32_w32", 13, 32, 32},
    {"t5_h16_w24", 5, 16, 24},
};

static int read_bin(const char *dir, const char *name, float *dst, size_t n) {
    char path[512];
    FILE *f;
    size_t got;
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    f = fopen(path, "rb");
    if (!f) { printf("MISSING %s\n", path); return 0; }
    got = fread(dst, sizeof(float), n, f);
    fclose(f);
    if (got != n) { printf("SHORT %s (%zu of %zu)\n", path, got, n); return 0; }
    return 1;
}

int main(void) {
    const char *ref = getenv("LCAT_M9_REF");
    const char *vae = getenv("LCAT_VAE_PATH");
    char error[512] = {0};
    lcat_wan21_vae_encoder *enc;
    int pass = 1;
    size_t cases = sizeof(CASES) / sizeof(CASES[0]);

    if (!ref || !*ref) ref = "D:/AI/convert/digitalhuman/LongCatNative/work/enc_ref";
    if (!vae || !*vae) vae = "C:/AI_Models/LongCat/vae/wan_2.1_vae.safetensors";
    setvbuf(stdout, NULL, _IONBF, 0);

    enc = lcat_wan21_vae_encoder_load(vae, error, sizeof(error));
    if (!enc) {
        printf("encoder load failed: %s\n", error);
        return 1;
    }
    printf("M9 VAE encoder: %s\n", vae);

    for (size_t i = 0; i < cases; ++i) {
        const enc_case *c = &CASES[i];
        int out_t = 0, out_h = 0, out_w = 0;
        size_t in_n = (size_t)3 * (size_t)c->t * (size_t)c->h * (size_t)c->w;
        size_t out_n;
        float *in, *got, *want;
        char in_name[64], out_name[64];
        double mx = 0.0, ss = 0.0, rr = 0.0, gg = 0.0, dot = 0.0;
        double rms, cos;

        lcat_wan21_vae_encode_shape(c->t, c->h, c->w, &out_t, &out_h, &out_w);
        out_n = (size_t)16 * (size_t)out_t * (size_t)out_h * (size_t)out_w;
        in = (float *)malloc(in_n * sizeof(float));
        got = (float *)malloc(out_n * sizeof(float));
        want = (float *)malloc(out_n * sizeof(float));
        if (!in || !got || !want) { printf("OOM\n"); pass = 0; free(in); free(got); free(want); continue; }
        snprintf(in_name, sizeof(in_name), "enc_in_%s", c->tag);
        snprintf(out_name, sizeof(out_name), "enc_out_%s", c->tag);
        if (!read_bin(ref, in_name, in, in_n) ||
            !read_bin(ref, out_name, want, out_n)) {
            pass = 0;
            free(in); free(got); free(want);
            continue;
        }
        error[0] = 0;
        if (!lcat_wan21_vae_encode(enc, in, c->t, c->h, c->w, got,
                                   error, sizeof(error))) {
            printf("%-14s FAIL encode: %s\n", c->tag, error);
            pass = 0;
            free(in); free(got); free(want);
            continue;
        }
        for (size_t k = 0; k < out_n; ++k) {
            double delta = (double)got[k] - (double)want[k];
            if (fabs(delta) > mx) mx = fabs(delta);
            ss += delta * delta;
            rr += (double)want[k] * want[k];
            gg += (double)got[k] * got[k];
            dot += (double)got[k] * (double)want[k];
        }
        rms = sqrt(ss / (double)out_n);
        cos = (rr > 0.0 && gg > 0.0) ? dot / sqrt(rr * gg) : 0.0;
        printf("%-14s in[3,%d,%d,%d] latent[16,%d,%d,%d] max=%.4e rms=%.4e cos=%.9f %s\n",
               c->tag, c->t, c->h, c->w, out_t, out_h, out_w, mx, rms, cos,
               (mx <= 2e-3 && cos >= 0.9999) ? "PASS" : "FAIL");
        if (!(mx <= 2e-3 && cos >= 0.9999)) pass = 0;
        free(in); free(got); free(want);
    }

    lcat_wan21_vae_encoder_free(enc);
    printf("M9 %s\n", pass ? "ALL PASS" : "FAILURES");
    return pass ? 0 : 1;
}
