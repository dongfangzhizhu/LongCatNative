/* K3: Wan2.1 VAE decoder against the ComfyUI F32 reference. */
#include "lcat_vae_decoder.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define Z_DIM 16
#define FRAMES 3
#define HEIGHT 2
#define WIDTH 2

static int read_f32(const char *dir, const char *name, float *dst, size_t n) {
    char path[512];
    FILE *f;
    size_t got;
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    f = fopen(path, "rb");
    if (!f) { printf("MISSING %s\n", path); return 0; }
    got = fread(dst, sizeof(float), n, f);
    fclose(f);
    if (got != n) { printf("SHORT %s\n", path); return 0; }
    return 1;
}

int main(void) {
    const char *ref = getenv("LCAT_K3_REF");
    const char *vae = getenv("LCAT_VAE_PATH");
    if (!ref || !*ref) ref = "D:/AI/convert/digitalhuman/work/k3";
    if (!vae || !*vae) vae = "C:/AI_Models/LongCat/vae/wan_2.1_vae.safetensors";
    setvbuf(stdout, NULL, _IONBF, 0);

    const size_t zn = Z_DIM * FRAMES * HEIGHT * WIDTH;
    const int out_t = 4 * FRAMES - 3;
    const int out_h = 8 * HEIGHT;
    const int out_w = 8 * WIDTH;
    const size_t on = 3 * out_t * out_h * out_w;
    float *z = (float *)malloc(zn * sizeof(float));
    float *reference = (float *)malloc(on * sizeof(float));
    float *got = (float *)malloc(on * sizeof(float));
    if (!z || !reference || !got) return 1;
    if (!read_f32(ref, "latent", z, zn) ||
        !read_f32(ref, "rgb_ref", reference, on)) return 1;

    char error[512] = {0};
    lcat_wan21_vae_decoder *decoder =
        lcat_wan21_vae_decoder_load(vae, error, sizeof(error));
    if (!decoder) {
        printf("decoder load failed: %s\n", error);
        return 1;
    }
    printf("K3 VAE path: %s\n", vae);
    if (!lcat_wan21_vae_decode(decoder, z, FRAMES, HEIGHT, WIDTH,
                               got, error, sizeof(error))) {
        printf("decode failed: %s\n", error);
        lcat_wan21_vae_decoder_free(decoder);
        return 1;
    }
    lcat_wan21_vae_decoder_free(decoder);

    double mx = 0.0, ss = 0.0, rr = 0.0, gg = 0.0, dot = 0.0;
    for (size_t i = 0; i < on; ++i) {
        double delta = (double)got[i] - (double)reference[i];
        if (fabs(delta) > mx) mx = fabs(delta);
        ss += delta * delta;
        rr += (double)reference[i] * reference[i];
        gg += (double)got[i] * got[i];
        dot += (double)got[i] * reference[i];
    }
    double rms = sqrt(ss / (double)on);
    double cos = dot / sqrt(rr * gg);
    printf("rgb n=%zu max=%.4e rms=%.4e cos=%.9f\n", on, mx, rms, cos);
    int pass = mx <= 5e-3 && cos >= 0.999;

    lcat_segment_options seg_options = {0};
    lcat_segment_schedule schedule = {0};
    if (!lcat_segment_plan(8.0, 123, &seg_options, &schedule,
                           error, sizeof(error))) {
        printf("segment plan failed: %s\n", error);
        pass = 0;
    } else {
        const int sc = 3, sh = 2, sw = 2;
        const size_t frame_elems = (size_t)sc * sh * sw;
        const float *const *segments =
            (const float *const *)malloc((size_t)schedule.count * sizeof(float *));
        float *stitched = (float *)malloc((size_t)schedule.total_frames * frame_elems * sizeof(float));
        float *stitch_ref = (float *)malloc((size_t)schedule.total_frames * frame_elems * sizeof(float));
        if (!segments || !stitched || !stitch_ref) {
            pass = 0;
        } else {
            for (int i = 0; i < schedule.count; ++i) {
                float *seg = (float *)malloc((size_t)schedule.items[i].frames *
                                             frame_elems * sizeof(float));
                ((float **)segments)[i] = seg;
                for (int f = 0; f < schedule.items[i].frames; ++f)
                    for (size_t e = 0; e < frame_elems; ++e)
                        seg[(size_t)f * frame_elems + e] = (float)(i * 1000 + f);
            }
            size_t oi = 0;
            for (int i = 0; i < schedule.count; ++i) {
                for (int f = schedule.items[i].trim_frames;
                     f < schedule.items[i].frames; ++f) {
                    for (size_t e = 0; e < frame_elems; ++e)
                        stitch_ref[oi * frame_elems + e] =
                            (float)(i * 1000 + f);
                    ++oi;
                }
            }
            error[0] = 0;
            int ok = lcat_vae_stitch_frames(segments, &schedule, sc, sh, sw,
                                            stitched, error, sizeof(error));
            if (!ok) {
                printf("stitch failed: %s\n", error);
                pass = 0;
            } else {
                double smax = 0.0;
                for (size_t i = 0; i < oi * frame_elems; ++i) {
                    double d = fabs((double)stitched[i] - (double)stitch_ref[i]);
                    if (d > smax) smax = d;
                }
                printf("stitch   frames=%d n=%zu max=%.4e %s\n",
                       schedule.total_frames, oi * frame_elems, smax,
                       smax == 0.0 && oi == (size_t)schedule.total_frames
                           ? "OK" : "FAIL");
                pass &= smax == 0.0 && oi == (size_t)schedule.total_frames;
            }
            for (int i = 0; i < schedule.count; ++i)
                free(((float **)segments)[i]);
        }
        free((void *)segments);
        free(stitched);
        free(stitch_ref);
        lcat_segment_plan_free(&schedule);
    }

    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    free(z); free(reference); free(got);
    return pass ? 0 : 1;
}
