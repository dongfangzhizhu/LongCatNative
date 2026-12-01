/* M9k: Wan2.1 VAE encoder timing at a caller-chosen shape.
 *
 * The multi-segment continuation pass re-encodes the last trim_image frames of
 * the previous segment, so the production shape is t=13 at 480x832 and the
 * whole pass took 28-44 s of a job.  The alignment test is pinned to 32x32 so
 * it cannot measure that; this one only times, so it can.
 *
 *   ENC_BENCH_T=13 ENC_BENCH_H=832 ENC_BENCH_W=480 lcat_enc_bench.exe
 *   LCAT_ENC_PROF=1 ...  (conv / norm / host-elementwise split)
 */
#include "lcat_vae_encoder.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Wall clock, not clock(): the encoder's elementwise passes are threaded now,
 * so CPU-seconds would overstate the cost by the thread count. */
static double now_s(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    const char *vae = getenv("LCAT_VAE_PATH");
    int t = getenv("ENC_BENCH_T") ? atoi(getenv("ENC_BENCH_T")) : 13;
    int h = getenv("ENC_BENCH_H") ? atoi(getenv("ENC_BENCH_H")) : 832;
    int w = getenv("ENC_BENCH_W") ? atoi(getenv("ENC_BENCH_W")) : 480;
    int reps = getenv("ENC_BENCH_REPS") ? atoi(getenv("ENC_BENCH_REPS")) : 3;
    char error[1024] = {0};
    lcat_wan21_vae_encoder *enc;
    int ot = 0, oh = 0, ow = 0;
    size_t in_n, out_n;
    float *in, *out;
    double best = 0.0;
    int r;

    if (!vae || !*vae) vae = "C:/AI_Models/LongCat/vae/wan_2.1_vae.safetensors";
    setvbuf(stdout, NULL, _IONBF, 0);
    if (t < 1 || h < 1 || w < 1 || reps < 1) { printf("bad ENC_BENCH_*\n"); return 1; }

    lcat_wan21_vae_encode_shape(t, h, w, &ot, &oh, &ow);
    in_n = (size_t)3 * (size_t)t * (size_t)h * (size_t)w;
    out_n = (size_t)16 * (size_t)ot * (size_t)oh * (size_t)ow;
    printf("encoder [3,%d,%d,%d] -> latent [16,%d,%d,%d]  (%.0f MB in)\n",
           t, h, w, ot, oh, ow, (double)in_n * 4.0 / (1024.0 * 1024.0));

    in = (float *)malloc(in_n * sizeof(float));
    out = (float *)malloc(out_n * sizeof(float));
    if (!in || !out) { printf("host OOM\n"); free(in); free(out); return 1; }
    for (size_t i = 0; i < in_n; ++i)
        in[i] = (float)((double)(i % 997) / 997.0) * 2.0f - 1.0f;

    enc = lcat_wan21_vae_encoder_load(vae, error, sizeof(error));
    if (!enc) { printf("encoder load failed: %s\n", error); return 1; }

    for (r = 0; r < reps; ++r) {
        double t0 = now_s();
        error[0] = 0;
        if (!lcat_wan21_vae_encode(enc, in, t, h, w, out, error, sizeof(error))) {
            printf("encode FAILED: %s\n", error);
            lcat_wan21_vae_encoder_free(enc);
            free(in); free(out);
            return 1;
        }
        {
            double dt = now_s() - t0;
            printf("  rep %d  %6.2f s\n", r, dt);
            if (best == 0.0 || dt < best) best = dt;
        }
    }
    {
        /* Bit-exactness gate: LCAT_EW_THREADS=1 and the default must print the
         * same hash, otherwise the split changed the arithmetic. */
        double ss = 0.0;
        unsigned long long h = 1469598103934665603ull;
        const unsigned char *b = (const unsigned char *)out;
        for (size_t i = 0; i < out_n; ++i) ss += (double)out[i] * out[i];
        for (size_t i = 0; i < out_n * sizeof(float); ++i) {
            h ^= b[i];
            h *= 1099511628211ull;
        }
        printf("best %.2f s   rms %.9f   fnv %016llx\n", best,
               sqrt(ss / (double)out_n), h);
    }
    lcat_wan21_vae_encoder_free(enc);
    free(in); free(out);
    return 0;
}
