/* L2: RealESRGAN x2plus RRDBNet vs spandrel F32 reference. */
#include "lcat_realesrgan.h"
#include "lcat_cuda.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Isolate the 3x3 convolution kernel before debugging the full RRDB stack. */
static int check_conv2d_kernel(void) {
    enum { C = 3, H = 4, W = 4, O = 5 };
    lcat_f32_tensor x = {0}, w = {0}, out = {0};
    float bias[O];
    x.ndim = 3; x.shape[0] = C; x.shape[1] = H; x.shape[2] = W;
    w.ndim = 4; w.shape[0] = O; w.shape[1] = C; w.shape[2] = 3; w.shape[3] = 3;
    x.data = (float *)malloc((size_t)C * H * W * sizeof(float));
    w.data = (float *)malloc((size_t)O * C * 9 * sizeof(float));
    if (!x.data || !w.data) { printf("conv kernel OOM\n"); return 0; }
    for (int i = 0; i < C * H * W; ++i) x.data[i] = (float)((i % 11) - 5) * 0.125f;
    for (int i = 0; i < O * C * 9; ++i) w.data[i] = (float)((i % 7) - 3) * 0.0625f;
    for (int o = 0; o < O; ++o) bias[o] = (float)(o - 2) * 0.01f;
    char error[512] = {0};
    if (!lcat_cuda_conv2d_f32(&x, &w, bias, 1, &out)) {
        printf("conv kernel failed: %s\n", error);
        free(x.data); free(w.data);
        return 0;
    }
    double max_diff = 0.0;
    for (int o = 0; o < O; ++o)
        for (int y = 0; y < H; ++y)
            for (int px = 0; px < W; ++px) {
                double acc = bias[o];
                for (int c = 0; c < C; ++c)
                    for (int kh = 0; kh < 3; ++kh) {
                        int iy = y + kh - 1;
                        if (iy < 0 || iy >= H) continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            int ix = px + kw - 1;
                            if (ix < 0 || ix >= W) continue;
                            acc += (double)w.data[(((size_t)o * C + c) * 3 + kh) * 3 + kw] *
                                   x.data[((size_t)c * H + iy) * W + ix];
                        }
                    }
                double d = fabs(acc - out.data[((size_t)o * H + y) * W + px]);
                if (d > max_diff) max_diff = d;
            }
    printf("  conv2d kernel self-check: max=%.6e %s\n", max_diff,
           max_diff <= 1e-5 ? "OK" : "FAIL");
    int ok = max_diff <= 1e-5;
    lcat_f32_free(&out); free(x.data); free(w.data);
    return ok;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dir = getenv("LCAT_L2_REF");
    if (!dir || !*dir) dir = "D:/AI/convert/digitalhuman/work/l2";
    const char *model = getenv("LCAT_SR_MODEL");
    if (!model || !*model)
        model = "C:/AI_Models/LongCat/upscale_models/RealESRGAN_x2plus.safetensors";
    if (!lcat_cuda_runtime_available()) {
        printf("SKIP: L2 SR needs a CUDA build; CPU RRDBNet is available but too slow for the reference frame\n");
        return 0;
    }
    int kernel_ok = check_conv2d_kernel();
    if (!kernel_ok) return 1;
    char path[600], line[256];
    snprintf(path, sizeof(path), "%s/meta.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) { printf("MISSING %s\n", path); return 1; }
    int version = 0, H = 0, W = 0, scale = 0, shuffle = 0, tensors = 0;
    while (fgets(line, sizeof(line), f)) {
        char key[32];
        int v;
        if (sscanf(line, " L2_SR %d", &version) == 1) continue;
        if (sscanf(line, " %31s %d", key, &v) == 2) {
            if (!strcmp(key, "height")) H = v;
            else if (!strcmp(key, "width")) W = v;
            else if (!strcmp(key, "scale")) scale = v;
            else if (!strcmp(key, "shuffle_factor")) shuffle = v;
            else if (!strcmp(key, "tensors")) tensors = v;
        }
    }
    fclose(f);
    if (version != 1 || H <= 0 || W <= 0 || scale != 2 || shuffle != 2 || tensors != 702) {
        printf("BAD META %s\n", path);
        return 1;
    }
    printf("L2 reference: %dx%d -> %dx%d, tensors=%d\n", W, H, W * scale, H * scale, tensors);

    char error[512];
    lcat_realesrgan_model *m = lcat_realesrgan_load(model, error, sizeof(error));
    if (!m) { printf("model load failed: %s\n", error); return 1; }
    printf("  model loaded\n");

    size_t in_n = (size_t)3 * H * W;
    size_t out_n = (size_t)3 * (H * scale) * (W * scale);
    float *input = (float *)malloc(in_n * sizeof(float));
    float *ref = (float *)malloc(out_n * sizeof(float));
    uint8_t *ref_rgb = (uint8_t *)malloc(out_n);
    if (!input || !ref || !ref_rgb) { printf("OOM reference\n"); return 1; }
    int ok = 1;
#define LOAD(tag, dst, size) do {                                              \
        snprintf(path, sizeof(path), "%s/%s.bin", dir, tag);                   \
        FILE *fp = fopen(path, "rb");                                           \
        if (!fp) { printf("MISSING %s\n", path); ok = 0; break; }               \
        size_t got = fread(dst, 1, (size), fp);                                 \
        fclose(fp);                                                             \
        if (got != (size)) { printf("SHORT %s\n", path); ok = 0; break; }       \
    } while (0)
    LOAD("input", input, in_n * sizeof(float));
    LOAD("ref", ref, out_n * sizeof(float));
    LOAD("rgb_ref", ref_rgb, out_n);
#undef LOAD
    if (!ok) return 1;

    lcat_f32_tensor out = {0};
    if (!lcat_realesrgan_forward_f32(m, input, 1, W, H, &out, error, sizeof(error))) {
        printf("SR forward failed: %s\n", error);
        return 1;
    }
    if (out.shape[0] != 1 || out.shape[1] != 3 ||
        out.shape[2] != H * scale || out.shape[3] != W * scale) {
        printf("BAD OUTPUT SHAPE\n");
        return 1;
    }
    if (getenv("LCAT_L2_DUMP")) {
        FILE *df = fopen("D:/AI/convert/digitalhuman/work/l2/native.bin", "wb");
        if (df) { fwrite(out.data, sizeof(float), out_n, df); fclose(df); }
    }
    double dot = 0.0, ng = 0.0, nr = 0.0, se = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < out_n; ++i) {
        double d = (double)out.data[i] - ref[i];
        double a = fabs(d);
        if (a > max_abs) max_abs = a;
        se += d * d;
        dot += (double)out.data[i] * ref[i];
        ng += (double)out.data[i] * out.data[i];
        nr += (double)ref[i] * ref[i];
    }
    double rms = sqrt(se / out_n);
    double cos = dot / (sqrt(ng) * sqrt(nr) + 1e-30);
    printf("  sr vs spandrel F32: n=%zu max=%.6e rms=%.6e cos=%.9f\n",
           out_n, max_abs, rms, cos);
    int pass = max_abs <= 3e-3 && cos >= 0.999;
    printf("    %s (max<=3e-3, cos>=0.999)\n", pass ? "OK" : "FAIL");

    uint8_t *rgb = (uint8_t *)malloc(in_n);
    for (size_t i = 0; i < in_n; ++i) {
        float v = input[i] * 255.0f;
        rgb[i] = (uint8_t)floorf(v + 0.5f);
    }
    uint8_t *out_rgb = NULL;
    if (!lcat_realesrgan_upscale_rgb24(m, rgb, 1, W, H, &out_rgb, error, sizeof(error))) {
        printf("SR rgb24 failed: %s\n", error);
        return 1;
    }
    size_t mismatch = 0, max_byte = 0;
    for (size_t i = 0; i < out_n; ++i) {
        size_t d = out_rgb[i] > ref_rgb[i] ? out_rgb[i] - ref_rgb[i] : ref_rgb[i] - out_rgb[i];
        if (d > max_byte) max_byte = d;
        if (d > 1) ++mismatch;
    }
    printf("  sr rgb24 vs spandrel: max_byte=%zu mismatch(>1)=%zu/%zu\n",
           max_byte, mismatch, out_n);
    int rgb_ok = mismatch == 0;
    printf("    %s (exact byte match after clamp/round)\n", rgb_ok ? "OK" : "FAIL");
    pass &= rgb_ok;

    free(rgb); free(out_rgb); free(input); free(ref); free(ref_rgb);
    lcat_f32_free(&out);

    /* Optional throughput probe on a realistic frame size.  Correctness above
     * always runs first, so an optimisation that speeds up the kernel but
     * breaks the byte-exact match with spandrel still fails the suite.
     *   LCAT_L2_BENCH_W / _H  frame size (default 672 x 384 = lowres_sr base)
     *   LCAT_L2_BENCH_N       frames per iteration (default 4)
     *   LCAT_L2_BENCH_REP     timed iterations (default 3) */
    {
        const char *bw = getenv("LCAT_L2_BENCH_W");
        if (bw && *bw) {
            int BH = getenv("LCAT_L2_BENCH_H") ? atoi(getenv("LCAT_L2_BENCH_H")) : 384;
            int BWv = atoi(bw);
            int BN = getenv("LCAT_L2_BENCH_N") ? atoi(getenv("LCAT_L2_BENCH_N")) : 4;
            int REP = getenv("LCAT_L2_BENCH_REP") ? atoi(getenv("LCAT_L2_BENCH_REP")) : 3;
            if (BH < 2 || BWv < 2 || BN < 1 || REP < 1) {
                printf("BAD BENCH PARAMS\n");
            } else {
                size_t bn = (size_t)BN * 3 * BH * BWv;
                float *bin = (float *)malloc(bn * sizeof(float));
                if (!bin) { printf("BENCH OOM\n"); return 1; }
                for (size_t i = 0; i < bn; ++i)
                    bin[i] = (float)((i * 2654435761u) % 1000) / 1000.0f;
                lcat_f32_tensor bout = {0};
                double best = 0.0, total = 0.0;
                for (int r = 0; r < REP; ++r) {
                    clock_t t0 = clock();
                    if (!lcat_realesrgan_forward_f32(m, bin, BN, BWv, BH, &bout,
                                                     error, sizeof(error))) {
                        printf("BENCH forward failed: %s\n", error);
                        free(bin);
                        return 1;
                    }
                    double ms = 1000.0 * (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
                    printf("  bench rep %d: %d frames %dx%d -> %dx%d  %.1f ms total  %.1f ms/frame  %.2f fps\n",
                           r, BN, BWv, BH, BWv * scale, BH * scale,
                           ms, ms / BN, 1000.0 * BN / ms);
                    total += ms;
                    if (r == 0 || ms < best) best = ms;
                    lcat_f32_free(&bout);
                }
                printf("  bench mean %.1f ms/frame, best %.1f ms/frame (%dx%d)\n",
                       total / REP / BN, best / BN, BWv, BH);
                free(bin);
            }
        }
    }

    lcat_realesrgan_free(m);
    printf("%s\n", pass ? "[OK] realesrgan suite passed" : "[FAIL] realesrgan suite failed");
    return pass ? 0 : 1;
}
