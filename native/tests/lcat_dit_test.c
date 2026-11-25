/* H2 smoke: run one real LongCat DiT block on synthetic inputs.
 * Optional third argument dumps the output to compare with ComfyUI. */
#include "lcat_cuda.h"
#include "lcat_dit.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N_TOKENS 4
#define CTX_TOKENS 8

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1]
        : "C:/AI_Models/LongCat/diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors";
    const char *dump = argc > 2 ? argv[2] : NULL;
    printf("lcatrt H2 DiT block test\n  model: %s\n", model);
    if (!lcat_cuda_build_enabled()) {
        printf("SKIP: DiT block requires a CUDA build.\n");
        return 0;
    }
    lcat_f32_tensor x = {0}, ctx = {0}, out = {0};
    x.ndim = ctx.ndim = 2;
    x.shape[0] = N_TOKENS; x.shape[1] = LCAT_DIT_DIM;
    ctx.shape[0] = CTX_TOKENS; ctx.shape[1] = LCAT_DIT_DIM;
    x.data = (float *)malloc(sizeof(float) * N_TOKENS * LCAT_DIT_DIM);
    ctx.data = (float *)malloc(sizeof(float) * CTX_TOKENS * LCAT_DIT_DIM);
    for (int i = 0; i < N_TOKENS * LCAT_DIT_DIM; ++i)
        x.data[i] = 0.02f * (float)((i * 37) % 101 - 50) / 50.0f;
    for (int i = 0; i < CTX_TOKENS * LCAT_DIT_DIM; ++i)
        ctx.data[i] = 0.01f * (float)((i * 17) % 97 - 48) / 48.0f;

    float e[LCAT_DIT_ADALN];
    int32_t positions[N_TOKENS * 3] = {0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1};
    char error[1024];
    int ok = lcat_dit_time_embedding(model, 1.0f, e, error, sizeof(error));
    if (!ok) { printf("FAIL time embedding: %s\n", error); return 1; }
    printf("  time embedding: finite=%d first=%.6f\n", isfinite(e[0]), e[0]);

    ok = lcat_dit_block_forward(model, 0, &x, &ctx, e, positions,
                                &out, error, sizeof(error));
    if (!ok) { printf("FAIL block: %s\n", error); return 1; }
    int finite = 1, nonzero = 0;
    double ss = 0.0;
    for (int i = 0; i < N_TOKENS * LCAT_DIT_DIM; ++i) {
        if (!isfinite(out.data[i])) { finite = 0; break; }
        ss += (double)out.data[i] * out.data[i];
        if (fabsf(out.data[i]) > 1e-8f) nonzero++;
    }
    int shape_ok = out.ndim == 2 && out.shape[0] == N_TOKENS && out.shape[1] == LCAT_DIT_DIM;
    printf("  shape [%lld,%lld] finite=%d nonzero=%d rms=%.6f\n",
           (long long)out.shape[0], (long long)out.shape[1], finite, nonzero,
           sqrt(ss / (N_TOKENS * LCAT_DIT_DIM)));
    if (dump) {
        FILE *f = fopen(dump, "wb");
        if (f) { fwrite(out.data, sizeof(float), (size_t)N_TOKENS * LCAT_DIT_DIM, f); fclose(f); }
        printf("  dumped: %s\n", dump);
    }
    lcat_f32_free(&x); lcat_f32_free(&ctx); lcat_f32_free(&out);
    int pass = shape_ok && finite && nonzero > 0;
    printf("\n%s\n", pass ? "ALL PASS" : "FAILED");
    return pass ? 0 : 1;
}
