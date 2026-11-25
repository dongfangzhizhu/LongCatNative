/* M2 smoke test: run the native UMT5-XXL encoder on a real prompt and verify
 * the conditioning tensor shape/finiteness. Optional third argument dumps the
 * F32 embedding so it can be compared against ComfyUI offline. */
#include "lcat_cuda.h"
#include "lcat_umt5.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1]
        : "C:/AI_Models/LongCat/text_encoders/umt5_xxl_int8_convrot.safetensors";
    const char *prompt = argc > 2 ? argv[2]
        : "a smiling woman in a red dress, cinematic lighting";
    const char *dump = argc > 3 ? argv[3] : NULL;

    printf("lcatrt M2 UMT5 encoder test\n");
    printf("  model : %s\n  prompt: %s\n", model, prompt);
    if (!lcat_cuda_build_enabled()) {
        printf("SKIP: UMT5 forward requires a CUDA build.\n");
        return 0;
    }

    int32_t ids[512];
    uint8_t mask[512];
    lcat_f32_tensor emb = {0};
    char error[1024];
    clock_t started = clock();

    int ok = lcat_umt5_encode_text(model, prompt, ids, mask, 512,
                                   &emb, error, sizeof(error));
    if (!ok) { printf("FAIL: %s\n", error); return 1; }
    printf("  elapsed: %.2fs\n", (double)(clock() - started) / CLOCKS_PER_SEC);

    int tokens = 0;
    for (int i = 0; i < 512; ++i) if (mask[i]) tokens++;
    printf("  tokens: %d, shape: [%lld,%lld,%lld]\n", tokens,
           (long long)emb.shape[0], (long long)emb.shape[1], (long long)emb.shape[2]);
    int shape_ok = emb.ndim == 3 && emb.shape[0] == 1 &&
                   emb.shape[1] == 512 && emb.shape[2] == 4096;
    int finite = 1, nonzero = 0, padded_zero = 1;
    double ss = 0.0;
    for (int i = 0; i < 512 * 4096; ++i) {
        if (!isfinite(emb.data[i])) { finite = 0; break; }
        ss += (double)emb.data[i] * emb.data[i];
        if (fabsf(emb.data[i]) > 1e-6f) nonzero++;
    }
    for (int i = 0; i < 512; ++i) {
        if (mask[i]) continue;
        for (int d = 0; d < 4096; ++d)
            if (emb.data[(size_t)i * 4096 + d] != 0.0f) { padded_zero = 0; break; }
        if (!padded_zero) break;
    }
    printf("  first values: %.6f %.6f %.6f\n", emb.data[0], emb.data[1], emb.data[2]);
    printf("  embedding RMS: %.6f, nonzero values: %d\n",
           sqrt(ss / (512.0 * 4096.0)), nonzero);

    if (dump) {
        FILE *f = fopen(dump, "wb");
        if (f) { fwrite(emb.data, sizeof(float), (size_t)512 * 4096, f); fclose(f); }
        printf("  dumped: %s\n", dump);
    }

    lcat_f32_free(&emb);
    int ok_all = shape_ok && finite && nonzero > 0 && padded_zero;
    printf("\n%s\n", ok_all ? "ALL PASS" : "FAILED");
    return ok_all ? 0 : 1;
}
