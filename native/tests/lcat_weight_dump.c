/* Diagnostic helper: dump one safetensors tensor as raw F32 (ConvRot-aware).
 * Usage: lcat_weight_dump <model.safetensors> <tensor.name> <out.bin> */
#include "lcat_tensor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <model> <tensor> <out.bin>\n", argv[0]);
        return 2;
    }
    lcat_st_header h;
    char error[512];
    if (!lcat_st_open(argv[1], &h, error, sizeof(error))) {
        fprintf(stderr, "open failed: %s\n", error);
        return 1;
    }
    lcat_f32_tensor t = {0};
    if (!lcat_st_read_f32(&h, argv[2], &t, error, sizeof(error))) {
        fprintf(stderr, "read failed: %s\n", error);
        lcat_st_close(&h);
        return 1;
    }
    size_t n = 1;
    for (int i = 0; i < t.ndim; ++i) n *= (size_t)t.shape[i];
    FILE *f = fopen(argv[3], "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", argv[3]); lcat_f32_free(&t); lcat_st_close(&h); return 1; }
    fwrite(t.data, sizeof(float), n, f);
    fclose(f);
    printf("dumped %s [%lld,%lld] %zu floats to %s\n", argv[2],
           (long long)t.shape[0], (long long)(t.ndim > 1 ? t.shape[1] : 1), n, argv[3]);
    lcat_f32_free(&t);
    lcat_st_close(&h);
    return 0;
}
