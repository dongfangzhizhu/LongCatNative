/* M8k diagnostic: isolate the cost of M8j's per-matrix device dequant.
 *
 * M8j's load_dev_weight_bf16() calls lcat_cuda_convrot_dequantize_bf16(),
 * which for every one of the 11 big DiT matrices does:
 *   cudaMalloc(I8) + H2D + cudaMalloc(scales) + H2D
 *   + cudaMalloc(bf16 out) + butterfly kernel + cudaFree(I8/scales)
 * At 48 layers x 8 steps that is ~4200 cudaMalloc/cudaFree pairs.
 * This benchmark compares that path against a preallocated staging buffer
 * where only the H2D copies and the kernel remain. */
#include "lcat_cuda.h"
#include "lcat_tensor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1]
        : "C:/AI_Models/LongCat/diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors";
    int reps = argc > 2 ? atoi(argv[2]) : 3;
    if (reps < 1) reps = 1;
    printf("lcatrt M8k device-dequant staging benchmark\n  model: %s\n  reps: %d\n",
           model, reps);
    if (!lcat_cuda_build_enabled()) {
        printf("SKIP: requires a CUDA build.\n");
        return 0;
    }

    lcat_st_header h;
    char err[512] = {0};
    if (!lcat_st_open(model, &h, err, sizeof(err))) {
        printf("FAIL open model: %s\n", err); return 1;
    }

    static const char *const names[] = {
        "blocks.0.self_attn.q.weight", "blocks.0.self_attn.k.weight",
        "blocks.0.self_attn.v.weight", "blocks.0.self_attn.o.weight",
        "blocks.0.cross_attn.q.weight", "blocks.0.cross_attn.k.weight",
        "blocks.0.cross_attn.v.weight", "blocks.0.cross_attn.o.weight",
        "blocks.0.ffn.w1.weight", "blocks.0.ffn.w2.weight", "blocks.0.ffn.w3.weight"
    };
    const int n = (int)(sizeof(names) / sizeof(names[0]));
    uint8_t *q[11] = {0}; float *sc[11] = {0};
    uint64_t rows[11] = {0}, cols[11] = {0};
    size_t max_q = 0, max_sc = 0;

    for (int i = 0; i < n; ++i) {
        const lcat_st_tensor *t = lcat_st_find(&h, names[i]);
        if (!t || t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2) {
            printf("FAIL tensor %s\n", names[i]); return 1;
        }
        rows[i] = t->shape[0]; cols[i] = t->shape[1];
        char sn[512]; snprintf(sn, sizeof(sn), "%s_scale", names[i]);
        size_t qn = 0, snb = 0;
        uint8_t *sc_raw = NULL;
        if (!lcat_st_read_bytes(&h, names[i], &q[i], &qn, err, sizeof(err)) ||
            !lcat_st_read_bytes(&h, sn, &sc_raw, &snb, err, sizeof(err))) {
            printf("FAIL read %s: %s\n", names[i], err); return 1;
        }
        sc[i] = (float *)sc_raw;
        if (qn > max_q) max_q = qn;
        if (snb > max_sc) max_sc = snb;
    }
    printf("  weights: %d, max I8 %.1f MB, max scale %.1f KB\n",
           n, max_q / 1e6, max_sc / 1e3);

    /* Path A: M8j current -- one cudaMalloc set + free per matrix. */
    double tA = now_ms();
    for (int r = 0; r < reps; ++r) {
        for (int i = 0; i < n; ++i) {
            void *out = NULL;
            if (!lcat_cuda_convrot_dequantize_bf16((const int8_t *)q[i], sc[i],
                    rows[i], cols[i], 1, &out) || !out) {
                printf("FAIL path A dequant %s: %s\n", names[i], lcat_cuda_last_error());
                return 1;
            }
            lcat_cuda_free_device((float *)out);
        }
    }
    double msA = now_ms() - tA;

    /* Path B: preallocated I8/scales staging AND bf16 outputs; only H2D +
     * kernel per matrix.  This is the layout used by the forward's M8k pool. */
    float *d_q = (float *)lcat_cuda_dev_alloc_bytes(max_q);
    float *d_sc = lcat_cuda_dev_alloc((int64_t)(max_sc / sizeof(float)));
    void *out[11] = {0};
    for (int i = 0; i < n; ++i)
        out[i] = lcat_cuda_dev_alloc_bytes((size_t)(rows[i] * cols[i]) * 2);
    if (!d_q || !d_sc) { printf("FAIL staging alloc\n"); return 1; }
    for (int i = 0; i < n; ++i) {
        if (!out[i]) { printf("FAIL output alloc %s\n", names[i]); return 1; }
    }
    double tB = now_ms();
    for (int r = 0; r < reps; ++r) {
        for (int i = 0; i < n; ++i) {
            int ok = lcat_cuda_dev_upload(d_q, (const float *)q[i],
                         (int64_t)(rows[i] * cols[i] / sizeof(float))) &&
                     lcat_cuda_dev_upload(d_sc, sc[i],
                         (int64_t)(rows[i])) &&
                     lcat_cuda_convrot_dequantize_bf16_into(
                         (const int8_t *)d_q, d_sc, rows[i], cols[i], 1, out[i]);
            if (!ok) {
                printf("FAIL path B dequant %s: %s\n", names[i], lcat_cuda_last_error());
                return 1;
            }
        }
    }
    double msB = now_ms() - tB;

    /* M11g: split path B into its two halves.  "weights 37 ms/layer" was
     * being read as "the butterfly kernel is slow", but path B also contains
     * the H2D of the whole I8 payload, and a pageable copy runs at ~11 GB/s.
     * 270 MB of I8 per layer is 25 ms on its own, so the split has to be
     * measured before anything is rewritten. */
    double tC = now_ms();
    for (int r = 0; r < reps; ++r) {
        for (int i = 0; i < n; ++i) {
            if (!lcat_cuda_dev_upload(d_q, (const float *)q[i],
                                      (int64_t)(rows[i] * cols[i] / sizeof(float))) ||
                !lcat_cuda_dev_upload(d_sc, sc[i], (int64_t)(rows[i]))) {
                printf("FAIL path C upload: %s\n", lcat_cuda_last_error()); return 1;
            }
        }
    }
    double msC = now_ms() - tC;

    double tD = now_ms();
    for (int r = 0; r < reps; ++r) {
        for (int i = 0; i < n; ++i) {
            if (!lcat_cuda_convrot_dequantize_bf16_into(
                    (const int8_t *)d_q, d_sc, rows[i], cols[i], 1, out[i])) {
                printf("FAIL path D kernel: %s\n", lcat_cuda_last_error()); return 1;
            }
        }
    }
    double msD = now_ms() - tD;
    size_t tot_q = 0, tot_bf = 0;
    for (int i = 0; i < n; ++i) { tot_q += rows[i] * cols[i]; tot_bf += rows[i] * cols[i] * 2; }

    for (int i = 0; i < n; ++i) lcat_cuda_free_device((float *)out[i]);
    lcat_cuda_dev_free(d_q); lcat_cuda_dev_free(d_sc);
    for (int i = 0; i < n; ++i) { free(q[i]); free(sc[i]); }
    lcat_st_close(&h);

    printf("  path A (per-matrix malloc): %8.1f ms / %d layers = %.1f ms/layer\n",
           msA, reps, msA / reps);
    printf("  path B (staging pool):      %8.1f ms / %d layers = %.1f ms/layer\n",
           msB, reps, msB / reps);
    printf("  speedup: %.2fx  (saved %.1f ms/layer)\n",
           msB > 0 ? msA / msB : 0.0, (msA - msB) / reps);
    printf("  path C (H2D only):          %8.1f ms / %d layers = %.1f ms/layer"
           "  (%.1f MB I8 -> %.1f GB/s)\n",
           msC, reps, msC / reps, tot_q / 1e6,
           reps ? (double)tot_q * reps / (msC * 1e6) : 0.0);
    printf("  path D (kernel only):       %8.1f ms / %d layers = %.1f ms/layer"
           "  (%.1f MB read + %.1f MB written -> %.1f GB/s)\n",
           msD, reps, msD / reps, tot_q / 1e6, tot_bf / 1e6,
           reps ? (double)(tot_q + tot_bf) * reps / (msD * 1e6) : 0.0);
    printf("\nALL PASS\n");
    return 0;
}
