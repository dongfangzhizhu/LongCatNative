/* M8i: device-side ConvRot dequantisation must produce exactly the same bf16
 * weight matrix as the old host dequant -> host transpose -> bf16 upload path.
 * The comparison is done through the real device linear kernel so the bf16
 * bits are exercised, not just a host-side reinterpretation. */
#include "lcat_cuda.h"
#include "lcat_tensor.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill_q(int8_t *p, size_t n, uint32_t seed) {
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        p[i] = (int8_t)(int)((seed >> 24) % 251u) - 125;
    }
}

static void fill_f(float *p, size_t n, uint32_t seed) {
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        p[i] = 0.01f * (float)((int)((seed >> 16) % 2001u) - 1000);
    }
}

int main(void) {
    const int64_t rows = 512, cols = 4096, m = 128;
    printf("lcatrt M8i ConvRot -> bf16 device weight test\n");
    if (!lcat_cuda_build_enabled()) {
        printf("SKIP: requires a CUDA build.\n");
        return 0;
    }
    int8_t *q = (int8_t *)malloc((size_t)rows * cols);
    float *sc = (float *)malloc((size_t)rows * sizeof(float));
    float *deq = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *tr = (float *)malloc((size_t)rows * cols * sizeof(float));
    float *x = (float *)malloc((size_t)m * cols * sizeof(float));
    float *out_ref = (float *)malloc((size_t)m * rows * sizeof(float));
    float *out_new = (float *)malloc((size_t)m * rows * sizeof(float));
    if (!q || !sc || !deq || !tr || !x || !out_ref || !out_new) {
        printf("FAIL host alloc\n"); return 1;
    }
    fill_q(q, (size_t)rows * cols, 12345);
    fill_f(sc, (size_t)rows, 777);
    for (int64_t i = 0; i < rows; ++i) sc[i] = fabsf(sc[i]) + 0.5f;
    fill_f(x, (size_t)m * cols, 991);

    if (!lcat_convrot_dequantize(q, sc, rows, cols, deq)) {
        printf("FAIL host dequant\n"); return 1;
    }
    lcat_f32_tensor deq_t = {0}, tr_t = {0};
    deq_t.ndim = 2; deq_t.shape[0] = rows; deq_t.shape[1] = cols; deq_t.data = deq;
    if (!lcat_f32_transpose(&deq_t, &tr_t) || !tr_t.data) {
        printf("FAIL host transpose\n"); return 1;
    }
    if (tr_t.shape[0] != cols || tr_t.shape[1] != rows) {
        printf("FAIL transpose shape\n"); return 1;
    }
    memcpy(tr, tr_t.data, (size_t)rows * cols * sizeof(float));

    void *w_ref = lcat_cuda_dev_weight_bf16(tr, cols, rows);
    void *w_new = NULL;
    if (!w_ref || !lcat_cuda_convrot_dequantize_bf16(q, sc, rows, cols,
                                                    1, &w_new) || !w_new) {
        printf("FAIL weight upload: %s\n", lcat_cuda_last_error()); return 1;
    }
    float *d_x = lcat_cuda_dev_alloc((size_t)m * cols);
    float *d_ref = lcat_cuda_dev_alloc((size_t)m * rows);
    float *d_new = lcat_cuda_dev_alloc((size_t)m * rows);
    /* lcat_cuda_dev_linear_wbf16 stages x into a caller-owned bf16 scratch. */
    void *d_scratch = lcat_cuda_dev_alloc_bytes((size_t)m * cols * 2);
    if (!d_x || !d_ref || !d_new || !d_scratch) { printf("FAIL device alloc\n"); return 1; }
    if (!lcat_cuda_dev_upload(d_x, x, (size_t)m * cols) ||
        !lcat_cuda_dev_linear_wbf16(d_x, m, cols, w_ref, rows, NULL, d_ref, d_scratch) ||
        !lcat_cuda_dev_linear_wbf16(d_x, m, cols, w_new, rows, NULL, d_new, d_scratch) ||
        !lcat_cuda_dev_download(out_ref, d_ref, (size_t)m * rows) ||
        !lcat_cuda_dev_download(out_new, d_new, (size_t)m * rows) ||
        !lcat_cuda_dev_sync()) {
        printf("FAIL device path: %s\n", lcat_cuda_last_error()); return 1;
    }

    double max_abs = 0.0;
    for (size_t i = 0; i < (size_t)m * rows; ++i) {
        double d = fabs((double)out_ref[i] - (double)out_new[i]);
        if (d > max_abs) max_abs = d;
    }
    printf("  linear output max abs diff = %.6e (expect 0)\n", max_abs);
    int pass = max_abs == 0.0;
    printf("\n%s\n", pass ? "ALL PASS" : "FAILED");

    lcat_cuda_dev_free(d_x); lcat_cuda_dev_free(d_ref); lcat_cuda_dev_free(d_new);
    lcat_cuda_free_device((float *)d_scratch);
    lcat_cuda_free_device((float *)w_ref);
    lcat_cuda_free_device((float *)w_new);
    lcat_f32_free(&tr_t);
    free(q); free(sc); free(deq); free(tr); free(x); free(out_ref); free(out_new);
    return pass ? 0 : 1;
}
