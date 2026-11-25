/* GPU/CPU numerical alignment tests for lcat_cuda.cu.
 *
 * On a CUDA build with a visible device this verifies every GPU primitive
 * against the M1 CPU reference. On CPU-only builds it reports SKIP and exits
 * successfully so existing Windows/MinGW and Linux/WSL pipelines stay green.
 */
#include "lcat_cuda.h"
#include "lcat_tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static unsigned int seed = 123456789u;

static void check(int cond, const char *what) {
    printf("  [%s] %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) failures++;
}

static float rnd(void) {
    seed = seed * 1664525u + 1013904223u;
    return (float)(((seed >> 8) & 0xffffu) / 32768.0 - 1.0);
}

static int close_enough(float got, float ref) {
    float tol = 2e-4f + 2e-3f * fabsf(ref);
    return fabsf(got - ref) <= tol;
}

static double max_error(const float *got, const float *ref, size_t n) {
    double e = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = fabs((double)got[i] - (double)ref[i]);
        if (d > e) e = d;
    }
    return e;
}

static int all_close(const float *got, const float *ref, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!close_enough(got[i], ref[i])) return 0;
    return 1;
}

static void test_convrot(void) {
    printf("=== CUDA ConvRot dequantise ===\n");
    const uint64_t rows = 4, cols = 512;
    int8_t *q = (int8_t *)malloc((size_t)(rows * cols));
    float *scales = (float *)malloc((size_t)rows * sizeof(float));
    float *cpu = (float *)malloc((size_t)(rows * cols) * sizeof(float));
    float *gpu = (float *)malloc((size_t)(rows * cols) * sizeof(float));
    if (!q || !scales || !cpu || !gpu) { check(0, "alloc"); goto done; }
    for (size_t i = 0; i < rows * cols; ++i) q[i] = (int8_t)(rnd() * 127.0f);
    for (uint64_t i = 0; i < rows; ++i) scales[i] = 0.05f + 0.1f * (float)i;

    int ok_cpu = lcat_convrot_dequantize(q, scales, rows, cols, cpu);
    int ok_gpu = lcat_cuda_convrot_dequantize(q, scales, rows, cols, gpu);
    check(ok_cpu && ok_gpu, "CPU and GPU dequant calls succeed");
    if (ok_cpu && ok_gpu) {
        double err = max_error(gpu, cpu, (size_t)(rows * cols));
        printf("  max abs error: %.3g\n", err);
        check(err < 1e-3, "GPU dequant matches CPU");
    } else {
        printf("  cuda error: %s\n", lcat_cuda_last_error());
    }
done:
    free(q); free(scales); free(cpu); free(gpu);
}

static void test_matmul(void) {
    printf("=== CUDA matmul F32 ===\n");
    const int64_t m = 48, k = 96, n = 64;
    lcat_f32_tensor a = {0}, b = {0}, cpu = {0}, gpu = {0};
    a.ndim = b.ndim = 2;
    a.shape[0] = m; a.shape[1] = k;
    b.shape[0] = k; b.shape[1] = n;
    a.data = (float *)malloc((size_t)(m * k) * sizeof(float));
    b.data = (float *)malloc((size_t)(k * n) * sizeof(float));
    if (!a.data || !b.data) { check(0, "alloc"); goto done; }
    for (int i = 0; i < m * k; ++i) a.data[i] = rnd();
    for (int i = 0; i < k * n; ++i) b.data[i] = rnd();

    int ok_cpu = lcat_op_matmul_f32(&a, &b, &cpu);
    int ok_gpu = lcat_cuda_matmul_f32(&a, &b, &gpu);
    check(ok_cpu && ok_gpu, "CPU and GPU matmul calls succeed");
    if (ok_cpu && ok_gpu) {
        double err = max_error(gpu.data, cpu.data, (size_t)(m * n));
        printf("  max abs error: %.3g\n", err);
        check(all_close(gpu.data, cpu.data, (size_t)(m * n)), "GPU matmul matches CPU");
    } else {
        printf("  cuda error: %s\n", lcat_cuda_last_error());
    }
done:
    free(a.data); free(b.data);
    lcat_f32_free(&cpu); lcat_f32_free(&gpu);
}

static void test_rmsnorm(void) {
    printf("=== CUDA RMSNorm F32 ===\n");
    const int64_t rows = 8, dim = 256;
    lcat_f32_tensor x = {0}, cpu = {0}, gpu = {0};
    float *gain = (float *)malloc((size_t)dim * sizeof(float));
    x.ndim = 2; x.shape[0] = rows; x.shape[1] = dim;
    x.data = (float *)malloc((size_t)(rows * dim) * sizeof(float));
    if (!x.data || !gain) { check(0, "alloc"); free(gain); goto done; }
    for (int i = 0; i < rows * dim; ++i) x.data[i] = rnd() * 2.0f;
    for (int i = 0; i < dim; ++i) gain[i] = 0.5f + rnd() * 0.5f;

    int ok_cpu = lcat_op_rmsnorm_f32(&x, gain, &cpu);
    int ok_gpu = lcat_cuda_rmsnorm_f32(&x, gain, &gpu);
    check(ok_cpu && ok_gpu, "CPU and GPU RMSNorm calls succeed");
    if (ok_cpu && ok_gpu) {
        double err = max_error(gpu.data, cpu.data, (size_t)(rows * dim));
        printf("  max abs error: %.3g\n", err);
        check(all_close(gpu.data, cpu.data, (size_t)(rows * dim)), "GPU RMSNorm matches CPU");
    } else {
        printf("  cuda error: %s\n", lcat_cuda_last_error());
    }
done:
    free(x.data); free(gain);
    lcat_f32_free(&cpu); lcat_f32_free(&gpu);
}

static void test_rope(void) {
    printf("=== CUDA RoPE F32 ===\n");
    const int64_t rows = 6, dim = 64;
    size_t n = (size_t)(rows * dim);
    float *src_q = (float *)malloc(n * sizeof(float));
    float *src_k = (float *)malloc(n * sizeof(float));
    lcat_f32_tensor cq = {0}, ck = {0}, gq = {0}, gk = {0};
    cq.ndim = ck.ndim = gq.ndim = gk.ndim = 2;
    cq.shape[0] = ck.shape[0] = gq.shape[0] = gk.shape[0] = rows;
    cq.shape[1] = ck.shape[1] = gq.shape[1] = gk.shape[1] = dim;
    cq.data = (float *)malloc(n * sizeof(float));
    ck.data = (float *)malloc(n * sizeof(float));
    gq.data = (float *)malloc(n * sizeof(float));
    gk.data = (float *)malloc(n * sizeof(float));
    if (!src_q || !src_k || !cq.data || !ck.data || !gq.data || !gk.data) {
        check(0, "alloc"); goto done;
    }
    for (size_t i = 0; i < n; ++i) { src_q[i] = rnd(); src_k[i] = rnd(); }
    memcpy(cq.data, src_q, n * sizeof(float));
    memcpy(ck.data, src_k, n * sizeof(float));
    memcpy(gq.data, src_q, n * sizeof(float));
    memcpy(gk.data, src_k, n * sizeof(float));

    int ok_cpu = lcat_op_rope_f32(&cq, &ck, 7, 10000.0f);
    int ok_gpu = lcat_cuda_rope_f32(&gq, &gk, 7, 10000.0f);
    check(ok_cpu && ok_gpu, "CPU and GPU RoPE calls succeed");
    if (ok_cpu && ok_gpu) {
        double err = fmax(max_error(gq.data, cq.data, n), max_error(gk.data, ck.data, n));
        printf("  max abs error: %.3g\n", err);
        check(all_close(gq.data, cq.data, n) && all_close(gk.data, ck.data, n),
              "GPU RoPE matches CPU");
    } else {
        printf("  cuda error: %s\n", lcat_cuda_last_error());
    }
done:
    free(src_q); free(src_k);
    free(cq.data); free(ck.data); free(gq.data); free(gk.data);
}

static void test_swiglu(void) {
    printf("=== CUDA SwiGLU F32 ===\n");
    const int64_t rows = 2, dim = 512;
    lcat_f32_tensor gate = {0}, up = {0}, cpu = {0}, gpu = {0};
    gate.ndim = up.ndim = 2;
    gate.shape[0] = up.shape[0] = rows;
    gate.shape[1] = up.shape[1] = dim;
    gate.data = (float *)malloc((size_t)(rows * dim) * sizeof(float));
    up.data = (float *)malloc((size_t)(rows * dim) * sizeof(float));
    if (!gate.data || !up.data) { check(0, "alloc"); goto done; }
    for (int i = 0; i < rows * dim; ++i) { gate.data[i] = rnd() * 3.0f; up.data[i] = rnd(); }

    int ok_cpu = lcat_op_swiglu_f32(&gate, &up, &cpu);
    int ok_gpu = lcat_cuda_swiglu_f32(&gate, &up, &gpu);
    check(ok_cpu && ok_gpu, "CPU and GPU SwiGLU calls succeed");
    if (ok_cpu && ok_gpu) {
        double err = max_error(gpu.data, cpu.data, (size_t)(rows * dim));
        printf("  max abs error: %.3g\n", err);
        check(all_close(gpu.data, cpu.data, (size_t)(rows * dim)), "GPU SwiGLU matches CPU");
    } else {
        printf("  cuda error: %s\n", lcat_cuda_last_error());
    }
done:
    free(gate.data); free(up.data);
    lcat_f32_free(&cpu); lcat_f32_free(&gpu);
}

static void attention_case(int seq, int kv_seq, int heads, int dim, int causal,
                           const char *label) {
    lcat_f32_tensor q = {0}, k = {0}, v = {0}, cpu = {0}, gpu = {0};
    size_t qn = (size_t)seq * heads * dim;
    size_t kn = (size_t)kv_seq * heads * dim;
    q.ndim = k.ndim = v.ndim = 3;
    q.shape[0] = seq; q.shape[1] = heads; q.shape[2] = dim;
    k.shape[0] = v.shape[0] = kv_seq;
    k.shape[1] = v.shape[1] = heads;
    k.shape[2] = v.shape[2] = dim;
    q.data = (float *)malloc(qn * sizeof(float));
    k.data = (float *)malloc(kn * sizeof(float));
    v.data = (float *)malloc(kn * sizeof(float));
    if (!q.data || !k.data || !v.data) { check(0, "alloc"); goto done; }
    for (size_t i = 0; i < qn; ++i) q.data[i] = rnd();
    for (size_t i = 0; i < kn; ++i) { k.data[i] = rnd(); v.data[i] = rnd(); }

    int ok_cpu = lcat_op_attention_f32(&q, &k, &v, causal, &cpu);
    int ok_gpu = lcat_cuda_attention_f32(&q, &k, &v, causal, &gpu);
    check(ok_cpu && ok_gpu, label);
    if (ok_cpu && ok_gpu) {
        double err = max_error(gpu.data, cpu.data, qn);
        printf("  max abs error: %.3g\n", err);
        check(all_close(gpu.data, cpu.data, qn), "GPU attention matches CPU");
    } else {
        printf("  cuda error: %s\n", lcat_cuda_last_error());
    }
done:
    free(q.data); free(k.data); free(v.data);
    lcat_f32_free(&cpu); lcat_f32_free(&gpu);
}

static void test_attention(void) {
    printf("=== CUDA attention F32 ===\n");
    attention_case(4, 7, 2, 8, 0, "cross-attention calls succeed");
    attention_case(6, 6, 3, 16, 1, "causal attention calls succeed");
}

int main(void) {
    printf("lcatrt CUDA kernel alignment test\n\n");
    if (!lcat_cuda_build_enabled()) {
        printf("SKIP: CUDA kernels are not compiled into this build.\n");
        printf("  %s\n", lcat_cuda_last_error());
        return 0;
    }
    if (!lcat_cuda_runtime_available()) {
        printf("SKIP: CUDA build has no available device.\n");
        printf("  %s\n", lcat_cuda_last_error());
        return 0;
    }
    printf("device: %s (%d visible)\n\n", lcat_cuda_device_name(),
           lcat_cuda_device_count());

    test_convrot();
    test_matmul();
    test_rmsnorm();
    test_rope();
    test_swiglu();
    test_attention();

    printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
