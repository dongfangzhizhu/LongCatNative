/* M8q: standalone cublas bf16 GEMM benchmark to establish the achievable
 * tensor-core throughput on this GPU, independent of the DiT call path. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>

static int env_int(const char *k, int d) {
    const char *v = getenv(k);
    return v && *v ? atoi(v) : d;
}

/* B0: is int8 tensor-core GEMM actually faster than bf16 for our shapes, and
 * by how much?  The plan (§1.4) argues bf16 cannot reach the 98 ms/layer
 * budget, so this probe decides whether route B is worth building.  It uses
 * plain cublasGemmEx with CUDA_R_8I operands and CUBLAS_COMPUTE_32I, i.e. no
 * custom kernel and no per-channel scale epilogue -- those are B1's job. */
static int run_int8(int m, int k, int n, int rep) {
    int8_t *da = NULL, *db = NULL;
    int32_t *dc = NULL;
    cudaMalloc(&da, (size_t)m * k);
    cudaMalloc(&db, (size_t)k * n);
    cudaMalloc(&dc, (size_t)m * n * sizeof(*dc));
    cudaMemset(da, 1, (size_t)m * k);
    cudaMemset(db, 1, (size_t)k * n);
    cublasHandle_t h; cublasCreate(&h);
    const int32_t alpha = 1, beta = 0;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
        &alpha, db, CUDA_R_8I, n, da, CUDA_R_8I, k, &beta, dc, CUDA_R_32I, n,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        printf("int8 m=%d k=%d n=%d -> cublas status %d (not supported)\n",
               m, k, n, (int)st);
        cudaFree(da); cudaFree(db); cudaFree(dc); cublasDestroy(h);
        return 0;
    }
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, 0);
    for (int i = 0; i < rep; ++i)
        cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                     db, CUDA_R_8I, n, da, CUDA_R_8I, k, &beta, dc, CUDA_R_32I, n,
                     CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    double flop = 2.0 * m * k * (double)n;
    printf("int8 m=%d k=%d n=%d  mean=%.2f ms  %.1f TOPS\n",
           m, k, n, ms / rep, flop / (ms / rep) / 1e9);
    cudaFree(da); cudaFree(db); cudaFree(dc); cublasDestroy(h);
    return 1;
}

/* B0b: fp16 tensor cores.  mode 1 = fp16 in, f32 out, FAST_16F compute (no
 * output cast needed by the caller); mode 2 = fp16 in/out with 16F compute
 * (the absolute peak, needs a cast kernel afterwards). */
static int run_fp16(int m, int k, int n, int rep, int mode) {
    uint16_t *da = NULL, *db = NULL, *dc16 = NULL;
    float *dc32 = NULL;
    cudaMalloc(&da, (size_t)m * k * sizeof(uint16_t));
    cudaMalloc(&db, (size_t)k * n * sizeof(uint16_t));
    if (mode == 1) cudaMalloc(&dc32, (size_t)m * n * sizeof(float));
    else cudaMalloc(&dc16, (size_t)m * n * sizeof(uint16_t));
    cudaMemset(da, 0x3c, (size_t)m * k * sizeof(uint16_t));
    cudaMemset(db, 0x3c, (size_t)k * n * sizeof(uint16_t));
    cublasHandle_t h; cublasCreate(&h);
    const float alpha = 1.0f, beta = 0.0f;
    cublasComputeType_t ct = mode == 1 ? CUBLAS_COMPUTE_32F_FAST_16F
                                       : CUBLAS_COMPUTE_16F;
    cudaDataType_t cdt = mode == 1 ? CUDA_R_32F : CUDA_R_16F;
    void *cptr = mode == 1 ? (void *)dc32 : (void *)dc16;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
        &alpha, db, CUDA_R_16F, n, da, CUDA_R_16F, k, &beta, cptr, cdt, n,
        ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        printf("fp16 mode=%d m=%d k=%d n=%d -> status %d\n", mode, m, k, n, (int)st);
        cudaFree(da); cudaFree(db); cudaFree(dc16); cudaFree(dc32);
        cublasDestroy(h);
        return 0;
    }
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, 0);
    for (int i = 0; i < rep; ++i)
        cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                     db, CUDA_R_16F, n, da, CUDA_R_16F, k, &beta, cptr, cdt, n,
                     ct, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess)
        printf("fp16 mode=%d launch error: %s\n", mode, cudaGetErrorString(le));
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    double flop = 2.0 * m * k * (double)n;
    printf("fp16 mode=%d m=%d k=%d n=%d  mean=%.2f ms  %.1f TFLOPS\n",
           mode, m, k, n, ms / rep, flop / (ms / rep) / 1e9);
    cudaFree(da); cudaFree(db); cudaFree(dc16); cudaFree(dc32);
    cublasDestroy(h);
    return 1;
}

/* M8x: fp8 tensor cores.  Ada (sm_89) has 2x the bf16 rate for E4M3/E5M2, and
 * unlike int8 -- which cuBLAS only drove at 26% of peak on this card -- fp8 is
 * what the library's fast paths are tuned for.  This probe decides whether a
 * W8A8-fp8 DiT path is worth building, before any kernel work.  alpha/beta are
 * left at 1/0: per-tensor scaling is the caller's epilogue and does not change
 * the tensor-core rate. */
static int run_fp8(int m, int k, int n, int rep, int e5m2) {
    void *da = NULL, *db = NULL;
    float *dc = NULL;
    cudaMalloc(&da, (size_t)m * k);
    cudaMalloc(&db, (size_t)k * n);
    cudaMalloc(&dc, (size_t)m * n * sizeof(float));
    cudaMemset(da, 0x3c, (size_t)m * k);
    cudaMemset(db, 0x3c, (size_t)k * n);
    cublasHandle_t h; cublasCreate(&h);
    const float alpha = 1.0f, beta = 0.0f;
    cudaDataType_t t = e5m2 ? CUDA_R_8F_E5M2 : CUDA_R_8F_E4M3;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
        &alpha, db, t, n, da, t, k, &beta, dc, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        printf("fp8 %s m=%d k=%d n=%d -> cublas status %d (unsupported)\n",
               e5m2 ? "e5m2" : "e4m3", m, k, n, (int)st);
        cudaFree(da); cudaFree(db); cudaFree(dc); cublasDestroy(h);
        return 0;
    }
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, 0);
    for (int i = 0; i < rep; ++i)
        cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                     db, t, n, da, t, k, &beta, dc, CUDA_R_32F, n,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
    cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) printf("fp8 launch error: %s\n", cudaGetErrorString(le));
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    double flop = 2.0 * m * k * (double)n;
    printf("fp8 %s m=%d k=%d n=%d  mean=%.2f ms  %.1f TFLOPS\n",
           e5m2 ? "e5m2" : "e4m3", m, k, n, ms / rep, flop / (ms / rep) / 1e9);
    cudaFree(da); cudaFree(db); cudaFree(dc); cublasDestroy(h);
    return 1;
}

int main(void) {
    int m = env_int("GB_M", 8192), k = env_int("GB_K", 4096),
        n = env_int("GB_N", 11008), rep = env_int("GB_REP", 5);
    if (getenv("GB_FP16")) {
        int mode = atoi(getenv("GB_FP16"));
        run_fp16(8192, k, n, rep, mode);
        run_fp16(37440, k, n, rep, mode);
        run_fp16(512, k, n, rep, mode);
        run_fp16(8192, n, 4096, rep, mode);
        return 0;
    }
    if (getenv("GB_FP8")) {
        int e5 = atoi(getenv("GB_FP8")) == 2;
        run_fp8(8192, k, n, rep, e5);
        run_fp8(37440, k, n, rep, e5);
        run_fp8(512, k, n, rep, e5);
        run_fp8(8192, n, 4096, rep, e5);
        return 0;
    }
    if (getenv("GB_INT8")) {
        /* FFN (full and chunked) + cond-stream width, which is where route B
         * would be applied first. */
        run_int8(m, k, n, rep);
        run_int8(37440, k, n, rep);
        run_int8(512, k, n, rep);
        run_int8(m, n, 4096, rep);
        return 0;
    }
    const char *cts = getenv("GB_CT");
    cublasComputeType_t ct = CUBLAS_COMPUTE_32F;
    if (cts && !strcmp(cts, "fast16bf")) ct = CUBLAS_COMPUTE_32F_FAST_16BF;
    /* B0b: fp16 operands with fp16 accumulate.  On Ada this doubles the tensor
     * core rate versus bf16 with fp32 accumulate (330 vs 165 TFLOPS), which is
     * what a torch-autocast reference implementation gets for free. */
    if (cts && !strcmp(cts, "16f")) ct = CUBLAS_COMPUTE_16F;
    printf("gemm bench m=%d k=%d n=%d rep=%d ct=%s\n", m, k, n, rep,
           cts ? cts : "32F");

    uint16_t *da = NULL, *db = NULL;
    float *dc = NULL;
    cudaMalloc(&da, (size_t)m * k * sizeof(*da));
    cudaMalloc(&db, (size_t)k * n * sizeof(*db));
    cudaMalloc(&dc, (size_t)m * n * sizeof(*dc));
    cudaMemset(da, 0x3f80, (size_t)m * k * sizeof(*da));
    cudaMemset(db, 0x3f80, (size_t)k * n * sizeof(*db));

    cublasHandle_t h; cublasCreate(&h);
    const float alpha = 1.0f, beta = 0.0f;
    /* warmup */
    cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                 db, CUDA_R_16BF, n, da, CUDA_R_16BF, k,
                 &beta, dc, CUDA_R_32F, n, ct, CUBLAS_GEMM_DEFAULT);
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const int percall = getenv("GB_PERCALL") != NULL;
    float ms = 0;
    if (!percall) {
        cudaEventRecord(e0, 0);
        for (int i = 0; i < rep; ++i)
            cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                         db, CUDA_R_16BF, n, da, CUDA_R_16BF, k,
                         &beta, dc, CUDA_R_32F, n, ct, CUBLAS_GEMM_DEFAULT);
        cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1);
    } else {
        for (int i = 0; i < rep; ++i) {
            cudaEventRecord(e0, 0);
            cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                         db, CUDA_R_16BF, n, da, CUDA_R_16BF, k,
                         &beta, dc, CUDA_R_32F, n, ct, CUBLAS_GEMM_DEFAULT);
            cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
            float one = 0; cudaEventElapsedTime(&one, e0, e1); ms += one;
        }
    }
    double flop = 2.0 * m * k * (double)n;
    printf("total=%.1f ms mean=%.2f ms  %.1f TFLOPS\n", ms, ms / rep,
           flop / (ms / rep) / 1e9);

    /* M8q: strided batched QK-shaped GEMM, matching the attention core. */
    if (getenv("GB_BATCH")) {
        int qm = env_int("GB_QM", 2048), heads = env_int("GB_HEADS", 32);
        int dim = env_int("GB_DIM", 128);
        int cols = qm < n % qm ? qm : qm;  /* tile width for K */
        (void)cols;
        /* K tile: [heads, cols, dim], Q tile: [heads, rows, dim];
         * C = K * Q^T = [heads, cols, rows] (col-major m=cols,n=rows,k=dim). */
        int rows = qm, kc = dim;
        size_t tile = (size_t)heads * qm * dim;
        uint16_t *dk = NULL, *dq = NULL;
        float *ds = NULL;
        cudaMalloc(&dk, tile * sizeof(*dk));
        cudaMalloc(&dq, tile * sizeof(*dq));
        cudaMalloc(&ds, (size_t)heads * qm * qm * sizeof(*ds));
        cudaMemset(dk, 0x3f80, tile * sizeof(*dk));
        cudaMemset(dq, 0x3f80, tile * sizeof(*dq));
        long long sa = (long long)qm * dim, sb = sa;
        cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
            rows, rows, kc, &alpha,
            dk, CUDA_R_16BF, kc, sa, dq, CUDA_R_16BF, kc, sb,
            &beta, ds, CUDA_R_32F, rows, (long long)rows * rows, heads,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cudaDeviceSynchronize();
        cudaEventRecord(e0, 0);
        for (int i = 0; i < rep; ++i)
            cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                rows, rows, kc, &alpha,
                dk, CUDA_R_16BF, kc, sa, dq, CUDA_R_16BF, kc, sb,
                &beta, ds, CUDA_R_32F, rows, (long long)rows * rows, heads,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
        float bms = 0; cudaEventElapsedTime(&bms, e0, e1);
        double bflop = 2.0 * heads * rows * rows * kc;
        printf("strided batched heads=%d rows=%d k=%d mean=%.2f ms  %.1f TFLOPS\n",
               heads, rows, kc, bms / rep, bflop / (bms / rep) / 1e9);
        cudaFree(dk); cudaFree(dq); cudaFree(ds);
    }

    cudaFree(da); cudaFree(db); cudaFree(dc); cublasDestroy(h);
    return 0;
}
