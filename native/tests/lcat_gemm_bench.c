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

int main(void) {
    int m = env_int("GB_M", 8192), k = env_int("GB_K", 4096),
        n = env_int("GB_N", 11008), rep = env_int("GB_REP", 5);
    const char *cts = getenv("GB_CT");
    cublasComputeType_t ct = CUBLAS_COMPUTE_32F;
    if (cts && !strcmp(cts, "fast16bf")) ct = CUBLAS_COMPUTE_32F_FAST_16BF;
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
