/* M8q: standalone cublas bf16 GEMM benchmark to establish the achievable
 * tensor-core throughput on this GPU, independent of the DiT call path. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <stdint.h>
#include "lcat_cuda.h"
#ifdef _WIN32
#include <windows.h>
#endif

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
    /* CUBLAS_COMPUTE_16F takes __half alpha/beta; passing float* there is
     * undefined behaviour and made the earlier mode-2 numbers meaningless
     * (3883 "TFLOPS" is 12x the card's peak, i.e. the GEMM never ran). */
    const float alpha_f = 1.0f, beta_f = 0.0f;
    /* fp16 bit patterns: 1.0 = 0x3C00, 0.0 = 0x0000.  Avoids depending on
     * cuda_fp16.h, which does not expose __half to this C translation unit. */
    const uint16_t alpha_h = 0x3C00u, beta_h = 0x0000u;
    const void *ap = mode == 1 ? (const void *)&alpha_f : (const void *)&alpha_h;
    const void *bp = mode == 1 ? (const void *)&beta_f : (const void *)&beta_h;
    cublasComputeType_t ct = mode == 1 ? CUBLAS_COMPUTE_32F_FAST_16F
                                       : CUBLAS_COMPUTE_16F;
    cudaDataType_t cdt = mode == 1 ? CUDA_R_32F : CUDA_R_16F;
    void *cptr = mode == 1 ? (void *)dc32 : (void *)dc16;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
        ap, db, CUDA_R_16F, n, da, CUDA_R_16F, k, bp, cptr, cdt, n,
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
        cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, ap,
                     db, CUDA_R_16F, n, da, CUDA_R_16F, k, bp, cptr, cdt, n,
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

/* M9h: every DiT projection runs m=35880, k=4096, n=4096 through
 * lcat_cuda_dev_linear_wbf16, i.e. a bf16 GEMM with an fp32 accumulator and
 * CUBLAS_GEMM_DEFAULT -- cuBLAS's own heuristic.  The layer profiler puts the
 * four self-attention projections at ~55 ms, 88 TFLOPS against a 165 TFLOPS
 * bf16 peak, so the question is whether the heuristic is the thing leaving
 * 47% on the table or whether the shape simply cannot do better.
 *
 * This sweeps every algorithm cuBLAS exposes for that exact shape with the
 * exact operand types and layout the engine uses, then repeats the sweep with
 * n=12288 to see what a fused q/k/v projection would buy.  GB_ALGO_CAST=1
 * prepends the fp32->bf16 cast of the activation, so the numbers are directly
 * comparable to the profiler's. */
static int run_algo(int m, int k, int n, int rep, int with_cast) {
    float *da = NULL;
    void *dcast = NULL, *db = NULL, *dc = NULL;
    if (cudaMalloc((void **)&da, (size_t)m * k * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dcast, (size_t)m * k * 2) != cudaSuccess ||
        cudaMalloc(&db, (size_t)k * n * 2) != cudaSuccess ||
        cudaMalloc(&dc, (size_t)m * n * sizeof(float)) != cudaSuccess) {
        printf("algo m=%d k=%d n=%d: alloc failed (%s)\n", m, k, n,
               cudaGetErrorString(cudaGetLastError()));
        cudaFree(da); cudaFree(dcast); cudaFree(db); cudaFree(dc);
        return 0;
    }
    cudaMemset(da, 0x3c, (size_t)m * k * sizeof(float));
    cudaMemset(db, 0x3c, (size_t)k * n * 2);
    cublasHandle_t h; cublasCreate(&h);
    const float alpha = 1.0f, beta = 0.0f;
    const double flop = 2.0 * m * k * (double)n;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    static const struct { int v; const char *name; } algos[] = {
        {CUBLAS_GEMM_DEFAULT, "DEFAULT"},
        {CUBLAS_GEMM_DEFAULT_TENSOR_OP, "TENSOR_OP"},
        {CUBLAS_GEMM_ALGO0, "ALGO0"},  {CUBLAS_GEMM_ALGO1, "ALGO1"},
        {CUBLAS_GEMM_ALGO2, "ALGO2"},  {CUBLAS_GEMM_ALGO3, "ALGO3"},
        {CUBLAS_GEMM_ALGO4, "ALGO4"},  {CUBLAS_GEMM_ALGO5, "ALGO5"},
        {CUBLAS_GEMM_ALGO6, "ALGO6"},  {CUBLAS_GEMM_ALGO7, "ALGO7"},
        {CUBLAS_GEMM_ALGO8, "ALGO8"},  {CUBLAS_GEMM_ALGO9, "ALGO9"},
        {CUBLAS_GEMM_ALGO10, "ALGO10"}, {CUBLAS_GEMM_ALGO11, "ALGO11"},
        {CUBLAS_GEMM_ALGO12, "ALGO12"}, {CUBLAS_GEMM_ALGO13, "ALGO13"},
        {CUBLAS_GEMM_ALGO14, "ALGO14"}, {CUBLAS_GEMM_ALGO15, "ALGO15"},
        {CUBLAS_GEMM_ALGO16, "ALGO16"}, {CUBLAS_GEMM_ALGO17, "ALGO17"},
        {CUBLAS_GEMM_ALGO18, "ALGO18"}, {CUBLAS_GEMM_ALGO19, "ALGO19"},
        {CUBLAS_GEMM_ALGO20, "ALGO20"}, {CUBLAS_GEMM_ALGO21, "ALGO21"},
        {CUBLAS_GEMM_ALGO22, "ALGO22"}, {CUBLAS_GEMM_ALGO23, "ALGO23"},
        /* DEFAULT again, measured last: if this matches the first DEFAULT the
         * difference is a residual clock ramp, if it matches the plateau the
         * heuristic really is picking a slower kernel. */
        {CUBLAS_GEMM_DEFAULT, "DEFAULT_2"}
    };
    const int nalgo = (int)(sizeof(algos) / sizeof(algos[0]));
    double best_ms = 1e30;
    const char *best_name = "-";
    printf("algo sweep m=%d k=%d n=%d rep=%d cast=%d  (%.3f TFLOP/call)\n",
           m, k, n, rep, with_cast, flop / 1e12);
    /* Warm-up pass over EVERY candidate before timing any of them.
     *
     * Without this the first candidate is measured while the card is still
     * ramping its clocks, and it comes out 5-7% slow -- which reads exactly
     * like a real algorithmic difference.  The tell was a monotone decreasing
     * sequence across the first three candidates followed by a flat plateau
     * (7.40, 7.21, 6.94, 6.97, 6.98).  In situ, after a full forward, DEFAULT
     * measured 6.93 ms, i.e. the plateau.  Never compare candidates cold. */
    for (int i = 0; i < nalgo; ++i)
        cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                     db, CUDA_R_16BF, n, dcast, CUDA_R_16BF, k,
                     &beta, dc, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                     (cublasGemmAlgo_t)algos[i].v);
    cudaDeviceSynchronize();
    for (int i = 0; i < nalgo; ++i) {
        /* Same call the engine makes, only the trailing algo differs. */
        cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
            &alpha, db, CUDA_R_16BF, n, dcast, CUDA_R_16BF, k,
            &beta, dc, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
            (cublasGemmAlgo_t)algos[i].v);
        if (st != CUBLAS_STATUS_SUCCESS) {
            cudaGetLastError();
            printf("  %-9s unsupported (%d)\n", algos[i].name, (int)st);
            continue;
        }
        cudaDeviceSynchronize();
        cudaEventRecord(e0, 0);
        for (int r = 0; r < rep; ++r) {
            if (with_cast)
                lcat_cuda_dev_cast_bf16(dcast, da, (size_t)m * k);
            cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                         db, CUDA_R_16BF, n, dcast, CUDA_R_16BF, k,
                         &beta, dc, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                         (cublasGemmAlgo_t)algos[i].v);
        }
        cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        const double per = ms / rep;
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
            printf("  %-9s launch error: %s\n", algos[i].name,
                   cudaGetErrorString(le));
            continue;
        }
        if (per < best_ms) { best_ms = per; best_name = algos[i].name; }
        printf("  %-9s %7.2f ms  %6.1f TFLOPS\n", algos[i].name, per,
               flop / per / 1e9);
    }
    printf("algo sweep best = %s at %.2f ms (%.1f TFLOPS)\n", best_name, best_ms,
           flop / best_ms / 1e9);
    cudaFree(da); cudaFree(dcast); cudaFree(db); cudaFree(dc);
    cublasDestroy(h); cudaEventDestroy(e0); cudaEventDestroy(e1);
    return 1;
}

/* M9h: cuBLASLt for the same shape.  Two questions at once:
 *
 *  (a) does Lt's heuristic land on the ALGO3..23 kernel family that the raw
 *      cublasGemmEx heuristic misses by 6% (7.41 -> 6.94 ms at n=4096), and
 *  (b) can the bias add ride along as an epilogue, which would delete a
 *      whole m*n fp32 read-modify-write per projection -- 147M elements,
 *      ~0.7 ms each, four of them per layer.
 *
 * The layouts mirror the engine exactly: C^T[n,m] = w^T[n,k] * x^T[k,m] with
 * `w` a row-major [k,n] bf16 buffer read as column-major [n,k] ld=n, and `x`
 * a row-major [m,k] bf16 buffer read as column-major [k,m] ld=k. */
static int run_lt(int m, int k, int n, int rep, int with_bias) {
    void *db = NULL, *da = NULL, *dws = NULL;
    float *dc = NULL, *dbias = NULL;
    if (cudaMalloc(&db, (size_t)k * n * 2) != cudaSuccess ||
        cudaMalloc(&da, (size_t)m * k * 2) != cudaSuccess ||
        cudaMalloc((void **)&dc, (size_t)m * n * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&dbias, (size_t)n * sizeof(float)) != cudaSuccess) {
        printf("lt: alloc failed\n");
        cudaFree(db); cudaFree(da); cudaFree(dc); cudaFree(dbias);
        return 0;
    }
    cudaMemset(db, 0x3c, (size_t)k * n * 2);
    cudaMemset(da, 0x3c, (size_t)m * k * 2);
    cudaMemset(dbias, 0, (size_t)n * sizeof(float));

    cublasLtHandle_t lt = NULL;
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
        printf("lt: handle create failed\n");
        cudaFree(db); cudaFree(da); cudaFree(dc); cudaFree(dbias);
        return 0;
    }
    cublasLtMatmulDesc_t op = NULL;
    cublasLtMatrixLayout_t Ad = NULL, Bd = NULL, Cd = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    const cublasOperation_t nn = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &nn, sizeof(nn));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &nn, sizeof(nn));
    if (with_bias) {
        const cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                       &dbias, sizeof(dbias));
    }
    cublasLtMatrixLayoutCreate(&Ad, CUDA_R_16BF, n, k, n);
    cublasLtMatrixLayoutCreate(&Bd, CUDA_R_16BF, k, m, k);
    cublasLtMatrixLayoutCreate(&Cd, CUDA_R_32F, n, m, n);
    cublasLtMatmulPreferenceCreate(&pref);
    /* The kernels that win here are split-k/stream-k; they need workspace. */
    const size_t ws_bytes = 128u << 20;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &ws_bytes, sizeof(ws_bytes));
    cudaMalloc(&dws, ws_bytes);
    cublasLtMatmulHeuristicResult_t heur;
    int nret = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, op, Ad, Bd, Cd, Cd,
                                                       pref, 1, &heur, &nret);
    if (st != CUBLAS_STATUS_SUCCESS || nret < 1) {
        printf("lt: no heuristic (status %d, n=%d)\n", (int)st, nret);
        goto done;
    }
    /* cublasLtMatmulAlgo_t is opaque, so identify the pick by its tunables. */
    {
        uint32_t tile = 0, stages = 0, splitk = 0, red = 0;
        size_t got = 0;
        cublasLtMatmulAlgoConfigGetAttribute(&heur.algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                            &tile, sizeof(tile), &got);
        cublasLtMatmulAlgoConfigGetAttribute(&heur.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                            &stages, sizeof(stages), &got);
        cublasLtMatmulAlgoConfigGetAttribute(&heur.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                            &splitk, sizeof(splitk), &got);
        cublasLtMatmulAlgoConfigGetAttribute(&heur.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                            &red, sizeof(red), &got);
        printf("lt m=%d k=%d n=%d bias=%d  tile %u stages %u splitk %u red %u  "
               "ws %.1f MB  waves %d\n",
               m, k, n, with_bias, tile, stages, splitk, red,
               heur.workspaceSize / 1048576.0, (int)heur.wavesCount);
    }
    {
        const float alpha = 1.0f, beta = 0.0f;
        const double flop = 2.0 * m * k * (double)n;
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        /* warmup + algo check */
        st = cublasLtMatmul(lt, op, &alpha, db, Ad, da, Bd, &beta, dc, Cd, dc, Cd,
                            &heur.algo, dws, ws_bytes, 0);
        if (st != CUBLAS_STATUS_SUCCESS) {
            printf("lt: matmul failed (%d)\n", (int)st);
            goto done;
        }
        cudaDeviceSynchronize();
        cudaEventRecord(e0, 0);
        for (int r = 0; r < rep; ++r)
            cublasLtMatmul(lt, op, &alpha, db, Ad, da, Bd, &beta, dc, Cd, dc, Cd,
                           &heur.algo, dws, ws_bytes, 0);
        cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        printf("lt m=%d k=%d n=%d bias=%d  %7.2f ms  %6.1f TFLOPS\n",
               m, k, n, with_bias, ms / rep, flop / (ms / rep) / 1e9);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
done:
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd);
    cublasLtMatrixLayoutDestroy(Cd); cublasLtMatmulDescDestroy(op);
    cublasLtDestroy(lt);
    cudaFree(db); cudaFree(da); cudaFree(dc); cudaFree(dbias); cudaFree(dws);
    return 1;
}

/* M8y: how long does the ConvRot -> bf16 dequant kernel actually take?
 *
 * The per-layer profiler attributes 53-57 ms per block to `devdeq`, but that
 * bucket is a sequential wall-clock interval at the start of a block, and the
 * block loop does not synchronise at the end of the previous one -- so it also
 * absorbs whatever GPU work is still in flight.  Time the kernel alone, with
 * one layer's worth of resident weights (4 attention + 3 FFN matrices), and
 * report the achievable bandwidth so the 0.7 ms floor is checkable.
 * LCAT_DIT_WDEQ_T=0 selects the old scattered-store kernel for comparison. */
static int run_deq(int rep) {
    /* M8y: the kernel measures 2.07 ms per layer here, but the layer profiler
     * attributes 34-57 ms per block to the same work.  The difference is the
     * live VRAM: a real forward holds ~21.5 GB of 24 GB.  GB_DEQ_FILL=<MB>
     * pads the card with a dummy allocation so the two states can be compared
     * without running a whole job. */
    void *fill = NULL;
    int fill_mb = env_int("GB_DEQ_FILL", 0);
    if (fill_mb > 0) {
        if (cudaMalloc(&fill, (size_t)fill_mb << 20) != cudaSuccess) {
            printf("deq: fill alloc of %d MB failed: %s\n", fill_mb,
                   cudaGetErrorString(cudaGetLastError()));
            return 0;
        }
        cudaMemset(fill, 0, (size_t)fill_mb << 20);
        size_t fr = 0, tr = 0;
        cudaMemGetInfo(&fr, &tr);
        printf("deq: padded %d MB, free %zu MB / %zu MB\n", fill_mb,
               fr >> 20, tr >> 20);
    }
    static const struct { int rows, cols; } shapes[] = {
        {4096, 4096}, {4096, 4096}, {4096, 4096}, {4096, 4096},
        {11008, 4096}, {4096, 11008}, {11008, 4096}
    };
    const int nshapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    const int maxrows = 11008, maxcols = 11008;
    int8_t *q = NULL;
    float *sc = NULL;
    void *out = NULL;
    if (cudaMalloc((void **)&q, (size_t)maxrows * maxcols) != cudaSuccess ||
        cudaMalloc((void **)&sc, (size_t)maxrows * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&out, (size_t)maxrows * maxcols * 2) != cudaSuccess) {
        printf("deq: alloc failed\n");
        return 0;
    }
    cudaMemset(q, 1, (size_t)maxrows * maxcols);
    cudaMemset(sc, 0, (size_t)maxrows * sizeof(float));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    double total_ms = 0.0;
    size_t total_elems = 0;
    for (int i = 0; i < nshapes; ++i) {
        const int rows = shapes[i].rows, cols = shapes[i].cols;
        cudaEventRecord(e0, 0);
        for (int r = 0; r < rep; ++r) {
            if (!lcat_cuda_convrot_dequantize_bf16_into(q, sc, (uint64_t)rows,
                    (uint64_t)cols, 1, out)) {
                printf("deq %dx%d: %s\n", rows, cols, lcat_cuda_last_error());
                return 0;
            }
        }
        cudaEventRecord(e1, 0);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        const double per = ms / rep;
        const size_t elems = (size_t)rows * cols;
        total_ms += per;
        total_elems += elems;
        /* int8 in + bf16 out, plus the transposed write pattern */
        printf("deq %5dx%-5d  %7.2f ms  in %.1f GB/s  out %.1f GB/s\n",
               rows, cols, per, elems / per / 1e6, (double)elems * 2 / per / 1e6);
    }
    printf("deq layer total %7.2f ms  %zu elems  (floor ~%.2f ms at 900 GB/s)\n",
           total_ms, total_elems, (double)total_elems * 3 / 900e6);
    /* GB_DEQ_CHAIN=1 reproduces the real per-block sequence: three FFN GEMMs
     * followed by the 11 dequant launches, 48 times, with NO synchronisation
     * in between -- exactly how block_two_stream runs when the activation is
     * handed off.  Reports both the CPU-side launch interval (what the layer
     * profiler calls `devdeq`) and the true GPU time of the same kernels. */
    if (env_int("GB_DEQ_CHAIN", 0)) {
        const int m = 8192, k = 4096, n = 11008;
        uint16_t *da = NULL, *db = NULL;
        float *dc = NULL;
        cublasHandle_t h = NULL;
        if (cudaMalloc((void **)&da, (size_t)m * k * 2) != cudaSuccess ||
            cudaMalloc((void **)&db, (size_t)k * n * 2) != cudaSuccess ||
            cudaMalloc((void **)&dc, (size_t)m * n * 4) != cudaSuccess ||
            cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            printf("chain: alloc failed\n");
            return 0;
        }
        cudaMemset(da, 0, (size_t)m * k * 2);
        cudaMemset(db, 0, (size_t)k * n * 2);
        const float one = 1.0f, zero = 0.0f;
        double cpu_ms = 0.0, gpu_ms = 0.0;
        cudaEvent_t c0, c1, d0, d1;
        cudaEventCreate(&c0); cudaEventCreate(&c1);
        cudaEventCreate(&d0); cudaEventCreate(&d1);
        for (int layer = 0; layer < 48; ++layer) {
            for (int g = 0; g < 3; ++g)
                cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one,
                             db, CUDA_R_16BF, n, da, CUDA_R_16BF, k, &zero,
                             dc, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT);
            cudaEventRecord(c0, 0);
            LARGE_INTEGER f, a, b;
            QueryPerformanceFrequency(&f);
            QueryPerformanceCounter(&a);
            for (int i = 0; i < nshapes; ++i)
                lcat_cuda_convrot_dequantize_bf16_into(q, sc,
                    (uint64_t)shapes[i].rows, (uint64_t)shapes[i].cols, 1, out);
            QueryPerformanceCounter(&b);
            const double wall0 =
                (double)(b.QuadPart - a.QuadPart) * 1000.0 / (double)f.QuadPart;
            cudaEventRecord(c1, 0);
            cudaEventSynchronize(c1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, c0, c1);
            cpu_ms += wall0;
            gpu_ms += ms;
        }
        printf("chain 48 blocks: launch interval %.1f ms/block, "
               "GPU time %.1f ms/block\n", cpu_ms / 48.0, gpu_ms / 48.0);
        cudaFree(da); cudaFree(db); cudaFree(dc);
        cublasDestroy(h);
        cudaEventDestroy(c0); cudaEventDestroy(c1);
        cudaEventDestroy(d0); cudaEventDestroy(d1);
    }
    cudaFree(q); cudaFree(sc); cudaFree(out); cudaFree(fill);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return 1;
}

int main(void) {
    int m = env_int("GB_M", 8192), k = env_int("GB_K", 4096),
        n = env_int("GB_N", 11008), rep = env_int("GB_REP", 5);
    if (getenv("GB_DEQ")) return run_deq(env_int("GB_REP", 10)) ? 0 : 1;
    if (getenv("GB_LT")) {
        const int lm = env_int("GB_AM", 35880), lk = env_int("GB_AK", 4096);
        const int ln = env_int("GB_AN", 4096);
        const int lr = env_int("GB_REP", 5);
        run_lt(lm, lk, ln, lr, 0);
        run_lt(lm, lk, ln, lr, 1);
        run_lt(lm, lk, 11008, lr, 0);
        run_lt(lm, lk, 11008, lr, 1);
        return 0;
    }
    if (getenv("GB_ALGO")) {
        const int am = env_int("GB_AM", 35880), ak = env_int("GB_AK", 4096);
        const int an = env_int("GB_AN", 4096);
        const int cast = env_int("GB_ALGO_CAST", 0);
        run_algo(am, ak, an, env_int("GB_REP", 5), cast);
        /* n=12288: the same three q/k/v products as one GEMM, which is what a
         * fused projection would issue. */
        if (env_int("GB_ALGO_FUSED", 1))
            run_algo(am, ak, an * 3, env_int("GB_REP", 5), cast);
        return 0;
    }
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
