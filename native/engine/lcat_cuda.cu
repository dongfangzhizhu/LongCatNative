/* CUDA kernels for the LongCat Python-free engine.
 *
 * This is the first GPU layer: correctness-focused device implementations of
 * the M1 host operators. They are intentionally shaped like lcat_tensor.c so
 * every path can be checked numerically against the CPU reference before the
 * larger DiT/VAE graphs start depending on it. Later milestones can replace
 * individual kernels (e.g. flash attention, CUTLASS GEMM) without changing
 * this C surface.
 */
#include "lcat_cuda.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static char g_last_error[512] = "no CUDA operation has failed";
static char g_device_name[256] = "";
static int  g_device_count = -1;

static int set_cuda_error(const char *op, cudaError_t err) {
    if (err == cudaSuccess) {
        g_last_error[0] = 0;
        strcat(g_last_error, "no CUDA operation has failed");
        return 1;
    }
    snprintf(g_last_error, sizeof(g_last_error), "%s: %s", op,
             cudaGetErrorString(err));
    return 0;
}

#define LCAT_CUDA_CHECK(call)                                                  \
    do {                                                                       \
        cudaError_t lcat_cuda_err__ = (call);                                  \
        if (!set_cuda_error(#call, lcat_cuda_err__)) return 0;                 \
    } while (0)

static int set_error_msg(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(g_last_error, sizeof(g_last_error), fmt, args);
    va_end(args);
    return 0;
}

static cublasHandle_t g_cublas = NULL;

static int set_cublas_error(const char *op, cublasStatus_t status) {
    if (status == CUBLAS_STATUS_SUCCESS) {
        g_last_error[0] = 0;
        strcat(g_last_error, "no CUDA operation has failed");
        return 1;
    }
    snprintf(g_last_error, sizeof(g_last_error), "%s: cuBLAS status %d", op,
             (int)status);
    return 0;
}

static int query_devices(void) {
    if (g_device_count >= 0) return g_device_count;
    cudaError_t err = cudaGetDeviceCount(&g_device_count);
    if (!set_cuda_error("cudaGetDeviceCount", err)) {
        g_device_count = 0;
        return 0;
    }
    if (g_device_count > 0) {
        cudaDeviceProp prop;
        err = cudaGetDeviceProperties(&prop, 0);
        if (set_cuda_error("cudaGetDeviceProperties", err)) {
            snprintf(g_device_name, sizeof(g_device_name), "%s (sm_%d%d, %d SMs)",
                     prop.name, prop.major, prop.minor, prop.multiProcessorCount);
        } else {
            snprintf(g_device_name, sizeof(g_device_name), "CUDA device %d", 0);
        }
    } else {
        g_device_name[0] = 0;
    }
    return g_device_count;
}

int lcat_cuda_build_enabled(void) { return 1; }

int lcat_cuda_runtime_available(void) { return query_devices() > 0; }

int lcat_cuda_device_count(void) { return query_devices(); }

const char *lcat_cuda_device_name(void) {
    query_devices();
    return g_device_name;
}

const char *lcat_cuda_last_error(void) { return g_last_error; }

template <typename T>
static int upload_array(const T *src, size_t count, T **device) {
    *device = NULL;
    if (!src || !count) return 0;
    size_t bytes = count * sizeof(T);
    LCAT_CUDA_CHECK(cudaMalloc((void **)device, bytes));
    cudaError_t err = cudaMemcpy(*device, src, bytes, cudaMemcpyHostToDevice);
    if (!set_cuda_error("cudaMemcpy(HostToDevice)", err)) {
        cudaFree(*device);
        *device = NULL;
        return 0;
    }
    return 1;
}

static int alloc_output(lcat_f32_tensor *out, int ndim, const int64_t *shape,
                        size_t elements) {
    out->data = (float *)malloc(elements * sizeof(float));
    if (!out->data) return 0;
    out->ndim = ndim;
    for (int i = 0; i < ndim && i < 4; ++i) out->shape[i] = shape[i];
    return 1;
}

static int download_output(const float *device, lcat_f32_tensor *out,
                           size_t elements) {
    cudaError_t err = cudaMemcpy(out->data, device, elements * sizeof(float),
                                 cudaMemcpyDeviceToHost);
    return set_cuda_error("cudaMemcpy(DeviceToHost)", err);
}

static int finish_kernel(void) {
    LCAT_CUDA_CHECK(cudaGetLastError());
    LCAT_CUDA_CHECK(cudaDeviceSynchronize());
    return 1;
}

/* ------------------------------------------------------------------------ */
/* INT8 ConvRot dequantisation: y = H256(q * scale / 16)                     */
/* ------------------------------------------------------------------------ */
__global__ void lcat_convrot_dequant_kernel(const int8_t *q, const float *scales,
                                            int columns, int groups, int rows,
                                            int transpose, float *out) {
    __shared__ float block_values[256];
    int tid = threadIdx.x;
    int row = blockIdx.x / groups;
    int group = blockIdx.x - row * groups;
    int offset = row * columns + group * 256;

    block_values[tid] = (float)q[offset + tid] * (scales[row] * 0.0625f);
    __syncthreads();

    const int strides[4] = {1, 4, 16, 64};
    for (int pass = 0; pass < 4; ++pass) {
        int stride = strides[pass];
        int lane = tid % stride;
        int subgroup = tid / (4 * stride);
        int base = subgroup * 4 * stride;
        float x0 = block_values[base + lane];
        float x1 = block_values[base + stride + lane];
        float x2 = block_values[base + 2 * stride + lane];
        float x3 = block_values[base + 3 * stride + lane];
        float sum = (x0 + x1) + (x2 + x3);
        /* Every thread has read its inputs before any thread writes. */
        __syncthreads();
        block_values[base + lane] = sum - 2.0f * x3;
        block_values[base + stride + lane] = sum - 2.0f * x2;
        block_values[base + 2 * stride + lane] = sum - 2.0f * x1;
        block_values[base + 3 * stride + lane] = sum - 2.0f * x0;
        __syncthreads();
    }
    int col = group * 256 + tid;
    size_t index = transpose ? (size_t)col * (size_t)rows + (size_t)row
                             : (size_t)(row * columns + col);
    out[index] = block_values[tid];
}

/* M8i: dequantise ConvRot weights straight to bf16 in the layout the DiT
 * device linear layers consume.  The arithmetic is the same F32 butterfly as
 * lcat_convrot_dequant_kernel; only the final store differs, so the bf16
 * result matches the old host-dequant -> transpose -> bf16 upload path. */
__global__ void lcat_convrot_dequant_bf16_kernel(const int8_t *__restrict__ q,
                                                 const float *__restrict__ scales,
                                                 int columns, int groups, int rows,
                                                 int transpose,
                                                 __nv_bfloat16 *__restrict__ out) {
    __shared__ float block_values[256];
    int tid = threadIdx.x;
    int row = blockIdx.x / groups;
    int group = blockIdx.x - row * groups;
    int offset = row * columns + group * 256;

    block_values[tid] = (float)q[offset + tid] * (scales[row] * 0.0625f);
    __syncthreads();

    const int strides[4] = {1, 4, 16, 64};
    for (int pass = 0; pass < 4; ++pass) {
        int stride = strides[pass];
        int lane = tid % stride;
        int subgroup = tid / (4 * stride);
        int base = subgroup * 4 * stride;
        float x0 = block_values[base + lane];
        float x1 = block_values[base + stride + lane];
        float x2 = block_values[base + 2 * stride + lane];
        float x3 = block_values[base + 3 * stride + lane];
        float sum = (x0 + x1) + (x2 + x3);
        __syncthreads();
        block_values[base + lane] = sum - 2.0f * x3;
        block_values[base + stride + lane] = sum - 2.0f * x2;
        block_values[base + 2 * stride + lane] = sum - 2.0f * x1;
        block_values[base + 3 * stride + lane] = sum - 2.0f * x0;
        __syncthreads();
    }
    int col = group * 256 + tid;
    size_t index = transpose ? (size_t)col * (size_t)rows + (size_t)row
                             : (size_t)(row * columns + col);
    out[index] = __float2bfloat16(block_values[tid]);
}

int lcat_cuda_convrot_dequantize(const int8_t *q, const float *scales,
                                 uint64_t rows, uint64_t columns, float *out) {
    if (!q || !scales || !out || !rows || !columns || (columns % 256)) return 0;
    uint64_t groups64 = columns / 256;
    uint64_t blocks64 = rows * groups64;
    if (groups64 > INT_MAX || blocks64 > INT_MAX) return 0;

    int8_t *d_q = NULL;
    float *d_scales = NULL, *d_out = NULL;
    if (!upload_array(q, (size_t)(rows * columns), &d_q)) return 0;
    if (!upload_array(scales, (size_t)rows, &d_scales)) goto cleanup;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_out, (size_t)(rows * columns * sizeof(float))));

    lcat_convrot_dequant_kernel<<<(int)blocks64, 256>>>(
        d_q, d_scales, (int)columns, (int)groups64, (int)rows, 0, d_out);
    if (!finish_kernel()) goto cleanup;

    {
        cudaError_t err = cudaMemcpy(out, d_out, (size_t)(rows * columns * sizeof(float)),
                                     cudaMemcpyDeviceToHost);
        if (!set_cuda_error("cudaMemcpy(DeviceToHost)", err)) goto cleanup;
    }

    cudaFree(d_q); cudaFree(d_scales); cudaFree(d_out);
    return 1;

cleanup:
    cudaFree(d_q); cudaFree(d_scales); cudaFree(d_out);
    return 0;
}

/* G8: keep the dequantised weight on the device and hand it straight to
 * cuBLAS.  The butterfly kernel is launched on the default stream, so the
 * following GEMM observes it without a host synchronisation or a 21 GB
 * DeviceToHost + HostToDevice round-trip. */
int lcat_cuda_convrot_dequantize_device(const int8_t *q, const float *scales,
                                        uint64_t rows, uint64_t columns,
                                        int transpose, float **device_out) {
    *device_out = NULL;
    if (!q || !scales || !rows || !columns || (columns % 256)) return 0;
    uint64_t groups64 = columns / 256;
    uint64_t blocks64 = rows * groups64;
    if (groups64 > INT_MAX || blocks64 > INT_MAX) return 0;

    int8_t *d_q = NULL;
    float *d_scales = NULL, *d_out = NULL;
    if (!upload_array(q, (size_t)(rows * columns), &d_q)) return 0;
    if (!upload_array(scales, (size_t)rows, &d_scales)) goto fail;
    if (!set_cuda_error("cudaMalloc(dequant_device)",
                        cudaMalloc((void **)&d_out,
                                   (size_t)(rows * columns * sizeof(float)))))
        goto fail;

    lcat_convrot_dequant_kernel<<<(int)blocks64, 256>>>(
        d_q, d_scales, (int)columns, (int)groups64, (int)rows, transpose, d_out);
    if (!set_cuda_error("convrot_dequant_kernel", cudaGetLastError())) goto fail;

    cudaFree(d_q); cudaFree(d_scales);
    *device_out = d_out;
    return 1;
fail:
    cudaFree(d_q); cudaFree(d_scales); cudaFree(d_out);
    return 0;
}

/* M8i: device-resident int8/scales -> device-resident bf16 weights.  No host
 * staging and no synchronisation; the following GEMM is stream-ordered. */
int lcat_cuda_convrot_dequantize_bf16_dev(const int8_t *q, const float *scales,
                                          uint64_t rows, uint64_t columns,
                                          int transpose, void **device_out) {
    if (!device_out) return set_error_msg("convrot_bf16_dev: null output");
    *device_out = NULL;
    if (!q || !scales || !rows || !columns || (columns % 256))
        return set_error_msg("convrot_bf16_dev: bad arguments");
    uint64_t groups64 = columns / 256;
    uint64_t blocks64 = rows * groups64;
    if (groups64 > INT_MAX || blocks64 > INT_MAX)
        return set_error_msg("convrot_bf16_dev: shape too large");

    __nv_bfloat16 *d_out = NULL;
    if (!set_cuda_error("cudaMalloc(convrot_bf16_dev)",
            cudaMalloc((void **)&d_out,
                       (size_t)(rows * columns) * sizeof(*d_out))))
        return 0;
    lcat_convrot_dequant_bf16_kernel<<<(int)blocks64, 256>>>(
        q, scales, (int)columns, (int)groups64, (int)rows, transpose, d_out);
    if (!set_cuda_error("convrot_bf16_dev kernel", cudaGetLastError())) {
        cudaFree(d_out);
        return 0;
    }
    *device_out = d_out;
    return 1;
}

/* M8k: same butterfly into a caller-owned device buffer (no cudaMalloc).
 * The staging pool allocates the 11 bf16 matrices once per forward and
 * rewrites them in place every layer; launches are stream-ordered so the
 * following GEMM sees the new weights. */
int lcat_cuda_convrot_dequantize_bf16_into(const int8_t *q, const float *scales,
                                           uint64_t rows, uint64_t columns,
                                           int transpose, void *device_out) {
    if (!q || !scales || !device_out || !rows || !columns || (columns % 256))
        return set_error_msg("convrot_bf16_into: bad arguments");
    uint64_t groups64 = columns / 256;
    uint64_t blocks64 = rows * groups64;
    if (groups64 > INT_MAX || blocks64 > INT_MAX)
        return set_error_msg("convrot_bf16_into: shape too large");
    lcat_convrot_dequant_bf16_kernel<<<(int)blocks64, 256>>>(
        q, scales, (int)columns, (int)groups64, (int)rows, transpose,
        (__nv_bfloat16 *)device_out);
    return set_cuda_error("convrot_bf16_into kernel", cudaGetLastError());
}

/* Host-buffer convenience wrapper used by tests and by the first-stage
 * weight cache: upload int8/scales once, then dequantise on the device. */
int lcat_cuda_convrot_dequantize_bf16(const int8_t *q, const float *scales,
                                      uint64_t rows, uint64_t columns,
                                      int transpose, void **device_out) {
    if (!device_out) return set_error_msg("convrot_bf16: null output");
    *device_out = NULL;
    if (!q || !scales || !rows || !columns || (columns % 256))
        return set_error_msg("convrot_bf16: bad arguments");
    int8_t *d_q = NULL;
    float *d_scales = NULL;
    void *d_out = NULL;
    if (!upload_array(q, (size_t)(rows * columns), &d_q)) return 0;
    if (!upload_array(scales, (size_t)rows, &d_scales)) goto cleanup;
    if (!lcat_cuda_convrot_dequantize_bf16_dev(d_q, d_scales, rows, columns,
                                               transpose, &d_out))
        goto cleanup;
    cudaFree(d_q); cudaFree(d_scales);
    *device_out = d_out;
    return 1;
cleanup:
    cudaFree(d_q); cudaFree(d_scales); cudaFree(d_out);
    return 0;
}

void lcat_cuda_free_device(float *device_ptr) {
    if (device_ptr) cudaFree(device_ptr);
}

int lcat_cuda_matmul_f32_device_b(const lcat_f32_tensor *a,
                                  const float *device_b, int b_rows, int b_cols,
                                  lcat_f32_tensor *out) {
    if (!a || !device_b || !out || a->ndim != 2 || !a->data ||
        b_rows <= 0 || b_cols <= 0) return set_error_msg(
            "matmul_device_b: invalid tensor arguments");
    int64_t m = a->shape[0], k = a->shape[1];
    if (k != b_rows || m <= 0 || k <= 0 || m > INT_MAX || b_cols > INT_MAX)
        return set_error_msg("matmul_device_b: shape mismatch");
    size_t elements = (size_t)m * (size_t)b_cols;
    int64_t shape[2] = { m, b_cols };
    memset(out, 0, sizeof(*out));
    if (!alloc_output(out, 2, shape, elements))
        return set_error_msg("matmul_device_b: output allocation failed");

    float *d_a = NULL, *d_c = NULL;
    if (!upload_array(a->data, (size_t)(m * k), &d_a)) goto fail;
    if (!set_cuda_error("cudaMalloc(matmul_device_b)",
                        cudaMalloc((void **)&d_c, elements * sizeof(float))))
        goto fail;
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        goto fail;
    {
        const float alpha = 1.0f, beta = 0.0f;
        if (!set_cublas_error("cublasSgemm(device_b)",
                cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            (int)b_cols, (int)m, (int)k, &alpha,
                            device_b, (int)b_cols, d_a, (int)k, &beta,
                            d_c, (int)b_cols))) goto fail;
    }
    if (!finish_kernel() || !download_output(d_c, out, elements)) goto fail;
    cudaFree(d_a); cudaFree(d_c);
    return 1;
fail:
    cudaFree(d_a); cudaFree(d_c);
    lcat_f32_free(out);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* Tiled F32 GEMM: C[m,n] = A[m,k] * B[k,n]                                  */
/* ------------------------------------------------------------------------ */
#define LCAT_MATMUL_TILE 16
__global__ void lcat_matmul_f32_kernel(const float *a, const float *b, float *c,
                                       int m, int n, int k) {
    __shared__ float a_tile[LCAT_MATMUL_TILE][LCAT_MATMUL_TILE];
    __shared__ float b_tile[LCAT_MATMUL_TILE][LCAT_MATMUL_TILE];
    int col = blockIdx.x * LCAT_MATMUL_TILE + threadIdx.x;
    int row = blockIdx.y * LCAT_MATMUL_TILE + threadIdx.y;
    float acc = 0.0f;

    for (int t = 0; t < k; t += LCAT_MATMUL_TILE) {
        int ak = t + threadIdx.x;
        int bk = t + threadIdx.y;
        a_tile[threadIdx.y][threadIdx.x] =
            (row < m && ak < k) ? a[(int64_t)row * k + ak] : 0.0f;
        b_tile[threadIdx.y][threadIdx.x] =
            (bk < k && col < n) ? b[(int64_t)bk * n + col] : 0.0f;
        __syncthreads();

        for (int p = 0; p < LCAT_MATMUL_TILE; ++p)
            acc += a_tile[threadIdx.y][p] * b_tile[p][threadIdx.x];
        __syncthreads();
    }
    if (row < m && col < n) c[(int64_t)row * n + col] = acc;
}

int lcat_cuda_matmul_f32(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                         lcat_f32_tensor *out) {
    if (!a || !b || !out || a->ndim != 2 || b->ndim != 2 || !a->data || !b->data)
        return set_error_msg("matmul: invalid tensor arguments (ndim %d/%d)",
                             a ? a->ndim : -1, b ? b->ndim : -1);
    int64_t m = a->shape[0], k = a->shape[1], n = b->shape[1];
    if (k != b->shape[0] || m <= 0 || n <= 0 || k <= 0)
        return set_error_msg("matmul: shape mismatch [%lld,%lld] x [%lld,%lld]",
                             (long long)m, (long long)k,
                             (long long)b->shape[0], (long long)n);
    if (m > INT_MAX || n > INT_MAX || k > INT_MAX)
        return set_error_msg("matmul: dimension exceeds INT_MAX");
    memset(out, 0, sizeof(*out));
    size_t elements = (size_t)m * (size_t)n;
    int64_t shape[2] = {m, n};
    if (!alloc_output(out, 2, shape, elements))
        return set_error_msg("matmul: output allocation failed (%llu floats)",
                             (unsigned long long)elements);

    float *d_a = NULL, *d_b = NULL, *d_c = NULL;
    if (!upload_array(a->data, (size_t)(m * k), &d_a)) goto fail;
    if (!upload_array(b->data, (size_t)(k * n), &d_b)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_c, elements * sizeof(float)));

    /* Row-major C[m,n] = A[m,k] * B[k,n] is column-major
     * C^T[n,m] = B^T[n,k] * A^T[k,m], which is a plain cuBLAS SGEMM. */
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas))) goto fail;
    {
        const float alpha = 1.0f, beta = 0.0f;
        if (!set_cublas_error("cublasSgemm",
                cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            (int)n, (int)m, (int)k, &alpha,
                            d_b, (int)n, d_a, (int)k, &beta, d_c, (int)n))) goto fail;
    }
    if (!finish_kernel() || !download_output(d_c, out, elements)) goto fail;

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    return 1;

fail:
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    lcat_f32_free(out);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* bf16 tensor-core GEMM: C[m,n] = A[m,k] * B[k,n]                           */
/* ------------------------------------------------------------------------ */
static double lcat_now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

__global__ void lcat_f32_to_bf16_kernel(const float *__restrict__ src,
                                        __nv_bfloat16 *__restrict__ dst,
                                        int64_t total) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * blockDim.x)
        dst[i] = __float2bfloat16(src[i]);
}

/* Every DiT linear layer lands here.  The F32 SGEMM path measured ~1 TFLOPS
 * (37k tokens x 4096 x 4096 took ~1.3 s per matmul), i.e. two orders of
 * magnitude below the 4090's bf16 tensor-core peak, because it also uploaded
 * both operands and synchronised the device per call.  bf16 halves the traffic
 * and moves the product onto tensor cores; the F32 accumulator keeps the
 * precision loss at bf16-rounding level, which the attention path already
 * showed to be cosine 0.9999999 against the F32 reference. */
int lcat_cuda_matmul_bf16(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                          lcat_f32_tensor *out) {
    if (!a || !b || !out || a->ndim != 2 || b->ndim != 2 || !a->data || !b->data)
        return set_error_msg("matmul_bf16: invalid tensor arguments");
    int64_t m = a->shape[0], k = a->shape[1], n = b->shape[1];
    if (k != b->shape[0] || m <= 0 || n <= 0 || k <= 0)
        return set_error_msg("matmul_bf16: shape mismatch");
    if (m > INT_MAX || n > INT_MAX || k > INT_MAX)
        return set_error_msg("matmul_bf16: dimension exceeds INT_MAX");
    memset(out, 0, sizeof(*out));
    size_t elements = (size_t)m * (size_t)n;
    int64_t shape[2] = { m, n };
    if (!alloc_output(out, 2, shape, elements))
        return set_error_msg("matmul_bf16: output allocation failed");

    const size_t a_elems = (size_t)m * (size_t)k, b_elems = (size_t)k * (size_t)n;
    __nv_bfloat16 *d_ab = NULL, *d_bb = NULL;
    float *d_stage = NULL, *d_c = NULL;
    int ok = 0;
    /* Splitting the wall time of one GEMM decides the next optimisation step:
     * if the transfers dominate, the fix is to keep activations resident on the
     * device; if the product dominates, it is the kernel. */
    const int prof = getenv("LCAT_GEMM_PROF") != NULL;
    double t_malloc = 0, t_upload = 0, t_gemm = 0, t_download = 0, t_prev = 0;
#define GEMM_MARK(acc) do { if (prof) { double n_ = lcat_now_ms(); acc += n_ - t_prev; t_prev = n_; } } while (0)
    if (prof) t_prev = lcat_now_ms();

    if (!set_cuda_error("cudaMalloc(matmul_bf16 a)",
                        cudaMalloc((void **)&d_ab, a_elems * sizeof(*d_ab))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(matmul_bf16 b)",
                        cudaMalloc((void **)&d_bb, b_elems * sizeof(*d_bb))))
        goto cleanup;
    /* One F32 staging buffer, sized for the larger operand, reused for both:
     * the cast kernel needs the source on the device. */
    if (!set_cuda_error("cudaMalloc(matmul_bf16 stage)",
                        cudaMalloc((void **)&d_stage,
                                   (a_elems > b_elems ? a_elems : b_elems) *
                                       sizeof(float))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(matmul_bf16 c)",
                        cudaMalloc((void **)&d_c, elements * sizeof(float))))
        goto cleanup;
    GEMM_MARK(t_malloc);
    {
        const float *srcs[2] = { a->data, b->data };
        const size_t lens[2] = { a_elems, b_elems };
        __nv_bfloat16 *dsts[2] = { d_ab, d_bb };
        for (int i = 0; i < 2; ++i) {
            int blocks = (int)((lens[i] + 255) / 256);
            if (blocks > 65535) blocks = 65535;
            if (!set_cuda_error("cudaMemcpy(matmul_bf16 stage)",
                    cudaMemcpy(d_stage, srcs[i], lens[i] * sizeof(float),
                               cudaMemcpyHostToDevice)))
                goto cleanup;
            lcat_f32_to_bf16_kernel<<<blocks, 256>>>(d_stage, dsts[i],
                                                     (int64_t)lens[i]);
        }
    }
    if (!finish_kernel()) goto cleanup;
    GEMM_MARK(t_upload);
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        goto cleanup;
    {
        /* Row-major C[m,n] = A[m,k]*B[k,n] is the column-major product
         * C^T[n,m] = B^T[n,k] * A^T[k,m]: B stored row-major [k,n] is
         * column-major [n,k] with lda = n, A row-major [m,k] is column-major
         * [k,m] with ldb = k. */
        const float alpha = 1.0f, beta = 0.0f;
        if (!set_cublas_error("cublasGemmEx(matmul bf16)",
                cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             (int)n, (int)m, (int)k, &alpha,
                             d_bb, CUDA_R_16BF, (int)n,
                             d_ab, CUDA_R_16BF, (int)k,
                             &beta, d_c, CUDA_R_32F, (int)n,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
            goto cleanup;
    }
    if (!finish_kernel()) goto cleanup;
    GEMM_MARK(t_gemm);
    if (!download_output(d_c, out, elements)) goto cleanup;
    GEMM_MARK(t_download);
    if (prof) {
        fprintf(stderr,
                "gemm-prof m=%lld k=%lld n=%lld  malloc %7.1f  upload %7.1f  "
                "gemm %7.1f  download %7.1f  (ms)\n",
                (long long)m, (long long)k, (long long)n,
                t_malloc, t_upload, t_gemm, t_download);
        fflush(stderr);
    }
#undef GEMM_MARK
    ok = 1;
cleanup:
    if (!ok) lcat_f32_free(out);
    cudaFree(d_ab); cudaFree(d_bb); cudaFree(d_stage); cudaFree(d_c);
    return ok;
}

/* ------------------------------------------------------------------------ */
/* RMS normalisation over the last dimension                                 */
/* ------------------------------------------------------------------------ */
__global__ void lcat_rmsnorm_f32_kernel(const float *x, const float *gain,
                                        float *out, int dim, int has_gain) {
    __shared__ float scratch[256];
    int tid = threadIdx.x;
    int64_t row = blockIdx.x;
    const float *src = x + row * dim;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) ss += src[i] * src[i];
    scratch[tid] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) scratch[tid] += scratch[tid + off];
        __syncthreads();
    }
    if (tid == 0) scratch[0] = rsqrtf(scratch[0] / (float)dim + 1e-6f);
    __syncthreads();
    float inv = scratch[0];
    for (int i = tid; i < dim; i += blockDim.x)
        out[row * dim + i] = src[i] * inv * (has_gain ? gain[i] : 1.0f);
}

int lcat_cuda_rmsnorm_f32(const lcat_f32_tensor *x, const float *gain,
                          lcat_f32_tensor *out) {
    if (!x || !out || !x->data || x->ndim < 1) return 0;
    int64_t dim = x->shape[x->ndim - 1];
    int64_t rows = 1;
    for (int i = 0; i < x->ndim - 1; ++i) rows *= x->shape[i];
    if (dim <= 0 || rows <= 0 || dim > INT_MAX || rows > INT_MAX) return 0;
    memset(out, 0, sizeof(*out));
    size_t elements = (size_t)rows * (size_t)dim;
    if (!alloc_output(out, x->ndim, x->shape, elements)) return 0;

    float *d_x = NULL, *d_gain = NULL, *d_out = NULL;
    if (!upload_array(x->data, elements, &d_x)) goto fail;
    if (gain && !upload_array(gain, (size_t)dim, &d_gain)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_out, elements * sizeof(float)));

    lcat_rmsnorm_f32_kernel<<<(int)rows, 256>>>(
        d_x, d_gain ? d_gain : d_x, d_out, (int)dim, gain ? 1 : 0);
    if (!finish_kernel() || !download_output(d_out, out, elements)) goto fail;

    cudaFree(d_x); cudaFree(d_gain); cudaFree(d_out);
    return 1;

fail:
    cudaFree(d_x); cudaFree(d_gain); cudaFree(d_out);
    lcat_f32_free(out);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* RoPE, half-split convention (same as lcat_op_rope_f32)                    */
/* ------------------------------------------------------------------------ */
__global__ void lcat_rope_f32_kernel(float *q, float *k, int total_pairs,
                                     int half, int dim, int has_k,
                                     float pos, float base) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    int row = idx / half;
    int i = idx - row * half;
    float angle = pos / powf(base, (float)(2 * i) / (float)dim);
    float c = cosf(angle), s = sinf(angle);
    int64_t offset = (int64_t)row * dim + i;
    float q0 = q[offset], q1 = q[offset + half];
    q[offset] = q0 * c - q1 * s;
    q[offset + half] = q0 * s + q1 * c;
    if (has_k) {
        float k0 = k[offset], k1 = k[offset + half];
        k[offset] = k0 * c - k1 * s;
        k[offset + half] = k0 * s + k1 * c;
    }
}

int lcat_cuda_rope_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                       int64_t pos, float rope_base) {
    if (!q || !q->data || q->ndim < 2) return 0;
    int64_t dim = q->shape[q->ndim - 1];
    if (dim < 2 || (dim & 1) || dim > INT_MAX) return 0;
    int64_t rows = 1;
    for (int i = 0; i < q->ndim - 1; ++i) rows *= q->shape[i];
    int64_t elements = rows * dim;
    int half = (int)(dim / 2);
    int64_t pairs = rows * half;
    int has_k = k && k->data ? 1 : 0;
    if (has_k && k->ndim != q->ndim) return 0;
    if (has_k) {
        for (int i = 0; i < q->ndim; ++i) if (k->shape[i] != q->shape[i]) return 0;
    }
    if (pairs > INT_MAX) return 0;

    float *d_q = NULL, *d_k = NULL;
    int threads = 256, blocks = 1;
    if (!upload_array(q->data, (size_t)elements, &d_q)) return 0;
    if (has_k && !upload_array(k->data, (size_t)elements, &d_k)) goto fail;

    blocks = (int)((pairs + threads - 1) / threads);
    lcat_rope_f32_kernel<<<blocks, threads>>>(
        d_q, has_k ? d_k : d_q, (int)pairs, half, (int)dim, has_k,
        (float)pos, rope_base);
    if (!finish_kernel()) goto fail;

    {
        cudaError_t err = cudaMemcpy(q->data, d_q, (size_t)elements * sizeof(float),
                                     cudaMemcpyDeviceToHost);
        if (!set_cuda_error("cudaMemcpy(DeviceToHost)", err)) goto fail;
        if (has_k) {
            err = cudaMemcpy(k->data, d_k, (size_t)elements * sizeof(float),
                             cudaMemcpyDeviceToHost);
            if (!set_cuda_error("cudaMemcpy(DeviceToHost)", err)) goto fail;
        }
    }

    cudaFree(d_q); cudaFree(d_k);
    return 1;

fail:
    cudaFree(d_q); cudaFree(d_k);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* SwiGLU: out = silu(gate) * up                                             */
/* ------------------------------------------------------------------------ */
__global__ void lcat_swiglu_f32_kernel(const float *gate, const float *up,
                                       float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

int lcat_cuda_swiglu_f32(const lcat_f32_tensor *gate, const lcat_f32_tensor *up,
                         lcat_f32_tensor *out) {
    if (!gate || !up || !out || !gate->data || !up->data) return 0;
    size_t n = 1;
    int ndim = gate->ndim < 4 ? gate->ndim : 4;
    for (int i = 0; i < ndim; ++i) n *= (size_t)gate->shape[i];
    if (!n || up->ndim != gate->ndim) return 0;
    for (int i = 0; i < ndim; ++i) if (up->shape[i] != gate->shape[i]) return 0;
    if (n > INT_MAX) return 0;
    memset(out, 0, sizeof(*out));
    if (!alloc_output(out, gate->ndim, gate->shape, n)) return 0;

    float *d_g = NULL, *d_u = NULL, *d_o = NULL;
    int threads = 256, blocks = 1;
    if (!upload_array(gate->data, n, &d_g)) goto fail;
    if (!upload_array(up->data, n, &d_u)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_o, n * sizeof(float)));

    blocks = (int)((n + threads - 1) / threads);
    lcat_swiglu_f32_kernel<<<blocks, threads>>>(d_g, d_u, d_o, (int)n);
    if (!finish_kernel() || !download_output(d_o, out, n)) goto fail;

    cudaFree(d_g); cudaFree(d_u); cudaFree(d_o);
    return 1;

fail:
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* Scaled dot-product attention, q/k/v layout [seq, heads, dim].              */
/* One block handles one (query position, head); K/V length may differ.       */
/* ------------------------------------------------------------------------ */
__device__ static float block_reduce_max(float value, float *scratch) {
    int tid = threadIdx.x;
    scratch[tid] = value;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) scratch[tid] = fmaxf(scratch[tid], scratch[tid + off]);
        __syncthreads();
    }
    return scratch[0];
}

__device__ static float block_reduce_sum(float value, float *scratch) {
    int tid = threadIdx.x;
    scratch[tid] = value;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) scratch[tid] += scratch[tid + off];
        __syncthreads();
    }
    return scratch[0];
}

/* Generic fallback for head_dim > blockDim.x: one dot per (query, key) is not
 * expressible when a thread cannot own a single output dimension. */
__global__ void lcat_attention_f32_kernel_generic(const float *q, const float *k,
                                                  const float *v, float *out,
                                                  int heads, int dim, int kv_seq,
                                                  int seq, int causal) {
    __shared__ float scratch[128];
    int query = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;
    float scale = rsqrtf((float)dim);
    const float *qv = q + ((int64_t)query * heads + head) * dim;

    float local_max = -INFINITY;
    for (int j = tid; j < kv_seq; j += blockDim.x) {
        if (causal && kv_seq == seq && j > query) continue;
        const float *kv = k + ((int64_t)j * heads + head) * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot += qv[d] * kv[d];
        local_max = fmaxf(local_max, dot * scale);
    }
    float maxv = block_reduce_max(local_max, scratch);

    float local_sum = 0.0f;
    for (int j = tid; j < kv_seq; j += blockDim.x) {
        if (causal && kv_seq == seq && j > query) continue;
        const float *kv = k + ((int64_t)j * heads + head) * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot += qv[d] * kv[d];
        local_sum += __expf(dot * scale - maxv);
    }
    float sum = block_reduce_sum(local_sum, scratch);
    float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;

    float *dst = out + ((int64_t)query * heads + head) * dim;
    for (int d = tid; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < kv_seq; ++j) {
            if (causal && kv_seq == seq && j > query) continue;
            const float *kv = k + ((int64_t)j * heads + head) * dim;
            float dot = 0.0f;
            for (int p = 0; p < dim; ++p) dot += qv[p] * kv[p];
            acc += __expf(dot * scale - maxv) * v[((int64_t)j * heads + head) * dim + d];
        }
        dst[d] = acc * inv_sum;
    }
}

/* Tiled online-softmax attention: one block per (query, head), thread tid
 * owning output dimension tid.
 *
 * The previous version recomputed the q.k dot in all three phases, and its
 * output phase swept every key once per output dimension, i.e. seq*dim dots
 * per (query, head) instead of seq.  Measured cost: 10 s per DiT layer at
 * 4096 tokens, ~0.03 TFLOPS, growing quadratically.  Now each key's score is
 * computed once into a shared tile and reused for the max, the sum and the
 * weighted sum, with the running max/sum rescaled between tiles (flash
 * attention style), so shared memory stays at TILE floats regardless of seq. */
#define LCAT_ATTN_TILE 2048

__global__ void lcat_attention_f32_kernel(const float *q, const float *k,
                                          const float *v, float *out,
                                          int heads, int dim, int kv_seq,
                                          int seq, int causal) {
    __shared__ float scratch[128];
    __shared__ float tile_s[LCAT_ATTN_TILE];
    int query = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;
    float scale = rsqrtf((float)dim);
    const int64_t stride = (int64_t)heads * dim;
    const float *qv = q + ((int64_t)query * heads + head) * dim;
    /* Causal masking only applies when q and k cover the same sequence. */
    const int limit = (causal && kv_seq == seq) ? query + 1 : kv_seq;

    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (int j0 = 0; j0 < limit; j0 += LCAT_ATTN_TILE) {
        int count = limit - j0 < LCAT_ATTN_TILE ? limit - j0 : LCAT_ATTN_TILE;
        for (int jj = tid; jj < count; jj += blockDim.x) {
            const float *kv = k + (int64_t)(j0 + jj) * stride + (int64_t)head * dim;
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) dot += qv[d] * kv[d];
            tile_s[jj] = dot * scale;
        }
        __syncthreads();
        float lm = -INFINITY;
        for (int jj = tid; jj < count; jj += blockDim.x) lm = fmaxf(lm, tile_s[jj]);
        float tmax = block_reduce_max(lm, scratch);
        float newm = fmaxf(m, tmax);
        float corr = (m == -INFINITY) ? 0.0f : __expf(m - newm);
        float ls = 0.0f;
        for (int jj = tid; jj < count; jj += blockDim.x) {
            float e = __expf(tile_s[jj] - newm);
            tile_s[jj] = e;
            ls += e;
        }
        __syncthreads();
        float tsum = block_reduce_sum(ls, scratch);
        if (tid < dim) {
            float a = acc * corr;
            const float *vb = v + (int64_t)j0 * stride + (int64_t)head * dim + tid;
            for (int jj = 0; jj < count; ++jj)
                a += tile_s[jj] * vb[(int64_t)jj * stride];
            acc = a;
        }
        l = l * corr + tsum;
        m = newm;
        __syncthreads();
    }
    if (tid < dim) {
        float *dst = out + ((int64_t)query * heads + head) * dim;
        dst[tid] = l > 0.0f ? acc / l : 0.0f;
    }
}

int lcat_cuda_attention_f32(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                            const lcat_f32_tensor *v, int causal,
                            lcat_f32_tensor *out) {
    if (!q || !k || !v || !out || q->ndim != 3 || k->ndim != 3 || v->ndim != 3) return 0;
    if (!q->data || !k->data || !v->data) return 0;
    int64_t seq = q->shape[0], heads = q->shape[1], dim = q->shape[2];
    int64_t kv_seq = k->shape[0];
    if (k->shape[1] != heads || v->shape[1] != heads ||
        k->shape[2] != dim || v->shape[2] != dim || v->shape[0] != kv_seq) return 0;
    if (seq <= 0 || kv_seq <= 0 || heads <= 0 || dim <= 0) return 0;
    if (seq > INT_MAX || kv_seq > INT_MAX || heads > INT_MAX || dim > INT_MAX) return 0;
    memset(out, 0, sizeof(*out));
    size_t elements = (size_t)seq * (size_t)heads * (size_t)dim;
    int64_t shape[3] = {seq, heads, dim};
    if (!alloc_output(out, 3, shape, elements)) return 0;

    float *d_q = NULL, *d_k = NULL, *d_v = NULL, *d_o = NULL;
    dim3 grid(1, 1);
    if (!upload_array(q->data, elements, &d_q)) goto fail;
    if (!upload_array(k->data, (size_t)kv_seq * (size_t)heads * (size_t)dim, &d_k)) goto fail;
    if (!upload_array(v->data, (size_t)kv_seq * (size_t)heads * (size_t)dim, &d_v)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_o, elements * sizeof(float)));

    grid = dim3((int)seq, (int)heads);
    if (dim <= 128) {
        lcat_attention_f32_kernel<<<grid, 128>>>(
            d_q, d_k, d_v, d_o, (int)heads, (int)dim, (int)kv_seq, (int)seq, causal ? 1 : 0);
    } else {
        lcat_attention_f32_kernel_generic<<<grid, 128>>>(
            d_q, d_k, d_v, d_o, (int)heads, (int)dim, (int)kv_seq, (int)seq, causal ? 1 : 0);
    }
    if (!finish_kernel() || !download_output(d_o, out, elements)) goto fail;

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    return 1;

fail:
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* Tensor-core attention: bf16 GEMMs + fp32 softmax, tiled over queries/keys */
/* ------------------------------------------------------------------------ */
/* ComfyUI runs this model's self-attention through comfy_kitchen's INT8
 * kernel -- every block's `comfy_attention.config` in the checkpoint reads
 * {"attention": "comfy_kitchen_int8"} -- so the reference gets tensor-core
 * throughput where our F32 CUDA-core kernel manages ~0.2 TFLOPS.  This path
 * reproduces the shape of that design at bf16: QK^T and PV go through
 * cublasGemmEx on tensor cores with fp32 accumulation, the softmax stays
 * fp32, and the score matrix is tiled so memory stays bounded.  The default
 * path is a single flash-style sweep: each key tile's QK^T is computed once,
 * the F32 accumulator is rescaled by the running-max correction, and the
 * final output is divided by the running exponent sum.  The original two-sweep
 * path (max/sum, then exp*V) remains available via LCAT_ATTN_TC_ONEPASS=0
 * for A/B and fallback.
 *
 * Layout: q/k/v arrive as [seq, heads, dim]; the pack kernel converts them to
 * bf16 [heads, seq, dim] so each head is a contiguous batched-GEMM operand. */
/* M8q: env-tunable so a 37k-token sweep can pick the sweet spot between
 * GEMM launch count and score-tile HBM traffic. */
static int attn_tc_tile(void) {
    const char *e = getenv("LCAT_ATTN_TC_TILE");
    int v = e && *e ? atoi(e) : 2048;
    if (v < 128) v = 128;
    if (v > 4096) v = 4096;
    return v;
}

__global__ void lcat_attn_pack_bf16_kernel(const float *__restrict__ src,
                                           __nv_bfloat16 *__restrict__ dst,
                                           int seq, int heads, int dim) {
    int64_t total = (int64_t)seq * heads * dim;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * blockDim.x) {
        int d = (int)(i % dim);
        int64_t r = i / dim;
        int h = (int)(r % heads);
        int s = (int)(r / heads);
        dst[((int64_t)h * seq + s) * dim + d] = __float2bfloat16(src[i]);
    }
}

__global__ void lcat_attn_unpack_f32_kernel(const float *__restrict__ src,
                                            float *__restrict__ dst,
                                            int seq, int heads, int dim) {
    int64_t total = (int64_t)seq * heads * dim;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * blockDim.x) {
        int d = (int)(i % dim);
        int64_t r = i / dim;
        int h = (int)(r % heads);
        int s = (int)(r / heads);
        dst[((int64_t)h * seq + s) * dim + d] = src[i];
    }
}

__global__ void lcat_attn_init_ml_kernel(float *m, float *l, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) { m[i] = -INFINITY; l[i] = 0.0f; }
}

/* Two-sweep running-max update used by the legacy (LCAT_ATTN_TC_ONEPASS=0)
 * path.  Only one thread may fold the tile into the running (m, l): the pair
 * lives in global memory, so `l[row] = l[row] * corr + tsum` executed by all
 * 128 threads is a read-modify-write race. */
__global__ void lcat_attn_ml_kernel(const float *__restrict__ s,
                                    int rows, int cols, int q0, int k0,
                                    int causal, int seq,
                                    float *__restrict__ m, float *__restrict__ l) {
    __shared__ float scratch[128];
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int q = q0 + row;
    const float *srow = s + (int64_t)row * cols;

    float lm = -INFINITY;
    for (int c = tid; c < cols; c += blockDim.x) {
        if (causal && k0 + c > q) continue;
        lm = fmaxf(lm, srow[c]);
    }
    float tmax = block_reduce_max(lm, scratch);
    float prev = m[row];
    float newm = fmaxf(prev, tmax);
    float corr = (prev == -INFINITY) ? 0.0f : __expf(prev - newm);
    float ls = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        if (causal && k0 + c > q) continue;
        ls += __expf(srow[c] - newm);
    }
    float tsum = block_reduce_sum(ls, scratch);
    if (threadIdx.x == 0) {
        l[row] = l[row] * corr + tsum;
        m[row] = newm;
    }
}

__global__ void lcat_attn_exp_kernel(const float *__restrict__ s,
                                     __nv_bfloat16 *__restrict__ p,
                                     int rows, int cols, int q0, int k0,
                                     int causal, int seq,
                                     const float *__restrict__ m,
                                     const float *__restrict__ inv_l) {
    int64_t total = (int64_t)rows * cols;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * blockDim.x) {
        int row = (int)(i / cols);
        int c = (int)(i % cols);
        float val = 0.0f;
        if (!(causal && k0 + c > q0 + row))
            val = __expf(s[i] - m[row]) * inv_l[row];
        p[i] = __float2bfloat16(val);
    }
}

__global__ void lcat_attn_inv_kernel(const float *l, float *inv, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) inv[i] = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
}

/* M8s: fused online-softmax update and exponentiation for the one-pass path.
 *
 * The two-kernel version (ml_onepass then exp_onepass) read the score tile from
 * HBM twice and launched twice per (head, q-tile, k-tile).  Attention is now
 * HBM-bandwidth bound on that score tile, so folding the passes together drops
 * one full read of S per tile -- 25% of the algorithm's traffic -- with an
 * identical result: p = exp(s - m_new) with the same running max and rescale
 * of the accumulator.
 *
 * One block per query row; `scratch` is reused by both reductions, and the
 * explicit barrier keeps the second reduction from racing the first one's
 * final read of scratch[0]. */
__global__ void lcat_attn_ml_exp_onepass_kernel(
        const float *__restrict__ s, __nv_bfloat16 *__restrict__ p,
        int rows, int cols, int q0, int k0, int causal, int seq,
        float *__restrict__ m, float *__restrict__ l,
        float *__restrict__ acc, int dim) {
    __shared__ float scratch[128];
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int q = q0 + row;
    const float *srow = s + (int64_t)row * cols;
    __nv_bfloat16 *prow = p + (int64_t)row * cols;

    float lm = -INFINITY;
    for (int c = tid; c < cols; c += blockDim.x) {
        if (causal && k0 + c > q) continue;
        lm = fmaxf(lm, srow[c]);
    }
    float tmax = block_reduce_max(lm, scratch);
    float prev = m[row];
    float newm = fmaxf(prev, tmax);
    float corr = (prev == -INFINITY) ? 0.0f : __expf(prev - newm);

    /* fold the accumulator into the new max frame before adding this tile */
    for (int d = tid; d < dim; d += blockDim.x)
        acc[(int64_t)row * dim + d] *= corr;

    float ls = 0.0f;
    for (int c = tid; c < cols; c += blockDim.x) {
        float val = 0.0f;
        if (!(causal && k0 + c > q)) {
            val = __expf(srow[c] - newm);
            ls += val;
        }
        prow[c] = __float2bfloat16(val);
    }
    __syncthreads();
    float tsum = block_reduce_sum(ls, scratch);
    if (tid == 0) {
        l[row] = l[row] * corr + tsum;
        m[row] = newm;
    }
}

/* One score tile: S[rows, cols] = (Q[q0..] * K[k0..]^T) * scale, row-major.
 * q and k have their own sequence lengths (the noise stream attends to the
 * concatenated [cond | noise] keys), so both strides are explicit. */
static int attn_tc_scores(int h, int qseq, int kseq, int dim, int q0, int rows,
                          int k0, int cols, float scale,
                          const __nv_bfloat16 *d_q, const __nv_bfloat16 *d_k,
                          float *d_s) {
    const float alpha = scale, beta = 0.0f;
    const __nv_bfloat16 *q = d_q + ((int64_t)h * qseq + q0) * dim;
    const __nv_bfloat16 *k = d_k + ((int64_t)h * kseq + k0) * dim;
    /* Row-major C[rows, cols] = Q[rows, dim] * K[cols, dim]^T is the
     * column-major product C[cols, rows] = K^T * Q.  K is stored row-major
     * [cols, dim], i.e. column-major [dim, cols], so its op is OP_T (with
     * lda = dim >= k); Q is column-major [dim, rows] with ldb = dim, which
     * needs ldb >= k = dim, not >= rows -- that is why the earlier
     * OP_N/OP_N form was rejected with "parameter 9 illegal". */
    return set_cublas_error("cublasGemmEx(attn scores)",
        cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     cols, rows, dim, &alpha,
                     k, CUDA_R_16BF, dim, q, CUDA_R_16BF, dim,
                     &beta, d_s, CUDA_R_32F, cols,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

/* Opt-in trace for the tiled path: the host loop is easy to get subtly wrong
 * and a failed launch only surfaces as a fallback to the F32 kernel. */
static void tc_trace(const char *fmt, ...) {
    if (!getenv("LCAT_ATTN_TC_TRACE")) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fflush(stderr);
}

/* Scatter one query tile of the accumulator into out[seq, heads, dim].
 * The core accumulates into a compact [rows, dim] buffer, so the result has to
 * be strided into the per-head layout; a D2H plus host memcpy would cost a
 * synchronisation per tile instead. */
__global__ void lcat_attn_scatter_rows_kernel(const float *__restrict__ acc,
                                              float *__restrict__ out,
                                              int rows, int dim, int h,
                                              int heads, int q0) {
    int r = blockIdx.x;
    if (r >= rows || threadIdx.x >= dim) return;
    out[((int64_t)(q0 + r) * heads + h) * dim + threadIdx.x] =
        acc[(int64_t)r * dim + threadIdx.x];
}

/* One-pass counterpart: divide the unnormalised accumulator by the final
 * exponent sum while scattering into [seq, heads, dim]. */
__global__ void lcat_attn_scatter_onepass_kernel(const float *__restrict__ acc,
                                                 float *__restrict__ out,
                                                 const float *__restrict__ inv_l,
                                                 int rows, int dim, int h,
                                                 int heads, int q0) {
    int r = blockIdx.x;
    if (r >= rows || threadIdx.x >= dim) return;
    out[((int64_t)(q0 + r) * heads + h) * dim + threadIdx.x] =
        acc[(int64_t)r * dim + threadIdx.x] * inv_l[r];
}

/* Default to the single-sweep flash path; LCAT_ATTN_TC_ONEPASS=0 restores the
 * original two-sweep implementation for A/B comparison and fallback. */
static int attn_tc_onepass_enabled(void) {
    const char *e = getenv("LCAT_ATTN_TC_ONEPASS");
    return !e || strcmp(e, "0") != 0;
}

/* M8q: the core used to cudaMalloc/free ~900 MB of scratch on every call.
 * A 48-layer forward calls it 48 times, so keep one grow-only scratch set
 * for the process.  Every consumer is on the same stream and the buffers are
 * fully overwritten before reuse, so sharing across calls is safe. */
typedef struct {
    __nv_bfloat16 *q, *k, *v, *p;
    float *s, *acc, *m, *l, *inv;
    size_t q_cap, k_cap, v_cap, p_cap, s_cap, acc_cap, m_cap, l_cap, inv_cap;
} attn_tc_scratch;
static attn_tc_scratch g_attn_sc = {0};

static int attn_sc_reserve(void **ptr, size_t *cap, size_t need,
                           const char *tag) {
    if (*ptr && *cap >= need) return 1;
    if (*ptr) cudaFree(*ptr);
    *ptr = NULL; *cap = 0;
    if (!set_cuda_error(tag, cudaMalloc(ptr, need))) return 0;
    *cap = need;
    return 1;
}

/* Core of the bf16 tensor-core attention.  q/k/v are F32 on the device in the
 * [seq, heads, dim] layout and the result is written to `dout` in the same
 * layout.  Split out of lcat_cuda_attention_tc_f32 so the DiT self-attention
 * chain can run it without leaving the GPU: uploading and downloading the
 * three 511 MB operands per layer was the reason the chain was slow, not the
 * attention itself. */
static int attn_tc_dev_core(int64_t seq, int64_t kseq, int64_t heads,
                            int64_t dim, int causal, const float *dq,
                            const float *dk, const float *dv, float *dout) {
    if (seq <= 0 || kseq <= 0 || heads <= 0 || dim <= 0 ||
        seq > INT_MAX || kseq > INT_MAX || heads > INT_MAX || dim > INT_MAX)
        return set_error_msg("attn_tc: unsupported shape");
    if (causal && kseq != seq)
        return set_error_msg("attn_tc: causal needs k == q");
    tc_trace("attn_tc enter seq=%lld kseq=%lld heads=%lld dim=%lld causal=%d\n",
             (long long)seq, (long long)kseq, (long long)heads, (long long)dim,
             causal);

    const int onepass = attn_tc_onepass_enabled();
    tc_trace("attn_tc mode=%s\n", onepass ? "onepass" : "twopass");
    const int qm = attn_tc_tile();
    const int kn = qm;
    const float scale = 1.0f / sqrtf((float)dim);
    const size_t q_elems = (size_t)seq * heads * dim;
    const size_t kv_elems = (size_t)kseq * heads * dim;
    int ok = 0;
    attn_tc_scratch *sc = &g_attn_sc;
    if (!attn_sc_reserve((void **)&sc->q, &sc->q_cap,
                         q_elems * sizeof(*sc->q), "cudaMalloc(attn_tc q)") ||
        !attn_sc_reserve((void **)&sc->k, &sc->k_cap,
                         kv_elems * sizeof(*sc->k), "cudaMalloc(attn_tc k)") ||
        !attn_sc_reserve((void **)&sc->v, &sc->v_cap,
                         kv_elems * sizeof(*sc->v), "cudaMalloc(attn_tc v)") ||
        !attn_sc_reserve((void **)&sc->s, &sc->s_cap,
                         (size_t)qm * kn * sizeof(float), "cudaMalloc(attn_tc s)") ||
        !attn_sc_reserve((void **)&sc->p, &sc->p_cap,
                         (size_t)qm * kn * sizeof(*sc->p), "cudaMalloc(attn_tc p)") ||
        !attn_sc_reserve((void **)&sc->acc, &sc->acc_cap,
                         (size_t)qm * dim * sizeof(float), "cudaMalloc(attn_tc acc)") ||
        !attn_sc_reserve((void **)&sc->m, &sc->m_cap,
                         (size_t)qm * sizeof(float), "cudaMalloc(attn_tc m)") ||
        !attn_sc_reserve((void **)&sc->l, &sc->l_cap,
                         (size_t)qm * sizeof(float), "cudaMalloc(attn_tc l)") ||
        !attn_sc_reserve((void **)&sc->inv, &sc->inv_cap,
                         (size_t)qm * sizeof(float), "cudaMalloc(attn_tc inv)"))
        goto cleanup;
    __nv_bfloat16 *d_q = sc->q, *d_k = sc->k, *d_v = sc->v, *d_p = sc->p;
    float *d_s = sc->s, *d_acc = sc->acc;
    float *d_m = sc->m, *d_l = sc->l, *d_inv = sc->inv;
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        goto cleanup;

    {
        int qb = (int)((q_elems + 255) / 256);
        int kb = (int)((kv_elems + 255) / 256);
        if (qb > 65535) qb = 65535;
        if (kb > 65535) kb = 65535;
        lcat_attn_pack_bf16_kernel<<<qb, 256>>>(dq, d_q, (int)seq, (int)heads,
                                                (int)dim);
        lcat_attn_pack_bf16_kernel<<<kb, 256>>>(dk, d_k, (int)kseq, (int)heads,
                                                (int)dim);
        lcat_attn_pack_bf16_kernel<<<kb, 256>>>(dv, d_v, (int)kseq, (int)heads,
                                                (int)dim);
        if (!finish_kernel()) goto cleanup;
        tc_trace("attn_tc packed\n");
    }

    for (int h = 0; h < (int)heads; ++h) {
        for (int q0 = 0; q0 < (int)seq; q0 += qm) {
            int rows = (int)seq - q0 < qm ? (int)seq - q0 : qm;
            int klimit = causal ? q0 + rows : (int)kseq;
            lcat_attn_init_ml_kernel<<<(rows + 127) / 128, 128>>>(d_m, d_l, rows);

            if (onepass) {
                /* One QK^T per key tile.  acc stays unnormalised: after each
                 * tile's new running max is known, fold the previous tiles
                 * into that frame with corr, then add exp(S - new_m)*V. */
                if (!set_cuda_error("cudaMemset(attn_tc acc)",
                        cudaMemset(d_acc, 0, (size_t)qm * dim * sizeof(float))))
                    goto cleanup;
                for (int k0 = 0; k0 < klimit; k0 += kn) {
                    int cols = klimit - k0 < kn ? klimit - k0 : kn;
                    if (!attn_tc_scores(h, (int)seq, (int)kseq, (int)dim, q0,
                                        rows, k0, cols, scale, d_q, d_k, d_s))
                        goto cleanup;
                    lcat_attn_ml_exp_onepass_kernel<<<rows, 128>>>(
                        d_s, d_p, rows, cols, q0, k0, causal, (int)kseq,
                        d_m, d_l, d_acc, (int)dim);
                    {
                        const float one = 1.0f;
                        const __nv_bfloat16 *vb =
                            d_v + ((int64_t)h * kseq + k0) * dim;
                        if (!set_cublas_error("cublasGemmEx(attn pv)",
                                cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                             (int)dim, rows, cols, &one,
                                             vb, CUDA_R_16BF, (int)dim,
                                             d_p, CUDA_R_16BF, cols,
                                             &one, d_acc, CUDA_R_32F, (int)dim,
                                             CUBLAS_COMPUTE_32F,
                                             CUBLAS_GEMM_DEFAULT)))
                            goto cleanup;
                    }
                }
                /* M8q: every launch is stream-ordered on the default stream,
                 * so the GPU already sees memset -> QK -> softmax -> PV in
                 * order.  The old per-tile cudaDeviceSynchronize forced the
                 * host to wait for all 18 key tiles on every one of the 576
                 * head/query tiles and left the GPU idle between them. */
                lcat_attn_inv_kernel<<<(rows + 127) / 128, 128>>>(d_l, d_inv,
                                                                 rows);
                lcat_attn_scatter_onepass_kernel<<<rows, 128>>>(
                    d_acc, dout, d_inv, rows, (int)dim, h, (int)heads, q0);
            } else {
                /* Legacy two-sweep path kept for A/B and fallback. */
                for (int k0 = 0; k0 < klimit; k0 += kn) {
                    int cols = klimit - k0 < kn ? klimit - k0 : kn;
                    if (!attn_tc_scores(h, (int)seq, (int)kseq, (int)dim, q0,
                                        rows, k0, cols, scale, d_q, d_k, d_s))
                        goto cleanup;
                    lcat_attn_ml_kernel<<<rows, 128>>>(d_s, rows, cols, q0, k0,
                                                       causal, (int)kseq,
                                                       d_m, d_l);
                }
                lcat_attn_inv_kernel<<<(rows + 127) / 128, 128>>>(d_l, d_inv,
                                                                 rows);
                if (!set_cuda_error("cudaMemset(attn_tc acc)",
                        cudaMemset(d_acc, 0,
                                   (size_t)qm * dim * sizeof(float))))
                    goto cleanup;
                for (int k0 = 0; k0 < klimit; k0 += kn) {
                    int cols = klimit - k0 < kn ? klimit - k0 : kn;
                    if (!attn_tc_scores(h, (int)seq, (int)kseq, (int)dim, q0,
                                        rows, k0, cols, scale, d_q, d_k, d_s))
                        goto cleanup;
                    {
                        int64_t total = (int64_t)rows * cols;
                        int blocks = (int)((total + 255) / 256);
                        if (blocks > 65535) blocks = 65535;
                        lcat_attn_exp_kernel<<<blocks, 256>>>(
                            d_s, d_p, rows, cols, q0, k0, causal,
                            (int)kseq, d_m, d_inv);
                    }
                    {
                        const float one = 1.0f;
                        const __nv_bfloat16 *vb =
                            d_v + ((int64_t)h * kseq + k0) * dim;
                        if (!set_cublas_error("cublasGemmEx(attn pv)",
                                cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                             (int)dim, rows, cols, &one,
                                             vb, CUDA_R_16BF, (int)dim,
                                             d_p, CUDA_R_16BF, cols,
                                             &one, d_acc, CUDA_R_32F, (int)dim,
                                             CUBLAS_COMPUTE_32F,
                                             CUBLAS_GEMM_DEFAULT)))
                            goto cleanup;
                    }
                }
                lcat_attn_scatter_rows_kernel<<<rows, 128>>>(
                    d_acc, dout, rows, (int)dim, h, (int)heads, q0);
            }
            tc_trace("attn_tc head=%d q0=%d rows=%d written\n", h, q0, rows);
        }
    }
    /* M8q: one sync for the whole tile grid instead of one per head/query
     * tile.  The shared scratch buffers are safe because all work above is
     * enqueued on the same stream and therefore cannot overlap. */
    if (!finish_kernel()) goto cleanup;
    ok = 1;
cleanup:
    /* M8q: scratch is cached in g_attn_sc and reused by later layers. */
    return ok;
}

/* Host-facing entry point: uploads the three operands, runs the core and
 * downloads the result.  LCAT_DIT_ATTN=f32 pins the full-precision kernel. */
int lcat_cuda_attention_tc_f32(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                               const lcat_f32_tensor *v, int causal,
                               lcat_f32_tensor *out) {
    if (!q || !k || !v || !out || q->ndim != 3 || k->ndim != 3 || v->ndim != 3)
        return set_error_msg("attn_tc: bad arguments");
    if (!q->data || !k->data || !v->data) return set_error_msg("attn_tc: null data");
    int64_t seq = q->shape[0], heads = q->shape[1], dim = q->shape[2];
    int64_t kseq = k->shape[0];
    if (k->shape[1] != heads || v->shape[1] != heads ||
        k->shape[2] != dim || v->shape[2] != dim || v->shape[0] != kseq)
        return set_error_msg("attn_tc: shape mismatch");

    memset(out, 0, sizeof(*out));
    int64_t shape[3] = { seq, heads, dim };
    size_t elems = (size_t)seq * heads * dim;
    if (!alloc_output(out, 3, shape, elems))
        return set_error_msg("attn_tc: output allocation failed");

    float *d_q = NULL, *d_k = NULL, *d_v = NULL, *d_o = NULL;
    int ok = 0;
    if (!set_cuda_error("cudaMalloc(attn_tc host q)",
                        cudaMalloc((void **)&d_q, elems * sizeof(float))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(attn_tc host k)",
                        cudaMalloc((void **)&d_k,
                                   (size_t)kseq * heads * dim * sizeof(float))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(attn_tc host v)",
                        cudaMalloc((void **)&d_v,
                                   (size_t)kseq * heads * dim * sizeof(float))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(attn_tc host o)",
                        cudaMalloc((void **)&d_o, elems * sizeof(float))))
        goto cleanup;
    if (!set_cuda_error("cudaMemcpy(attn_tc host q)",
            cudaMemcpy(d_q, q->data, elems * sizeof(float),
                       cudaMemcpyHostToDevice)))
        goto cleanup;
    if (!set_cuda_error("cudaMemcpy(attn_tc host k)",
            cudaMemcpy(d_k, k->data, (size_t)kseq * heads * dim * sizeof(float),
                       cudaMemcpyHostToDevice)))
        goto cleanup;
    if (!set_cuda_error("cudaMemcpy(attn_tc host v)",
            cudaMemcpy(d_v, v->data, (size_t)kseq * heads * dim * sizeof(float),
                       cudaMemcpyHostToDevice)))
        goto cleanup;
    if (!attn_tc_dev_core(seq, kseq, heads, dim, causal, d_q, d_k, d_v, d_o))
        goto cleanup;
    if (!lcat_cuda_dev_download(out->data, d_o, elems)) goto cleanup;
    ok = 1;
cleanup:
    if (!ok) lcat_f32_free(out);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    return ok;
}

/* Device-resident entry point: no transfer at all. */
int lcat_cuda_attention_tc_dev(const float *q, const float *k, const float *v,
                               int64_t seq, int64_t kseq, int64_t heads,
                               int64_t dim, int causal, float *out) {
    if (!q || !k || !v || !out) return set_error_msg("attn_tc_dev: null data");
    return attn_tc_dev_core(seq, kseq, heads, dim, causal, q, k, v, out);
}

/* ------------------------------------------------------------------------ */
/* T5 attention with relative-position bias and key padding mask.            */
/* ------------------------------------------------------------------------ */
__global__ void lcat_attention_bias_kernel(const float *q, const float *k,
                                           const float *v, const float *bias,
                                           const uint8_t *mask, float *out,
                                           int heads, int dim, int seq) {
    __shared__ float scratch[128];
    int query = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;
    const float *qv = q + ((int64_t)query * heads + head) * dim;

    float local_max = -INFINITY;
    for (int j = tid; j < seq; j += blockDim.x) {
        if (mask && !mask[j]) continue;
        const float *kv = k + ((int64_t)j * heads + head) * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot += qv[d] * kv[d];
        if (bias) dot += bias[((int64_t)head * seq + query) * seq + j];
        local_max = fmaxf(local_max, dot);
    }
    float maxv = block_reduce_max(local_max, scratch);

    float local_sum = 0.0f;
    for (int j = tid; j < seq; j += blockDim.x) {
        if (mask && !mask[j]) continue;
        const float *kv = k + ((int64_t)j * heads + head) * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot += qv[d] * kv[d];
        if (bias) dot += bias[((int64_t)head * seq + query) * seq + j];
        local_sum += __expf(dot - maxv);
    }
    float sum = block_reduce_sum(local_sum, scratch);
    float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;

    float *dst = out + ((int64_t)query * heads + head) * dim;
    for (int d = tid; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < seq; ++j) {
            if (mask && !mask[j]) continue;
            const float *kv = k + ((int64_t)j * heads + head) * dim;
            float dot = 0.0f;
            for (int p = 0; p < dim; ++p) dot += qv[p] * kv[p];
            if (bias) dot += bias[((int64_t)head * seq + query) * seq + j];
            acc += __expf(dot - maxv) *
                   v[((int64_t)j * heads + head) * dim + d];
        }
        dst[d] = acc * inv_sum;
    }
}

int lcat_cuda_attention_bias_f32(const lcat_f32_tensor *q,
                                 const lcat_f32_tensor *k,
                                 const lcat_f32_tensor *v,
                                 const float *bias, const uint8_t *mask,
                                 lcat_f32_tensor *out) {
    if (!q || !k || !v || !out || q->ndim != 3 || k->ndim != 3 || v->ndim != 3) return 0;
    if (!q->data || !k->data || !v->data) return 0;
    int64_t seq = q->shape[0], heads = q->shape[1], dim = q->shape[2];
    if (k->shape[0] != seq || v->shape[0] != seq ||
        k->shape[1] != heads || v->shape[1] != heads ||
        k->shape[2] != dim || v->shape[2] != dim) return 0;
    if (seq <= 0 || heads <= 0 || dim <= 0 || seq > INT_MAX || heads > INT_MAX || dim > INT_MAX) return 0;
    memset(out, 0, sizeof(*out));
    size_t elements = (size_t)seq * (size_t)heads * (size_t)dim;
    int64_t shape[3] = {seq, heads, dim};
    if (!alloc_output(out, 3, shape, elements)) return 0;

    float *d_q = NULL, *d_k = NULL, *d_v = NULL, *d_bias = NULL, *d_out = NULL;
    uint8_t *d_mask = NULL;
    if (!upload_array(q->data, elements, &d_q)) goto fail;
    if (!upload_array(k->data, elements, &d_k)) goto fail;
    if (!upload_array(v->data, elements, &d_v)) goto fail;
    if (bias && !upload_array(bias, (size_t)heads * (size_t)seq * (size_t)seq, &d_bias)) goto fail;
    if (mask && !upload_array(mask, (size_t)seq, &d_mask)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_out, elements * sizeof(float)));

    lcat_attention_bias_kernel<<<dim3((int)seq, (int)heads), 128>>>(
        d_q, d_k, d_v, d_bias, d_mask, d_out, (int)heads, (int)dim, (int)seq);
    if (!finish_kernel() || !download_output(d_out, out, elements)) goto fail;

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_bias);
    cudaFree(d_mask); cudaFree(d_out);
    return 1;

fail:
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_bias);
    cudaFree(d_mask); cudaFree(d_out);
    lcat_f32_free(out);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* T5 gated FFN activation: gelu_tanh(a) * b                                 */
/* ------------------------------------------------------------------------ */
__global__ void lcat_gelu_mul_kernel(const float *a, const float *b,
                                     float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    float gelu = 0.5f * x * (1.0f + tanhf(inner));
    out[i] = gelu * b[i];
}

__global__ void lcat_gelu_kernel(const float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    /* erff keeps Whisper's exact GELU close to PyTorch's F.gelu; the tanh
     * approximation used by lcat_gelu_mul_kernel is noticeably different. */
    out[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.7071067811865476f));
}

int lcat_cuda_gelu_f32(const lcat_f32_tensor *x, lcat_f32_tensor *out) {
    if (!x || !out || !x->data) return 0;
    size_t n = 1;
    for (int i = 0; i < x->ndim && i < 4; ++i) n *= (size_t)x->shape[i];
    if (!n || n > INT_MAX) return 0;
    memset(out, 0, sizeof(*out));
    if (!alloc_output(out, x->ndim, x->shape, n)) return 0;
    float *d_x = NULL, *d_o = NULL;
    if (!upload_array(x->data, n, &d_x)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_o, n * sizeof(float)));
    lcat_gelu_kernel<<<(int)((n + 255) / 256), 256>>>(d_x, d_o, (int)n);
    if (!finish_kernel() || !download_output(d_o, out, n)) goto fail;
    cudaFree(d_x); cudaFree(d_o);
    return 1;
fail:
    cudaFree(d_x); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

int lcat_cuda_gelu_mul_f32(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                           lcat_f32_tensor *out) {
    if (!a || !b || !out || !a->data || !b->data) return 0;
    size_t n = 1;
    int ndim = a->ndim < 4 ? a->ndim : 4;
    for (int i = 0; i < ndim; ++i) {
        if (b->ndim != a->ndim || b->shape[i] != a->shape[i]) return 0;
        n *= (size_t)a->shape[i];
    }
    if (!n || n > INT_MAX) return 0;
    memset(out, 0, sizeof(*out));
    if (!alloc_output(out, a->ndim, a->shape, n)) return 0;

    float *d_a = NULL, *d_b = NULL, *d_o = NULL;
    int threads = 256, blocks = 1;
    if (!upload_array(a->data, n, &d_a)) goto fail;
    if (!upload_array(b->data, n, &d_b)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_o, n * sizeof(float)));
    blocks = (int)((n + threads - 1) / threads);
    lcat_gelu_mul_kernel<<<blocks, threads>>>(d_a, d_b, d_o, (int)n);
    if (!finish_kernel() || !download_output(d_o, out, n)) goto fail;

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_o);
    return 1;

fail:
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* LongCat DiT primitives                                                    */
/* ------------------------------------------------------------------------ */
__global__ void lcat_layernorm_kernel(const float *x, const float *gain,
                                      const float *bias, float *out,
                                      int dim, float eps, int has_gain, int has_bias) {
    __shared__ float scratch[256];
    int tid = threadIdx.x;
    int64_t row = blockIdx.x;
    const float *src = x + row * dim;
    /* LayerNorm needs the mean as well as the second moment. The previous
     * implementation skipped the mean subtraction and quietly computed a
     * zero-centred RMS norm, which biased every adaLN branch. */
    float sum = 0.0f, sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        sum += src[i];
        sq += src[i] * src[i];
    }
    scratch[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) scratch[tid] += scratch[tid + off];
        __syncthreads();
    }
    float mean = scratch[0] / (float)dim;
    __syncthreads();
    scratch[tid] = sq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) scratch[tid] += scratch[tid + off];
        __syncthreads();
    }
    float var = fmaxf(scratch[0] / (float)dim - mean * mean, 0.0f);
    float inv = rsqrtf(var + eps);
    __syncthreads();
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = (src[i] - mean) * inv;
        if (has_gain) v *= gain[i];
        if (has_bias) v += bias[i];
        out[row * dim + i] = v;
    }
}

int lcat_cuda_layernorm_f32(const lcat_f32_tensor *x, const float *gain,
                            const float *bias, float eps, lcat_f32_tensor *out) {
    if (!x || !x->data || !out || x->ndim < 1 || eps <= 0.0f) return 0;
    int64_t dim = x->shape[x->ndim - 1], rows = 1;
    for (int i = 0; i < x->ndim - 1; ++i) rows *= x->shape[i];
    if (dim <= 0 || rows <= 0 || dim > INT_MAX || rows > INT_MAX) return 0;
    size_t n = (size_t)rows * (size_t)dim;
    memset(out, 0, sizeof(*out));
    if (!alloc_output(out, x->ndim, x->shape, n)) return 0;
    float *d_x = NULL, *d_gain = NULL, *d_bias = NULL, *d_o = NULL;
    if (!upload_array(x->data, n, &d_x)) goto fail;
    if (gain && !upload_array(gain, (size_t)dim, &d_gain)) goto fail;
    if (bias && !upload_array(bias, (size_t)dim, &d_bias)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_o, n * sizeof(float)));
    lcat_layernorm_kernel<<<(int)rows, 256>>>(d_x, d_gain, d_bias, d_o,
        (int)dim, eps, gain ? 1 : 0, bias ? 1 : 0);
    if (!finish_kernel() || !download_output(d_o, out, n)) goto fail;
    cudaFree(d_x); cudaFree(d_gain); cudaFree(d_bias); cudaFree(d_o);
    return 1;
fail:
    cudaFree(d_x); cudaFree(d_gain); cudaFree(d_bias); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

__global__ void lcat_affine_kernel(const float *x, const float *scale,
                                   const float *shift, float *out, int n, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int d = i % dim;
    out[i] = x[i] * (1.0f + scale[d]) + shift[d];
}

int lcat_cuda_affine_f32(const lcat_f32_tensor *x, const float *scale,
                         const float *shift, lcat_f32_tensor *out) {
    if (!x || !x->data || !scale || !shift || !out || x->ndim < 1) return 0;
    int64_t dim = x->shape[x->ndim - 1], n = 1;
    for (int i = 0; i < x->ndim; ++i) n *= x->shape[i];
    if (dim <= 0 || n <= 0 || n > INT_MAX) return 0;
    memset(out, 0, sizeof(*out));
    if (!alloc_output(out, x->ndim, x->shape, (size_t)n)) return 0;
    float *d_x = NULL, *d_s = NULL, *d_b = NULL, *d_o = NULL;
    int threads = 256, blocks = (int)((n + threads - 1) / threads);
    if (!upload_array(x->data, (size_t)n, &d_x)) goto fail;
    if (!upload_array(scale, (size_t)dim, &d_s)) goto fail;
    if (!upload_array(shift, (size_t)dim, &d_b)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_o, (size_t)n * sizeof(float)));
    lcat_affine_kernel<<<blocks, threads>>>(d_x, d_s, d_b, d_o, (int)n, (int)dim);
    if (!finish_kernel() || !download_output(d_o, out, (size_t)n)) goto fail;
    cudaFree(d_x); cudaFree(d_s); cudaFree(d_b); cudaFree(d_o);
    return 1;
fail:
    cudaFree(d_x); cudaFree(d_s); cudaFree(d_b); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

__global__ void lcat_add_bias_kernel(const float *x, const float *bias,
                                     float *out, int n, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + bias[i % dim];
}

int lcat_cuda_add_bias_f32(const lcat_f32_tensor *x, const float *bias,
                           lcat_f32_tensor *out) {
    if (!x || !x->data || !bias || !out || x->ndim < 1) return 0;
    int64_t dim = x->shape[x->ndim - 1], n = 1;
    for (int i = 0; i < x->ndim; ++i) n *= x->shape[i];
    if (dim <= 0 || n <= 0 || n > INT_MAX) return 0;
    memset(out, 0, sizeof(*out));
    if (!alloc_output(out, x->ndim, x->shape, (size_t)n)) return 0;
    float *d_x = NULL, *d_b = NULL, *d_o = NULL;
    int threads = 256, blocks = (int)((n + threads - 1) / threads);
    if (!upload_array(x->data, (size_t)n, &d_x)) goto fail;
    if (!upload_array(bias, (size_t)dim, &d_b)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_o, (size_t)n * sizeof(float)));
    lcat_add_bias_kernel<<<blocks, threads>>>(d_x, d_b, d_o, (int)n, (int)dim);
    if (!finish_kernel() || !download_output(d_o, out, (size_t)n)) goto fail;
    cudaFree(d_x); cudaFree(d_b); cudaFree(d_o);
    return 1;
fail:
    cudaFree(d_x); cudaFree(d_b); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

__global__ void lcat_gated_residual_kernel(float *x, const float *y,
                                           const float *gate, int n, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i] * gate[i % dim];
}

int lcat_cuda_gated_residual_f32(lcat_f32_tensor *x,
                                 const lcat_f32_tensor *y, const float *gate) {
    if (!x || !x->data || !y || !y->data || !gate || x->ndim < 1) return 0;
    int64_t n = 1, dim = x->shape[x->ndim - 1];
    for (int i = 0; i < x->ndim; ++i) {
        if (y->ndim != x->ndim || y->shape[i] != x->shape[i]) return 0;
        n *= x->shape[i];
    }
    if (n <= 0 || n > INT_MAX) return 0;
    float *d_x = NULL, *d_y = NULL, *d_g = NULL;
    cudaError_t err = cudaSuccess;
    int threads = 256, blocks = (int)((n + threads - 1) / threads);
    if (!upload_array(x->data, (size_t)n, &d_x)) return 0;
    if (!upload_array(y->data, (size_t)n, &d_y)) goto fail;
    if (!upload_array(gate, (size_t)dim, &d_g)) goto fail;
    lcat_gated_residual_kernel<<<blocks, threads>>>(d_x, d_y, d_g, (int)n, (int)dim);
    if (!finish_kernel()) goto fail;
    err = cudaMemcpy(x->data, d_x, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
    if (!set_cuda_error("gated_residual download", err)) goto fail;
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_g);
    return 1;
fail:
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_g);
    return 0;
}

__global__ void lcat_silu_mul_kernel(const float *a, const float *b,
                                     float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (a[i] / (1.0f + __expf(-a[i]))) * b[i];
}

int lcat_cuda_silu_mul_f32(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                           lcat_f32_tensor *out) {
    if (!a || !b || !out || !a->data || !b->data) return 0;
    size_t n = 1;
    int ndim = a->ndim < 4 ? a->ndim : 4;
    for (int i = 0; i < ndim; ++i) {
        if (b->ndim != a->ndim || b->shape[i] != a->shape[i]) return 0;
        n *= (size_t)a->shape[i];
    }
    if (!n || n > INT_MAX) return 0;
    memset(out, 0, sizeof(*out));
    if (!alloc_output(out, a->ndim, a->shape, n)) return 0;
    float *d_a = NULL, *d_b = NULL, *d_o = NULL;
    int threads = 256, blocks = (int)((n + threads - 1) / threads);
    if (!upload_array(a->data, n, &d_a)) goto fail;
    if (!upload_array(b->data, n, &d_b)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_o, n * sizeof(float)));
    lcat_silu_mul_kernel<<<blocks, threads>>>(d_a, d_b, d_o, (int)n);
    if (!finish_kernel() || !download_output(d_o, out, n)) goto fail;
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_o);
    return 1;
fail:
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

__global__ void lcat_apply_rope_kernel(float *q, float *k, const float *cos,
                                       const float *sin, int pairs, int dim, int has_k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    int pair_index = i % (dim / 2);
    int row = i / (dim / 2);
    int64_t base = (int64_t)row * dim + pair_index * 2;
    float c = cos[(int64_t)row * dim + pair_index * 2];
    float s = sin[(int64_t)row * dim + pair_index * 2];
    float q0 = q[base], q1 = q[base + 1];
    q[base] = q0 * c - q1 * s;
    q[base + 1] = q0 * s + q1 * c;
    if (has_k) {
        float k0 = k[base], k1 = k[base + 1];
        k[base] = k0 * c - k1 * s;
        k[base + 1] = k0 * s + k1 * c;
    }
}

int lcat_cuda_apply_rope_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                             const float *cos, const float *sin) {
    if (!q || !q->data || !cos || !sin || q->ndim < 2) return 0;
    int64_t dim = q->shape[q->ndim - 1], rows = 1;
    for (int i = 0; i < q->ndim - 1; ++i) rows *= q->shape[i];
    if (dim < 2 || (dim & 1) || rows <= 0 || dim > INT_MAX) return 0;
    int64_t n = rows * dim, pairs = n / 2;
    if (pairs > INT_MAX) return 0;
    int has_k = k && k->data ? 1 : 0;
    if (has_k) {
        int64_t kn = 1;
        for (int i = 0; i < k->ndim; ++i) kn *= k->shape[i];
        if (k->ndim != q->ndim || kn != n) return 0;  /* full element count, not shape[0]*dim */
    }
    float *d_q = NULL, *d_k = NULL, *d_c = NULL, *d_s = NULL;
    int threads = 256, blocks = (int)((pairs + threads - 1) / threads);
    if (!upload_array(q->data, (size_t)n, &d_q)) return 0;
    if (has_k && !upload_array(k->data, (size_t)n, &d_k)) goto fail;
    if (!upload_array(cos, (size_t)n, &d_c)) goto fail;
    if (!upload_array(sin, (size_t)n, &d_s)) goto fail;
    lcat_apply_rope_kernel<<<blocks, threads>>>(d_q, has_k ? d_k : d_q,
        d_c, d_s, (int)pairs, (int)dim, has_k);
    if (!finish_kernel()) goto fail;
    {
        cudaError_t err = cudaMemcpy(q->data, d_q, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
        if (!set_cuda_error("rope q download", err)) goto fail;
        if (has_k) {
            err = cudaMemcpy(k->data, d_k, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
            if (!set_cuda_error("rope k download", err)) goto fail;
        }
    }
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_c); cudaFree(d_s);
    return 1;
fail:
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_c); cudaFree(d_s);
    return 0;
}

__global__ void lcat_silu_kernel(const float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] / (1.0f + __expf(-x[i]));
}

int lcat_cuda_silu_f32(const lcat_f32_tensor *x, lcat_f32_tensor *out) {
    if (!x || !x->data || !out || x->ndim < 1) return 0;
    size_t n = 1;
    for (int i = 0; i < x->ndim; ++i) n *= (size_t)x->shape[i];
    if (!n || n > INT_MAX) return 0;
    memset(out, 0, sizeof(*out));
    if (!alloc_output(out, x->ndim, x->shape, n)) return 0;
    float *d_x = NULL, *d_o = NULL;
    int threads = 256, blocks = (int)((n + threads - 1) / threads);
    if (!upload_array(x->data, n, &d_x)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_o, n * sizeof(float)));
    lcat_silu_kernel<<<blocks, threads>>>(d_x, d_o, (int)n);
    if (!finish_kernel() || !download_output(d_o, out, n)) goto fail;
    cudaFree(d_x); cudaFree(d_o);
    return 1;
fail:
    cudaFree(d_x); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* Audio-projection primitives                                               */
/* ------------------------------------------------------------------------ */
__global__ void lcat_relu_kernel(const float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fmaxf(x[i], 0.0f);
}

int lcat_cuda_relu_f32(const lcat_f32_tensor *x, lcat_f32_tensor *out) {
    if (!x || !x->data || !out || x->ndim < 1) return 0;
    size_t n = 1;
    for (int i = 0; i < x->ndim; ++i) n *= (size_t)x->shape[i];
    if (!n || n > INT_MAX) return 0;
    memset(out, 0, sizeof(*out));
    if (!alloc_output(out, x->ndim, x->shape, n)) return 0;
    float *d_x = NULL, *d_o = NULL;
    int threads = 256, blocks = (int)((n + threads - 1) / threads);
    if (!upload_array(x->data, n, &d_x)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_o, n * sizeof(float)));
    lcat_relu_kernel<<<blocks, threads>>>(d_x, d_o, (int)n);
    if (!finish_kernel() || !download_output(d_o, out, n)) goto fail;
    cudaFree(d_x); cudaFree(d_o);
    return 1;
fail:
    cudaFree(d_x); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

int lcat_cuda_rope_1d_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                          const float *pos, int n) {
    if (!q || !q->data || !pos || q->ndim != 3 || n <= 0) return 0;
    int heads = (int)q->shape[1], dim = (int)q->shape[2];
    if (heads <= 0 || dim <= 0 || dim % 2 || (int64_t)n * heads * dim > INT_MAX) return 0;
    size_t count = (size_t)n * (size_t)heads * (size_t)dim;
    float *cos = (float *)malloc(count * sizeof(float));
    float *sin = (float *)malloc(count * sizeof(float));
    if (!cos || !sin) { free(cos); free(sin); return 0; }
    for (int t = 0; t < n; ++t) {
        float vals[512];  /* head_dim=128 for LongCat */
        if (dim / 2 > 512) { free(cos); free(sin); return 0; }
        for (int j = 0; j < dim / 2; ++j) {
            double omega = 1.0 / pow(10000.0, (double)(2 * j) / (double)dim);
            double angle = (double)pos[t] * omega;
            vals[2 * j]     = cosf((float)angle);
            vals[2 * j + 1] = sinf((float)angle);
        }
        for (int h = 0; h < heads; ++h) {
            size_t off = ((size_t)t * heads + h) * dim;
            memcpy(cos + off, vals, (size_t)dim * sizeof(float));
            memcpy(sin + off, vals, (size_t)dim * sizeof(float));
        }
    }
    int ok = lcat_cuda_apply_rope_f32(q, k, cos, sin);
    free(cos); free(sin);
    return ok;
}

/* ------------------------------------------------------------------------ */
/* Speaker attention map (H4): only the first `speakers` value channels are
 * needed by speaker_positions, so avoid materialising a full [seq, heads, dim]
 * attention output for a long noise stream.                                  */
/* ------------------------------------------------------------------------ */
__global__ void lcat_speaker_map_kernel(const float *q, const float *k,
                                        const float *v, float *out,
                                        int heads, int dim, int kv,
                                        int speakers) {
    __shared__ float scratch[128];
    int query = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;
    float scale = rsqrtf((float)dim);
    const float *qv = q + ((int64_t)query * heads + head) * dim;

    float local_max = -INFINITY;
    for (int j = tid; j < kv; j += blockDim.x) {
        const float *kv_row = k + ((int64_t)j * heads + head) * dim;
        float dot = 0.0f;
        for (int p = 0; p < dim; ++p) dot += qv[p] * kv_row[p];
        local_max = fmaxf(local_max, dot * scale);
    }
    float maxv = block_reduce_max(local_max, scratch);

    float local_sum = 0.0f;
    for (int j = tid; j < kv; j += blockDim.x) {
        const float *kv_row = k + ((int64_t)j * heads + head) * dim;
        float dot = 0.0f;
        for (int p = 0; p < dim; ++p) dot += qv[p] * kv_row[p];
        local_sum += __expf(dot * scale - maxv);
    }
    float sum = block_reduce_sum(local_sum, scratch);
    float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;

    for (int s = tid; s < speakers; s += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < kv; ++j) {
            const float *kv_row = k + ((int64_t)j * heads + head) * dim;
            float dot = 0.0f;
            for (int p = 0; p < dim; ++p) dot += qv[p] * kv_row[p];
            acc += __expf(dot * scale - maxv) * v[(int64_t)j * speakers + s];
        }
        out[((int64_t)query * heads + head) * speakers + s] = acc * inv_sum;
    }
}

int lcat_cuda_attention_speaker_map_f32(const lcat_f32_tensor *q,
                                        const lcat_f32_tensor *k,
                                        const float *v, int speakers,
                                        lcat_f32_tensor *out) {
    if (!q || !q->data || !k || !k->data || !v || !out || q->ndim != 3 ||
        k->ndim != 3 || speakers <= 0) return 0;
    int64_t seq = q->shape[0], heads = q->shape[1], dim = q->shape[2];
    int64_t kv = k->shape[0];
    if (seq <= 0 || heads <= 0 || dim <= 0 || kv <= 0 || seq > INT_MAX ||
        heads > INT_MAX || dim > INT_MAX || kv > INT_MAX) return 0;
    if (k->shape[1] != heads || k->shape[2] != dim) return 0;
    memset(out, 0, sizeof(*out));
    size_t qn = (size_t)seq * (size_t)heads * (size_t)dim;
    size_t kn = (size_t)kv * (size_t)heads * (size_t)dim;
    size_t on = (size_t)seq * (size_t)heads * (size_t)speakers;
    int64_t oshape[3] = {seq, heads, speakers};
    if (!alloc_output(out, 3, oshape, on)) return 0;

    float *d_q = NULL, *d_k = NULL, *d_v = NULL, *d_o = NULL;
    if (!upload_array(q->data, qn, &d_q)) goto fail;
    if (!upload_array(k->data, kn, &d_k)) goto fail;
    if (!upload_array(v, (size_t)kv * (size_t)speakers, &d_v)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&d_o, on * sizeof(float)));
    lcat_speaker_map_kernel<<<dim3((int)seq, (int)heads), 128>>>(
        d_q, d_k, d_v, d_o, (int)heads, (int)dim, (int)kv, speakers);
    if (!finish_kernel() || !download_output(d_o, out, on)) goto fail;
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    return 1;
fail:
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* K2: Wan VAE causal Conv3d and channel-first RMSNorm                       */
/* ------------------------------------------------------------------------ */
__global__ void lcat_vae_conv3d_kernel(
    int in_c, int out_c, int kt, int kh, int kw,
    int st, int sh, int sw, int pad_t, int pad_s,
    int in_t, int in_h, int in_w, int out_t, int out_h, int out_w,
    const float *x, const float *w, const float *bias, float *out) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)out_c * out_t * out_h * out_w;
    if (index >= total) return;

    int ow = (int)(index % (size_t)out_w); index /= (size_t)out_w;
    int oy = (int)(index % (size_t)out_h); index /= (size_t)out_h;
    int ot = (int)(index % (size_t)out_t);
    int o = (int)(index / (size_t)out_t);

    size_t in_plane = (size_t)in_h * in_w;
    size_t in_frames = in_plane * in_t;
    size_t out_plane = (size_t)out_h * out_w;
    size_t filter_plane = (size_t)kh * kw;
    size_t filter = (size_t)in_c * kt * filter_plane;
    const float *wo = w + (size_t)o * filter;
    float acc = bias ? bias[o] : 0.0f;

    for (int ic = 0; ic < in_c; ++ic) {
        for (int dt = 0; dt < kt; ++dt) {
            int it = ot * st + dt - pad_t;
            if (it < 0 || it >= in_t) continue;
            for (int dy = 0; dy < kh; ++dy) {
                int iy = oy * sh + dy - pad_s;
                if (iy < 0 || iy >= in_h) continue;
                for (int dx = 0; dx < kw; ++dx) {
                    int ix = ow * sw + dx - pad_s;
                    if (ix < 0 || ix >= in_w) continue;
                    size_t wi = ((size_t)ic * kt + dt) * filter_plane +
                                (size_t)dy * kw + dx;
                    size_t xi = (size_t)ic * in_frames + (size_t)it * in_plane +
                                (size_t)iy * in_w + ix;
                    acc += wo[wi] * x[xi];
                }
            }
        }
    }
    out[((size_t)o * out_t + ot) * out_plane + (size_t)oy * out_w + ow] = acc;
}

/* M8c: im2col + SGEMM Conv3d.
 *
 * The naive kernel above costs C_in*kt*kh*kw global loads per output element,
 * which dominates the decoder (measured 7 min for one 64x64 segment).  Turning
 * the convolution into one GEMM per output-position chunk removes the
 * redundant weight reads: the column matrix is materialised once per chunk and
 * multiplied with the [O, K] weight matrix.  Small convolutions keep the naive
 * kernel because the im2col materialisation would cost more than it saves.
 *
 * col layout: [K, n_count] row-major with K = C_in*kt*kh*kw, n a flattened
 * (out_t, out_y, out_x) index.  cuBLAS is column-major, so the GEMM is issued
 * as out^T[n, O] = col^T[n, K] * w^T[K, O]. */
__global__ void lcat_vae_im2col_kernel(
    const float *__restrict__ x, float *__restrict__ col,
    int c_in, int in_t, int in_h, int in_w,
    int kt, int kh, int kw, int st, int sh, int sw, int pad_t, int pad_s,
    int out_t, int out_h, int out_w, long k_total,
    int n_begin, int n_count) {
    long total = k_total * (long)n_count;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        long k = idx / n_count;
        int n = (int)(idx % n_count);
        int n_global = n_begin + n;
        int rem = (int)k;
        int dx = rem % kw; rem /= kw;
        int dy = rem % kh; rem /= kh;
        int dt = rem % kt; rem /= kt;
        int ic = rem;
        int ox = n_global % out_w; n_global /= out_w;
        int oy = n_global % out_h;
        int ot = n_global / out_h;
        int it = ot * st + dt - pad_t;
        int iy = oy * sh + dy - pad_s;
        int ix = ox * sw + dx - pad_s;
        float v = 0.0f;
        if (it >= 0 && it < in_t && iy >= 0 && iy < in_h && ix >= 0 && ix < in_w)
            v = x[((long)ic * in_t + it) * in_h * in_w + (long)iy * in_w + ix];
        col[idx] = v;
    }
}

/* M8l: bf16 im2col.  The VAE checkpoint stores its weights as BF16 and the
 * F32 im2col values are rounded on the way into the column matrix, so the
 * tensor-core GEMM reads bf16 operands and accumulates in F32.  Kept as a
 * separate kernel so the F32 reference path stays bit-for-bit unchanged. */
__global__ void lcat_vae_im2col_bf16_kernel(
    const float *__restrict__ x, __nv_bfloat16 *__restrict__ col,
    int c_in, int in_t, int in_h, int in_w,
    int kt, int kh, int kw, int st, int sh, int sw, int pad_t, int pad_s,
    int out_t, int out_h, int out_w, long k_total,
    int n_begin, int n_count) {
    long total = k_total * (long)n_count;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        long k = idx / n_count;
        int n = (int)(idx % n_count);
        int n_global = n_begin + n;
        int rem = (int)k;
        int dx = rem % kw; rem /= kw;
        int dy = rem % kh; rem /= kh;
        int dt = rem % kt; rem /= kt;
        int ic = rem;
        int ox = n_global % out_w; n_global /= out_w;
        int oy = n_global % out_h;
        int ot = n_global / out_h;
        int it = ot * st + dt - pad_t;
        int iy = oy * sh + dy - pad_s;
        int ix = ox * sw + dx - pad_s;
        float v = 0.0f;
        if (it >= 0 && it < in_t && iy >= 0 && iy < in_h && ix >= 0 && ix < in_w)
            v = x[((long)ic * in_t + it) * in_h * in_w + (long)iy * in_w + ix];
        col[idx] = __float2bfloat16(v);
    }
}

/* Fold the bias and scatter the [O, n_count] GEMM result back into the
 * [O, n_total] output, which is not contiguous along n once chunked. */
__global__ void lcat_vae_conv_scatter_kernel(
    const float *__restrict__ src, const float *__restrict__ bias,
    float *__restrict__ out, int out_c, long n_total,
    int n_begin, int n_count) {
    long total = (long)out_c * n_count;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        int c = (int)(idx / n_count);
        int n = (int)(idx % n_count);
        out[(long)c * n_total + n_begin + n] =
            src[idx] + (bias ? bias[c] : 0.0f);
    }
}

/* 256 MB of column matrix per chunk: large enough for the GEMM to reach peak
 * throughput, small enough that a 96x27x480x832 layer does not need a
 * multi-gigabyte scratch allocation. */
#define LCAT_VAE_COL_BYTES (256u * 1024u * 1024u)

/* Device-resident form: d_x / d_weight / d_bias / d_out all live on the GPU.
 * The host wrapper below uploads and downloads; the streaming decoder uses this
 * one directly so a block's activations never cross PCIe. */
static int vae_conv3d_sgemm_dev(const lcat_conv3d_desc *desc,
                                int in_t, int in_h, int in_w,
                                const float *d_x, const float *d_weight,
                                const float *d_bias, float *d_out,
                                int out_t, int out_h, int out_w) {
    const long k_total = (long)desc->in_channels * desc->kernel_t *
                         desc->kernel_h * desc->kernel_w;
    const long n_total = (long)out_t * out_h * out_w;
    const long out_c = desc->out_channels;
    /* M8l: bf16 tensor-core GEMM was measured but gives NO end-to-end win
     * (GEMM is only ~0.2 s of a 180 s decode) while raising K3 max error from
     * 2.7e-06 to 4.8e-03.  Default to the exact F32 path; keep bf16 behind an
     * explicit opt-in for future GEMM-bound shapes. */
    const char *be = getenv("LCAT_VAE_CONV_BF16");
    int use_bf16 = be && ((!strcmp(be, "1") || !strcmp(be, "on")));

    /* bf16 halves the im2col footprint, so twice as many positions fit in a
     * chunk; the GEMM itself moves onto the tensor cores.  F32 path is kept
     * bit-for-bit for A/B and for the exact Kuae/ComfyUI reference. */
    long n_chunk = (long)(LCAT_VAE_COL_BYTES /
                    ((use_bf16 ? sizeof(__nv_bfloat16) : sizeof(float)) *
                     (size_t)k_total));
    if (n_chunk < 1) n_chunk = 1;
    if (n_chunk > n_total) n_chunk = n_total;

    void *dcol = NULL;      /* float* (F32 path) or bfloat16* (bf16 path) */
    float *dtmp = NULL;
    __nv_bfloat16 *d_wb = NULL;
    int ok = 0;
    if (!set_cuda_error("cudaMalloc(conv3d col)",
                        cudaMalloc(&dcol, (size_t)k_total * (size_t)n_chunk *
                                   (use_bf16 ? sizeof(__nv_bfloat16)
                                             : sizeof(float))))) goto cleanup;
    if (!set_cuda_error("cudaMalloc(conv3d tmp)",
                        cudaMalloc((void **)&dtmp,
                                   (size_t)out_c * (size_t)n_chunk *
                                   sizeof(float)))) goto cleanup;
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        goto cleanup;

    if (use_bf16) {
        /* The checkpoint stores VAE weights as BF16; the decoder uploaded them
         * as F32, so round once here (out_c*k_total elements) and reuse for
         * every chunk.  F32 accumulation keeps the result at bf16 rounding. */
        size_t wb = (size_t)out_c * (size_t)k_total;
        if (!set_cuda_error("cudaMalloc(conv3d wb)",
                            cudaMalloc((void **)&d_wb,
                                       wb * sizeof(*d_wb)))) goto cleanup;
        int wb_blocks = (int)((wb + 255) / 256);
        if (wb_blocks > 65535) wb_blocks = 65535;
        lcat_f32_to_bf16_kernel<<<wb_blocks, 256>>>(d_weight, d_wb, (int64_t)wb);
        if (!finish_kernel()) goto cleanup;
    }

    const float alpha = 1.0f, beta = 0.0f;
    const int conv_prof = getenv("LCAT_VAE_CONV_PROF") != NULL;
    double t_im = 0, t_gemm = 0, t_sc = 0, t_mark = conv_prof ? lcat_now_ms() : 0;
#define CONV_MARK(acc) do { if (conv_prof) { double n_ = lcat_now_ms(); acc += n_ - t_mark; t_mark = n_; } } while (0)
    for (long begin = 0; begin < n_total; begin += n_chunk) {
        long count = n_total - begin < n_chunk ? n_total - begin : n_chunk;
        int n_count = (int)count;
        long col_elems = k_total * count;
        int blocks = (int)((col_elems + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        if (use_bf16)
            lcat_vae_im2col_bf16_kernel<<<blocks, 256>>>(
                d_x, (__nv_bfloat16 *)dcol, desc->in_channels, in_t, in_h, in_w,
                desc->kernel_t, desc->kernel_h, desc->kernel_w,
                desc->stride_t, desc->stride_h, desc->stride_w,
                desc->pad_front, desc->pad_spatial,
                out_t, out_h, out_w, k_total, (int)begin, n_count);
        else
            lcat_vae_im2col_kernel<<<blocks, 256>>>(
                d_x, (float *)dcol, desc->in_channels, in_t, in_h, in_w,
                desc->kernel_t, desc->kernel_h, desc->kernel_w,
                desc->stride_t, desc->stride_h, desc->stride_w,
                desc->pad_front, desc->pad_spatial,
                out_t, out_h, out_w, k_total, (int)begin, n_count);
        if (!finish_kernel()) goto cleanup;
        CONV_MARK(t_im);

        if (use_bf16) {
            /* Same column-major mapping as the F32 cublasSgemm below: row-major
             * col[K,n] = column-major col^T[n,K] (lda=n), row-major w[O,K] =
             * column-major w^T[K,O] (ldb=k), C row-major [O,n] = column-major
             * [n,O] (ldc=n). */
            if (!set_cublas_error("cublasGemmEx(vae conv3d bf16)",
                    cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                 n_count, (int)out_c, (int)k_total, &alpha,
                                 dcol, CUDA_R_16BF, n_count,
                                 d_wb, CUDA_R_16BF, (int)k_total,
                                 &beta, dtmp, CUDA_R_32F, n_count,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
                goto cleanup;
        } else {
            if (!set_cublas_error("cublasSgemm(vae conv3d)",
                    cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                n_count, (int)out_c, (int)k_total,
                                &alpha, (float *)dcol, n_count, d_weight,
                                (int)k_total, &beta, dtmp, n_count))) goto cleanup;
        }
        CONV_MARK(t_gemm);

        long out_elems = out_c * count;
        blocks = (int)((out_elems + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_vae_conv_scatter_kernel<<<blocks, 256>>>(
            dtmp, d_bias, d_out, (int)out_c, n_total, (int)begin, n_count);
        if (!finish_kernel()) goto cleanup;
        CONV_MARK(t_sc);
    }
    if (conv_prof) {
        fprintf(stderr, "conv-prof %s kt*kh*kw=%d in=%d out=%d K=%ld  "
                "im2col %8.1f  gemm %8.1f  scatter %8.1f ms  chunks=%ld\n",
                use_bf16 ? "bf16" : "f32", desc->kernel_t * desc->kernel_h * desc->kernel_w,
                desc->in_channels, (int)out_c, k_total,
                t_im, t_gemm, t_sc, (n_total + n_chunk - 1) / n_chunk);
        fflush(stderr);
    }
#undef CONV_MARK
    ok = 1;
cleanup:
    cudaFree(dcol); cudaFree(dtmp); cudaFree(d_wb);
    return ok;
}

/* Host wrapper: upload the activation, run the device kernel, copy back. */
static int vae_conv3d_sgemm(const lcat_conv3d_desc *desc,
                            int in_t, int in_h, int in_w,
                            const float *x, const float *d_weight,
                            const float *d_bias, float *out,
                            int out_t, int out_h, int out_w) {
    const long out_c = desc->out_channels;
    const long n_total = (long)out_t * out_h * out_w;
    float *dx = NULL, *dout = NULL;
    int ok = 0;
    if (!upload_array(x, (size_t)desc->in_channels * in_t * in_h * in_w, &dx))
        return 0;
    if (!set_cuda_error("cudaMalloc(conv3d out)",
                        cudaMalloc((void **)&dout,
                                   (size_t)out_c * (size_t)n_total *
                                   sizeof(float)))) goto cleanup;
    if (!vae_conv3d_sgemm_dev(desc, in_t, in_h, in_w, dx, d_weight, d_bias,
                              dout, out_t, out_h, out_w)) goto cleanup;
    if (!set_cuda_error("cudaMemcpy(vae conv3d)",
            cudaMemcpy(out, dout, (size_t)out_c * (size_t)n_total *
                                   sizeof(float), cudaMemcpyDeviceToHost)))
        goto cleanup;
    ok = 1;
cleanup:
    cudaFree(dx); cudaFree(dout);
    return ok;
}

int lcat_cuda_vae_conv3d_f32(const lcat_conv3d_desc *desc,
                             int in_t, int in_h, int in_w,
                             const float *x, const float *weight,
                             const float *bias, float *out) {
    if (!desc || !x || !weight || !out || in_t < 1 || in_h < 1 || in_w < 1)
        return set_error_msg("vae_conv3d: bad arguments");
    if (desc->in_channels < 1 || desc->out_channels < 1 ||
        desc->kernel_t < 1 || desc->kernel_h < 1 || desc->kernel_w < 1 ||
        desc->stride_t < 1 || desc->stride_h < 1 || desc->stride_w < 1 ||
        desc->pad_front < 0 || desc->pad_spatial < 0)
        return set_error_msg("vae_conv3d: invalid descriptor");

    int out_t, out_h, out_w;
    lcat_vae_conv3d_shape(desc, in_t, in_h, in_w, &out_t, &out_h, &out_w);
    if (out_t < 1 || out_h < 1 || out_w < 1)
        return set_error_msg("vae_conv3d: output shape invalid");

    size_t xn = (size_t)desc->in_channels * in_t * in_h * in_w;
    size_t wn = (size_t)desc->out_channels * desc->in_channels *
                desc->kernel_t * desc->kernel_h * desc->kernel_w;
    size_t on = (size_t)desc->out_channels * out_t * out_h * out_w;
    float *dx = NULL, *dw = NULL, *db = NULL, *dout = NULL;

    /* The im2col path materialises K*n floats of scratch per chunk, so it only
     * pays off once the convolution has real work to do.  1e7 MACs is roughly
     * where a 64x64 layer with 3x3x3 kernels crosses over. */
    {
        double macs = (double)desc->in_channels * desc->kernel_t *
                      desc->kernel_h * desc->kernel_w *
                      (double)desc->out_channels * out_t * out_h * out_w;
        if (macs >= 1e7) {
            int ok;
            if (!upload_array(weight, wn, &dw)) return 0;
            if (bias && !upload_array(bias, (size_t)desc->out_channels, &db)) {
                cudaFree(dw);
                return 0;
            }
            ok = vae_conv3d_sgemm(desc, in_t, in_h, in_w, x, dw, db, out,
                                  out_t, out_h, out_w);
            cudaFree(dw); cudaFree(db);
            return ok;
        }
    }

    int total = (int)on;
    int blocks = (total + 255) / 256;
    if (!upload_array(x, xn, &dx)) goto fail;
    if (!upload_array(weight, wn, &dw)) goto fail;
    if (bias && !upload_array(bias, (size_t)desc->out_channels, &db)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&dout, on * sizeof(float)));

    lcat_vae_conv3d_kernel<<<blocks, 256>>>(
        desc->in_channels, desc->out_channels,
        desc->kernel_t, desc->kernel_h, desc->kernel_w,
        desc->stride_t, desc->stride_h, desc->stride_w,
        desc->pad_front, desc->pad_spatial,
        in_t, in_h, in_w, out_t, out_h, out_w,
        dx, dw, db, dout);
    if (!finish_kernel()) goto fail;
    {
        cudaError_t err = cudaMemcpy(out, dout, on * sizeof(float),
                                     cudaMemcpyDeviceToHost);
        if (!set_cuda_error("cudaMemcpy(DeviceToHost)", err)) goto fail;
    }
    cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(dout);
    return 1;
fail:
    cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(dout);
    return 0;
}

__global__ void lcat_vae_rms_norm_kernel(const float *x, const float *gamma,
                                         int channels, size_t pixels, float eps,
                                         float *out) {
    size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pixels) return;
    float ss = 0.0f;
    for (int c = 0; c < channels; ++c) {
        float v = x[(size_t)c * pixels + p];
        ss += v * v;
    }
    float norm = sqrtf(ss);
    if (norm < eps) norm = eps;
    float scale = sqrtf((float)channels) / norm;
    for (int c = 0; c < channels; ++c) {
        size_t i = (size_t)c * pixels + p;
        out[i] = x[i] * scale * gamma[c];
    }
}

int lcat_cuda_vae_rms_norm_f32(const float *x, const float *gamma,
                               int channels, int frames, int height, int width,
                               float eps, float *out) {
    if (!x || !gamma || !out || channels < 1 || frames < 1 ||
        height < 1 || width < 1 || eps <= 0.0f)
        return set_error_msg("vae_rms_norm: bad arguments");
    size_t xn = (size_t)channels * frames * height * width;
    size_t pixels = (size_t)frames * height * width;
    float *dx = NULL, *dg = NULL, *dout = NULL;
    int total = (int)pixels;
    int blocks = (total + 255) / 256;
    if (!upload_array(x, xn, &dx)) goto fail;
    if (!upload_array(gamma, (size_t)channels, &dg)) goto fail;
    LCAT_CUDA_CHECK(cudaMalloc((void **)&dout, xn * sizeof(float)));
    lcat_vae_rms_norm_kernel<<<blocks, 256>>>(
        dx, dg, channels, pixels, eps, dout);
    if (!finish_kernel()) goto fail;
    {
        cudaError_t err = cudaMemcpy(out, dout, xn * sizeof(float),
                                     cudaMemcpyDeviceToHost);
        if (!set_cuda_error("cudaMemcpy(DeviceToHost)", err)) goto fail;
    }
    cudaFree(dx); cudaFree(dg); cudaFree(dout);
    return 1;
fail:
    cudaFree(dx); cudaFree(dg); cudaFree(dout);
    return 0;
}

/* M8c: Wan VAE spatial self-attention, one frame at a time.
 *
 * The host implementation is a triple loop in double precision: at the
 * 480x832 latent resolution (60x104 = 6240 tokens, 384 channels) a single
 * frame costs 2*6240^2*384 = 30 GFLOP, which is ~6 s per frame on one core and
 * dominates the decoder once the convolutions are on the GPU.  Here the same
 * math runs as two SGEMMs plus a softmax over a materialised [N, N] score
 * matrix (156 MB at that resolution, comfortably inside 24 GB).
 *
 * qkv is channel-major [3C, T, N]; out is [C, T, N] like the host version. */
__global__ void lcat_vae_attn_gather_kernel(
    const float *__restrict__ qkv, float *__restrict__ q,
    float *__restrict__ k, float *__restrict__ v,
    int channels, int frames, int tokens, int f) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)tokens * channels;
    if (idx >= total) return;
    int i = (int)(idx / channels);
    int ch = (int)(idx % channels);
    long base = (long)f * tokens + i;
    long stride = (long)frames * tokens;
    q[idx] = qkv[(long)ch * stride + base];
    k[idx] = qkv[(long)(channels + ch) * stride + base];
    v[idx] = qkv[(long)(2 * channels + ch) * stride + base];
}

__global__ void lcat_vae_attn_softmax_kernel(float *__restrict__ s,
                                             int tokens, float scale) {
    int row = blockIdx.x;
    if (row >= tokens) return;
    float *r = s + (long)row * tokens;
    __shared__ float red[256];
    int tid = threadIdx.x;
    float m = -INFINITY;
    for (int j = tid; j < tokens; j += blockDim.x) {
        float val = r[j] * scale;
        r[j] = val;
        if (val > m) m = val;
    }
    red[tid] = m;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step && red[tid + step] > red[tid]) red[tid] = red[tid + step];
        __syncthreads();
    }
    m = red[0];
    float sum = 0.0f;
    for (int j = tid; j < tokens; j += blockDim.x) {
        float e = __expf(r[j] - m);
        r[j] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step) red[tid] += red[tid + step];
        __syncthreads();
    }
    float inv = 1.0f / red[0];
    for (int j = tid; j < tokens; j += blockDim.x) r[j] *= inv;
}

__global__ void lcat_vae_attn_scatter_kernel(
    const float *__restrict__ o, float *__restrict__ out,
    int channels, int frames, int tokens, int f) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)tokens * channels;
    if (idx >= total) return;
    int i = (int)(idx / channels);
    int ch = (int)(idx % channels);
    out[(long)ch * (long)frames * tokens + (long)f * tokens + i] = o[idx];
}

/* Device-resident form: d_qkv and d_out are already on the GPU. */
int lcat_cuda_vae_attention_dev(const float *d_qkv, int channels, int frames,
                                int tokens, float *d_out) {
    if (!d_qkv || !d_out || channels < 1 || frames < 1 || tokens < 1)
        return set_error_msg("vae_attention_dev: bad arguments");
    const long nc = (long)tokens * channels;
    const long nn = (long)tokens * tokens;
    float *dq = NULL, *dk = NULL, *dv = NULL;
    float *ds = NULL, *dprod = NULL;
    int ok = 0;
    if (!set_cuda_error("cudaMalloc(vae attn q)",
                        cudaMalloc((void **)&dq, (size_t)nc * sizeof(float))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(vae attn k)",
                        cudaMalloc((void **)&dk, (size_t)nc * sizeof(float))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(vae attn v)",
                        cudaMalloc((void **)&dv, (size_t)nc * sizeof(float))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(vae attn s)",
                        cudaMalloc((void **)&ds, (size_t)nn * sizeof(float))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(vae attn prod)",
                        cudaMalloc((void **)&dprod, (size_t)nc * sizeof(float))))
        goto cleanup;
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        goto cleanup;

    const float one = 1.0f, zero = 0.0f;
    const float scale = 1.0f / sqrtf((float)channels);
    int gblocks = (int)((nc + 255) / 256);
    if (gblocks > 65535) gblocks = 65535;
    int sblocks = gblocks;

    for (int f = 0; f < frames; ++f) {
        lcat_vae_attn_gather_kernel<<<gblocks, 256>>>(
            d_qkv, dq, dk, dv, channels, frames, tokens, f);
        if (!finish_kernel()) goto cleanup;

        /* cuBLAS writes C column-major, so asking for C[n][m] = S^T[n][m]
         * makes the buffer row-major S -- which is the layout the row-wise
         * softmax below needs.  With A=k (OP_T) and B=q (OP_N) both declared
         * as [channels, tokens] column-major views of the row-major [tokens,
         * channels] buffers, lda = ldb = channels stays >= the operand rows
         * even when tokens > channels. */
        if (!set_cublas_error("cublasSgemm(vae attn scores)",
                cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            tokens, tokens, channels, &one,
                            dk, channels, dq, channels, &zero, ds, tokens)))
            goto cleanup;

        lcat_vae_attn_softmax_kernel<<<tokens, 256>>>(ds, tokens, scale);
        if (!finish_kernel()) goto cleanup;

        /* O^T = V^T * S^T, i.e. O = S * V. */
        if (!set_cublas_error("cublasSgemm(vae attn values)",
                cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            channels, tokens, tokens, &one,
                            dv, channels, ds, tokens, &zero, dprod, channels)))
            goto cleanup;

        lcat_vae_attn_scatter_kernel<<<sblocks, 256>>>(
            dprod, d_out, channels, frames, tokens, f);
        if (!finish_kernel()) goto cleanup;
    }
    ok = 1;
cleanup:
    cudaFree(dq); cudaFree(dk); cudaFree(dv);
    cudaFree(ds); cudaFree(dprod);
    return ok;
}

int lcat_cuda_vae_attention_f32(const float *qkv, int channels, int frames,
                                int tokens, float *out) {
    if (!qkv || !out || channels < 1 || frames < 1 || tokens < 1)
        return set_error_msg("vae_attention: bad arguments");
    float *dqkv = NULL, *dout = NULL;
    int ok = 0;
    if (!upload_array(qkv, (size_t)3 * channels * frames * tokens, &dqkv))
        return 0;
    if (!set_cuda_error("cudaMalloc(vae attn out)",
                        cudaMalloc((void **)&dout,
                                   (size_t)channels * frames * tokens *
                                   sizeof(float)))) goto cleanup;
    if (!lcat_cuda_vae_attention_dev(dqkv, channels, frames, tokens, dout))
        goto cleanup;
    if (!set_cuda_error("cudaMemcpy(vae attention)",
            cudaMemcpy(out, dout,
                       (size_t)channels * frames * tokens * sizeof(float),
                       cudaMemcpyDeviceToHost))) goto cleanup;
    ok = 1;
cleanup:
    cudaFree(dqkv); cudaFree(dout);
    return ok;
}

/* --- M8c: device-resident VAE helpers ------------------------------------ */
void *lcat_cuda_vae_dev_alloc(size_t bytes) {
    void *p = NULL;
    if (!bytes) return NULL;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        set_error_msg("cudaMalloc(vae): %s", cudaGetErrorString(cudaGetLastError()));
        return NULL;
    }
    return p;
}

void lcat_cuda_vae_dev_free(void *p) {
    if (p) cudaFree(p);
}

int lcat_cuda_vae_upload(const void *host, size_t bytes, void *dev) {
    if (!host || !dev || !bytes) return set_error_msg("vae_upload: bad args");
    return set_cuda_error("cudaMemcpy(vae upload)",
                          cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice));
}

int lcat_cuda_vae_download(const void *dev, void *host, size_t bytes) {
    if (!dev || !host || !bytes) return set_error_msg("vae_download: bad args");
    return set_cuda_error("cudaMemcpy(vae download)",
                          cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost));
}

/* M8m: copy one chunk between a host [C,frames,H,W] tensor and a compact
 * device [C,n,H,W] buffer.  The whole-clip activation is too large to keep in
 * VRAM at 480x832/49 frames (~7.5 GB each for input and output), so the
 * streaming decoder uploads/downloads one chunk at a time.  cudaMemcpy2D
 * gathers the per-channel frame offset without a host staging buffer. */
int lcat_cuda_vae_upload_frames_strided(const float *host, float *dev,
                                        int channels, int frames, int offset,
                                        int n, size_t plane) {
    if (!host || !dev || channels < 1 || frames < 1 || n < 1 || !plane ||
        offset < 0 || offset + n > frames)
        return set_error_msg("vae_upload_frames: bad arguments");
    size_t width = (size_t)n * plane * sizeof(float);
    return set_cuda_error("cudaMemcpy2D(vae upload frames)",
        cudaMemcpy2D(dev, width,
                     host + (size_t)offset * plane,
                     (size_t)frames * plane * sizeof(float),
                     width, (size_t)channels, cudaMemcpyHostToDevice));
}

int lcat_cuda_vae_download_frames_strided(const float *dev, float *host,
                                          int channels, int frames, int offset,
                                          int n, size_t plane) {
    if (!host || !dev || channels < 1 || frames < 1 || n < 1 || !plane ||
        offset < 0 || offset + n > frames)
        return set_error_msg("vae_download_frames: bad arguments");
    size_t width = (size_t)n * plane * sizeof(float);
    return set_cuda_error("cudaMemcpy2D(vae download frames)",
        cudaMemcpy2D(host + (size_t)offset * plane,
                     (size_t)frames * plane * sizeof(float),
                     dev, width, width, (size_t)channels,
                     cudaMemcpyDeviceToHost));
}

int lcat_cuda_vae_rms_norm_dev(const float *d_x, const float *d_gamma,
                               int channels, int frames, int height, int width,
                               float eps, float *d_out) {
    if (!d_x || !d_gamma || !d_out || channels < 1 || frames < 1 ||
        height < 1 || width < 1 || eps <= 0.0f)
        return set_error_msg("vae_rms_norm_dev: bad arguments");
    size_t pixels = (size_t)frames * height * width;
    int blocks = (int)((pixels + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_vae_rms_norm_kernel<<<blocks, 256>>>(
        d_x, d_gamma, channels, pixels, eps, d_out);
    return finish_kernel();
}

__global__ void lcat_vae_nearest2x_kernel(const float *__restrict__ src,
                                          float *__restrict__ out,
                                          int c, int h, int w,
                                          long src_stride) {
    int h2 = h * 2, w2 = w * 2;
    long total = (long)c * h2 * w2;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        int ch = (int)(idx / ((long)h2 * w2));
        long rem = idx % ((long)h2 * w2);
        int y = (int)(rem / w2);
        int x = (int)(rem % w2);
        out[idx] = src[(long)ch * src_stride + (long)(y >> 1) * w + (x >> 1)];
    }
}

int lcat_cuda_vae_nearest2x_dev(const float *d_src, size_t src_stride,
                                float *d_out, int c, int h, int w) {
    if (!d_src || !d_out || c < 1 || h < 1 || w < 1)
        return set_error_msg("vae_nearest2x: bad arguments");
    long total = (long)c * (h * 2) * (w * 2);
    int blocks = (int)((total + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_vae_nearest2x_kernel<<<blocks, 256>>>(
        d_src, d_out, c, h, w, (long)src_stride);
    return finish_kernel();
}

__global__ void lcat_vae_silu_kernel(float *__restrict__ x, long n) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long)gridDim.x * blockDim.x) {
        float v = x[i];
        x[i] = v / (1.0f + __expf(-v));
    }
}

int lcat_cuda_vae_silu_dev(float *d_x, size_t n) {
    if (!d_x || !n) return set_error_msg("vae_silu: bad arguments");
    int blocks = (int)((n + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_vae_silu_kernel<<<blocks, 256>>>(d_x, (long)n);
    return finish_kernel();
}

__global__ void lcat_vae_add_kernel(float *__restrict__ x,
                                    const float *__restrict__ y, long n) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long)gridDim.x * blockDim.x)
        x[i] += y[i];
}

int lcat_cuda_vae_add_dev(float *d_x, const float *d_y, size_t n) {
    if (!d_x || !d_y || !n) return set_error_msg("vae_add: bad arguments");
    int blocks = (int)((n + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_vae_add_kernel<<<blocks, 256>>>(d_x, d_y, (long)n);
    return finish_kernel();
}

int lcat_cuda_vae_copy_dev(float *d_dst, const float *d_src, size_t n) {
    if (!d_dst || !d_src || !n) return set_error_msg("vae_copy: bad arguments");
    return set_cuda_error("cudaMemcpy(vae copy)",
                          cudaMemcpy(d_dst, d_src, n * sizeof(float),
                                     cudaMemcpyDeviceToDevice));
}

/* M8m: one channel-major frame-copy kernel serves every layout shuffle in the
 * device-resident streaming decoder:
 *   dst[ch*dst_f + dst_off + f] = src[ch*src_f + src_off + f], f in [0,n).
 * Used for frame_slice, cache2 build/update and frame_tail. */
__global__ void lcat_vae_frames_copy_kernel(const float *__restrict__ src,
                                            float *__restrict__ dst,
                                            int channels, int src_f, int dst_f,
                                            int src_off, int dst_off, int n,
                                            long plane) {
    long total = (long)channels * n * plane;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (long)gridDim.x * blockDim.x) {
        long ch = idx / (n * plane);
        long rem = idx % (n * plane);
        int f = (int)(rem / plane);
        long p = rem % plane;
        dst[(ch * dst_f + dst_off + f) * plane + p] =
            src[(ch * src_f + src_off + f) * plane + p];
    }
}

int lcat_cuda_vae_frames_copy_dev(const float *d_src, float *d_dst,
                                  int channels, int src_frames, int dst_frames,
                                  int src_off, int dst_off, int n,
                                  size_t plane) {
    if (!d_src || !d_dst || channels < 1 || n < 1 || !plane ||
        src_off < 0 || dst_off < 0 || src_off + n > src_frames ||
        dst_off + n > dst_frames)
        return set_error_msg("vae_frames_copy: bad arguments");
    long total = (long)channels * n * (long)plane;
    int blocks = (int)((total + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_vae_frames_copy_kernel<<<blocks, 256>>>(
        d_src, d_dst, channels, src_frames, dst_frames, src_off, dst_off, n,
        (long)plane);
    return finish_kernel();
}

int lcat_cuda_vae_zero_dev(float *d_x, size_t n) {
    if (!d_x || !n) return set_error_msg("vae_zero: bad arguments");
    return set_cuda_error("cudaMemset(vae zero)",
                          cudaMemset(d_x, 0, n * sizeof(float)));
}

int lcat_cuda_vae_conv3d_dev(const lcat_conv3d_desc *desc,
                             int in_t, int in_h, int in_w,
                             const float *d_x, const float *d_w,
                             const float *d_b, float *d_out) {
    if (!desc || !d_x || !d_w || !d_out || in_t < 1 || in_h < 1 || in_w < 1)
        return set_error_msg("vae_conv3d_dev: bad arguments");
    int out_t, out_h, out_w;
    lcat_vae_conv3d_shape(desc, in_t, in_h, in_w, &out_t, &out_h, &out_w);
    if (out_t < 1 || out_h < 1 || out_w < 1)
        return set_error_msg("vae_conv3d_dev: output shape invalid");
    {
        double macs = (double)desc->in_channels * desc->kernel_t *
                      desc->kernel_h * desc->kernel_w *
                      (double)desc->out_channels * out_t * out_h * out_w;
        if (macs >= 1e7)
            return vae_conv3d_sgemm_dev(desc, in_t, in_h, in_w, d_x, d_w, d_b,
                                        d_out, out_t, out_h, out_w);
    }
    size_t on = (size_t)desc->out_channels * out_t * out_h * out_w;
    int blocks = (int)((on + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_vae_conv3d_kernel<<<blocks, 256>>>(
        desc->in_channels, desc->out_channels,
        desc->kernel_t, desc->kernel_h, desc->kernel_w,
        desc->stride_t, desc->stride_h, desc->stride_w,
        desc->pad_front, desc->pad_spatial,
        in_t, in_h, in_w, out_t, out_h, out_w,
        d_x, d_w, d_b, d_out);
    return finish_kernel();
}

/* ------------------------------------------------------------------------ */
/* L1: Sol-Attn block-sparse self-attention.                                 */
/* Four passes: block pool proxies -> K centring stats -> route bitmap ->   */
/* online-softmax over exact tokens plus pooled block terms.                */
/* ------------------------------------------------------------------------ */
#define SOL_D 128
__device__ __forceinline__ size_t sol_tidx(int t, int h, int d, int H) {
    return (((size_t)t * H + h) * SOL_D + d);
}
__device__ __forceinline__ size_t sol_bidx(int n, int h, int d, int H) {
    return (((size_t)n * H + h) * SOL_D + d);
}
__device__ __forceinline__ size_t sol_eidx(int nb, int h, int n, int H, int N) {
    return ((size_t)nb * H + h) * N + n;
}
__device__ __forceinline__ int sol_block_len(int n, int T) {
    int len = T - n * 64;
    return len > 64 ? 64 : len;
}

__global__ void sol_pool_kernel(const float *q, const float *k, const float *v,
                                float *kc, float *vc, float *qc,
                                int T, int H) {
    int n = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (d >= SOL_D) return;
    int len = sol_block_len(n, T);
    float sk = 0.0f, sv = 0.0f, sq = 0.0f;
    for (int r = 0; r < len; ++r) {
        size_t i = sol_tidx(n * 64 + r, h, d, H);
        sk += k[i];
        sv += v[i];
        sq += q[i];
    }
    size_t b = sol_bidx(n, h, d, H);
    kc[b] = sk / (float)len;
    vc[b] = sv;
    qc[b] = sq / (float)len;
}

__global__ void sol_stats_kernel(const float *kc, float *kmean, float *kvar,
                                 int H, int N) {
    int h = blockIdx.x, d = threadIdx.x;
    if (d >= SOL_D) return;
    double sum = 0.0;
    for (int n = 0; n < N; ++n) sum += kc[sol_bidx(n, h, d, H)];
    float mean = (float)(sum / (double)N);
    kmean[(size_t)h * SOL_D + d] = mean;
    double var = 0.0;
    for (int n = 0; n < N; ++n) {
        float x = kc[sol_bidx(n, h, d, H)] - mean;
        var += (double)x * x;
    }
    kvar[(size_t)h * SOL_D + d] = (float)(var / (double)N);
}

__global__ void sol_route_kernel(const float *qc, const float *kc,
                                 const float *kmean, const float *kvar,
                                 float *colmean, float *thr, uint8_t *exact,
                                 int H, int N, float tau, int token_aug,
                                 int s0, int s1, int sq0, int sq1) {
    __shared__ float svar;
    __shared__ float sbest[SOL_D];
    __shared__ int sidx[SOL_D];
    int nb = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const float log2s = rsqrtf((float)SOL_D) * 1.4426950408889634f;

    if (tid < SOL_D) {
        double v = 0.0;
        for (int d = 0; d < SOL_D; ++d) {
            float qd = qc[sol_bidx(nb, h, d, H)];
            v += (double)qd * qd * kvar[(size_t)h * SOL_D + d];
        }
        if (tid == 0) svar = (float)v;
    }
    __syncthreads();
    float t = tau * sqrtf(svar * log2s * log2s + 1e-6f);
    if (tid == 0) thr[(size_t)nb * H + h] = t;

    for (int n = tid; n < N; n += SOL_D) {
        double dot = 0.0;
        for (int d = 0; d < SOL_D; ++d)
            dot += (double)qc[sol_bidx(nb, h, d, H)] *
                   (kc[sol_bidx(n, h, d, H)] - kmean[(size_t)h * SOL_D + d]);
        float s = (float)(dot * log2s);
        size_t e = sol_eidx(nb, h, n, H, N);
        colmean[e] = s;
        int diff = nb - n;
        if (diff < 0) diff = -diff;
        int forced = diff <= 1 || (n >= s0 && n < s1) || (nb >= sq0 && nb < sq1);
        exact[e] = (uint8_t)((forced || s > t) ? 1 : 0);
    }
    __syncthreads();

    /* token_aug: whole 64-token blocks with the highest centroid score.
     * Deterministic regardless of thread scheduling. */
    int aug_blocks = token_aug / 64;
    for (int a = 0; a < aug_blocks; ++a) {
        float best = -INFINITY;
        int best_idx = -1;
        for (int n = tid; n < N; n += SOL_D) {
            if (exact[sol_eidx(nb, h, n, H, N)]) continue;
            float s = colmean[sol_eidx(nb, h, n, H, N)];
            if (s > best) { best = s; best_idx = n; }
        }
        sbest[tid] = best;
        sidx[tid] = best_idx;
        __syncthreads();
        for (int off = SOL_D / 2; off > 0; off >>= 1) {
            if (tid < off && sbest[tid + off] > sbest[tid]) {
                sbest[tid] = sbest[tid + off];
                sidx[tid] = sidx[tid + off];
            }
            __syncthreads();
        }
        if (tid == 0 && sidx[0] >= 0)
            exact[sol_eidx(nb, h, sidx[0], H, N)] = 1;
        __syncthreads();
    }
}

__global__ void sol_out_kernel(const float *q, const float *k, const float *v,
                               const float *vc, const float *kmean,
                               const float *colmean, const uint8_t *exact,
                               float *out, int T, int H, int N) {
    __shared__ float scratch[128];
    int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, nb = t / 64;
    const float log2s = rsqrtf((float)SOL_D) * 1.4426950408889634f;

    float local_max = -INFINITY;
    for (int n = 0; n < N; ++n) {
        if (exact[sol_eidx(nb, h, n, H, N)]) {
            int len = sol_block_len(n, T);
            for (int r = 0; r < len; ++r) {
                int j = n * 64 + r;
                float dot = 0.0f;
                for (int d = 0; d < SOL_D; ++d)
                    dot += q[sol_tidx(t, h, d, H)] *
                           (k[sol_tidx(j, h, d, H)] - kmean[(size_t)h * SOL_D + d]);
                float s = dot * log2s;
                if (s > local_max) local_max = s;
            }
        } else {
            float s = colmean[sol_eidx(nb, h, n, H, N)];
            if (s > local_max) local_max = s;
        }
    }
    float maxv = block_reduce_max(local_max, scratch);
    if (maxv < -1e30f) maxv = 0.0f;

    /* Work is sharded across the 128 threads here: block_reduce_sum adds the
     * partial sums.  Pass 3 below deliberately recomputes the full numerator
     * per output dimension instead (one thread per d). */
    float local_sum = 0.0f;
    for (int n = tid; n < N; n += 128) {
        if (exact[sol_eidx(nb, h, n, H, N)]) {
            int len = sol_block_len(n, T);
            for (int r = 0; r < len; ++r) {
                int j = n * 64 + r;
                float dot = 0.0f;
                for (int d = 0; d < SOL_D; ++d)
                    dot += q[sol_tidx(t, h, d, H)] *
                           (k[sol_tidx(j, h, d, H)] - kmean[(size_t)h * SOL_D + d]);
                local_sum += exp2f(dot * log2s - maxv);
            }
        } else {
            int len = sol_block_len(n, T);
            local_sum += exp2f(colmean[sol_eidx(nb, h, n, H, N)] - maxv) * len;
        }
    }
    float sum = block_reduce_sum(local_sum, scratch);
    float inv = sum > 0.0f ? 1.0f / sum : 0.0f;

    if (tid < SOL_D) {
        float acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            if (exact[sol_eidx(nb, h, n, H, N)]) {
                int len = sol_block_len(n, T);
                for (int r = 0; r < len; ++r) {
                    int j = n * 64 + r;
                    float dot = 0.0f;
                    for (int d = 0; d < SOL_D; ++d)
                        dot += q[sol_tidx(t, h, d, H)] *
                               (k[sol_tidx(j, h, d, H)] - kmean[(size_t)h * SOL_D + d]);
                    acc += exp2f(dot * log2s - maxv) * v[sol_tidx(j, h, tid, H)];
                }
            } else {
                int len = sol_block_len(n, T);
                size_t b = sol_bidx(n, h, tid, H);
                acc += exp2f(colmean[sol_eidx(nb, h, n, H, N)] - maxv) *
                       vc[sol_bidx(n, h, tid, H)];
            }
        }
        out[sol_tidx(t, h, tid, H)] = acc * inv;
    }
}

int lcat_cuda_sol_attn_f32(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                           const lcat_f32_tensor *v, float tau, int token_aug,
                           int sink0, int sink1, int sink_q0, int sink_q1,
                           lcat_f32_tensor *out) {
    if (!q || !k || !v || !out || !q->data || !k->data || !v->data ||
        q->ndim != 3 || k->ndim != 3 || v->ndim != 3 ||
        q->shape[0] != k->shape[0] || q->shape[0] != v->shape[0] ||
        q->shape[1] != k->shape[1] || q->shape[1] != v->shape[1] ||
        q->shape[2] != SOL_D || k->shape[2] != SOL_D || v->shape[2] != SOL_D ||
        q->shape[0] <= 0 || q->shape[1] <= 0 ||
        q->shape[0] > INT_MAX || q->shape[1] > INT_MAX)
        return set_error_msg("sol_attn: expect q/k/v [tokens,heads,128]");
    if (token_aug < 0 || token_aug > 256 || token_aug % 64)
        return set_error_msg("sol_attn: token_aug must be 0/64/128/256");

    int T = (int)q->shape[0], H = (int)q->shape[1], N = (T + 63) / 64;
    size_t elems = (size_t)T * H * SOL_D;
    size_t blocks = (size_t)N * H * SOL_D;
    size_t route = (size_t)N * H * N;
    float *dq = NULL, *dk = NULL, *dv = NULL, *kc = NULL, *vc = NULL, *qc = NULL;
    float *kmean = NULL, *kvar = NULL, *colmean = NULL, *thr = NULL, *dout = NULL;
    uint8_t *exact = NULL;
    lcat_f32_tensor host = {0};
    int64_t shape[3] = {T, H, SOL_D};
    if (!alloc_output(&host, 3, shape, elems)) return 0;

    if (cudaMalloc((void **)&kc, blocks * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&vc, blocks * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&qc, blocks * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&kmean, (size_t)H * SOL_D * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&kvar, (size_t)H * SOL_D * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&colmean, route * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&thr, (size_t)N * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&exact, route) != cudaSuccess ||
        cudaMalloc((void **)&dout, elems * sizeof(float)) != cudaSuccess) {
        set_cuda_error("sol_attn cudaMalloc", cudaGetLastError());
        goto fail;
    }
    if (cudaMalloc((void **)&dq, elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&dk, elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&dv, elems * sizeof(float)) != cudaSuccess) {
        set_cuda_error("sol_attn cudaMalloc", cudaGetLastError());
        goto fail;
    }
    {
        cudaError_t err = cudaMemcpy(dq, q->data, elems * sizeof(float), cudaMemcpyHostToDevice);
        if (!set_cuda_error("sol_attn q upload", err)) goto fail;
        err = cudaMemcpy(dk, k->data, elems * sizeof(float), cudaMemcpyHostToDevice);
        if (!set_cuda_error("sol_attn k upload", err)) goto fail;
        err = cudaMemcpy(dv, v->data, elems * sizeof(float), cudaMemcpyHostToDevice);
        if (!set_cuda_error("sol_attn v upload", err)) goto fail;
    }

    sol_pool_kernel<<<dim3(N, H), SOL_D>>>(dq, dk, dv, kc, vc, qc, T, H);
    sol_stats_kernel<<<H, SOL_D>>>(kc, kmean, kvar, H, N);
    sol_route_kernel<<<dim3(N, H), SOL_D>>>(qc, kc, kmean, kvar, colmean, thr,
        exact, H, N, tau, token_aug, sink0, sink1, sink_q0, sink_q1);
    sol_out_kernel<<<dim3(T, H), 128>>>(dq, dk, dv, vc, kmean, colmean, exact,
                                         dout, T, H, N);
    if (!finish_kernel() || !download_output(dout, &host, elems)) goto fail;

    *out = host;
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(kc); cudaFree(vc);
    cudaFree(qc); cudaFree(kmean); cudaFree(kvar); cudaFree(colmean);
    cudaFree(thr); cudaFree(exact); cudaFree(dout);
    return 1;
fail:
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(kc); cudaFree(vc);
    cudaFree(qc); cudaFree(kmean); cudaFree(kvar); cudaFree(colmean);
    cudaFree(thr); cudaFree(exact); cudaFree(dout);
    lcat_f32_free(&host);
    return 0;
}

/* M9: device-resident entry point for the block-sparse self-attention.
 * The kernels above already take device pointers; only the operand
 * marshalling and the output allocation differ, so the same code serves both
 * the host-facing wrapper and the DiT device chain. */
int lcat_cuda_sol_attn_dev(const float *dq, const float *dk, const float *dv,
                           int T, int H, float tau, int token_aug,
                           int sink0, int sink1, int sink_q0, int sink_q1,
                           float *dout) {
    if (!dq || !dk || !dv || !dout || T <= 0 || H <= 0) {
        return set_error_msg("sol_attn_dev: bad arguments");
    }
    if (token_aug < 0 || token_aug > 256 || token_aug % 64)
        return set_error_msg("sol_attn_dev: token_aug must be 0/64/128/256");
    int N = (T + 63) / 64;
    size_t blocks = (size_t)N * H * SOL_D;
    size_t route = (size_t)N * H * N;
    float *kc = NULL, *vc = NULL, *qc = NULL;
    float *kmean = NULL, *kvar = NULL, *colmean = NULL, *thr = NULL;
    uint8_t *exact = NULL;
    if (cudaMalloc((void **)&kc, blocks * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&vc, blocks * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&qc, blocks * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&kmean, (size_t)H * SOL_D * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&kvar, (size_t)H * SOL_D * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&colmean, route * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&thr, (size_t)N * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&exact, route) != cudaSuccess) {
        set_cuda_error("sol_attn_dev cudaMalloc", cudaGetLastError());
        cudaFree(kc); cudaFree(vc); cudaFree(qc); cudaFree(kmean);
        cudaFree(kvar); cudaFree(colmean); cudaFree(thr); cudaFree(exact);
        return 0;
    }
    sol_pool_kernel<<<dim3(N, H), SOL_D>>>((float *)dq, (float *)dk, (float *)dv,
                                           kc, vc, qc, T, H);
    sol_stats_kernel<<<H, SOL_D>>>(kc, kmean, kvar, H, N);
    sol_route_kernel<<<dim3(N, H), SOL_D>>>(qc, kc, kmean, kvar, colmean, thr,
        exact, H, N, tau, token_aug, sink0, sink1, sink_q0, sink_q1);
    sol_out_kernel<<<dim3(T, H), 128>>>((float *)dq, (float *)dk, (float *)dv,
                                        vc, kmean, colmean, exact, dout, T, H, N);
    int ok = finish_kernel();
    cudaFree(kc); cudaFree(vc); cudaFree(qc); cudaFree(kmean);
    cudaFree(kvar); cudaFree(colmean); cudaFree(thr); cudaFree(exact);
    if (!ok) set_error_msg("sol_attn_dev: kernel failed");
    return ok;
}

/* M9: interleaved 1-D RoPE for the audio cross-attention, with the position
 * vector staying on the device.  The host path builds [rows,heads,dim]
 * cos/sin tables (25 MB per frame at 1536x4096) and uploads them; this kernel
 * derives the same angles from `pos` (6 KB) instead. */
__global__ void lcat_rope_1d_pos_kernel(float *q, const float *pos, int rows,
                                        int heads, int dim) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t half = (int64_t)rows * heads * (dim / 2);
    if (idx >= half) return;
    int j = (int)(idx % (dim / 2));
    int64_t rest = idx / (dim / 2);
    int h = (int)(rest % heads);
    int r = (int)(rest / heads);
    double omega = 1.0 / pow(10000.0, (double)(2 * j) / (double)dim);
    double angle = (double)pos[r] * omega;
    float c = cosf((float)angle), s = sinf((float)angle);
    float *p = q + ((int64_t)r * heads + h) * dim;
    float x0 = p[2 * j], x1 = p[2 * j + 1];
    p[2 * j] = x0 * c - x1 * s;
    p[2 * j + 1] = x0 * s + x1 * c;
}

int lcat_cuda_dev_rope_1d(float *q, const float *pos, int64_t rows, int heads,
                          int dim) {
    if (!q || !pos || rows <= 0 || heads <= 0 || dim <= 0 || (dim & 1))
        return set_error_msg("dev_rope_1d: bad arguments");
    int64_t half = rows * (int64_t)heads * (dim / 2);
    int64_t blocks = (half + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    lcat_rope_1d_pos_kernel<<<(int)blocks, 256>>>(q, pos, (int)rows, heads, dim);
    return finish_kernel();
}

/* M10: split the audio cross-attention's fused projection.
 *
 * `audio_cross_attn.kv_linear` emits k and v side by side as one [tokens, 2*half]
 * row, and the reference then does `k, v = kv.chunk(2, dim=-1)`.  The attention
 * kernel wants each operand contiguous per head, so the halves have to be
 * gathered out; doing it here keeps the whole audio block on the device. */
__global__ void lcat_split_kv_kernel(const float *__restrict__ src,
                                     float *__restrict__ k,
                                     float *__restrict__ v,
                                     int rows, int half) {
    int64_t total = (int64_t)rows * half;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * blockDim.x) {
        int64_t r = i / half;
        int c = (int)(i - r * half);
        const float *s = src + r * 2 * half;
        k[i] = s[c];
        v[i] = s[c + half];
    }
}

int lcat_cuda_dev_split_kv(const float *kv, float *k, float *v,
                           int64_t rows, int64_t half) {
    if (!kv || !k || !v || rows <= 0 || half <= 0 || rows > INT_MAX ||
        half > INT_MAX)
        return set_error_msg("dev_split_kv: bad arguments");
    int64_t total = rows * half;
    int64_t blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    lcat_split_kv_kernel<<<(int)blocks, 256>>>(kv, k, v, (int)rows, (int)half);
    return 1;
}

/* M10: dst += t * (src - dst), i.e. the reference's `y[1].lerp_(y[0], s)`.
 * The audio block blends the null-audio branch into the real one with this,
 * and it used to be a 25 MB host loop per frame. */
__global__ void lcat_lerp_kernel(float *__restrict__ dst,
                                 const float *__restrict__ src, float t,
                                 int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x)
        dst[i] += t * (src[i] - dst[i]);
}

int lcat_cuda_dev_lerp(float *dst, const float *src, float t, int64_t n) {
    if (!dst || !src || n <= 0) return set_error_msg("dev_lerp: bad arguments");
    int64_t blocks = (n + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    lcat_lerp_kernel<<<(int)blocks, 256>>>(dst, src, t, n);
    return 1;
}


__global__ void lcat_conv2d_f32_kernel(const float *x, const float *w,
                                       const float *bias, float *out,
                                       int in_ch, int H, int W, int out_ch,
                                       int pad) {
    __shared__ float scratch[256];
    int o = blockIdx.x, py = blockIdx.y, px = blockIdx.z, tid = threadIdx.x;
    /* Each thread owns a disjoint slice of the C*3*3 kernel taps.  Computing
     * the full dot product in every thread and reducing would multiply the
     * convolution by blockDim.x (256) and overflow deep RRDB stacks. */
    int taps = in_ch * 9;
    float acc = 0.0f;
    for (int t = tid; t < taps; t += blockDim.x) {
        int c = t / 9;
        int r = t % 9;
        int kh = r / 3, kw = r % 3;
        int iy = py + kh - pad;
        int ix = px + kw - pad;
        if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
        acc += w[(((size_t)o * in_ch + c) * 3 + kh) * 3 + kw] *
               x[((size_t)c * H + iy) * W + ix];
    }
    float sum = block_reduce_sum(acc, scratch);
    if (tid == 0) out[((size_t)o * H + py) * W + px] = sum + (bias ? bias[o] : 0.0f);
}

int lcat_cuda_conv2d_f32(const lcat_f32_tensor *x, const lcat_f32_tensor *w,
                         const float *bias, int pad, lcat_f32_tensor *out) {
    if (!x || !w || !out || !x->data || !w->data || x->ndim != 3 ||
        w->ndim != 4 || w->shape[2] != 3 || w->shape[3] != 3 ||
        x->shape[0] != w->shape[1] || pad != 1 ||
        x->shape[1] <= 0 || x->shape[2] <= 0 || w->shape[0] <= 0 ||
        x->shape[1] > INT_MAX || x->shape[2] > INT_MAX || w->shape[0] > INT_MAX)
        return set_error_msg("conv2d: expect x[C,H,W], w[O,C,3,3], pad=1");
    int C = (int)x->shape[0], H = (int)x->shape[1], W = (int)x->shape[2];
    int O = (int)w->shape[0];
    size_t xn = (size_t)C * H * W, wn = (size_t)O * C * 9, on = (size_t)O * H * W;
    float *dx = NULL, *dw = NULL, *db = NULL, *dout = NULL;
    lcat_f32_tensor host = {0};
    int64_t shape[3] = {O, H, W};
    if (!alloc_output(&host, 3, shape, on)) return 0;
    if (cudaMalloc((void **)&dx, xn * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&dw, wn * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&dout, on * sizeof(float)) != cudaSuccess) {
        set_cuda_error("conv2d cudaMalloc", cudaGetLastError());
        goto fail;
    }
    if (bias && cudaMalloc((void **)&db, (size_t)O * sizeof(float)) != cudaSuccess) {
        set_cuda_error("conv2d bias cudaMalloc", cudaGetLastError());
        goto fail;
    }
    {
        cudaError_t err = cudaMemcpy(dx, x->data, xn * sizeof(float), cudaMemcpyHostToDevice);
        if (!set_cuda_error("conv2d x upload", err)) goto fail;
        err = cudaMemcpy(dw, w->data, wn * sizeof(float), cudaMemcpyHostToDevice);
        if (!set_cuda_error("conv2d w upload", err)) goto fail;
        if (db) {
            err = cudaMemcpy(db, bias, (size_t)O * sizeof(float), cudaMemcpyHostToDevice);
            if (!set_cuda_error("conv2d bias upload", err)) goto fail;
        }
    }
    lcat_conv2d_f32_kernel<<<dim3(O, H, W), 256>>>(dx, dw, db, dout, C, H, W, O, pad);
    if (!finish_kernel() || !download_output(dout, &host, on)) goto fail;
    *out = host;
    cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(dout);
    return 1;
fail:
    cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(dout);
    lcat_f32_free(&host);
    return 0;
}

/* ======================================================================== */
/* M8e: device-resident DiT ops.                                            */
/*                                                                          */
/* Every host-facing op above uploads its input and downloads its output.   */
/* At 37k tokens an activation is 613 MB, so one op costs ~1.2 GB of PCIe    */
/* traffic; a DiT layer runs ~45 of them.  LCAT_GEMM_PROF measured 92% of a  */
/* linear layer's wall time inside those copies while the GEMM itself ran    */
/* at 105 TFLOPS.  These entry points take device pointers, so a whole block */
/* can stay on the GPU between one H2D at the entrance and one D2H at the    */
/* exit -- which is what the reference's dynamic VRAM loading does.          */
/* ======================================================================== */

/* M8r: pointer-stable scratch pool plus allocation-cost diagnostics.
 *
 * The earlier M8q pool attempt stored a size header immediately before each
 * device pointer.  Several call sites do their own pointer arithmetic, so that
 * layout corrupted unrelated allocations.  This version never changes the
 * pointer returned to a caller: a host-side table maps each pooled pointer to
 * its byte capacity and in-use bit.  Unknown pointers still go straight to
 * cudaFree(), so the pool cannot break paths that allocate directly. */
static int g_alloc_stat = -1;
static double g_alloc_ms = 0.0, g_free_ms = 0.0;
static long g_alloc_calls = 0, g_free_calls = 0;
static long g_pool_hits = 0, g_pool_misses = 0;
static long g_pool_recycles = 0, g_pool_unknown_frees = 0, g_pool_double_frees = 0;
static long g_pool_oom_purges = 0, g_pool_oom_retries = 0, g_pool_purged = 0;
static long g_pool_cap_frees = 0;
static size_t g_pool_idle_bytes = 0, g_pool_cap_bytes = 0;
static int g_pool_cap_init = 0;

static int g_dev_pool = -1;
typedef struct {
    void *ptr;
    size_t bytes;
    unsigned char in_use;
} dev_pool_block;
static dev_pool_block *g_dev_pool_blocks = NULL;
static size_t g_dev_pool_count = 0, g_dev_pool_cap = 0;

static int m8r_env_disabled(const char *e) {
    if (!e || !*e) return 0;
    return *e == '0' || *e == 'o' || *e == 'O' ||
           *e == 'f' || *e == 'F' || *e == 'n' || *e == 'N';
}

static int dev_pool_enabled(void) {
    /* Default on after M8r A/B; LCAT_DEV_POOL=0/off/false/no restores the
     * original cudaMalloc/free-per-scratch behaviour for debugging. */
    if (g_dev_pool < 0)
        g_dev_pool = !m8r_env_disabled(getenv("LCAT_DEV_POOL"));
    return g_dev_pool;
}

static int dev_pool_reserve(size_t need) {
    if (g_dev_pool_cap >= need) return 1;
    size_t cap = g_dev_pool_cap ? g_dev_pool_cap : 64;
    while (cap < need) cap *= 2;
    dev_pool_block *next = (dev_pool_block *)realloc(g_dev_pool_blocks,
                                                     cap * sizeof(*next));
    if (!next) return 0;
    g_dev_pool_blocks = next;
    g_dev_pool_cap = cap;
    return 1;
}

static void dev_free_raw(void *p) {
    if (!p) return;
    if (g_alloc_stat < 0) g_alloc_stat = getenv("LCAT_ALLOC_STAT") ? 1 : 0;
    double t0 = g_alloc_stat ? lcat_now_ms() : 0.0;
    cudaFree(p);
    if (g_alloc_stat) { g_free_ms += lcat_now_ms() - t0; g_free_calls++; }
}

static size_t dev_pool_cap_bytes_get(void) {
    if (!g_pool_cap_init) {
        const char *e = getenv("LCAT_DEV_POOL_CAP_MB");
        unsigned long long mb = e && *e ? strtoull(e, NULL, 10) : 4096ULL;
        /* 0 means unlimited; otherwise cap retained idle scratch. */
        g_pool_cap_bytes = mb ? (size_t)(mb * 1024ULL * 1024ULL)
                              : (size_t)-1;
        g_pool_cap_init = 1;
    }
    return g_pool_cap_bytes;
}

/* WDDM can page out device allocations when resident weights, the cond cache
 * and pooled scratch collectively exceed VRAM.  Keeping only a bounded amount
 * of idle scratch avoids that cliff while still recycling the hot per-layer
 * buffers. */
static void dev_pool_enforce_cap(void) {
    size_t cap = dev_pool_cap_bytes_get();
    if (cap == (size_t)-1) return;
    while (g_pool_idle_bytes > cap) {
        size_t best = g_dev_pool_count, i;
        for (i = 0; i < g_dev_pool_count; ++i) {
            if (!g_dev_pool_blocks[i].in_use && g_dev_pool_blocks[i].ptr &&
                (best == g_dev_pool_count ||
                 g_dev_pool_blocks[i].bytes > g_dev_pool_blocks[best].bytes))
                best = i;
        }
        if (best == g_dev_pool_count) break;
        dev_free_raw(g_dev_pool_blocks[best].ptr);
        g_pool_idle_bytes -= g_dev_pool_blocks[best].bytes;
        g_dev_pool_blocks[best].ptr = NULL;
        g_dev_pool_blocks[best].bytes = 0;
        g_pool_cap_frees++;
    }
}

static void dev_pool_purge_free(void) {
    size_t i;
    g_pool_oom_purges++;
    for (i = 0; i < g_dev_pool_count; ++i) {
        if (!g_dev_pool_blocks[i].in_use && g_dev_pool_blocks[i].ptr) {
            dev_free_raw(g_dev_pool_blocks[i].ptr);
            g_pool_idle_bytes -= g_dev_pool_blocks[i].bytes;
            g_dev_pool_blocks[i].ptr = NULL;
            g_dev_pool_blocks[i].bytes = 0;
            g_pool_purged++;
        }
    }
}

static void *dev_alloc_impl(size_t bytes, const char *tag) {
    void *p = NULL;
    cudaError_t err;
    if (g_alloc_stat < 0) g_alloc_stat = getenv("LCAT_ALLOC_STAT") ? 1 : 0;
    if (dev_pool_enabled()) {
        size_t best = g_dev_pool_count, i;
        for (i = 0; i < g_dev_pool_count; ++i) {
            if (!g_dev_pool_blocks[i].in_use && g_dev_pool_blocks[i].ptr &&
                g_dev_pool_blocks[i].bytes >= bytes &&
                (best == g_dev_pool_count ||
                 g_dev_pool_blocks[i].bytes < g_dev_pool_blocks[best].bytes))
                best = i;
        }
        if (best < g_dev_pool_count) {
            g_dev_pool_blocks[best].in_use = 1;
            g_pool_idle_bytes -= g_dev_pool_blocks[best].bytes;
            g_pool_hits++;
            return g_dev_pool_blocks[best].ptr;
        }
    }

    double t0 = g_alloc_stat ? lcat_now_ms() : 0.0;
    err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess && dev_pool_enabled()) {
        dev_pool_purge_free();
        err = cudaMalloc(&p, bytes);
        if (err == cudaSuccess) g_pool_oom_retries++;
    }
    if (!set_cuda_error(tag, err)) return NULL;
    if (g_alloc_stat) { g_alloc_ms += lcat_now_ms() - t0; g_alloc_calls++; }

    if (dev_pool_enabled()) {
        if (!dev_pool_reserve(g_dev_pool_count + 1)) {
            fprintf(stderr, "alloc-pool: host table OOM, returning untracked %p\n", p);
            return p;
        }
        /* Self-healing: CUDA never hands out a live address twice, so any entry
         * still holding `p` is a leftover from a caller that released a pooled
         * buffer with a bare cudaFree.  Drop those entries, otherwise the pool
         * would keep handing the same block to two owners at once. */
        for (size_t i = 0; i < g_dev_pool_count; ++i) {
            if (g_dev_pool_blocks[i].ptr != p) continue;
            if (!g_dev_pool_blocks[i].in_use)
                g_pool_idle_bytes -= g_dev_pool_blocks[i].bytes;
            else
                g_pool_unknown_frees++;
            g_dev_pool_blocks[i].ptr = NULL;
            g_dev_pool_blocks[i].bytes = 0;
            g_dev_pool_blocks[i].in_use = 0;
        }
        g_dev_pool_blocks[g_dev_pool_count].ptr = p;
        g_dev_pool_blocks[g_dev_pool_count].bytes = bytes;
        g_dev_pool_blocks[g_dev_pool_count].in_use = 1;
        g_dev_pool_count++;
        g_pool_misses++;
    }
    return p;
}

static void dev_free_impl(void *p) {
    if (!p) return;
    if (dev_pool_enabled()) {
        size_t i;
        for (i = 0; i < g_dev_pool_count; ++i) {
            if (g_dev_pool_blocks[i].ptr != p) continue;
            if (!g_dev_pool_blocks[i].in_use) {
                g_pool_double_frees++;
                if (getenv("LCAT_ALLOC_STAT"))
                    fprintf(stderr, "alloc-pool: double free ignored for %p\n", p);
                return;
            }
            g_dev_pool_blocks[i].in_use = 0;
            g_pool_idle_bytes += g_dev_pool_blocks[i].bytes;
            g_pool_recycles++;
            dev_pool_enforce_cap();
            return;
        }
        g_pool_unknown_frees++;
    }
    dev_free_raw(p);
}

float *lcat_cuda_dev_alloc(size_t n_floats) {
    if (!n_floats) return NULL;
    return (float *)dev_alloc_impl(n_floats * sizeof(float),
                                   "cudaMalloc(dev_alloc)");
}

/* Byte-granular allocation for bf16 scratch buffers, which are half the size
 * of an equivalent F32 buffer and would otherwise need a rounded-up float
 * count at every call site. */
void *lcat_cuda_dev_alloc_bytes(size_t n_bytes) {
    if (!n_bytes) return NULL;
    return dev_alloc_impl(n_bytes, "cudaMalloc(dev_alloc_bytes)");
}

void lcat_cuda_dev_free(float *p) { dev_free_impl(p); }

void lcat_cuda_alloc_stat_dump(void) {
    if (!getenv("LCAT_ALLOC_STAT")) return;
    fprintf(stderr,
            "alloc-stat malloc %.1f ms (%ld calls)  free %.1f ms (%ld calls)  "
            "pool hit %ld miss %ld recycle %ld unknown-free %ld double-free %ld  "
            "oom-purge %ld retry-ok %ld purged-blocks %ld  "
            "cap-free %ld idle %llu MB\n",
            g_alloc_ms, g_alloc_calls, g_free_ms, g_free_calls,
            g_pool_hits, g_pool_misses, g_pool_recycles,
            g_pool_unknown_frees, g_pool_double_frees,
            g_pool_oom_purges, g_pool_oom_retries, g_pool_purged,
            g_pool_cap_frees,
            (unsigned long long)(g_pool_idle_bytes / (1024ULL * 1024ULL)));
}

/* M8s: PCIe transfer accounting.
 *
 * Every device sub-chain in a DiT block round-trips its activation through
 * these two calls, and at realistic token counts (36k x 4096 F32 = 604 MB per
 * pass) the traffic dominates the block.  Measuring bytes and wall time here
 * is the only way to tell a bandwidth problem apart from a redundant-traffic
 * problem, and those two need opposite fixes. */
static int g_xfer_stat = -1;
static double g_xfer_ms = 0.0;
static long long g_xfer_bytes = 0;
static long long g_xfer_calls = 0;

static double xfer_now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static void xfer_account(size_t bytes, double ms) {
    if (g_xfer_stat < 0) g_xfer_stat = getenv("LCAT_XFER_STAT") ? 1 : 0;
    if (!g_xfer_stat) return;
    g_xfer_bytes += (long long)bytes;
    g_xfer_ms += ms;
    g_xfer_calls += 1;
}

void lcat_cuda_xfer_stat_reset(void) {
    g_xfer_ms = 0.0; g_xfer_bytes = 0; g_xfer_calls = 0;
}

int lcat_cuda_mem_info(uint64_t *free_bytes, uint64_t *total_bytes) {
    size_t f = 0, t = 0;
    cudaError_t err = cudaMemGetInfo(&f, &t);
    if (err != cudaSuccess) return set_cuda_error("cudaMemGetInfo", err);
    if (free_bytes) *free_bytes = (uint64_t)f;
    if (total_bytes) *total_bytes = (uint64_t)t;
    return 1;
}

void lcat_cuda_xfer_stat_dump(const char *tag) {
    if (g_xfer_stat <= 0 || g_xfer_calls == 0) return;
    double gbps = g_xfer_ms > 0.0
        ? (double)g_xfer_bytes / (g_xfer_ms / 1000.0) / 1e9 : 0.0;
    fprintf(stderr,
            "xfer-stat %-12s %8.1f ms  %8.1f MB  %6lld calls  %6.1f GB/s\n",
            tag ? tag : "", g_xfer_ms, (double)g_xfer_bytes / (1024.0 * 1024.0),
            g_xfer_calls, gbps);
    fflush(stderr);
}

int lcat_cuda_dev_upload(float *dev, const float *host, size_t n) {
    if (!dev || !host || !n) return set_error_msg("dev_upload: bad arguments");
    double t0 = xfer_now_ms();
    int rc = set_cuda_error("cudaMemcpy(dev_upload)",
                            cudaMemcpy(dev, host, n * sizeof(float),
                                       cudaMemcpyHostToDevice));
    xfer_account(n * sizeof(float), xfer_now_ms() - t0);
    return rc;
}

int lcat_cuda_dev_download(float *host, const float *dev, size_t n) {
    if (!host || !dev || !n) return set_error_msg("dev_download: bad arguments");
    double t0 = xfer_now_ms();
    int rc = set_cuda_error("cudaMemcpy(dev_download)",
                            cudaMemcpy(host, dev, n * sizeof(float),
                                       cudaMemcpyDeviceToHost));
    xfer_account(n * sizeof(float), xfer_now_ms() - t0);
    return rc;
}

int lcat_cuda_dev_copy(float *dst, const float *src, size_t n) {
    if (!dst || !src || !n) return set_error_msg("dev_copy: bad arguments");
    return set_cuda_error("cudaMemcpy(dev_copy)",
                          cudaMemcpy(dst, src, n * sizeof(float),
                                     cudaMemcpyDeviceToDevice));
}

int lcat_cuda_dev_sync(void) { return finish_kernel(); }

/* M9: zero a device buffer (the padded sol_attn query block needs cond_len
 * zero rows in front so query and key blocks line up). */
int lcat_cuda_dev_zero(float *dst, size_t n) {
    if (!dst || !n) return set_error_msg("dev_zero: bad arguments");
    return set_cuda_error("cudaMemset(dev_zero)",
                          cudaMemset(dst, 0, n * sizeof(float)));
}

/* y[m,n] = x[m,k] * w[k,n] + bias, all device-resident. */
int lcat_cuda_dev_linear(const float *x, int64_t m, int64_t k,
                         const float *w, int64_t n, const float *bias,
                         float *out) {
    if (!x || !w || !out || m <= 0 || k <= 0 || n <= 0)
        return set_error_msg("dev_linear: bad arguments");
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    {
        const float alpha = 1.0f, beta = 0.0f;
        /* Row-major C[m,n] = A[m,k]*B[k,n] as column-major C^T[n,m] =
         * B^T[n,k] * A^T[k,m]; both operands are already row-major on device. */
        if (!set_cublas_error("cublasSgemm(dev_linear)",
                cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            (int)n, (int)m, (int)k, &alpha,
                            w, (int)n, x, (int)k, &beta, out, (int)n)))
            return 0;
    }
    if (bias) {
        int64_t total = m * n;
        if (total <= INT_MAX)
            lcat_add_bias_kernel<<<(int)((total + 255) / 256), 256>>>(
                out, bias, out, (int)total, (int)n);
    }
    return 1;
}

/* Same product on bf16 tensor cores; `w` is a bf16 buffer of [k,n] and
 * `scratch` is a caller-owned bf16 buffer of at least m*k elements. */
int lcat_cuda_dev_linear_wbf16(const float *x, int64_t m, int64_t k,
                               const void *w, int64_t n, const float *bias,
                               float *out, void *scratch) {
    __nv_bfloat16 *cast = (__nv_bfloat16 *)scratch;
    if (!x || !w || !out || !cast || m <= 0 || k <= 0 || n <= 0)
        return set_error_msg("dev_linear_wbf16: bad arguments");
    const size_t x_elems = (size_t)m * (size_t)k;
    {
        int blocks = (int)((x_elems + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_f32_to_bf16_kernel<<<blocks, 256>>>(x, cast, (int64_t)x_elems);
    }
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    {
        const float alpha = 1.0f, beta = 0.0f;
        if (!set_cublas_error("cublasGemmEx(dev_linear_wbf16)",
                cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             (int)n, (int)m, (int)k, &alpha,
                             w, CUDA_R_16BF, (int)n,
                             cast, CUDA_R_16BF, (int)k,
                             &beta, out, CUDA_R_32F, (int)n,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
            return 0;
    }
    if (bias) {
        int64_t total = m * n;
        if (total <= INT_MAX)
            lcat_add_bias_kernel<<<(int)((total + 255) / 256), 256>>>(
                out, bias, out, (int)total, (int)n);
    }
    return 1;
}

/* Upload a [k,n] row-major F32 weight once and keep it as bf16 on the device.
 * bf16 for the whole model is 27 GB, which does not fit next to activations,
 * so the caller decides what to keep resident. */
void *lcat_cuda_dev_weight_bf16(const float *host_w, int64_t k, int64_t n) {
    if (!host_w || k <= 0 || n <= 0) { set_error_msg("dev_weight: bad arguments"); return NULL; }
    size_t elems = (size_t)k * (size_t)n;
    __nv_bfloat16 *d_w = NULL;
    float *d_stage = NULL;
    if (!set_cuda_error("cudaMalloc(dev_weight)",
                        cudaMalloc((void **)&d_w, elems * sizeof(*d_w)))) return NULL;
    if (!set_cuda_error("cudaMalloc(dev_weight stage)",
                        cudaMalloc((void **)&d_stage, elems * sizeof(float)))) {
        cudaFree(d_w); return NULL;
    }
    if (!set_cuda_error("cudaMemcpy(dev_weight stage)",
            cudaMemcpy(d_stage, host_w, elems * sizeof(float),
                       cudaMemcpyHostToDevice))) {
        cudaFree(d_stage); cudaFree(d_w); return NULL;
    }
    {
        int blocks = (int)((elems + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_f32_to_bf16_kernel<<<blocks, 256>>>(d_stage, d_w, (int64_t)elems);
    }
    if (!finish_kernel()) { cudaFree(d_stage); cudaFree(d_w); return NULL; }
    cudaFree(d_stage);
    return (void *)d_w;
}

int lcat_cuda_dev_rmsnorm(const float *x, const float *gain, int64_t rows,
                          int64_t dim, float *out) {
    if (!x || !gain || !out || rows <= 0 || dim <= 0 || rows > INT_MAX)
        return set_error_msg("dev_rmsnorm: bad arguments");
    lcat_rmsnorm_f32_kernel<<<(int)rows, 256>>>(x, gain, out, (int)dim, 1);
    return 1;
}

int lcat_cuda_dev_layernorm(const float *x, const float *gain,
                            const float *bias, int64_t rows, int64_t dim,
                            float *out) {
    if (!x || !out || rows <= 0 || dim <= 0 || rows > INT_MAX)
        return set_error_msg("dev_layernorm: bad arguments");
    lcat_layernorm_kernel<<<(int)rows, 256>>>(x, gain, bias, out, (int)dim,
                                              1e-6f, gain != NULL, bias != NULL);
    return 1;
}

int lcat_cuda_dev_affine(const float *x, const float *scale, const float *shift,
                         int64_t n, int64_t dim, float *out) {
    if (!x || !scale || !shift || !out || n <= 0 || dim <= 0 || n > INT_MAX)
        return set_error_msg("dev_affine: bad arguments");
    lcat_affine_kernel<<<(int)((n + 255) / 256), 256>>>(x, scale, shift, out,
                                                        (int)n, (int)dim);
    return 1;
}

int lcat_cuda_dev_silu(const float *x, int64_t n, float *out) {
    if (!x || !out || n <= 0 || n > INT_MAX)
        return set_error_msg("dev_silu: bad arguments");
    lcat_silu_kernel<<<(int)((n + 255) / 256), 256>>>(x, out, (int)n);
    return 1;
}

int lcat_cuda_dev_silu_mul(const float *a, const float *b, int64_t n,
                           float *out) {
    if (!a || !b || !out || n <= 0 || n > INT_MAX)
        return set_error_msg("dev_silu_mul: bad arguments");
    lcat_silu_mul_kernel<<<(int)((n + 255) / 256), 256>>>(a, b, out, (int)n);
    return 1;
}

/* x += y * gate (in place on device). */
int lcat_cuda_dev_gated_residual(float *x, const float *y, const float *gate,
                                 int64_t n, int64_t dim) {
    if (!x || !y || !gate || n <= 0 || dim <= 0 || n > INT_MAX)
        return set_error_msg("dev_gated_residual: bad arguments");
    lcat_gated_residual_kernel<<<(int)((n + 255) / 256), 256>>>(x, y, gate,
                                                               (int)n, (int)dim);
    return 1;
}

/* dst += src, elementwise (device). */
__global__ void lcat_dev_add_kernel(float *__restrict__ dst,
                                    const float *__restrict__ src, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x)
        dst[i] += src[i];
}

int lcat_cuda_dev_add(float *dst, const float *src, int64_t n) {
    if (!dst || !src || n <= 0) return set_error_msg("dev_add: bad arguments");
    int blocks = (int)((n + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_dev_add_kernel<<<blocks, 256>>>(dst, src, n);
    return 1;
}

/* M8f: dst += src * scale, elementwise (device).  Folds the LoRA
 * strength*alpha/rank scalar into the delta while it is still resident. */
__global__ void lcat_dev_scale_add_kernel(float *__restrict__ dst,
                                          const float *__restrict__ src,
                                          float scale, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x)
        dst[i] += src[i] * scale;
}

int lcat_cuda_dev_scale_add(float *dst, const float *src, float scale,
                            int64_t n) {
    if (!dst || !src || n <= 0)
        return set_error_msg("dev_scale_add: bad arguments");
    int blocks = (int)((n + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_dev_scale_add_kernel<<<blocks, 256>>>(dst, src, scale, n);
    return 1;
}

/* In-place 3D RoPE on device-resident q and k ([rows, dim], cos/sin are
 * [rows, dim] each, back to back in the caller's pe buffer). */
int lcat_cuda_dev_apply_rope(float *q, float *k, const float *cos,
                             const float *sin, int64_t rows, int64_t dim,
                             int has_k) {
    if (!q || !cos || !sin || rows <= 0 || dim <= 0 || (dim & 1))
        return set_error_msg("dev_apply_rope: bad arguments");
    int64_t pairs = rows * (dim / 2);
    if (pairs > INT_MAX) return set_error_msg("dev_apply_rope: too many pairs");
    lcat_apply_rope_kernel<<<(int)((pairs + 255) / 256), 256>>>(
        q, has_k ? k : NULL, cos, sin, (int)pairs, (int)dim, has_k);
    return 1;
}

/* Self/cross attention over device-resident [seq, heads, dim] tensors. */
int lcat_cuda_dev_attention(const float *q, const float *k, const float *v,
                            int heads, int dim, int seq, int kv_seq, int causal,
                            float *out) {
    if (!q || !k || !v || !out || heads <= 0 || dim <= 0 || seq <= 0 || kv_seq <= 0)
        return set_error_msg("dev_attention: bad arguments");
    if (dim > 128) return set_error_msg("dev_attention: head_dim > 128");
    dim3 grid((unsigned)seq, (unsigned)heads);
    lcat_attention_f32_kernel<<<grid, 128>>>(q, k, v, out, heads, dim, kv_seq,
                                             seq, causal);
    return 1;
}

