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

/* P1-3: cuDNN 9 is bound at runtime with LoadLibraryA/GetProcAddress so the
 * engine keeps its zero-header/zero-import-lib build.  WIN32_LEAN_AND_MEAN +
 * NOMINMAX keep windows.h from colliding with the CUDA headers' min/max. */
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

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

/* M8y: transposed ConvRot -> bf16 with coalesced stores.
 *
 * The kernel above writes out[col * rows + row] with col = group*256 + tid,
 * so consecutive lanes store 2 bytes 2*rows bytes apart: for ffn.w1
 * (rows=11008) a warp touches 32 distinct 32-byte sectors to deliver 64 bytes.
 * That is 16x write amplification, and the DiT pays it for all 202 M I8
 * weights on every block -- measured as devdeq 57.5 ms per layer, i.e. 38.6 s
 * over the 14 forwards of a job, against a ~0.7 ms bandwidth floor.
 *
 * This version keeps the butterfly and the __float2bfloat16 rounding exactly
 * as they are, so the bf16 payload is bit-identical; it only stages
 * LCAT_CVT_TILE rows of one 256-column group in shared memory and then writes
 * the transposed tile so that consecutive lanes fill consecutive rows of one
 * output column.  Each warp then writes 64 contiguous bytes per column. */
#define LCAT_CVT_TILE 32

__global__ void lcat_convrot_dequant_bf16_t_kernel(const int8_t *__restrict__ q,
                                                   const float *__restrict__ scales,
                                                   int columns, int groups, int rows,
                                                   __nv_bfloat16 *__restrict__ out) {
    __shared__ float vals[256];
    __shared__ __nv_bfloat16 tile[LCAT_CVT_TILE][256];
    const int tid = threadIdx.x;
    const int group = blockIdx.x % groups;
    const int row0 = (blockIdx.x / groups) * LCAT_CVT_TILE;
    const int colbase = group * 256;

    for (int r = 0; r < LCAT_CVT_TILE; ++r) {
        const int row = row0 + r;
        if (row >= rows) break;
        const int offset = row * columns + colbase;
        vals[tid] = (float)q[offset + tid] * (scales[row] * 0.0625f);
        __syncthreads();
        const int strides[4] = {1, 4, 16, 64};
        for (int pass = 0; pass < 4; ++pass) {
            int stride = strides[pass];
            int lane = tid % stride;
            int subgroup = tid / (4 * stride);
            int base = subgroup * 4 * stride;
            float x0 = vals[base + lane];
            float x1 = vals[base + stride + lane];
            float x2 = vals[base + 2 * stride + lane];
            float x3 = vals[base + 3 * stride + lane];
            float sum = (x0 + x1) + (x2 + x3);
            __syncthreads();
            vals[base + lane] = sum - 2.0f * x3;
            vals[base + stride + lane] = sum - 2.0f * x2;
            vals[base + 2 * stride + lane] = sum - 2.0f * x1;
            vals[base + 3 * stride + lane] = sum - 2.0f * x0;
            __syncthreads();
        }
        tile[r][tid] = __float2bfloat16(vals[tid]);
        __syncthreads();
    }
    for (int i = tid; i < LCAT_CVT_TILE * 256; i += 256) {
        const int c = i >> 5;
        const int r = i & (LCAT_CVT_TILE - 1);
        const int row = row0 + r;
        if (row < rows) out[(size_t)(colbase + c) * (size_t)rows + (size_t)row] = tile[r][c];
    }
}

/* M8y: LCAT_DIT_WDEQ_T=0 pins the old scattered-store kernel so the two
 * layouts can be A/B'd from one binary. */
static int convrot_tiled_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("LCAT_DIT_WDEQ_T");
        cached = (e && (!strcmp(e, "0") || !strcmp(e, "off"))) ? 0 : 1;
    }
    return cached;
}

/* Launch the transposed dequant in whichever layout is enabled.  Returns 0
 * when the grid would overflow int (caller reports it). */
static int launch_dequant_bf16(const int8_t *q, const float *scales,
                               int columns, int groups, int rows, int transpose,
                               __nv_bfloat16 *out) {
    if (transpose && convrot_tiled_enabled()) {
        int64_t blocks = ((int64_t)rows + LCAT_CVT_TILE - 1) / LCAT_CVT_TILE * groups;
        if (blocks > INT_MAX) return 0;
        lcat_convrot_dequant_bf16_t_kernel<<<(int)blocks, 256>>>(
            q, scales, columns, groups, rows, out);
    } else {
        int64_t blocks = (int64_t)rows * groups;
        if (blocks > INT_MAX) return 0;
        lcat_convrot_dequant_bf16_kernel<<<(int)blocks, 256>>>(
            q, scales, columns, groups, rows, transpose, out);
    }
    return 1;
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
    if (groups64 > INT_MAX || rows * groups64 > INT_MAX)
        return set_error_msg("convrot_bf16_dev: shape too large");

    __nv_bfloat16 *d_out = NULL;
    if (!set_cuda_error("cudaMalloc(convrot_bf16_dev)",
            cudaMalloc((void **)&d_out,
                       (size_t)(rows * columns) * sizeof(*d_out))))
        return 0;
    if (!launch_dequant_bf16(q, scales, (int)columns, (int)groups64, (int)rows,
                             transpose, d_out))
        return set_error_msg("convrot_bf16_dev: shape too large");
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
    if (groups64 > INT_MAX || rows * groups64 > INT_MAX)
        return set_error_msg("convrot_bf16_into: shape too large");
    if (!launch_dequant_bf16(q, scales, (int)columns, (int)groups64, (int)rows,
                             transpose, (__nv_bfloat16 *)device_out))
        return set_error_msg("convrot_bf16_into: shape too large");
    return set_cuda_error("convrot_bf16_into kernel", cudaGetLastError());
}

/* M11d: the same butterfly, but F32 and starting from device-resident int8 +
 * scales into a caller-owned device buffer.  This is the primitive that lets a
 * caller keep the quantised payload on the device (19.66 MB/layer) instead of
 * dequantising 19.66 M elements on the host, transposing them and uploading
 * 78.6 MB of F32 per layer.
 *
 * The arithmetic is character-identical to lcat_convrot_dequantize(): one
 * multiply by (scale * 0.0625) followed by the same four butterfly passes, so
 * the output is bit-identical to the host path.
 *
 * transpose=1 reproduces exactly the buffer lcat_f32_transpose() used to build
 * on the host, so the following cublasSgemm sees identical operands and the
 * GEMM stays bit-identical too.  transpose=0 stores [rows, cols] with
 * coalesced writes; measured against CUBLAS_OP_T on that layout the product
 * agrees to 1.2e-6 but is NOT bit-identical (different accumulation order),
 * so the transposed form is the one used in production. */
int lcat_cuda_convrot_dequantize_f32_into(const int8_t *d_q,
                                          const float *d_scales,
                                          uint64_t rows, uint64_t columns,
                                          int transpose, float *d_out) {
    if (!d_q || !d_scales || !d_out || !rows || !columns || (columns % 256))
        return set_error_msg("convrot_f32_into: bad arguments");
    uint64_t groups64 = columns / 256;
    if (groups64 > INT_MAX || rows * groups64 > INT_MAX)
        return set_error_msg("convrot_f32_into: shape too large");
    lcat_convrot_dequant_kernel<<<(int)(rows * groups64), 256>>>(
        d_q, d_scales, (int)columns, (int)groups64, (int)rows, transpose, d_out);
    return set_cuda_error("convrot_f32_into kernel", cudaGetLastError());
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

/* M9f: the scalar cast above ran at ~44 GB/s on a 1 TB/s card and cost as much
 * as a whole 8192x4096x11008 GEMM (lcat_ffn_bench: 4.6 ms per chunk, i.e.
 * 21 ms per layer for the w1/w3 input alone).  Eight elements per thread with
 * 16-byte loads and 16-byte stores; __floats2bfloat162_rn is the same
 * round-to-nearest-even as __float2bfloat16, so the result is bit-identical. */
__global__ void lcat_f32_to_bf16_vec_kernel(const float *__restrict__ src,
                                            __nv_bfloat16 *__restrict__ dst,
                                            int64_t total) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x * 8;
    int64_t i = tid * 8;
    for (; i + 7 < total; i += stride) {
        const float4 a = *reinterpret_cast<const float4 *>(src + i);
        const float4 b = *reinterpret_cast<const float4 *>(src + i + 4);
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 p2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 p3 = __floats2bfloat162_rn(b.z, b.w);
        uint4 v;
        v.x = *reinterpret_cast<const unsigned *>(&p0);
        v.y = *reinterpret_cast<const unsigned *>(&p1);
        v.z = *reinterpret_cast<const unsigned *>(&p2);
        v.w = *reinterpret_cast<const unsigned *>(&p3);
        *reinterpret_cast<uint4 *>(dst + i) = v;
    }
    /* Tail: elements [total & ~7, total). */
    const int64_t tail0 = total & ~(int64_t)7;
    for (int64_t j = tail0 + tid; j < total; j += stride / 8)
        dst[j] = __float2bfloat16(src[j]);
}

static void launch_f32_to_bf16(const float *src, __nv_bfloat16 *dst,
                               int64_t total) {
    if (total <= 0) return;
    int64_t threads = (total + 7) / 8;
    int blocks = (int)((threads + 255) / 256);
    if (blocks < 1) blocks = 1;
    if (blocks > 65535) blocks = 65535;
    lcat_f32_to_bf16_vec_kernel<<<blocks, 256>>>(src, dst, total);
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

/* M8t: B arrives as bf16 in [k,n] layout.  Everything else mirrors
 * lcat_cuda_matmul_bf16; only the cast and half the upload disappear. */
int lcat_cuda_matmul_bf16_bt(const lcat_f32_tensor *a, const uint16_t *b_bf16,
                             int64_t k, int64_t n, lcat_f32_tensor *out) {
    if (!a || !b_bf16 || !out || a->ndim != 2 || !a->data)
        return set_error_msg("matmul_bf16_bt: invalid arguments");
    const int64_t m = a->shape[0];
    if (a->shape[1] != k || m <= 0 || k <= 0 || n <= 0)
        return set_error_msg("matmul_bf16_bt: shape mismatch");
    if (m > INT_MAX || n > INT_MAX || k > INT_MAX)
        return set_error_msg("matmul_bf16_bt: dimension exceeds INT_MAX");
    memset(out, 0, sizeof(*out));
    const size_t elements = (size_t)m * (size_t)n;
    int64_t shape[2] = { m, n };
    if (!alloc_output(out, 2, shape, elements))
        return set_error_msg("matmul_bf16_bt: output allocation failed");

    const size_t a_elems = (size_t)m * (size_t)k, b_elems = (size_t)k * (size_t)n;
    __nv_bfloat16 *d_ab = NULL, *d_bb = NULL;
    float *d_stage = NULL, *d_c = NULL;
    int ok = 0;
    if (!set_cuda_error("cudaMalloc(matmul_bf16_bt a)",
                        cudaMalloc((void **)&d_ab, a_elems * sizeof(*d_ab))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(matmul_bf16_bt b)",
                        cudaMalloc((void **)&d_bb, b_elems * sizeof(*d_bb))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(matmul_bf16_bt stage)",
                        cudaMalloc((void **)&d_stage, a_elems * sizeof(float))))
        goto cleanup;
    if (!set_cuda_error("cudaMalloc(matmul_bf16_bt c)",
                        cudaMalloc((void **)&d_c, elements * sizeof(float))))
        goto cleanup;
    {
        int blocks = (int)((a_elems + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        if (!set_cuda_error("cudaMemcpy(matmul_bf16_bt stage)",
                cudaMemcpy(d_stage, a->data, a_elems * sizeof(float),
                           cudaMemcpyHostToDevice)))
            goto cleanup;
        lcat_f32_to_bf16_kernel<<<blocks, 256>>>(d_stage, d_ab, (int64_t)a_elems);
    }
    if (!set_cuda_error("cudaMemcpy(matmul_bf16_bt b)",
            cudaMemcpy(d_bb, b_bf16, b_elems * sizeof(uint16_t),
                       cudaMemcpyHostToDevice)))
        goto cleanup;
    if (!finish_kernel()) goto cleanup;
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        goto cleanup;
    {
        const float alpha = 1.0f, beta = 0.0f;
        if (!set_cublas_error("cublasGemmEx(matmul bf16 bt)",
                cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             (int)n, (int)m, (int)k, &alpha,
                             d_bb, CUDA_R_16BF, (int)n,
                             d_ab, CUDA_R_16BF, (int)k,
                             &beta, d_c, CUDA_R_32F, (int)n,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
            goto cleanup;
    }
    if (!finish_kernel()) goto cleanup;
    if (!download_output(d_c, out, elements)) goto cleanup;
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

/* M7: widen packed bf16 to f32.  The cond K/V cache is stored in bf16 because
 * the tensor-core GEMM rounds it to bf16 anyway; widening on the device keeps
 * the upload at half the bytes without a host-side conversion pass. */
__global__ void lcat_bf16_to_f32_kernel(const unsigned short *__restrict__ src,
                                        float *__restrict__ dst, long n) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long)gridDim.x * blockDim.x) {
        __nv_bfloat16 b;
        memcpy(&b, src + i, sizeof(b));
        dst[i] = __bfloat162float(b);
    }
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
 * original two-sweep implementation for A/B comparison and fallback.
 * LCAT_ATTN_FLASH=0 disables the fused SM89 FlashAttention-2 kernel and falls
 * back to the cuBLAS tile loop. */
static int attn_tc_onepass_enabled(void) {
    const char *e = getenv("LCAT_ATTN_TC_ONEPASS");
    return !e || strcmp(e, "0") != 0;
}

static int attn_fa2_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_ATTN_FLASH");
        const char *o = getenv("LCAT_ATTN_TC_ONEPASS");
        v = !((e && !strcmp(e, "0")) || (o && !strcmp(o, "0")));
    }
    return v;
}

/* ------------------------------------------------------------------------ */
/* SM89 Tensor-Core FlashAttention-2 (BR=64, BC=64, HD=128, 4 warps).        */
/* Keeps Q, S, P and O entirely in registers / XOR-swizzled shared memory    */
/* (32 KB/CTA, 0 HBM S/P traffic, single launch across (q_blocks, H, B)).    */
/* ------------------------------------------------------------------------ */
__device__ __forceinline__ int fa_swizzle(int row, int col) {
    return (row << 7) | (col ^ ((row & 7) << 3));
}

__device__ __forceinline__ int fa_swizzle64(int row, int col) {
    return (row << 6) | (col ^ ((row & 7) << 3));
}

__device__ __forceinline__ uint32_t fa_pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&v);
}

__device__ __forceinline__ uint32_t fa_pack_f16x2(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&v);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void fa_cp_async16(void *smem_ptr, const void *glob_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(glob_ptr));
}
__device__ __forceinline__ void fa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void fa_cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}
__device__ __forceinline__ void fa_ldmatrix_x4(uint32_t &r0, uint32_t &r1,
                                               uint32_t &r2, uint32_t &r3,
                                               const void *smem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}
__device__ __forceinline__ void fa_ldmatrix_x4_trans(uint32_t &r0, uint32_t &r1,
                                                     uint32_t &r2, uint32_t &r3,
                                                     const void *smem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}
__device__ __forceinline__ void fa_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
__device__ __forceinline__ void fa_mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
/* D-1: SM89 SageAttention2 MMA primitives:
 *  - m16n8k32.s8 -> 660 TOPS on RTX 4090 (4x BF16->FP32) for Q @ K^T
 *  - m16n8k16.f16.f16 -> 330 TFLOPS on RTX 4090 (2x BF16->FP32) for P @ V */
__device__ __forceinline__ void fa_mma_m16n8k32_s8(
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}
__device__ __forceinline__ void fa_mma_m16n8k16_f16_f16(
    uint32_t &d0, uint32_t &d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1));
}
__device__ __forceinline__ int fa_swizzle_i8(int row, int col_byte) {
    return (row << 7) + (col_byte ^ ((row & 7) << 4));
}
__device__ __forceinline__ uint32_t fa_quant_i8_pack4(
    float f0, float f1, float f2, float f3, float inv_s) {
    int q0 = __float2int_rn(f0 * inv_s);
    int q1 = __float2int_rn(f1 * inv_s);
    int q2 = __float2int_rn(f2 * inv_s);
    int q3 = __float2int_rn(f3 * inv_s);
    q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);
    return ((uint32_t)(uint8_t)(int8_t)q0) |
           (((uint32_t)(uint8_t)(int8_t)q1) << 8) |
           (((uint32_t)(uint8_t)(int8_t)q2) << 16) |
           (((uint32_t)(uint8_t)(int8_t)q3) << 24);
}
__device__ __forceinline__ void fa_load_tile_i8_async(
    int8_t *smem, const int8_t *head_ptr,
    int k_base, int kseq, int tid) {
    /* 64 x 128 int8 = 8 KB = 512 chunks of 16 bytes -> 4 iters for 128 threads. */
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int chunk = tid + i * 128;
        int r = chunk >> 3;
        int cb = (chunk & 7) << 4;
        int8_t *dst = smem + fa_swizzle_i8(r, cb);
        int row = k_base + r;
        if (row < kseq) {
            fa_cp_async16(dst, head_ptr + (int64_t)row * 128 + cb);
        } else {
            *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    fa_cp_async_commit();
}
__device__ __forceinline__ void fa_load_tile_i8_async_256(
    int8_t *smem, const int8_t *head_ptr,
    int k_base, int kseq, int tid) {
    /* 64 x 128 int8 = 512 chunks of 16 bytes -> 2 iters for 256 threads. */
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int chunk = tid + i * 256;
        int r = chunk >> 3;
        int cb = (chunk & 7) << 4;
        int8_t *dst = smem + fa_swizzle_i8(r, cb);
        int row = k_base + r;
        if (row < kseq) {
            fa_cp_async16(dst, head_ptr + (int64_t)row * 128 + cb);
        } else {
            *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    fa_cp_async_commit();
}
__device__ __forceinline__ void fa_load_tile_f16_async(
    __half *smem, const __half *head_ptr,
    int k_base, int kseq, int tid) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int chunk = tid + i * 128;
        int r = chunk >> 4;
        int c8 = chunk & 15;
        __half *dst = smem + fa_swizzle(r, c8 << 3);
        int row = k_base + r;
        if (row < kseq) {
            fa_cp_async16(dst, head_ptr + (int64_t)row * 128 + (c8 << 3));
        } else {
            *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    fa_cp_async_commit();
}
__device__ __forceinline__ void fa_load_tile_f16_async_256(
    __half *smem, const __half *head_ptr,
    int k_base, int kseq, int tid) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int chunk = tid + i * 256;
        int r = chunk >> 4;
        int c8 = chunk & 15;
        __half *dst = smem + fa_swizzle(r, c8 << 3);
        int row = k_base + r;
        if (row < kseq) {
            fa_cp_async16(dst, head_ptr + (int64_t)row * 128 + (c8 << 3));
        } else {
            *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    fa_cp_async_commit();
}
#endif

__device__ __forceinline__ float fa_to_f32(float v) { return v; }
__device__ __forceinline__ float fa_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

/* D-1: Per-head channel mean of K (optional, NULL for SOL) + per-head V max
 * scale (keeps |V_f16| <= 32 so FP16 direct PV accumulation never overflows). */
template<typename InT>
__global__ void lcat_fa2_kmean_kernel(const InT *__restrict__ dk,
                                      const InT *__restrict__ dv,
                                      float *__restrict__ kmean,
                                      float *__restrict__ v_head_scales,
                                      int kseq, int heads) {
    __shared__ float svm[128];
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x; /* 0..127 */
    const int64_t stride = (int64_t)heads * 128;
    const int64_t base_off = ((int64_t)b * kseq * heads + h) * 128 + d;
    const int64_t bh = (int64_t)b * heads + h;
    float sum = 0.0f, vmax = 0.0f;
    if (kmean && dk) {
        const InT *kp = dk + base_off;
        const InT *vp = dv + base_off;
        for (int t = 0; t < kseq; ++t) {
            sum += fa_to_f32(kp[(int64_t)t * stride]);
            vmax = fmaxf(vmax, fabsf(fa_to_f32(vp[(int64_t)t * stride])));
        }
        kmean[bh * 128 + d] = sum / (float)kseq;
    } else {
        const InT *vp = dv + base_off;
        for (int t = 0; t < kseq; ++t)
            vmax = fmaxf(vmax, fabsf(fa_to_f32(vp[(int64_t)t * stride])));
    }
    svm[d] = vmax;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (d < off) svm[d] = fmaxf(svm[d], svm[d + off]);
        __syncthreads();
    }
    if (d == 0) v_head_scales[bh] = fmaxf(svm[0] / 32.0f, 1.0f);
}

#define FA2_KMEAN_PARTS 8

template<typename InT>
__global__ void lcat_fa2_kmean_part_kernel(const InT *__restrict__ dk,
                                           const InT *__restrict__ dv,
                                           float *__restrict__ part_km,
                                           float *__restrict__ part_vm,
                                           int kseq, int heads) {
    __shared__ float svm[128];
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int p = blockIdx.z; /* 0..FA2_KMEAN_PARTS-1 */
    const int d = threadIdx.x; /* 0..127 */
    const int chunk = (kseq + FA2_KMEAN_PARTS - 1) / FA2_KMEAN_PARTS;
    const int t0 = p * chunk;
    const int t1 = (t0 + chunk < kseq) ? (t0 + chunk) : kseq;
    const int64_t stride = (int64_t)heads * 128;
    const int64_t bh = (int64_t)b * heads + h;
    const int64_t base_off = ((int64_t)b * kseq * heads + h) * 128 + d;
    const InT *kp = dk + base_off;
    const InT *vp = dv + base_off;
    float sum = 0.0f, vmax = 0.0f;
    for (int t = t0; t < t1; ++t) {
        sum += fa_to_f32(kp[(int64_t)t * stride]);
        vmax = fmaxf(vmax, fabsf(fa_to_f32(vp[(int64_t)t * stride])));
    }
    part_km[(bh * FA2_KMEAN_PARTS + p) * 128 + d] = sum;
    svm[d] = vmax;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (d < off) svm[d] = fmaxf(svm[d], svm[d + off]);
        __syncthreads();
    }
    if (d == 0) part_vm[bh * FA2_KMEAN_PARTS + p] = svm[0];
}

__global__ void lcat_fa2_kmean_reduce_kernel(const float *__restrict__ part_km,
                                             const float *__restrict__ part_vm,
                                             float *__restrict__ kmean,
                                             float *__restrict__ v_head_scales,
                                             int kseq, int heads) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x; /* 0..127 */
    const int64_t bh = (int64_t)b * heads + h;
    float sum = 0.0f;
    #pragma unroll
    for (int p = 0; p < FA2_KMEAN_PARTS; ++p)
        sum += part_km[(bh * FA2_KMEAN_PARTS + p) * 128 + d];
    kmean[bh * 128 + d] = sum / (float)kseq;
    if (d == 0) {
        float vmax = 0.0f;
        #pragma unroll
        for (int p = 0; p < FA2_KMEAN_PARTS; ++p)
            vmax = fmaxf(vmax, part_vm[bh * FA2_KMEAN_PARTS + p]);
        v_head_scales[bh] = fmaxf(vmax / 32.0f, 1.0f);
    }
}

/* D-1: Per-64-token-block Smooth-K INT8 + per-head scaled FP16 V packer.
 * Buffers centered K in 32 KB SMEM so src_k is read from HBM only ONCE. */
template<typename InT>
__global__ void lcat_fa2_sage_pack_kv_kernel(
    const InT *__restrict__ src_k,
    const InT *__restrict__ src_v,
    const float *__restrict__ kmean,
    const float *__restrict__ v_head_scales,
    int8_t *__restrict__ dst_k,
    __half *__restrict__ dst_v,
    float *__restrict__ k_scales,
    int kseq, int heads, int n_kv) {
    __shared__ float sk_buf[64 * 128];
    __shared__ float skm[128];
    const int kb = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int d = threadIdx.x; /* 0..127 */
    const int t0 = kb * 64;
    const int len = (kseq - t0) < 64 ? (kseq - t0) : 64;
    if (len <= 0) return;

    const int64_t bh = (int64_t)b * heads + h;
    const float km = kmean ? kmean[bh * 128 + d] : 0.0f;
    const float inv_vs = 1.0f / v_head_scales[bh];
    const int64_t stride = (int64_t)heads * 128;
    const InT *kp = src_k + ((int64_t)b * kseq * heads + (int64_t)t0 * heads + h) * 128 + d;
    const InT *vp = src_v + ((int64_t)b * kseq * heads + (int64_t)t0 * heads + h) * 128 + d;
    __half *dv = dst_v + (bh * kseq + t0) * 128 + d;

    float kmax = 0.0f;
    for (int r = 0; r < len; ++r) {
        float kv = fa_to_f32(kp[(int64_t)r * stride]) - km;
        sk_buf[r * 128 + d] = kv;
        kmax = fmaxf(kmax, fabsf(kv));
        dv[(int64_t)r * 128] = __float2half(fa_to_f32(vp[(int64_t)r * stride]) * inv_vs);
    }
    skm[d] = kmax;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (d < off) skm[d] = fmaxf(skm[d], skm[d + off]);
        __syncthreads();
    }
    const float ks = fmaxf(skm[0] / 127.0f, 1e-30f);
    if (d == 0) k_scales[bh * n_kv + kb] = ks;
    const float inv_ks = 1.0f / ks;
    int8_t *dk = dst_k + (bh * kseq + t0) * 128 + d;
    for (int r = 0; r < len; ++r) {
        int qi = __float2int_rn(sk_buf[r * 128 + d] * inv_ks);
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        dk[(int64_t)r * 128] = (int8_t)qi;
    }
}

/* D-1: SM89 SageAttention2 v2 dense FlashAttention-2 (HD=128, BR=128, BC=64, 8 warps):
 *   - 2x K/V reuse per CTA vs BR=64 (256 threads, 24 KB smem -> 2 CTAs/SM)
 *   - Per-row INT8 Q + per-block Smooth-K INT8 -> mma.m16n8k32.s8 (660 TOPS)
 *   - Direct FP16 o_acc[16][2] (32 regs, zero spill!) -> mma.m16n8k16.f16.f16
 *     (330 TFLOPS) with exact l>128 -> m+=4 renorm preventing FP16 overflow. */
template<bool IO_BF16>
__global__ __launch_bounds__(256, 2)
void lcat_fa2_sage_d128_kernel(const void *__restrict__ dq_v,
                               const int8_t *__restrict__ dk_i8,
                               const __half *__restrict__ dv_f16,
                               const float *__restrict__ k_scales,
                               const float *__restrict__ v_head_scales,
                               void *__restrict__ dout_v,
                               int seq, int kseq, int heads, int causal) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(128) int8_t sK[64 * 128];
    __shared__ __align__(128) __half sV[64 * 128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int qb = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;

    const int q_base = qb * 128 + warp * 16;
    const int row0 = q_base + g;
    const int row1 = q_base + g + 8;

    const int64_t bh = (int64_t)b * heads + h;
    const int n_kv_total = (kseq + 63) >> 6;
    const int8_t *k_head = dk_i8 + bh * kseq * 128;
    const __half *v_head = dv_f16 + bh * kseq * 128;
    const float *ks_head = k_scales + bh * n_kv_total;
    const float vsc = v_head_scales[bh];

    const int klimit = causal ? min(kseq, (qb + 1) * 128) : kseq;
    const int n_kv = (klimit + 63) >> 6;
    if (n_kv <= 0) {
        if (row0 < seq) {
            int64_t off0 = (((int64_t)b * seq + row0) * heads + h) * 128;
            if constexpr (IO_BF16) {
                __nv_bfloat16 *o0 = (__nv_bfloat16 *)dout_v + off0;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt)
                    *reinterpret_cast<uint32_t *>(o0 + nt * 8 + c * 2) = 0u;
            } else {
                float *o0 = (float *)dout_v + off0;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    int col = nt * 8 + c * 2;
                    o0[col] = 0.0f; o0[col + 1] = 0.0f;
                }
            }
        }
        if (row1 < seq) {
            int64_t off1 = (((int64_t)b * seq + row1) * heads + h) * 128;
            if constexpr (IO_BF16) {
                __nv_bfloat16 *o1 = (__nv_bfloat16 *)dout_v + off1;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt)
                    *reinterpret_cast<uint32_t *>(o1 + nt * 8 + c * 2) = 0u;
            } else {
                float *o1 = (float *)dout_v + off1;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    int col = nt * 8 + c * 2;
                    o1[col] = 0.0f; o1[col + 1] = 0.0f;
                }
            }
        }
        return;
    }

    fa_load_tile_i8_async_256(sK, k_head, 0, kseq, tid);

    /* Load Q (16x128 per warp) and quantize per-row to INT8 in registers. */
    float q0_buf[4][8], q1_buf[4][8];
    float qmax0 = 0.0f, qmax1 = 0.0f;
    if constexpr (IO_BF16) {
        const __nv_bfloat16 *dq = (const __nv_bfloat16 *)dq_v;
        const __nv_bfloat16 *q0p = (row0 < seq) ? (dq + (((int64_t)b * seq + row0) * heads + h) * 128) : nullptr;
        const __nv_bfloat16 *q1p = (row1 < seq) ? (dq + (((int64_t)b * seq + row1) * heads + h) * 128) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int col0 = ks * 32 + c * 4;
            int col1 = col0 + 16;
            if (q0p) {
                uint2 r0 = *reinterpret_cast<const uint2 *>(q0p + col0);
                uint2 r1 = *reinterpret_cast<const uint2 *>(q0p + col1);
                float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r0.x));
                float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r0.y));
                float2 c2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r1.x));
                float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r1.y));
                q0_buf[ks][0] = a.x; q0_buf[ks][1] = a.y; q0_buf[ks][2] = b2.x; q0_buf[ks][3] = b2.y;
                q0_buf[ks][4] = c2.x; q0_buf[ks][5] = c2.y; q0_buf[ks][6] = d2.x; q0_buf[ks][7] = d2.y;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) q0_buf[ks][j] = 0.0f;
            }
            if (q1p) {
                uint2 r0 = *reinterpret_cast<const uint2 *>(q1p + col0);
                uint2 r1 = *reinterpret_cast<const uint2 *>(q1p + col1);
                float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r0.x));
                float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r0.y));
                float2 c2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r1.x));
                float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r1.y));
                q1_buf[ks][0] = a.x; q1_buf[ks][1] = a.y; q1_buf[ks][2] = b2.x; q1_buf[ks][3] = b2.y;
                q1_buf[ks][4] = c2.x; q1_buf[ks][5] = c2.y; q1_buf[ks][6] = d2.x; q1_buf[ks][7] = d2.y;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) q1_buf[ks][j] = 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                qmax0 = fmaxf(qmax0, fabsf(q0_buf[ks][j]));
                qmax1 = fmaxf(qmax1, fabsf(q1_buf[ks][j]));
            }
        }
    } else {
        const float *dq = (const float *)dq_v;
        const float *q0p = (row0 < seq) ? (dq + (((int64_t)b * seq + row0) * heads + h) * 128) : nullptr;
        const float *q1p = (row1 < seq) ? (dq + (((int64_t)b * seq + row1) * heads + h) * 128) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int col0 = ks * 32 + c * 4;
            int col1 = col0 + 16;
            if (q0p) {
                float4 a = *reinterpret_cast<const float4 *>(q0p + col0);
                float4 b2 = *reinterpret_cast<const float4 *>(q0p + col1);
                q0_buf[ks][0] = a.x; q0_buf[ks][1] = a.y; q0_buf[ks][2] = a.z; q0_buf[ks][3] = a.w;
                q0_buf[ks][4] = b2.x; q0_buf[ks][5] = b2.y; q0_buf[ks][6] = b2.z; q0_buf[ks][7] = b2.w;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) q0_buf[ks][j] = 0.0f;
            }
            if (q1p) {
                float4 a = *reinterpret_cast<const float4 *>(q1p + col0);
                float4 b2 = *reinterpret_cast<const float4 *>(q1p + col1);
                q1_buf[ks][0] = a.x; q1_buf[ks][1] = a.y; q1_buf[ks][2] = a.z; q1_buf[ks][3] = a.w;
                q1_buf[ks][4] = b2.x; q1_buf[ks][5] = b2.y; q1_buf[ks][6] = b2.z; q1_buf[ks][7] = b2.w;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) q1_buf[ks][j] = 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                qmax0 = fmaxf(qmax0, fabsf(q0_buf[ks][j]));
                qmax1 = fmaxf(qmax1, fabsf(q1_buf[ks][j]));
            }
        }
    }
    qmax0 = fmaxf(qmax0, __shfl_xor_sync(0xffffffff, qmax0, 1));
    qmax0 = fmaxf(qmax0, __shfl_xor_sync(0xffffffff, qmax0, 2));
    qmax1 = fmaxf(qmax1, __shfl_xor_sync(0xffffffff, qmax1, 1));
    qmax1 = fmaxf(qmax1, __shfl_xor_sync(0xffffffff, qmax1, 2));
    const float qs0 = fmaxf(qmax0 / 127.0f, 1e-30f);
    const float qs1 = fmaxf(qmax1 / 127.0f, 1e-30f);
    const float inv_qs0 = 1.0f / qs0;
    const float inv_qs1 = 1.0f / qs1;
    uint32_t q_reg[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        q_reg[ks][0] = fa_quant_i8_pack4(q0_buf[ks][0], q0_buf[ks][1], q0_buf[ks][2], q0_buf[ks][3], inv_qs0);
        q_reg[ks][1] = fa_quant_i8_pack4(q1_buf[ks][0], q1_buf[ks][1], q1_buf[ks][2], q1_buf[ks][3], inv_qs1);
        q_reg[ks][2] = fa_quant_i8_pack4(q0_buf[ks][4], q0_buf[ks][5], q0_buf[ks][6], q0_buf[ks][7], inv_qs0);
        q_reg[ks][3] = fa_quant_i8_pack4(q1_buf[ks][4], q1_buf[ks][5], q1_buf[ks][6], q1_buf[ks][7], inv_qs1);
    }

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    const float qs0_log2 = qs0 * scale_log2;
    const float qs1_log2 = qs1 * scale_log2;
    const int ld_sub = lane >> 3;
    const int ld_rin = lane & 7;

    for (int kb = 0; kb < n_kv; ++kb) {
        const int k_base = kb * 64;
        fa_cp_async_wait_all();
        __syncthreads();

        fa_load_tile_f16_async_256(sV, v_head, k_base, kseq, tid);

        uint32_t p_reg[4][4];
        const int skip_warp = causal && (k_base > q_base + 15);
        if (!skip_warp) {
            union { int32_t i[8][4]; float f[8][4]; } s_u;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_u.i[nt][0] = 0; s_u.i[nt][1] = 0;
                s_u.i[nt][2] = 0; s_u.i[nt][3] = 0;
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_col_b = ks * 32 + ((ld_sub & 1) << 4);
                #pragma unroll
                for (int nt2 = 0; nt2 < 4; ++nt2) {
                    const int s_row = nt2 * 16 + ((ld_sub >> 1) << 3) + ld_rin;
                    uint32_t b0, b1, b2, b3;
                    fa_ldmatrix_x4(b0, b1, b2, b3, &sK[fa_swizzle_i8(s_row, k_col_b)]);
                    fa_mma_m16n8k32_s8(
                        s_u.i[nt2 * 2][0], s_u.i[nt2 * 2][1],
                        s_u.i[nt2 * 2][2], s_u.i[nt2 * 2][3],
                        q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                        b0, b1,
                        s_u.i[nt2 * 2][0], s_u.i[nt2 * 2][1],
                        s_u.i[nt2 * 2][2], s_u.i[nt2 * 2][3]);
                    fa_mma_m16n8k32_s8(
                        s_u.i[nt2 * 2 + 1][0], s_u.i[nt2 * 2 + 1][1],
                        s_u.i[nt2 * 2 + 1][2], s_u.i[nt2 * 2 + 1][3],
                        q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                        b2, b3,
                        s_u.i[nt2 * 2 + 1][0], s_u.i[nt2 * 2 + 1][1],
                        s_u.i[nt2 * 2 + 1][2], s_u.i[nt2 * 2 + 1][3]);
                }
            }

            const float ksc = __ldg(ks_head + kb);
            const float sc0 = qs0_log2 * ksc;
            const float sc1 = qs1_log2 * ksc;
            const int need_mask = causal || (k_base + 64 > kseq);
            float rm0 = -INFINITY, rm1 = -INFINITY;
            if (!need_mask) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    float f0 = (float)s_u.i[nt][0] * sc0;
                    float f1 = (float)s_u.i[nt][1] * sc0;
                    float f2 = (float)s_u.i[nt][2] * sc1;
                    float f3 = (float)s_u.i[nt][3] * sc1;
                    s_u.f[nt][0] = f0; s_u.f[nt][1] = f1;
                    s_u.f[nt][2] = f2; s_u.f[nt][3] = f3;
                    rm0 = fmaxf(rm0, fmaxf(f0, f1));
                    rm1 = fmaxf(rm1, fmaxf(f2, f3));
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int col0 = k_base + nt * 8 + c * 2;
                    int col1 = col0 + 1;
                    float f0 = (col0 < kseq && (!causal || col0 <= row0)) ? ((float)s_u.i[nt][0] * sc0) : -INFINITY;
                    float f1 = (col1 < kseq && (!causal || col1 <= row0)) ? ((float)s_u.i[nt][1] * sc0) : -INFINITY;
                    float f2 = (col0 < kseq && (!causal || col0 <= row1)) ? ((float)s_u.i[nt][2] * sc1) : -INFINITY;
                    float f3 = (col1 < kseq && (!causal || col1 <= row1)) ? ((float)s_u.i[nt][3] * sc1) : -INFINITY;
                    s_u.f[nt][0] = f0; s_u.f[nt][1] = f1;
                    s_u.f[nt][2] = f2; s_u.f[nt][3] = f3;
                    rm0 = fmaxf(rm0, fmaxf(f0, f1));
                    rm1 = fmaxf(rm1, fmaxf(f2, f3));
                }
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

            if (rm0 > -1e30f) {
                float m0_new = fmaxf(m0, rm0);
                if (m0_new != m0) {
                    float corr0 = (m0 > -1e30f) ? exp2f(m0 - m0_new) : 0.0f;
                    l0 *= corr0;
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        o_acc[d][0] *= corr0;
                        o_acc[d][1] *= corr0;
                    }
                    m0 = m0_new;
                }
            }
            if (rm1 > -1e30f) {
                float m1_new = fmaxf(m1, rm1);
                if (m1_new != m1) {
                    float corr1 = (m1 > -1e30f) ? exp2f(m1 - m1_new) : 0.0f;
                    l1 *= corr1;
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        o_acc[d][2] *= corr1;
                        o_acc[d][3] *= corr1;
                    }
                    m1 = m1_new;
                }
            }

            float rl0 = 0.0f, rl1 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                float p00 = (m0 > -1e30f) ? exp2f(s_u.f[2 * ks][0] - m0) : 0.0f;
                float p01 = (m0 > -1e30f) ? exp2f(s_u.f[2 * ks][1] - m0) : 0.0f;
                float p02 = (m0 > -1e30f) ? exp2f(s_u.f[2 * ks + 1][0] - m0) : 0.0f;
                float p03 = (m0 > -1e30f) ? exp2f(s_u.f[2 * ks + 1][1] - m0) : 0.0f;
                float p10 = (m1 > -1e30f) ? exp2f(s_u.f[2 * ks][2] - m1) : 0.0f;
                float p11 = (m1 > -1e30f) ? exp2f(s_u.f[2 * ks][3] - m1) : 0.0f;
                float p12 = (m1 > -1e30f) ? exp2f(s_u.f[2 * ks + 1][2] - m1) : 0.0f;
                float p13 = (m1 > -1e30f) ? exp2f(s_u.f[2 * ks + 1][3] - m1) : 0.0f;
                rl0 += (p00 + p01) + (p02 + p03);
                rl1 += (p10 + p11) + (p12 + p13);
                p_reg[ks][0] = fa_pack_f16x2(p00, p01);
                p_reg[ks][1] = fa_pack_f16x2(p10, p11);
                p_reg[ks][2] = fa_pack_f16x2(p02, p03);
                p_reg[ks][3] = fa_pack_f16x2(p12, p13);
            }
            rl0 += __shfl_xor_sync(0xffffffff, rl0, 1);
            rl0 += __shfl_xor_sync(0xffffffff, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffff, rl1, 1);
            rl1 += __shfl_xor_sync(0xffffffff, rl1, 2);
            l0 += rl0;
            l1 += rl1;
        }

        fa_cp_async_wait_all();
        __syncthreads();

        if (kb + 1 < n_kv) {
            fa_load_tile_i8_async_256(sK, k_head, (kb + 1) * 64, kseq, tid);
        }

        if (!skip_warp) {
            /* Two-level PV accumulation: 330-TFLOPS FP16 MMA into 4-reg tile
             * accumulator across ks=0..3, then exact FP32 flush into o_acc. */
            #pragma unroll
            for (int nt2 = 0; nt2 < 8; ++nt2) {
                const int v_col = nt2 * 16 + ((ld_sub >> 1) << 3);
                uint32_t ot00 = 0u, ot01 = 0u, ot10 = 0u, ot11 = 0u;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int v_row = ks * 16 + ((ld_sub & 1) << 3) + ld_rin;
                    uint32_t b0, b1, b2, b3;
                    fa_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[fa_swizzle(v_row, v_col)]);
                    fa_mma_m16n8k16_f16_f16(
                        ot00, ot01,
                        p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                        b0, b1, ot00, ot01);
                    fa_mma_m16n8k16_f16_f16(
                        ot10, ot11,
                        p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                        b2, b3, ot10, ot11);
                }
                float2 f00 = __half22float2(*reinterpret_cast<const __half2 *>(&ot00));
                float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&ot01));
                float2 f10 = __half22float2(*reinterpret_cast<const __half2 *>(&ot10));
                float2 f11 = __half22float2(*reinterpret_cast<const __half2 *>(&ot11));
                o_acc[nt2 * 2][0]     += f00.x; o_acc[nt2 * 2][1]     += f00.y;
                o_acc[nt2 * 2][2]     += f01.x; o_acc[nt2 * 2][3]     += f01.y;
                o_acc[nt2 * 2 + 1][0] += f10.x; o_acc[nt2 * 2 + 1][1] += f10.y;
                o_acc[nt2 * 2 + 1][2] += f11.x; o_acc[nt2 * 2 + 1][3] += f11.y;
            }
        }
    }

    const float inv0 = (l0 > 0.0f) ? (vsc / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (vsc / l1) : 0.0f;
    if (row0 < seq) {
        int64_t off0 = (((int64_t)b * seq + row0) * heads + h) * 128;
        if constexpr (IO_BF16) {
            __nv_bfloat16 *o0 = (__nv_bfloat16 *)dout_v + off0;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<uint32_t *>(o0 + nt * 8 + c * 2) =
                    fa_pack_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            }
        } else {
            float *o0 = (float *)dout_v + off0;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2 *>(o0 + nt * 8 + c * 2) =
                    make_float2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            }
        }
    }
    if (row1 < seq) {
        int64_t off1 = (((int64_t)b * seq + row1) * heads + h) * 128;
        if constexpr (IO_BF16) {
            __nv_bfloat16 *o1 = (__nv_bfloat16 *)dout_v + off1;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<uint32_t *>(o1 + nt * 8 + c * 2) =
                    fa_pack_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            }
        } else {
            float *o1 = (float *)dout_v + off1;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2 *>(o1 + nt * 8 + c * 2) =
                    make_float2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            }
        }
    }
#endif
}

/* Vectorised F32 [batch, kseq, heads, 128] -> BF16 [batch, heads, kseq, 128]
 * pack for K and V in a single launch (each thread moves float4 -> bf16x4). */
__global__ void lcat_fa2_pack_kv_d128_kernel(const float *__restrict__ src_k,
                                             const float *__restrict__ src_v,
                                             __nv_bfloat16 *__restrict__ dst_k,
                                             __nv_bfloat16 *__restrict__ dst_v,
                                             int batch, int kseq, int heads) {
    int64_t total_vec = (int64_t)batch * kseq * heads * 32; /* 128 / 4 */
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_vec;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int d4 = (int)(idx & 31);
        int64_t rest = idx >> 5;
        int h = (int)(rest % heads);
        rest /= heads;
        int t = (int)(rest % kseq);
        int b = (int)(rest / kseq);
        int64_t dst_off = (((int64_t)b * heads + h) * kseq + t) * 128 + d4 * 4;
        float4 fk = reinterpret_cast<const float4 *>(src_k)[idx];
        float4 fv = reinterpret_cast<const float4 *>(src_v)[idx];
        uint2 pk, pv;
        pk.x = fa_pack_bf16x2(fk.x, fk.y);
        pk.y = fa_pack_bf16x2(fk.z, fk.w);
        pv.x = fa_pack_bf16x2(fv.x, fv.y);
        pv.y = fa_pack_bf16x2(fv.z, fv.w);
        *reinterpret_cast<uint2 *>(dst_k + dst_off) = pk;
        *reinterpret_cast<uint2 *>(dst_v + dst_off) = pv;
    }
}

__device__ __forceinline__ void fa_load_tile_async(
    __nv_bfloat16 *smem, const __nv_bfloat16 *head_ptr,
    int k_base, int kseq, int tid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int chunk = tid + i * 128;
        int r = chunk >> 4;
        int c8 = chunk & 15;
        __nv_bfloat16 *dst = smem + fa_swizzle(r, c8 << 3);
        int row = k_base + r;
        if (row < kseq) {
            fa_cp_async16(dst, head_ptr + (int64_t)row * 128 + (c8 << 3));
        } else {
            *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    fa_cp_async_commit();
#endif
}

__device__ __forceinline__ void fa_load_tile_strided_async(
    __nv_bfloat16 *smem, const __nv_bfloat16 *head_ptr,
    int k_base, int kseq, int64_t row_stride, int tid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int chunk = tid + i * 128;
        int r = chunk >> 4;
        int c8 = chunk & 15;
        __nv_bfloat16 *dst = smem + fa_swizzle(r, c8 << 3);
        int row = k_base + r;
        if (row < kseq) {
            fa_cp_async16(dst, head_ptr + (int64_t)row * row_stride + (c8 << 3));
        } else {
            *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    fa_cp_async_commit();
#endif
}

/* Vectorized 16-byte BF16->BF16 pack from [B, kseq, H, 128] to [B, H, kseq, 128]
 * so FA2 sK/sV cp.async loads hit contiguous DRAM/L2 lines instead of 8 KB strides. */
__global__ void lcat_fa2_pack_kv_bf16_d128_kernel(
    const __nv_bfloat16 *__restrict__ src_k,
    const __nv_bfloat16 *__restrict__ src_v,
    __nv_bfloat16 *__restrict__ dst_k,
    __nv_bfloat16 *__restrict__ dst_v,
    int batch, int kseq, int heads) {
    int64_t total_vec = (int64_t)batch * kseq * heads * 16; /* 128 / 8 = 16 uint4s */
    const uint4 *sk = reinterpret_cast<const uint4 *>(src_k);
    const uint4 *sv = reinterpret_cast<const uint4 *>(src_v);
    uint4 *dk = reinterpret_cast<uint4 *>(dst_k);
    uint4 *dv = reinterpret_cast<uint4 *>(dst_v);
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_vec;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int d8 = (int)(idx & 15);
        int64_t rest = idx >> 4;
        int h = (int)(rest % heads);
        rest /= heads;
        int t = (int)(rest % kseq);
        int b = (int)(rest / kseq);
        int64_t dst_idx = (((int64_t)b * heads + h) * kseq + t) * 16 + d8;
        dk[dst_idx] = sk[idx];
        dv[dst_idx] = sv[idx];
    }
}

/* C-1: IO_BF16 controls Q/O dtype (F32 vs BF16); PACKED_KV controls whether K/V
 * are contiguous [B,H,kseq,128] (fast L2/DRAM bursts for kseq>=256) or strided
 * [B,kseq,H,128] (zero-pack for small kseq). */
template<bool IO_BF16, bool PACKED_KV = true>
__global__ __launch_bounds__(128, 3)
void lcat_fa2_bf16_d128_kernel(const void *__restrict__ dq_v,
                               const __nv_bfloat16 *__restrict__ dk_bf16,
                               const __nv_bfloat16 *__restrict__ dv_bf16,
                               void *__restrict__ dout_v,
                               int seq, int kseq, int heads, int causal) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(128) __nv_bfloat16 sK[64 * 128];
    __shared__ __align__(128) __nv_bfloat16 sV[64 * 128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int qb = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;

    const int q_base = qb * 64 + warp * 16;
    const int row0 = q_base + g;
    const int row1 = q_base + g + 8;

    const int64_t kv_stride = PACKED_KV ? 128 : ((int64_t)heads * 128);
    (void)kv_stride;
    const __nv_bfloat16 *k_head = PACKED_KV
        ? (dk_bf16 + ((int64_t)b * heads + h) * kseq * 128)
        : (dk_bf16 + ((int64_t)b * kseq * heads + h) * 128);
    const __nv_bfloat16 *v_head = PACKED_KV
        ? (dv_bf16 + ((int64_t)b * heads + h) * kseq * 128)
        : (dv_bf16 + ((int64_t)b * kseq * heads + h) * 128);

    const int klimit = causal ? min(kseq, (qb + 1) * 64) : kseq;
    const int n_kv = (klimit + 63) >> 6;
    if (n_kv <= 0) {
        if (row0 < seq) {
            int64_t off0 = (((int64_t)b * seq + row0) * heads + h) * 128;
            if constexpr (IO_BF16) {
                __nv_bfloat16 *o0 = (__nv_bfloat16 *)dout_v + off0;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt)
                    *reinterpret_cast<uint32_t *>(o0 + nt * 8 + c * 2) = 0u;
            } else {
                float *o0 = (float *)dout_v + off0;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    int col = nt * 8 + c * 2;
                    o0[col] = 0.0f; o0[col + 1] = 0.0f;
                }
            }
        }
        if (row1 < seq) {
            int64_t off1 = (((int64_t)b * seq + row1) * heads + h) * 128;
            if constexpr (IO_BF16) {
                __nv_bfloat16 *o1 = (__nv_bfloat16 *)dout_v + off1;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt)
                    *reinterpret_cast<uint32_t *>(o1 + nt * 8 + c * 2) = 0u;
            } else {
                float *o1 = (float *)dout_v + off1;
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    int col = nt * 8 + c * 2;
                    o1[col] = 0.0f; o1[col + 1] = 0.0f;
                }
            }
        }
        return;
    }

    /* Kick off K_0 async copy before loading Q registers. */
    if constexpr (PACKED_KV)
        fa_load_tile_async(sK, k_head, 0, kseq, tid);
    else
        fa_load_tile_strided_async(sK, k_head, 0, kseq, kv_stride, tid);

    /* Load Q (16x128 per warp) into BF16 MMA A-fragments. */
    uint32_t q_reg[8][4];
    if constexpr (IO_BF16) {
        const __nv_bfloat16 *dq = (const __nv_bfloat16 *)dq_v;
        const __nv_bfloat16 *q0_ptr = (row0 < seq) ? (dq + (((int64_t)b * seq + row0) * heads + h) * 128) : nullptr;
        const __nv_bfloat16 *q1_ptr = (row1 < seq) ? (dq + (((int64_t)b * seq + row1) * heads + h) * 128) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int col0 = ks * 16 + c * 2;
            int col1 = col0 + 8;
            if (q0_ptr) {
                q_reg[ks][0] = *reinterpret_cast<const uint32_t *>(q0_ptr + col0);
                q_reg[ks][2] = *reinterpret_cast<const uint32_t *>(q0_ptr + col1);
            } else {
                q_reg[ks][0] = 0u;
                q_reg[ks][2] = 0u;
            }
            if (q1_ptr) {
                q_reg[ks][1] = *reinterpret_cast<const uint32_t *>(q1_ptr + col0);
                q_reg[ks][3] = *reinterpret_cast<const uint32_t *>(q1_ptr + col1);
            } else {
                q_reg[ks][1] = 0u;
                q_reg[ks][3] = 0u;
            }
        }
    } else {
        const float *dq = (const float *)dq_v;
        const float *q0_ptr = (row0 < seq) ? (dq + (((int64_t)b * seq + row0) * heads + h) * 128) : nullptr;
        const float *q1_ptr = (row1 < seq) ? (dq + (((int64_t)b * seq + row1) * heads + h) * 128) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int col0 = ks * 16 + c * 2;
            int col1 = col0 + 8;
            if (q0_ptr) {
                float2 v0 = *reinterpret_cast<const float2 *>(q0_ptr + col0);
                float2 v1 = *reinterpret_cast<const float2 *>(q0_ptr + col1);
                q_reg[ks][0] = fa_pack_bf16x2(v0.x, v0.y);
                q_reg[ks][2] = fa_pack_bf16x2(v1.x, v1.y);
            } else {
                q_reg[ks][0] = 0u;
                q_reg[ks][2] = 0u;
            }
            if (q1_ptr) {
                float2 v0 = *reinterpret_cast<const float2 *>(q1_ptr + col0);
                float2 v1 = *reinterpret_cast<const float2 *>(q1_ptr + col1);
                q_reg[ks][1] = fa_pack_bf16x2(v0.x, v0.y);
                q_reg[ks][3] = fa_pack_bf16x2(v1.x, v1.y);
            } else {
                q_reg[ks][1] = 0u;
                q_reg[ks][3] = 0u;
            }
        }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f; /* 1/sqrt(128) * log2(e) */
    const int ld_sub = lane >> 3;
    const int ld_rin = lane & 7;

    for (int kb = 0; kb < n_kv; ++kb) {
        const int k_base = kb * 64;
        fa_cp_async_wait_all();
        __syncthreads();

        /* Prefetch V_kb while computing S = Q @ K_kb^T. */
        if constexpr (PACKED_KV)
            fa_load_tile_async(sV, v_head, k_base, kseq, tid);
        else
            fa_load_tile_strided_async(sV, v_head, k_base, kseq, kv_stride, tid);

        uint32_t p_reg[4][4];
        const int skip_warp = causal && (k_base > q_base + 15);
        if (!skip_warp) {
            float s_acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
                s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k_col = ks * 16 + ((ld_sub & 1) << 3);
                #pragma unroll
                for (int nt2 = 0; nt2 < 4; ++nt2) {
                    const int s_row = nt2 * 16 + ((ld_sub >> 1) << 3) + ld_rin;
                    uint32_t b0, b1, b2, b3;
                    fa_ldmatrix_x4(b0, b1, b2, b3, &sK[fa_swizzle(s_row, k_col)]);
                    fa_mma_m16n8k16_bf16(
                        s_acc[nt2 * 2][0], s_acc[nt2 * 2][1],
                        s_acc[nt2 * 2][2], s_acc[nt2 * 2][3],
                        q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                        b0, b1,
                        s_acc[nt2 * 2][0], s_acc[nt2 * 2][1],
                        s_acc[nt2 * 2][2], s_acc[nt2 * 2][3]);
                    fa_mma_m16n8k16_bf16(
                        s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3],
                        q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                        b2, b3,
                        s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3]);
                }
            }

            const int need_mask = causal || (k_base + 64 > kseq);
            float rm0 = -INFINITY, rm1 = -INFINITY;
            if (!need_mask) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    s_acc[nt][0] *= scale_log2; s_acc[nt][1] *= scale_log2;
                    s_acc[nt][2] *= scale_log2; s_acc[nt][3] *= scale_log2;
                    rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int col0 = k_base + nt * 8 + c * 2;
                    int col1 = col0 + 1;
                    s_acc[nt][0] = (col0 < kseq && (!causal || col0 <= row0)) ? (s_acc[nt][0] * scale_log2) : -INFINITY;
                    s_acc[nt][1] = (col1 < kseq && (!causal || col1 <= row0)) ? (s_acc[nt][1] * scale_log2) : -INFINITY;
                    s_acc[nt][2] = (col0 < kseq && (!causal || col0 <= row1)) ? (s_acc[nt][2] * scale_log2) : -INFINITY;
                    s_acc[nt][3] = (col1 < kseq && (!causal || col1 <= row1)) ? (s_acc[nt][3] * scale_log2) : -INFINITY;
                    rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

            if (rm0 > -1e30f) {
                float m0_new = fmaxf(m0, rm0);
                float corr0 = (m0 > -1e30f) ? exp2f(m0 - m0_new) : 0.0f;
                l0 *= corr0;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    o_acc[d][0] *= corr0;
                    o_acc[d][1] *= corr0;
                }
                m0 = m0_new;
            }
            if (rm1 > -1e30f) {
                float m1_new = fmaxf(m1, rm1);
                float corr1 = (m1 > -1e30f) ? exp2f(m1 - m1_new) : 0.0f;
                l1 *= corr1;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    o_acc[d][2] *= corr1;
                    o_acc[d][3] *= corr1;
                }
                m1 = m1_new;
            }

            float rl0 = 0.0f, rl1 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                float p00 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks][0] - m0) : 0.0f;
                float p01 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks][1] - m0) : 0.0f;
                float p02 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks + 1][0] - m0) : 0.0f;
                float p03 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks + 1][1] - m0) : 0.0f;
                float p10 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks][2] - m1) : 0.0f;
                float p11 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks][3] - m1) : 0.0f;
                float p12 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks + 1][2] - m1) : 0.0f;
                float p13 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks + 1][3] - m1) : 0.0f;
                rl0 += (p00 + p01) + (p02 + p03);
                rl1 += (p10 + p11) + (p12 + p13);
                p_reg[ks][0] = fa_pack_bf16x2(p00, p01);
                p_reg[ks][1] = fa_pack_bf16x2(p10, p11);
                p_reg[ks][2] = fa_pack_bf16x2(p02, p03);
                p_reg[ks][3] = fa_pack_bf16x2(p12, p13);
            }
            rl0 += __shfl_xor_sync(0xffffffff, rl0, 1);
            rl0 += __shfl_xor_sync(0xffffffff, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffff, rl1, 1);
            rl1 += __shfl_xor_sync(0xffffffff, rl1, 2);
            l0 += rl0;
            l1 += rl1;
        }

        fa_cp_async_wait_all();
        __syncthreads();

        /* Prefetch K_{kb+1} into sK while computing O += P @ V_kb. */
        if (kb + 1 < n_kv) {
            if constexpr (PACKED_KV)
                fa_load_tile_async(sK, k_head, (kb + 1) * 64, kseq, tid);
            else
                fa_load_tile_strided_async(sK, k_head, (kb + 1) * 64, kseq, kv_stride, tid);
        }

        if (!skip_warp) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int v_row = ks * 16 + ((ld_sub & 1) << 3) + ld_rin;
                #pragma unroll
                for (int nt2 = 0; nt2 < 8; ++nt2) {
                    const int v_col = nt2 * 16 + ((ld_sub >> 1) << 3);
                    uint32_t b0, b1, b2, b3;
                    fa_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[fa_swizzle(v_row, v_col)]);
                    fa_mma_m16n8k16_bf16(
                        o_acc[nt2 * 2][0], o_acc[nt2 * 2][1],
                        o_acc[nt2 * 2][2], o_acc[nt2 * 2][3],
                        p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                        b0, b1,
                        o_acc[nt2 * 2][0], o_acc[nt2 * 2][1],
                        o_acc[nt2 * 2][2], o_acc[nt2 * 2][3]);
                    fa_mma_m16n8k16_bf16(
                        o_acc[nt2 * 2 + 1][0], o_acc[nt2 * 2 + 1][1],
                        o_acc[nt2 * 2 + 1][2], o_acc[nt2 * 2 + 1][3],
                        p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                        b2, b3,
                        o_acc[nt2 * 2 + 1][0], o_acc[nt2 * 2 + 1][1],
                        o_acc[nt2 * 2 + 1][2], o_acc[nt2 * 2 + 1][3]);
                }
            }
        }
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (row0 < seq) {
        int64_t off0 = (((int64_t)b * seq + row0) * heads + h) * 128;
        if constexpr (IO_BF16) {
            __nv_bfloat16 *o0 = (__nv_bfloat16 *)dout_v + off0;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int col = nt * 8 + c * 2;
                *reinterpret_cast<uint32_t *>(o0 + col) =
                    fa_pack_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            }
        } else {
            float *o0 = (float *)dout_v + off0;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int col = nt * 8 + c * 2;
                float2 v = make_float2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
                *reinterpret_cast<float2 *>(o0 + col) = v;
            }
        }
    }
    if (row1 < seq) {
        int64_t off1 = (((int64_t)b * seq + row1) * heads + h) * 128;
        if constexpr (IO_BF16) {
            __nv_bfloat16 *o1 = (__nv_bfloat16 *)dout_v + off1;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int col = nt * 8 + c * 2;
                *reinterpret_cast<uint32_t *>(o1 + col) =
                    fa_pack_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            }
        } else {
            float *o1 = (float *)dout_v + off1;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int col = nt * 8 + c * 2;
                float2 v = make_float2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
                *reinterpret_cast<float2 *>(o1 + col) = v;
            }
        }
    }
#endif
}

/* C-3: SM80+ FP16 FlashAttention-2 for head_dim == 64 (Whisper large-v3:
 * 20 heads x 64 dim, T=1500).  Uses FP16 MMA with F32 accum (10-bit mantissa,
 * 8x finer than BF16) and 16 KB shared memory per CTA. */
__global__ void lcat_fa2_pack_kv_d64_kernel(const float *__restrict__ src_k,
                                            const float *__restrict__ src_v,
                                            __half *__restrict__ dst_k,
                                            __half *__restrict__ dst_v,
                                            int batch, int kseq, int heads) {
    int64_t total_vec = (int64_t)batch * kseq * heads * 16; /* 64 / 4 */
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_vec;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int d4 = (int)(idx & 15);
        int64_t rest = idx >> 4;
        int h = (int)(rest % heads);
        rest /= heads;
        int t = (int)(rest % kseq);
        int b = (int)(rest / kseq);
        int64_t dst_off = (((int64_t)b * heads + h) * kseq + t) * 64 + d4 * 4;
        float4 fk = reinterpret_cast<const float4 *>(src_k)[idx];
        float4 fv = reinterpret_cast<const float4 *>(src_v)[idx];
        uint2 pk, pv;
        pk.x = fa_pack_f16x2(fk.x, fk.y);
        pk.y = fa_pack_f16x2(fk.z, fk.w);
        pv.x = fa_pack_f16x2(fv.x, fv.y);
        pv.y = fa_pack_f16x2(fv.z, fv.w);
        *reinterpret_cast<uint2 *>(dst_k + dst_off) = pk;
        *reinterpret_cast<uint2 *>(dst_v + dst_off) = pv;
    }
}

__device__ __forceinline__ void fa_load_tile64_async(
    __half *smem, const __half *head_ptr,
    int k_base, int kseq, int tid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int chunk = tid + i * 128;
        int r = chunk >> 3;
        int c8 = chunk & 7;
        __half *dst = smem + fa_swizzle64(r, c8 << 3);
        int row = k_base + r;
        if (row < kseq) {
            fa_cp_async16(dst, head_ptr + (int64_t)row * 64 + (c8 << 3));
        } else {
            *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
        }
    }
    fa_cp_async_commit();
#endif
}

__global__ __launch_bounds__(128, 4)
void lcat_fa2_f16_d64_kernel(const float *__restrict__ dq,
                             const __half *__restrict__ dk_f16,
                             const __half *__restrict__ dv_f16,
                             float *__restrict__ dout,
                             int seq, int kseq, int heads, int causal) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(128) __half sK[64 * 64];
    __shared__ __align__(128) __half sV[64 * 64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int qb = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;

    const int q_base = qb * 64 + warp * 16;
    const int row0 = q_base + g;
    const int row1 = q_base + g + 8;

    const __half *k_head = dk_f16 + ((int64_t)b * heads + h) * kseq * 64;
    const __half *v_head = dv_f16 + ((int64_t)b * heads + h) * kseq * 64;

    const int klimit = causal ? min(kseq, (qb + 1) * 64) : kseq;
    const int n_kv = (klimit + 63) >> 6;
    if (n_kv <= 0) {
        if (row0 < seq) {
            float *o0 = dout + (((int64_t)b * seq + row0) * heads + h) * 64;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col = nt * 8 + c * 2;
                o0[col] = 0.0f; o0[col + 1] = 0.0f;
            }
        }
        if (row1 < seq) {
            float *o1 = dout + (((int64_t)b * seq + row1) * heads + h) * 64;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col = nt * 8 + c * 2;
                o1[col] = 0.0f; o1[col + 1] = 0.0f;
            }
        }
        return;
    }

    fa_load_tile64_async(sK, k_head, 0, kseq, tid);

    uint32_t q_reg[4][4];
    const float *q0_ptr = (row0 < seq) ? (dq + (((int64_t)b * seq + row0) * heads + h) * 64) : nullptr;
    const float *q1_ptr = (row1 < seq) ? (dq + (((int64_t)b * seq + row1) * heads + h) * 64) : nullptr;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int col0 = ks * 16 + c * 2;
        int col1 = col0 + 8;
        if (q0_ptr) {
            float2 v0 = *reinterpret_cast<const float2 *>(q0_ptr + col0);
            float2 v1 = *reinterpret_cast<const float2 *>(q0_ptr + col1);
            q_reg[ks][0] = fa_pack_f16x2(v0.x, v0.y);
            q_reg[ks][2] = fa_pack_f16x2(v1.x, v1.y);
        } else {
            q_reg[ks][0] = 0u;
            q_reg[ks][2] = 0u;
        }
        if (q1_ptr) {
            float2 v0 = *reinterpret_cast<const float2 *>(q1_ptr + col0);
            float2 v1 = *reinterpret_cast<const float2 *>(q1_ptr + col1);
            q_reg[ks][1] = fa_pack_f16x2(v0.x, v0.y);
            q_reg[ks][3] = fa_pack_f16x2(v1.x, v1.y);
        } else {
            q_reg[ks][1] = 0u;
            q_reg[ks][3] = 0u;
        }
    }

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    const float scale_log2 = 0.125f * 1.4426950408889634f; /* 1/sqrt(64) * log2(e) */
    const int ld_sub = lane >> 3;
    const int ld_rin = lane & 7;

    for (int kb = 0; kb < n_kv; ++kb) {
        const int k_base = kb * 64;
        fa_cp_async_wait_all();
        __syncthreads();

        fa_load_tile64_async(sV, v_head, k_base, kseq, tid);

        uint32_t p_reg[4][4];
        const int skip_warp = causal && (k_base > q_base + 15);
        if (!skip_warp) {
            float s_acc[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
                s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_col = ks * 16 + ((ld_sub & 1) << 3);
                #pragma unroll
                for (int nt2 = 0; nt2 < 4; ++nt2) {
                    const int s_row = nt2 * 16 + ((ld_sub >> 1) << 3) + ld_rin;
                    uint32_t b0, b1, b2, b3;
                    fa_ldmatrix_x4(b0, b1, b2, b3, &sK[fa_swizzle64(s_row, k_col)]);
                    fa_mma_m16n8k16_f16(
                        s_acc[nt2 * 2][0], s_acc[nt2 * 2][1],
                        s_acc[nt2 * 2][2], s_acc[nt2 * 2][3],
                        q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                        b0, b1,
                        s_acc[nt2 * 2][0], s_acc[nt2 * 2][1],
                        s_acc[nt2 * 2][2], s_acc[nt2 * 2][3]);
                    fa_mma_m16n8k16_f16(
                        s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3],
                        q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                        b2, b3,
                        s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3]);
                }
            }

            const int need_mask = causal || (k_base + 64 > kseq);
            float rm0 = -INFINITY, rm1 = -INFINITY;
            if (!need_mask) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    s_acc[nt][0] *= scale_log2; s_acc[nt][1] *= scale_log2;
                    s_acc[nt][2] *= scale_log2; s_acc[nt][3] *= scale_log2;
                    rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int col0 = k_base + nt * 8 + c * 2;
                    int col1 = col0 + 1;
                    s_acc[nt][0] = (col0 < kseq && (!causal || col0 <= row0)) ? (s_acc[nt][0] * scale_log2) : -INFINITY;
                    s_acc[nt][1] = (col1 < kseq && (!causal || col1 <= row0)) ? (s_acc[nt][1] * scale_log2) : -INFINITY;
                    s_acc[nt][2] = (col0 < kseq && (!causal || col0 <= row1)) ? (s_acc[nt][2] * scale_log2) : -INFINITY;
                    s_acc[nt][3] = (col1 < kseq && (!causal || col1 <= row1)) ? (s_acc[nt][3] * scale_log2) : -INFINITY;
                    rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

            if (rm0 > -1e30f) {
                float m0_new = fmaxf(m0, rm0);
                float corr0 = (m0 > -1e30f) ? exp2f(m0 - m0_new) : 0.0f;
                l0 *= corr0;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    o_acc[d][0] *= corr0;
                    o_acc[d][1] *= corr0;
                }
                m0 = m0_new;
            }
            if (rm1 > -1e30f) {
                float m1_new = fmaxf(m1, rm1);
                float corr1 = (m1 > -1e30f) ? exp2f(m1 - m1_new) : 0.0f;
                l1 *= corr1;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    o_acc[d][2] *= corr1;
                    o_acc[d][3] *= corr1;
                }
                m1 = m1_new;
            }

            float rl0 = 0.0f, rl1 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                float p00 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks][0] - m0) : 0.0f;
                float p01 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks][1] - m0) : 0.0f;
                float p02 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks + 1][0] - m0) : 0.0f;
                float p03 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks + 1][1] - m0) : 0.0f;
                float p10 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks][2] - m1) : 0.0f;
                float p11 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks][3] - m1) : 0.0f;
                float p12 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks + 1][2] - m1) : 0.0f;
                float p13 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks + 1][3] - m1) : 0.0f;
                rl0 += (p00 + p01) + (p02 + p03);
                rl1 += (p10 + p11) + (p12 + p13);
                p_reg[ks][0] = fa_pack_f16x2(p00, p01);
                p_reg[ks][1] = fa_pack_f16x2(p10, p11);
                p_reg[ks][2] = fa_pack_f16x2(p02, p03);
                p_reg[ks][3] = fa_pack_f16x2(p12, p13);
            }
            rl0 += __shfl_xor_sync(0xffffffff, rl0, 1);
            rl0 += __shfl_xor_sync(0xffffffff, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffff, rl1, 1);
            rl1 += __shfl_xor_sync(0xffffffff, rl1, 2);
            l0 += rl0;
            l1 += rl1;
        }

        fa_cp_async_wait_all();
        __syncthreads();

        if (kb + 1 < n_kv) {
            fa_load_tile64_async(sK, k_head, (kb + 1) * 64, kseq, tid);
        }

        if (!skip_warp) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int v_row = ks * 16 + ((ld_sub & 1) << 3) + ld_rin;
                #pragma unroll
                for (int nt2 = 0; nt2 < 4; ++nt2) {
                    const int v_col = nt2 * 16 + ((ld_sub >> 1) << 3);
                    uint32_t b0, b1, b2, b3;
                    fa_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[fa_swizzle64(v_row, v_col)]);
                    fa_mma_m16n8k16_f16(
                        o_acc[nt2 * 2][0], o_acc[nt2 * 2][1],
                        o_acc[nt2 * 2][2], o_acc[nt2 * 2][3],
                        p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                        b0, b1,
                        o_acc[nt2 * 2][0], o_acc[nt2 * 2][1],
                        o_acc[nt2 * 2][2], o_acc[nt2 * 2][3]);
                    fa_mma_m16n8k16_f16(
                        o_acc[nt2 * 2 + 1][0], o_acc[nt2 * 2 + 1][1],
                        o_acc[nt2 * 2 + 1][2], o_acc[nt2 * 2 + 1][3],
                        p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                        b2, b3,
                        o_acc[nt2 * 2 + 1][0], o_acc[nt2 * 2 + 1][1],
                        o_acc[nt2 * 2 + 1][2], o_acc[nt2 * 2 + 1][3]);
                }
            }
        }
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (row0 < seq) {
        float *o0 = dout + (((int64_t)b * seq + row0) * heads + h) * 64;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int col = nt * 8 + c * 2;
            float2 v = make_float2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            *reinterpret_cast<float2 *>(o0 + col) = v;
        }
    }
    if (row1 < seq) {
        float *o1 = dout + (((int64_t)b * seq + row1) * heads + h) * 64;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int col = nt * 8 + c * 2;
            float2 v = make_float2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            *reinterpret_cast<float2 *>(o1 + col) = v;
        }
    }
#endif
}

/* M8q: the core used to cudaMalloc/free ~900 MB of scratch on every call.
 * A 48-layer forward calls it 48 times, so keep one grow-only scratch set
 * for the process.  Every consumer is on the same stream and the buffers are
 * fully overwritten before reuse, so sharing across calls is safe. */
typedef struct {
    __nv_bfloat16 *q, *k, *v, *p;
    float *s, *acc, *m, *l, *inv;
    float *sage_ks, *sage_vs, *sage_kmean, *sage_pkm, *sage_pvm;
    size_t q_cap, k_cap, v_cap, p_cap, s_cap, acc_cap, m_cap, l_cap, inv_cap;
    size_t sage_ks_cap, sage_vs_cap, sage_kmean_cap, sage_pkm_cap, sage_pvm_cap;
} attn_tc_scratch;
static attn_tc_scratch g_attn_sc = {0};

static int attn_sage_enabled(int64_t kseq) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("LCAT_ATTN_SAGE");
        if (e && (!strcmp(e, "0") || !strcmp(e, "off"))) mode = 0;
        else if (e && (!strcmp(e, "2") || !strcmp(e, "force"))) mode = 2;
        else mode = 1; /* default ON for kseq >= 512 */
    }
    if (mode == 0) return 0;
    if (mode == 2) return 1;
    return kseq >= 512;
}

static int attn_sc_reserve(void **ptr, size_t *cap, size_t need,
                           const char *tag) {
    if (*ptr && *cap >= need) return 1;
    if (*ptr) cudaFree(*ptr);
    *ptr = NULL; *cap = 0;
    if (!set_cuda_error(tag, cudaMalloc(ptr, need))) return 0;
    *cap = need;
    return 1;
}

static int attn_fa2_batched_core(int64_t batch, int64_t seq, int64_t kseq,
                                 int64_t heads, int64_t dim, int causal,
                                 const float *dq, const float *dk,
                                 const float *dv, float *dout) {
    if (batch <= 0 || seq <= 0 || kseq <= 0 || heads <= 0 || dim != 128 ||
        batch > 65535 || seq > INT_MAX || kseq > INT_MAX || heads > 65535)
        return set_error_msg("attn_fa2: unsupported shape");
    if (causal && kseq != seq)
        return set_error_msg("attn_fa2: causal needs k == q");
    const size_t kv_elems = (size_t)batch * (size_t)kseq * (size_t)heads * 128;
    attn_tc_scratch *sc = &g_attn_sc;
    dim3 grid((unsigned int)((seq + 63) / 64), (unsigned int)heads, (unsigned int)batch);
    if (attn_sage_enabled(kseq)) {
        const int n_kv = (int)((kseq + 63) >> 6);
        const size_t sc_elems = (size_t)batch * (size_t)heads * (size_t)n_kv;
        const size_t bh_elems = (size_t)batch * (size_t)heads;
        const size_t km_elems = bh_elems * 128;
        if (!attn_sc_reserve((void **)&sc->k, &sc->k_cap, kv_elems, "cudaMalloc(sage k)") ||
            !attn_sc_reserve((void **)&sc->v, &sc->v_cap, kv_elems * sizeof(__half), "cudaMalloc(sage v)") ||
            !attn_sc_reserve((void **)&sc->sage_ks, &sc->sage_ks_cap, sc_elems * sizeof(float), "cudaMalloc(sage ks)") ||
            !attn_sc_reserve((void **)&sc->sage_vs, &sc->sage_vs_cap, bh_elems * sizeof(float), "cudaMalloc(sage vs)") ||
            !attn_sc_reserve((void **)&sc->sage_kmean, &sc->sage_kmean_cap, km_elems * sizeof(float), "cudaMalloc(sage kmean)"))
            return 0;
        if (kseq >= 2048 &&
            attn_sc_reserve((void **)&sc->sage_pkm, &sc->sage_pkm_cap, km_elems * FA2_KMEAN_PARTS * sizeof(float), "cudaMalloc(sage pkm)") &&
            attn_sc_reserve((void **)&sc->sage_pvm, &sc->sage_pvm_cap, bh_elems * FA2_KMEAN_PARTS * sizeof(float), "cudaMalloc(sage pvm)")) {
            lcat_fa2_kmean_part_kernel<float><<<dim3((unsigned)heads, (unsigned)batch, FA2_KMEAN_PARTS), 128>>>(
                dk, dv, sc->sage_pkm, sc->sage_pvm, (int)kseq, (int)heads);
            lcat_fa2_kmean_reduce_kernel<<<dim3((unsigned)heads, (unsigned)batch), 128>>>(
                sc->sage_pkm, sc->sage_pvm, sc->sage_kmean, sc->sage_vs, (int)kseq, (int)heads);
        } else {
            lcat_fa2_kmean_kernel<float><<<dim3((unsigned)heads, (unsigned)batch), 128>>>(
                dk, dv, sc->sage_kmean, sc->sage_vs, (int)kseq, (int)heads);
        }
        lcat_fa2_sage_pack_kv_kernel<float><<<dim3((unsigned)n_kv, (unsigned)heads, (unsigned)batch), 128>>>(
            dk, dv, sc->sage_kmean, sc->sage_vs, (int8_t *)sc->k, (__half *)sc->v,
            sc->sage_ks, (int)kseq, (int)heads, n_kv);
        dim3 sgrid((unsigned int)((seq + 127) / 128), (unsigned int)heads, (unsigned int)batch);
        lcat_fa2_sage_d128_kernel<false><<<sgrid, 256>>>(
            dq, (const int8_t *)sc->k, (const __half *)sc->v,
            sc->sage_ks, sc->sage_vs, dout, (int)seq, (int)kseq, (int)heads, causal);
        return finish_kernel();
    }
    if (!attn_sc_reserve((void **)&sc->k, &sc->k_cap,
                         kv_elems * sizeof(*sc->k), "cudaMalloc(fa2 k)") ||
        !attn_sc_reserve((void **)&sc->v, &sc->v_cap,
                         kv_elems * sizeof(*sc->v), "cudaMalloc(fa2 v)"))
        return 0;
    {
        int64_t vecs = (int64_t)batch * kseq * heads * 32;
        int blocks = (int)((vecs + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_fa2_pack_kv_d128_kernel<<<blocks, 256>>>(
            dk, dv, sc->k, sc->v, (int)batch, (int)kseq, (int)heads);
    }
    lcat_fa2_bf16_d128_kernel<false><<<grid, 128>>>(
        dq, sc->k, sc->v, dout, (int)seq, (int)kseq, (int)heads, causal);
    return finish_kernel();
}

int lcat_cuda_attention_tc_batched_bf16_dev(const void *q_bf16,
                                            const void *k_bf16,
                                            const void *v_bf16, int64_t batch,
                                            int64_t seq, int64_t kseq,
                                            int64_t heads, int64_t dim,
                                            int causal, void *out_bf16) {
    if (!q_bf16 || !k_bf16 || !v_bf16 || !out_bf16 || batch <= 0 || seq <= 0 ||
        kseq <= 0 || heads <= 0 || dim != 128 || batch > 65535 ||
        seq > INT_MAX || kseq > INT_MAX || heads > 65535)
        return set_error_msg("attn_tc_batched_bf16_dev: unsupported shape");
    if (causal && kseq != seq)
        return set_error_msg("attn_tc_batched_bf16_dev: causal needs k == q");
    dim3 grid((unsigned int)((seq + 63) / 64), (unsigned int)heads, (unsigned int)batch);
    if (attn_sage_enabled(kseq)) {
        const size_t kv_elems = (size_t)batch * (size_t)kseq * (size_t)heads * 128;
        const int n_kv = (int)((kseq + 63) >> 6);
        const size_t sc_elems = (size_t)batch * (size_t)heads * (size_t)n_kv;
        const size_t bh_elems = (size_t)batch * (size_t)heads;
        const size_t km_elems = bh_elems * 128;
        attn_tc_scratch *sc = &g_attn_sc;
        if (!attn_sc_reserve((void **)&sc->k, &sc->k_cap, kv_elems, "cudaMalloc(sage bf16 k)") ||
            !attn_sc_reserve((void **)&sc->v, &sc->v_cap, kv_elems * sizeof(__half), "cudaMalloc(sage bf16 v)") ||
            !attn_sc_reserve((void **)&sc->sage_ks, &sc->sage_ks_cap, sc_elems * sizeof(float), "cudaMalloc(sage ks)") ||
            !attn_sc_reserve((void **)&sc->sage_vs, &sc->sage_vs_cap, bh_elems * sizeof(float), "cudaMalloc(sage vs)") ||
            !attn_sc_reserve((void **)&sc->sage_kmean, &sc->sage_kmean_cap, km_elems * sizeof(float), "cudaMalloc(sage kmean)"))
            return 0;
        if (kseq >= 2048 &&
            attn_sc_reserve((void **)&sc->sage_pkm, &sc->sage_pkm_cap, km_elems * FA2_KMEAN_PARTS * sizeof(float), "cudaMalloc(sage pkm)") &&
            attn_sc_reserve((void **)&sc->sage_pvm, &sc->sage_pvm_cap, bh_elems * FA2_KMEAN_PARTS * sizeof(float), "cudaMalloc(sage pvm)")) {
            lcat_fa2_kmean_part_kernel<__nv_bfloat16><<<dim3((unsigned)heads, (unsigned)batch, FA2_KMEAN_PARTS), 128>>>(
                (const __nv_bfloat16 *)k_bf16, (const __nv_bfloat16 *)v_bf16,
                sc->sage_pkm, sc->sage_pvm, (int)kseq, (int)heads);
            lcat_fa2_kmean_reduce_kernel<<<dim3((unsigned)heads, (unsigned)batch), 128>>>(
                sc->sage_pkm, sc->sage_pvm, sc->sage_kmean, sc->sage_vs, (int)kseq, (int)heads);
        } else {
            lcat_fa2_kmean_kernel<__nv_bfloat16><<<dim3((unsigned)heads, (unsigned)batch), 128>>>(
                (const __nv_bfloat16 *)k_bf16, (const __nv_bfloat16 *)v_bf16,
                sc->sage_kmean, sc->sage_vs, (int)kseq, (int)heads);
        }
        lcat_fa2_sage_pack_kv_kernel<__nv_bfloat16><<<dim3((unsigned)n_kv, (unsigned)heads, (unsigned)batch), 128>>>(
            (const __nv_bfloat16 *)k_bf16, (const __nv_bfloat16 *)v_bf16,
            sc->sage_kmean, sc->sage_vs, (int8_t *)sc->k, (__half *)sc->v,
            sc->sage_ks, (int)kseq, (int)heads, n_kv);
        dim3 sgrid((unsigned int)((seq + 127) / 128), (unsigned int)heads, (unsigned int)batch);
        lcat_fa2_sage_d128_kernel<true><<<sgrid, 256>>>(
            q_bf16, (const int8_t *)sc->k, (const __half *)sc->v,
            sc->sage_ks, sc->sage_vs, out_bf16, (int)seq, (int)kseq, (int)heads, causal);
    } else if (kseq >= 256) {
        const size_t kv_elems = (size_t)batch * (size_t)kseq * (size_t)heads * 128;
        attn_tc_scratch *sc = &g_attn_sc;
        if (!attn_sc_reserve((void **)&sc->k, &sc->k_cap,
                             kv_elems * sizeof(*sc->k), "cudaMalloc(fa2 bf16 k)") ||
            !attn_sc_reserve((void **)&sc->v, &sc->v_cap,
                             kv_elems * sizeof(*sc->v), "cudaMalloc(fa2 bf16 v)"))
            return 0;
        int64_t vecs = (int64_t)batch * kseq * heads * 16;
        int blocks = (int)((vecs + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_fa2_pack_kv_bf16_d128_kernel<<<blocks, 256>>>(
            (const __nv_bfloat16 *)k_bf16, (const __nv_bfloat16 *)v_bf16,
            sc->k, sc->v, (int)batch, (int)kseq, (int)heads);
        lcat_fa2_bf16_d128_kernel<true, true><<<grid, 128>>>(
            q_bf16, sc->k, sc->v, out_bf16, (int)seq, (int)kseq, (int)heads, causal);
    } else {
        lcat_fa2_bf16_d128_kernel<true, false><<<grid, 128>>>(
            q_bf16, (const __nv_bfloat16 *)k_bf16, (const __nv_bfloat16 *)v_bf16,
            out_bf16, (int)seq, (int)kseq, (int)heads, causal);
    }
    return set_cuda_error("attn_tc_batched_bf16_dev", cudaGetLastError());
}

int lcat_cuda_attention_tc_bf16_dev(const void *q_bf16, const void *k_bf16,
                                    const void *v_bf16, int64_t seq,
                                    int64_t kseq, int64_t heads, int64_t dim,
                                    int causal, void *out_bf16) {
    return lcat_cuda_attention_tc_batched_bf16_dev(
        q_bf16, k_bf16, v_bf16, 1, seq, kseq, heads, dim, causal, out_bf16);
}

static int attn_fa2_d64_batched_core(int64_t batch, int64_t seq, int64_t kseq,
                                     int64_t heads, int causal,
                                     const float *dq, const float *dk,
                                     const float *dv, float *dout) {
    if (batch <= 0 || seq <= 0 || kseq <= 0 || heads <= 0 ||
        batch > 65535 || seq > INT_MAX || kseq > INT_MAX || heads > 65535)
        return set_error_msg("attn_fa2_d64: unsupported shape");
    if (causal && kseq != seq)
        return set_error_msg("attn_fa2_d64: causal needs k == q");
    const size_t kv_elems = (size_t)batch * (size_t)kseq * (size_t)heads * 64;
    attn_tc_scratch *sc = &g_attn_sc;
    if (!attn_sc_reserve((void **)&sc->k, &sc->k_cap,
                         kv_elems * sizeof(__half), "cudaMalloc(fa2_d64 k)") ||
        !attn_sc_reserve((void **)&sc->v, &sc->v_cap,
                         kv_elems * sizeof(__half), "cudaMalloc(fa2_d64 v)"))
        return 0;
    {
        int64_t vecs = (int64_t)batch * kseq * heads * 16;
        int blocks = (int)((vecs + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_fa2_pack_kv_d64_kernel<<<blocks, 256>>>(
            dk, dv, (__half *)sc->k, (__half *)sc->v,
            (int)batch, (int)kseq, (int)heads);
    }
    dim3 grid((unsigned int)((seq + 63) / 64), (unsigned int)heads, (unsigned int)batch);
    lcat_fa2_f16_d64_kernel<<<grid, 128>>>(
        dq, (const __half *)sc->k, (const __half *)sc->v, dout,
        (int)seq, (int)kseq, (int)heads, causal);
    return finish_kernel();
}

/* Core of the bf16 tensor-core attention.  q/k/v are F32 on the device in the
 * [seq, heads, dim] layout and the result is written to `dout` in the same
 * layout.  Uses fused SM89 FlashAttention-2 when dim == 128 or dim == 64 (0
 * HBM S/P traffic, single launch) and keeps the cuBLAS tiled path as fallback. */
static int attn_tc_dev_core(int64_t seq, int64_t kseq, int64_t heads,
                            int64_t dim, int causal, const float *dq,
                            const float *dk, const float *dv, float *dout) {
    if (seq <= 0 || kseq <= 0 || heads <= 0 || dim <= 0 ||
        seq > INT_MAX || kseq > INT_MAX || heads > INT_MAX || dim > INT_MAX)
        return set_error_msg("attn_tc: unsupported shape");
    if (causal && kseq != seq)
        return set_error_msg("attn_tc: causal needs k == q");
    if (dim == 128 && attn_fa2_enabled() && heads <= 65535) {
        return attn_fa2_batched_core(1, seq, kseq, heads, dim, causal,
                                     dq, dk, dv, dout);
    }
    if (dim == 64 && attn_fa2_enabled() && heads <= 65535) {
        return attn_fa2_d64_batched_core(1, seq, kseq, heads, causal,
                                         dq, dk, dv, dout);
    }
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
    __nv_bfloat16 *d_q = NULL, *d_k = NULL, *d_v = NULL, *d_p = NULL;
    float *d_s = NULL, *d_acc = NULL;
    float *d_m = NULL, *d_l = NULL, *d_inv = NULL;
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
    d_q = sc->q; d_k = sc->k; d_v = sc->v; d_p = sc->p;
    d_s = sc->s; d_acc = sc->acc;
    d_m = sc->m; d_l = sc->l; d_inv = sc->inv;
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

int lcat_cuda_attention_tc_batched_dev(const float *q, const float *k, const float *v,
                                       int64_t batch, int64_t seq, int64_t kseq,
                                       int64_t heads, int64_t dim, int causal,
                                       float *out) {
    if (!q || !k || !v || !out || batch <= 0)
        return set_error_msg("attn_tc_batched_dev: null data");
    if (dim == 128 && attn_fa2_enabled() && batch <= 65535 && heads <= 65535) {
        return attn_fa2_batched_core(batch, seq, kseq, heads, dim, causal,
                                     q, k, v, out);
    }
    size_t q_stride = (size_t)seq * (size_t)heads * (size_t)dim;
    size_t k_stride = (size_t)kseq * (size_t)heads * (size_t)dim;
    for (int64_t b = 0; b < batch; ++b) {
        if (!attn_tc_dev_core(seq, kseq, heads, dim, causal,
                              q + b * q_stride, k + b * k_stride,
                              v + b * k_stride, out + b * q_stride))
            return 0;
    }
    return 1;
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

/* M12: same biased/masked attention with every operand already on the device
 * (UMT5 keeps its 24-layer chain resident). */
int lcat_cuda_dev_attention_bias(const float *dq, const float *dk,
                                 const float *dv, const float *d_bias,
                                 const uint8_t *d_mask, int64_t seq,
                                 int64_t heads, int64_t dim, float *d_out) {
    if (!dq || !dk || !dv || !d_out || seq <= 0 || heads <= 0 || dim <= 0 ||
        seq > INT_MAX || heads > INT_MAX || dim > INT_MAX)
        return set_error_msg("dev_attention_bias: bad arguments");
    lcat_attention_bias_kernel<<<dim3((int)seq, (int)heads), 128>>>(
        dq, dk, dv, d_bias, d_mask, d_out, (int)heads, (int)dim, (int)seq);
    return finish_kernel();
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

/* M12: device-resident gated FFN activation, so a device chain (UMT5) does
 * not have to round-trip through the host for a pointwise op. */
int lcat_cuda_dev_gelu_mul(const float *a, const float *b, int64_t n, float *out) {
    if (!a || !b || !out || n <= 0)
        return set_error_msg("dev_gelu_mul: bad arguments");
    if (n > INT_MAX) return set_error_msg("dev_gelu_mul: too large");
    int blocks = (int)((n + 255) / 256);
    lcat_gelu_mul_kernel<<<blocks, 256>>>(a, b, out, (int)n);
    return set_cuda_error("dev_gelu_mul", cudaGetLastError());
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

/* Device-resident GELU: same kernel as the host-tensor path, but the caller
 * owns both buffers so a transformer block can stay on the device. */
int lcat_cuda_dev_gelu(const float *x, int64_t n, float *out) {
    if (!x || !out || n <= 0 || n > INT_MAX)
        return set_error_msg("dev_gelu: bad arguments");
    lcat_gelu_kernel<<<(int)((n + 255) / 256), 256>>>(x, out, (int)n);
    return set_cuda_error("dev_gelu", cudaGetLastError());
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

/* C-4: fused LayerNorm + AdaLN affine in one pass over HBM. */
__global__ void lcat_layernorm_affine_kernel(const float *__restrict__ x,
                                             const float *__restrict__ gain,
                                             const float *__restrict__ bias,
                                             const float *__restrict__ scale,
                                             const float *__restrict__ shift,
                                             float *__restrict__ out,
                                             int dim, float eps,
                                             int has_gain, int has_bias) {
    __shared__ float scratch[256];
    int tid = threadIdx.x;
    int64_t row = blockIdx.x;
    const float *src = x + row * dim;
    float sum = 0.0f, sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = src[i];
        sum += v;
        sq += v * v;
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
        out[row * dim + i] = v * (1.0f + scale[i]) + shift[i];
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

/* M9i: same arithmetic as lcat_silu_mul_kernel, but rounded to bf16 in the
 * same store.  The FFN's swiglu result is only ever consumed as the w2 GEMM's
 * bf16 input, and dev_linear_wbf16 would otherwise write it as f32 (1.58 GB at
 * 35880x11008) and immediately read it back to cast it.  The rounding is
 * __float2bfloat16 on the same f32 product, so the result is bit-identical. */
__global__ void lcat_silu_mul_bf16_kernel(const float *a, const float *b,
                                          __nv_bfloat16 *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16((a[i] / (1.0f + __expf(-a[i]))) * b[i]);
}

int lcat_cuda_dev_silu_mul_bf16(const float *a, const float *b, int64_t n,
                                void *out_bf16) {
    if (!a || !b || !out_bf16 || n <= 0)
        return set_error_msg("dev_silu_mul_bf16: bad arguments");
    if (n > INT_MAX) return set_error_msg("dev_silu_mul_bf16: too large");
    lcat_silu_mul_bf16_kernel<<<(int)((n + 255) / 256), 256>>>(
        a, b, (__nv_bfloat16 *)out_bf16, (int)n);
    return set_cuda_error("dev_silu_mul_bf16", cudaGetLastError());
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

/* dim is the row width of q/k (head_dim for a [tokens, heads, head_dim] view,
 * heads*head_dim for a flat [tokens, D] one), while the cos/sin tables hold
 * one head's worth per token.  heads is the number of q rows that share one
 * table row: 32 for the 3-D view (rows are token/head pairs), 1 for the flat
 * one (a row is a whole token).  head_dim is one head's width. */
__global__ void lcat_apply_rope_kernel(float *q, float *k, const float *cos,
                                       const float *sin, int pairs, int dim,
                                       int head_dim, int heads, int has_k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    int pair_index = i % (dim / 2);
    int row = i / (dim / 2);
    int64_t base = (int64_t)row * dim + pair_index * 2;
    int64_t cbase = (int64_t)(row / heads) * head_dim +
                    (int64_t)(pair_index % (head_dim / 2)) * 2;
    float c = cos[cbase];
    float s = sin[cbase];
    float q0 = q[base], q1 = q[base + 1];
    q[base] = q0 * c - q1 * s;
    q[base + 1] = q0 * s + q1 * c;
    if (has_k) {
        float k0 = k[base], k1 = k[base + 1];
        k[base] = k0 * c - k1 * s;
        k[base + 1] = k0 * s + k1 * c;
    }
}

/* Host entry shared by both table conventions.  head_dim is one head's width;
 * heads is the number of q rows that share a table row (see the kernel). */
static int rope_host_apply(lcat_f32_tensor *q, lcat_f32_tensor *k,
                           const float *cos, const float *sin,
                           int64_t head_dim, int64_t heads) {
    if (!q || !q->data || !cos || !sin || q->ndim < 2) return 0;
    int64_t dim = q->shape[q->ndim - 1], rows = 1;
    for (int i = 0; i < q->ndim - 1; ++i) rows *= q->shape[i];
    if (dim < 2 || (dim & 1) || rows <= 0 || dim > INT_MAX) return 0;
    if (head_dim < 2 || (head_dim & 1) || dim % head_dim || heads < 1 ||
        rows % heads)
        return 0;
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
    {
        const size_t table = (size_t)(rows / heads) * (size_t)head_dim;
        if (!upload_array(cos, table, &d_c)) goto fail;
        if (!upload_array(sin, table, &d_s)) goto fail;
    }
    lcat_apply_rope_kernel<<<blocks, threads>>>(d_q, has_k ? d_k : d_q,
        d_c, d_s, (int)pairs, (int)dim, (int)head_dim, (int)heads, has_k);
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

/* Legacy table: one cos/sin row per q row (the rotation duplicated per head). */
int lcat_cuda_apply_rope_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                             const float *cos, const float *sin) {
    if (!q || q->ndim < 2) return 0;
    return rope_host_apply(q, k, cos, sin, q->shape[q->ndim - 1], 1);
}

/* P0-2 table: one cos/sin row per token ([rows/heads, head_dim]). */
int lcat_cuda_apply_rope_heads_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                                   const float *cos, const float *sin,
                                   int64_t head_dim, int64_t heads) {
    return rope_host_apply(q, k, cos, sin, head_dim, heads);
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
template<typename InT>
__device__ __forceinline__ float lcat_to_f32(InT v);
template<>
__device__ __forceinline__ float lcat_to_f32<float>(float v) { return v; }
template<>
__device__ __forceinline__ float lcat_to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template<typename InT>
__global__ void lcat_speaker_map_kernel(const InT *q, const InT *k,
                                        const float *v, float *out,
                                        int heads, int dim, int kv,
                                        int speakers) {
    __shared__ float scratch[128];
    int query = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;
    float scale = rsqrtf((float)dim);
    const InT *qv = q + ((int64_t)query * heads + head) * dim;

    float local_max = -INFINITY;
    for (int j = tid; j < kv; j += blockDim.x) {
        const InT *kv_row = k + ((int64_t)j * heads + head) * dim;
        float dot = 0.0f;
        for (int p = 0; p < dim; ++p)
            dot += lcat_to_f32(qv[p]) * lcat_to_f32(kv_row[p]);
        local_max = fmaxf(local_max, dot * scale);
    }
    float maxv = block_reduce_max(local_max, scratch);

    float local_sum = 0.0f;
    for (int j = tid; j < kv; j += blockDim.x) {
        const InT *kv_row = k + ((int64_t)j * heads + head) * dim;
        float dot = 0.0f;
        for (int p = 0; p < dim; ++p)
            dot += lcat_to_f32(qv[p]) * lcat_to_f32(kv_row[p]);
        local_sum += __expf(dot * scale - maxv);
    }
    float sum = block_reduce_sum(local_sum, scratch);
    float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;

    for (int s = tid; s < speakers; s += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < kv; ++j) {
            const InT *kv_row = k + ((int64_t)j * heads + head) * dim;
            float dot = 0.0f;
            for (int p = 0; p < dim; ++p)
                dot += lcat_to_f32(qv[p]) * lcat_to_f32(kv_row[p]);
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
    lcat_speaker_map_kernel<float><<<dim3((int)seq, (int)heads), 128>>>(
        d_q, d_k, d_v, d_o, (int)heads, (int)dim, (int)kv, speakers);
    if (!finish_kernel() || !download_output(d_o, out, on)) goto fail;
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    return 1;
fail:
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
}

__global__ void lcat_speaker_map_headavg_kernel(const float *__restrict__ per_head,
                                                float *__restrict__ avg_out,
                                                int seq, int heads, int speakers) {
    int64_t total = (int64_t)speakers * seq;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
        int s = (int)(idx / seq);
        int t = (int)(idx % seq);
        float acc = 0.0f;
        for (int h = 0; h < heads; ++h)
            acc += per_head[((int64_t)t * heads + h) * speakers + s];
        avg_out[idx] = acc / (float)heads;
    }
}

int lcat_cuda_attention_speaker_map_dev(const float *d_q, const float *d_k_ref,
                                        const float *masks_host,
                                        int64_t seq, int64_t kv,
                                        int64_t heads, int64_t dim,
                                        int speakers,
                                        lcat_f32_tensor *out) {
    if (!d_q || !d_k_ref || !masks_host || !out || seq <= 0 || kv <= 0 ||
        heads <= 0 || dim <= 0 || speakers <= 0 ||
        seq > INT_MAX || kv > INT_MAX || heads > INT_MAX || dim > INT_MAX)
        return set_error_msg("speaker_map_dev: bad arguments");
    memset(out, 0, sizeof(*out));
    float *v_host = (float *)malloc((size_t)kv * (size_t)speakers * sizeof(float));
    if (!v_host) return set_error_msg("speaker_map_dev: host OOM");
    for (int s = 0; s < speakers; ++s) {
        double sum = 0.0;
        for (int64_t j = 0; j < kv; ++j) sum += masks_host[(size_t)s * (size_t)kv + (size_t)j];
        for (int64_t j = 0; j < kv; ++j)
            v_host[(size_t)j * (size_t)speakers + (size_t)s] =
                (float)(masks_host[(size_t)s * (size_t)kv + (size_t)j] / (sum + 1e-8));
    }

    int64_t oshape[2] = { speakers, seq };
    size_t avg_n = (size_t)speakers * (size_t)seq;
    size_t ph_n = (size_t)seq * (size_t)heads * (size_t)speakers;
    if (!alloc_output(out, 2, oshape, avg_n)) {
        free(v_host);
        return 0;
    }

    float *d_v = lcat_cuda_dev_alloc((size_t)kv * (size_t)speakers);
    float *d_ph = lcat_cuda_dev_alloc(ph_n);
    float *d_avg = lcat_cuda_dev_alloc(avg_n);
    int ok = 0;
    if (!d_v || !d_ph || !d_avg) {
        set_error_msg("speaker_map_dev: device OOM");
        goto cleanup;
    }
    if (!lcat_cuda_dev_upload(d_v, v_host, (size_t)kv * (size_t)speakers))
        goto cleanup;
    lcat_speaker_map_kernel<float><<<dim3((int)seq, (int)heads), 128>>>(
        d_q, d_k_ref, d_v, d_ph, (int)heads, (int)dim, (int)kv, speakers);
    {
        int blocks = (int)((avg_n + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_speaker_map_headavg_kernel<<<blocks, 256>>>(
            d_ph, d_avg, (int)seq, (int)heads, speakers);
    }
    if (!finish_kernel() || !lcat_cuda_dev_download(out->data, d_avg, avg_n))
        goto cleanup;
    ok = 1;
cleanup:
    free(v_host);
    lcat_cuda_dev_free(d_v);
    lcat_cuda_dev_free(d_ph);
    lcat_cuda_dev_free(d_avg);
    if (!ok) lcat_f32_free(out);
    return ok;
}

int lcat_cuda_attention_speaker_map_bf16_dev(const void *d_q_bf16,
                                             const void *d_k_ref_bf16,
                                             const float *masks_host,
                                             int64_t seq, int64_t kv,
                                             int64_t heads, int64_t dim,
                                             int speakers,
                                             lcat_f32_tensor *out) {
    if (!d_q_bf16 || !d_k_ref_bf16 || !masks_host || !out || seq <= 0 || kv <= 0 ||
        heads <= 0 || dim <= 0 || speakers <= 0 ||
        seq > INT_MAX || kv > INT_MAX || heads > INT_MAX || dim > INT_MAX)
        return set_error_msg("speaker_map_bf16_dev: bad arguments");
    memset(out, 0, sizeof(*out));
    float *v_host = (float *)malloc((size_t)kv * (size_t)speakers * sizeof(float));
    if (!v_host) return set_error_msg("speaker_map_bf16_dev: host OOM");
    for (int s = 0; s < speakers; ++s) {
        double sum = 0.0;
        for (int64_t j = 0; j < kv; ++j) sum += masks_host[(size_t)s * (size_t)kv + (size_t)j];
        for (int64_t j = 0; j < kv; ++j)
            v_host[(size_t)j * (size_t)speakers + (size_t)s] =
                (float)(masks_host[(size_t)s * (size_t)kv + (size_t)j] / (sum + 1e-8));
    }
    int64_t oshape[2] = { speakers, seq };
    size_t avg_n = (size_t)speakers * (size_t)seq;
    size_t ph_n = (size_t)seq * (size_t)heads * (size_t)speakers;
    if (!alloc_output(out, 2, oshape, avg_n)) {
        free(v_host);
        return 0;
    }
    float *d_v = lcat_cuda_dev_alloc((size_t)kv * (size_t)speakers);
    float *d_ph = lcat_cuda_dev_alloc(ph_n);
    float *d_avg = lcat_cuda_dev_alloc(avg_n);
    int ok = 0;
    if (!d_v || !d_ph || !d_avg) {
        set_error_msg("speaker_map_bf16_dev: device OOM");
        goto cleanup;
    }
    if (!lcat_cuda_dev_upload(d_v, v_host, (size_t)kv * (size_t)speakers))
        goto cleanup;
    lcat_speaker_map_kernel<__nv_bfloat16><<<dim3((int)seq, (int)heads), 128>>>(
        (const __nv_bfloat16 *)d_q_bf16, (const __nv_bfloat16 *)d_k_ref_bf16,
        d_v, d_ph, (int)heads, (int)dim, (int)kv, speakers);
    {
        int blocks = (int)((avg_n + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_speaker_map_headavg_kernel<<<blocks, 256>>>(
            d_ph, d_avg, (int)seq, (int)heads, speakers);
    }
    if (!finish_kernel() || !lcat_cuda_dev_download(out->data, d_avg, avg_n))
        goto cleanup;
    ok = 1;
cleanup:
    free(v_host);
    lcat_cuda_dev_free(d_v);
    lcat_cuda_dev_free(d_ph);
    lcat_cuda_dev_free(d_avg);
    if (!ok) lcat_f32_free(out);
    return ok;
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

/* M10b: im2col with the tap decomposition hoisted out of the inner loop.
 *
 * The generic kernel above derives (ic, dt, dy, dx) and (ot, oy, ox) from one
 * flat index, i.e. five integer divisions per output element.  On the decoder's
 * real shapes that is what limits the copy: 96x27x480x832 writes 16.6 GB per
 * call but ran at 382 GB/s, and the whole conv split measured 4137 ms im2col
 * against 2679 ms GEMM for the up3 resblocks.
 *
 * Here blockIdx.y is k (so the tap decomposition happens once per block, on a
 * value uniform across it), blockIdx.z is ot, blockIdx.x tiles ox, and oy is a
 * plain loop counter.  Nothing inside the hot loop divides.  Writes stay
 * coalesced because consecutive threadIdx.x means consecutive ox, hence
 * consecutive n.
 *
 * The bounds handling is split the same way: a tap whose t or x coordinate is
 * out of range zeroes its whole column, and only the y coordinate varies per
 * iteration, so the common case is a single compare on iy.
 *
 * Numerically identical to the generic kernel: same taps, same bf16 rounding. */
__global__ void lcat_vae_im2col_bf16_tiled_kernel(
    const float *__restrict__ x, __nv_bfloat16 *__restrict__ col,
    int in_t, int in_h, int in_w,
    int kt, int kh, int kw, int st, int sh, int sw, int pad_t, int pad_s,
    int out_t, int out_h, int out_w,
    int n_begin, int n_count, int ot_first) {
    /* The caller chunks n; every chunk is a contiguous run of (ot, oy) rows,
     * so clamp the row range up front.  Without this the grid still covers
     * every ot for every chunk and ~62x of the launched rows do nothing. */
    const long frame = (long)out_h * out_w;
    const long lo = n_begin, hi = (long)n_begin + n_count;
    const int ot = ot_first + blockIdx.z;
    if (ot < 0 || ot >= out_t) return;
    const long base = (long)ot * frame;
    if (hi <= base || lo >= base + frame) return;
    const long rlo = (lo > base ? lo - base : 0) / out_w;
    long rhi_num = (hi < base + frame ? hi - base : frame);
    const int oy0 = (int)rlo;
    int oy1 = (int)((rhi_num + out_w - 1) / out_w);
    if (oy1 > out_h) oy1 = out_h;

    const int k = blockIdx.y;
    int rem = k;
    const int dx = rem % kw; rem /= kw;
    const int dy = rem % kh; rem /= kh;
    const int dt = rem % kt; rem /= kt;
    const int ic = rem;
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    if (ox >= out_w) return;

    const int n_t_base = (ot * out_h) * out_w;
    const int n_end = n_begin + n_count;
    __nv_bfloat16 *dst = col + (long)k * n_count - n_begin;
    const int it = ot * st + dt - pad_t;
    const int ix = ox * sw + dx - pad_s;
    const int iy0 = dy - pad_s;
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);

    if (it < 0 || it >= in_t || ix < 0 || ix >= in_w) {
        for (int oy = oy0; oy < oy1; ++oy) {
            const int ng = n_t_base + oy * out_w + ox;
            if (ng >= n_begin && ng < n_end) dst[ng] = zero;
        }
        return;
    }
    const float *xp = x + ((long)ic * in_t + it) * in_h * in_w + ix;
    for (int oy = oy0; oy < oy1; ++oy) {
        const int ng = n_t_base + oy * out_w + ox;
        if (ng < n_begin || ng >= n_end) continue;
        const int iy = oy * sh + iy0;
        dst[ng] = __float2bfloat16(
            (iy >= 0 && iy < in_h) ? xp[(long)iy * in_w] : 0.0f);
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

/* Persistent grow-only scratch for Wan2.1 VAE Conv3d and RealESRGAN Conv2d
 * (eliminates hundreds of 256 MB cudaMalloc/cudaFree pairs per segment). */
typedef struct {
    void *dcol;
    float *dtmp;
    __nv_bfloat16 *d_wb;
    size_t col_cap, tmp_cap, wb_cap;
    /* P1-3: cuDNN path scratch (front-padded input, bf16 output, workspace). */
    void *d_pre, *d_yb, *d_ws;
    size_t pre_cap, yb_cap, ws_cap;
} vae_conv_scratch;
static vae_conv_scratch g_vae_sc = {0};

/* ------------------------------------------------------------------------ */
/* P1-3: optional cuDNN 9 forward-convolution backend                        */
/* ------------------------------------------------------------------------ */
/* The Wan decoder's convs are channel-major [C,T,H,W] with front-only
 * temporal padding.  cuDNN only takes symmetric pad, so we materialise a
 * front-padded copy once per call (small next to the im2col column matrix)
 * and use padA = {0, spatial, spatial}.  Everything else maps 1:1:
 * weight is already PyTorch [O,I,KT,KH,KW] == cuDNN NCHW filter layout, and
 * the output is [1,O,T,H,W] contiguous == [O,T,H,W]. */
__global__ void lcat_vae_add_bias_inplace_kernel(
    float *__restrict__ out, const float *__restrict__ bias,
    int out_c, long n_total);

enum {
    LCDNN_DATA_FLOAT = 0,
    LCDNN_DATA_DOUBLE = 1,
    LCDNN_DATA_HALF = 2,
    LCDNN_DATA_BFLOAT16 = 9,
    LCDNN_TENSOR_NCHW = 0,
    LCDNN_TENSOR_NHWC = 1,
    LCDNN_CROSS_CORRELATION = 1,
    LCDNN_DEFAULT_MATH = 0,
    LCDNN_TENSOR_OP_MATH = 1,
    LCDNN_FWD_IMPLICIT_GEMM = 0,
    LCDNN_FWD_IMPLICIT_PRECOMP_GEMM = 1
};

typedef struct {
    int (*create)(void **);
    int (*destroy)(void *);
    int (*set_stream)(void *, void *);
    int (*create_tensor_desc)(void **);
    int (*set_tensor_nd)(void *, int, int, const int *, const int *);
    int (*destroy_tensor_desc)(void *);
    int (*create_filter_desc)(void **);
    int (*set_filter_nd)(void *, int, int, int, const int *);
    int (*destroy_filter_desc)(void *);
    int (*create_conv_desc)(void **);
    int (*set_conv_nd)(void *, int, const int *, const int *,
                       const int *, int, int);
    int (*set_conv_math)(void *, int);
    int (*destroy_conv_desc)(void *);
    int (*get_ws_size)(void *, void *, void *, void *, void *, int, size_t *);
    int (*conv_fwd)(void *, const void *, void *, const void *, void *,
                    const void *, void *, int, void *, size_t,
                    const void *, void *, void *);
    const char *(*get_error_string)(int);
#ifdef _WIN32
    HMODULE lib;
#else
    void *lib;
    void *lib_cnn;
#endif
    void *handle;
    /* C-2: reusable descriptors (created once at init, avoids 4x create/destroy per conv). */
    void *xd, *wd, *yd, *cd;
    int state; /* 0 = untried, 1 = ready, -1 = unavailable */
} lcat_cudnn_api;
static lcat_cudnn_api g_cdnn;

static int lcat_cudnn_init(void) {
    if (g_cdnn.state) return g_cdnn.state > 0;
#ifdef _WIN32
    HMODULE lib = NULL;
    const char *env_dll = getenv("LCAT_CUDNN_DLL");
    if (env_dll && *env_dll) lib = LoadLibraryA(env_dll);
    if (!lib) lib = LoadLibraryA("cudnn64_9.dll");
    if (!lib) {
        char path[MAX_PATH];
        const char *dir = getenv("LCAT_CUDNN_DIR");
        if (dir && *dir)
            snprintf(path, sizeof(path), "%s\\cudnn64_9.dll", dir);
        else {
            GetModuleFileNameA(NULL, path, MAX_PATH);
            char *slash = strrchr(path, '\\');
            if (slash) strcpy(slash + 1, "cudnn64_9.dll");
            else strcpy(path, "cudnn64_9.dll");
        }
        lib = LoadLibraryA(path);
    }
    if (!lib) {
        set_error_msg("cudnn: cudnn64_9.dll not found (set LCAT_CUDNN_DLL)");
        g_cdnn.state = -1;
        return 0;
    }
#define LCDNN_BIND(field, sym)                                                 \
    do {                                                                       \
        g_cdnn.field = (decltype(g_cdnn.field))GetProcAddress(lib, sym);        \
        if (!g_cdnn.field) {                                                   \
            set_error_msg("cudnn: missing export %s", sym);                    \
            FreeLibrary(lib);                                                  \
            g_cdnn.state = -1;                                                 \
            return 0;                                                          \
        }                                                                      \
    } while (0)
#else
    void *lib = NULL;
    void *lib_cnn = NULL;
    const char *env_so = getenv("LCAT_CUDNN_DLL");
    if (env_so && *env_so) lib = dlopen(env_so, RTLD_LAZY | RTLD_GLOBAL);
    if (!lib) lib = dlopen("libcudnn.so.9", RTLD_LAZY | RTLD_GLOBAL);
    if (!lib) lib = dlopen("libcudnn.so", RTLD_LAZY | RTLD_GLOBAL);
    /* cuDNN 9 splits convolution APIs into libcudnn_cnn.so.9 on Linux. */
    lib_cnn = dlopen("libcudnn_cnn.so.9", RTLD_LAZY | RTLD_GLOBAL);
    if (!lib_cnn) lib_cnn = dlopen("libcudnn_cnn.so", RTLD_LAZY | RTLD_GLOBAL);
    if (!lib) {
        set_error_msg("cudnn: libcudnn.so.9 not found (set LCAT_CUDNN_DLL)");
        if (lib_cnn) dlclose(lib_cnn);
        g_cdnn.state = -1;
        return 0;
    }
#define LCDNN_BIND(field, sym)                                                 \
    do {                                                                       \
        void *fp = lib_cnn ? dlsym(lib_cnn, sym) : NULL;                       \
        if (!fp) fp = dlsym(lib, sym);                                         \
        if (!fp) fp = dlsym(RTLD_DEFAULT, sym);                                \
        g_cdnn.field = (decltype(g_cdnn.field))fp;                             \
        if (!g_cdnn.field) {                                                   \
            set_error_msg("cudnn: missing export %s", sym);                    \
            if (lib_cnn) dlclose(lib_cnn);                                     \
            dlclose(lib);                                                      \
            g_cdnn.state = -1;                                                 \
            return 0;                                                          \
        }                                                                      \
    } while (0)
#endif
    LCDNN_BIND(create, "cudnnCreate");
    LCDNN_BIND(destroy, "cudnnDestroy");
    LCDNN_BIND(set_stream, "cudnnSetStream");
    LCDNN_BIND(create_tensor_desc, "cudnnCreateTensorDescriptor");
    LCDNN_BIND(set_tensor_nd, "cudnnSetTensorNdDescriptor");
    LCDNN_BIND(destroy_tensor_desc, "cudnnDestroyTensorDescriptor");
    LCDNN_BIND(create_filter_desc, "cudnnCreateFilterDescriptor");
    LCDNN_BIND(set_filter_nd, "cudnnSetFilterNdDescriptor");
    LCDNN_BIND(destroy_filter_desc, "cudnnDestroyFilterDescriptor");
    LCDNN_BIND(create_conv_desc, "cudnnCreateConvolutionDescriptor");
    LCDNN_BIND(set_conv_nd, "cudnnSetConvolutionNdDescriptor");
    LCDNN_BIND(set_conv_math, "cudnnSetConvolutionMathType");
    LCDNN_BIND(destroy_conv_desc, "cudnnDestroyConvolutionDescriptor");
    LCDNN_BIND(get_ws_size, "cudnnGetConvolutionForwardWorkspaceSize");
    LCDNN_BIND(conv_fwd, "cudnnConvolutionForward");
    LCDNN_BIND(get_error_string, "cudnnGetErrorString");
#undef LCDNN_BIND
    g_cdnn.lib = lib;
#ifndef _WIN32
    g_cdnn.lib_cnn = lib_cnn;
#endif
    int st = g_cdnn.create(&g_cdnn.handle);
    if (st != 0) {
        set_error_msg("cudnnCreate: %s", g_cdnn.get_error_string(st));
#ifdef _WIN32
        FreeLibrary(lib);
#else
        if (lib_cnn) dlclose(lib_cnn);
        dlclose(lib);
        g_cdnn.lib_cnn = NULL;
#endif
        g_cdnn.lib = NULL;
        g_cdnn.state = -1;
        return 0;
    }
    if (g_cdnn.create_tensor_desc(&g_cdnn.xd) != 0 ||
        g_cdnn.create_filter_desc(&g_cdnn.wd) != 0 ||
        g_cdnn.create_tensor_desc(&g_cdnn.yd) != 0 ||
        g_cdnn.create_conv_desc(&g_cdnn.cd) != 0) {
        set_error_msg("cudnn: failed to create reusable descriptors");
        if (g_cdnn.cd) g_cdnn.destroy_conv_desc(g_cdnn.cd);
        if (g_cdnn.yd) g_cdnn.destroy_tensor_desc(g_cdnn.yd);
        if (g_cdnn.wd) g_cdnn.destroy_filter_desc(g_cdnn.wd);
        if (g_cdnn.xd) g_cdnn.destroy_tensor_desc(g_cdnn.xd);
        g_cdnn.destroy(g_cdnn.handle);
#ifdef _WIN32
        FreeLibrary(lib);
#else
        if (lib_cnn) dlclose(lib_cnn);
        dlclose(lib);
#endif
        memset(&g_cdnn, 0, sizeof(g_cdnn));
        g_cdnn.state = -1;
        return 0;
    }
    g_cdnn.state = 1;
    return 1;
}

/* Front-pad and cast in one pass so the extra halo frames cost one write.
 * dst is [C, in_t+pad, H, W] BF16; src is [C, in_t, H, W] F32. */
__global__ void lcat_vae_prepad_bf16_kernel(const float *__restrict__ src,
                                            __nv_bfloat16 *__restrict__ dst,
                                            int c_in, int in_t, int pad,
                                            long plane) {
    const int t2 = in_t + pad;
    const long total = (long)c_in * t2 * plane;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long)gridDim.x * blockDim.x) {
        long q = i / plane;
        int t = (int)(q % t2);
        long c = q / t2;
        long p = i % plane;
        dst[i] = t < pad ? __float2bfloat16(0.0f)
                         : __float2bfloat16(
                               src[(c * in_t + (t - pad)) * plane + p]);
    }
}

/* F32 variant used by the accuracy-preserving path: cuDNN accepts an F32
 * output descriptor only when x/w are F32 too. */
__global__ void lcat_vae_prepad_f32_kernel(const float *__restrict__ src,
                                           float *__restrict__ dst,
                                           int c_in, int in_t, int pad,
                                           size_t plane) {
    const int t2 = in_t + pad;
    const size_t total = (size_t)c_in * (size_t)t2 * plane;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        size_t q = i / plane;
        int t = (int)(q % (size_t)t2);
        size_t c = q / (size_t)t2;
        size_t p = i % plane;
        dst[i] = t < pad ? 0.0f
                         : src[(c * (size_t)in_t + (size_t)(t - pad)) * plane + p];
    }
}

/* C-2: fused NCDHW F32 -> NDHWC FP16/BF16 with front temporal zero-padding.
 * Output layout: [t2, H, W, C] (CUDNN_TENSOR_NHWC for 5D tensors), which
 * unlocks Ada Tensor Core implicit-GEMM kernels inside cuDNN 9. */
template<typename T>
__device__ __forceinline__ T vae_cast_f32(float v);
template<>
__device__ __forceinline__ __half vae_cast_f32<__half>(float v) {
    return __float2half_rn(v);
}
template<>
__device__ __forceinline__ __nv_bfloat16 vae_cast_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}
template<typename T>
__device__ __forceinline__ float vae_to_f32(T v);
template<>
__device__ __forceinline__ float vae_to_f32<__half>(__half v) {
    return __half2float(v);
}
template<>
__device__ __forceinline__ float vae_to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

/* C-2: 32x32 shared-memory tiled coalesced NCDHW F32 -> NDHWC FP16/BF16 with
 * front temporal zero-padding. Both HBM reads (along spatial s) and HBM writes
 * (along channel c) are 100% coalesced with zero shared-memory bank conflicts.
 * S-tiles live on blockIdx.x (max 2^31-1); C-tiles on blockIdx.y (<=16). */
template<typename T>
__global__ void lcat_vae_prepad_ndhwc_tiled_kernel(const float *__restrict__ src,
                                                   T *__restrict__ dst,
                                                   int c_in, int in_t, int pad,
                                                   size_t plane) {
    __shared__ T tile[32][33];
    const int tx = threadIdx.x; /* 0..31 */
    const int ty = threadIdx.y; /* 0..7 */
    const size_t s0 = (size_t)blockIdx.x * 32u;
    const int c0 = (int)blockIdx.y * 32;
    const size_t S = (size_t)(in_t + pad) * plane;

    /* Phase 1: coalesced read along s (contiguous within each frame plane). */
    const size_t sr = s0 + (size_t)tx;
    const int s_valid = (sr < S);
    const int tr = s_valid ? (int)(sr / plane) : 0;
    const size_t pr = s_valid ? (sr - (size_t)tr * plane) : 0;
    const int in_pad = (!s_valid) || (tr < pad);
    const size_t src_off = in_pad ? 0 : ((size_t)(tr - pad) * plane + pr);
    const size_t c_stride = (size_t)in_t * plane;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const int cr = c0 + ty + k;
        float v = (!in_pad && cr < c_in) ? src[(size_t)cr * c_stride + src_off]
                                         : 0.0f;
        tile[ty + k][tx] = vae_cast_f32<T>(v);
    }
    __syncthreads();

    /* Phase 2: coalesced write along c into NDHWC [S, c_in]. */
    const int cw = c0 + tx;
    if (cw < c_in) {
        #pragma unroll
        for (int k = 0; k < 32; k += 8) {
            const size_t sw = s0 + (size_t)(ty + k);
            if (sw < S)
                dst[sw * (size_t)c_in + (size_t)cw] = tile[tx][ty + k];
        }
    }
}

/* C-2: filter KCDHW [c_out, c_in, K_vol] F32 -> KDHWC [c_out, K_vol, c_in] T. */
template<typename T>
__global__ void lcat_vae_filter_kdhwc_kernel(const float *__restrict__ src,
                                             T *__restrict__ dst,
                                             int c_out, int c_in, int kvol) {
    const size_t total = (size_t)c_out * (size_t)kvol * (size_t)c_in;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        const int ci = (int)(i % (size_t)c_in);
        const size_t rk = i / (size_t)c_in;
        const int kv = (int)(rk % (size_t)kvol);
        const int co = (int)(rk / (size_t)kvol);
        dst[i] = vae_cast_f32<T>(
            src[((size_t)co * (size_t)c_in + (size_t)ci) * (size_t)kvol + (size_t)kv]);
    }
}

/* C-2: 32x32 shared-memory tiled coalesced NDHWC [S, c_out] T -> NCDHW
 * [c_out, S] F32 with fused bias addition in registers. */
template<typename T>
__global__ void lcat_vae_ndhwc_to_ncdhw_bias_tiled_kernel(
    const T *__restrict__ src, const float *__restrict__ bias,
    float *__restrict__ dst, int c_out, size_t S) {
    __shared__ float tile[32][33];
    const int tx = threadIdx.x; /* 0..31 */
    const int ty = threadIdx.y; /* 0..7 */
    const size_t s0 = (size_t)blockIdx.x * 32u;
    const int c0 = (int)blockIdx.y * 32;

    /* Phase 1: coalesced read along c from NDHWC [S, c_out] + fused bias. */
    const int cr = c0 + tx;
    const float bval = (bias && cr < c_out) ? bias[cr] : 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        const size_t sr = s0 + (size_t)(ty + k);
        float v = 0.0f;
        if (cr < c_out && sr < S)
            v = vae_to_f32<T>(src[sr * (size_t)c_out + (size_t)cr]) + bval;
        tile[ty + k][tx] = v;
    }
    __syncthreads();

    /* Phase 2: coalesced write along s into NCDHW [c_out, S]. */
    const size_t sw = s0 + (size_t)tx;
    if (sw < S) {
        #pragma unroll
        for (int k = 0; k < 32; k += 8) {
            const int cw = c0 + ty + k;
            if (cw < c_out)
                dst[(size_t)cw * S + sw] = tile[tx][ty + k];
        }
    }
}

__global__ void lcat_bf16_to_f32_kernel(const __nv_bfloat16 *__restrict__ src,
                                        float *__restrict__ dst, int64_t total) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (int64_t)gridDim.x * blockDim.x)
        dst[i] = __bfloat162float(src[i]);
}

static int vae_conv3d_cudnn_dev(const lcat_conv3d_desc *desc,
                                int in_t, int in_h, int in_w,
                                const float *d_x, const float *d_w,
                                const float *d_b, float *d_out,
                                int out_t, int out_h, int out_w) {
    if (!lcat_cudnn_init()) return 0;
    const int c_in = desc->in_channels, c_out = desc->out_channels;
    const int pad_t = desc->pad_front, pad_s = desc->pad_spatial;
    if (c_in < 1 || c_out < 1 || pad_t < 0 || pad_s < 0 ||
        desc->stride_t < 1 || desc->stride_h < 1 || desc->stride_w < 1)
        return set_error_msg("cudnn conv3d: unsupported descriptor");

    /* Precision selection:
     *   LCAT_VAE_CUDNN_PREC=fp16 (default for NDHWC Tensor Core: 10-bit
     *     mantissa, 8x finer than BF16, 2x Ada TC throughput)
     *   LCAT_VAE_CUDNN_PREC=bf16 (or legacy LCAT_VAE_CUDNN_BF16=1)
     *   LCAT_VAE_CUDNN_PREC=f32  (strict FP32 NCDHW, zero-copy when pad_t==0) */
    int prec = 1; /* 0 = f32, 1 = fp16-ndhwc, 2 = bf16-ndhwc */
    {
        const char *pe = getenv("LCAT_VAE_CUDNN_PREC");
        const char *be = getenv("LCAT_VAE_CUDNN_BF16");
        if (pe && *pe) {
            if (!strcmp(pe, "f32") || !strcmp(pe, "fp32")) prec = 0;
            else if (!strcmp(pe, "bf16")) prec = 2;
            else prec = 1;
        } else if (be && (be[0] == '1' || !strcmp(be, "on"))) {
            prec = 2;
        }
    }
    const int use_nhwc = (prec != 0);
    const int dtype = (prec == 1) ? LCDNN_DATA_HALF
                    : (prec == 2) ? LCDNN_DATA_BFLOAT16
                                  : LCDNN_DATA_FLOAT;
    const int math = getenv("LCAT_VAE_CUDNN_MATH")
                         ? atoi(getenv("LCAT_VAE_CUDNN_MATH"))
                         : (use_nhwc ? LCDNN_TENSOR_OP_MATH : LCDNN_DEFAULT_MATH);
    int algo = LCDNN_FWD_IMPLICIT_PRECOMP_GEMM;
    const char *ae = getenv("LCAT_VAE_CUDNN_ALGO");
    if (ae) algo = atoi(ae);

    vae_conv_scratch *sc = &g_vae_sc;
    const int in_t2 = in_t + pad_t;
    const size_t plane_in = (size_t)in_h * (size_t)in_w;
    const size_t plane_out = (size_t)out_h * (size_t)out_w;
    const size_t pre_elems = (size_t)c_in * (size_t)in_t2 * plane_in;
    const size_t out_elems = (size_t)c_out * (size_t)out_t * plane_out;
    const int kvol = desc->kernel_t * desc->kernel_h * desc->kernel_w;
    const size_t wb_elems = (size_t)c_out * (size_t)c_in * (size_t)kvol;

    const void *x_ptr = (const void *)d_x;
    const void *w_ptr = (const void *)d_w;
    void *y_ptr = (void *)d_out;

    if (use_nhwc) {
        if (!attn_sc_reserve((void **)&sc->d_pre, &sc->pre_cap,
                             pre_elems * sizeof(uint16_t),
                             "cudaMalloc(cudnn conv3d input)") ||
            !attn_sc_reserve((void **)&sc->d_wb, &sc->wb_cap,
                             wb_elems * sizeof(uint16_t),
                             "cudaMalloc(cudnn conv3d weight)") ||
            !attn_sc_reserve((void **)&sc->d_yb, &sc->yb_cap,
                             out_elems * sizeof(uint16_t),
                             "cudaMalloc(cudnn conv3d output)"))
            return 0;
        const size_t S_in = (size_t)in_t2 * plane_in;
        dim3 grid_x((unsigned)((S_in + 31u) / 32u),
                    (unsigned)((c_in + 31) / 32));
        dim3 blk_t(32, 8);
        int blk_w = (int)((wb_elems + 255) / 256);
        if (blk_w > 65535) blk_w = 65535;
        if (prec == 1) {
            lcat_vae_prepad_ndhwc_tiled_kernel<__half><<<grid_x, blk_t>>>(
                d_x, (__half *)sc->d_pre, c_in, in_t, pad_t, plane_in);
            lcat_vae_filter_kdhwc_kernel<__half><<<blk_w, 256>>>(
                d_w, (__half *)sc->d_wb, c_out, c_in, kvol);
        } else {
            lcat_vae_prepad_ndhwc_tiled_kernel<__nv_bfloat16><<<grid_x, blk_t>>>(
                d_x, (__nv_bfloat16 *)sc->d_pre, c_in, in_t, pad_t, plane_in);
            lcat_vae_filter_kdhwc_kernel<__nv_bfloat16><<<blk_w, 256>>>(
                d_w, (__nv_bfloat16 *)sc->d_wb, c_out, c_in, kvol);
        }
        x_ptr = sc->d_pre;
        w_ptr = sc->d_wb;
        y_ptr = sc->d_yb;
    } else if (pad_t > 0) {
        if (!attn_sc_reserve((void **)&sc->d_pre, &sc->pre_cap,
                             pre_elems * sizeof(float),
                             "cudaMalloc(cudnn conv3d input)"))
            return 0;
        int blk_x = (int)((pre_elems + 255) / 256);
        if (blk_x > 65535) blk_x = 65535;
        lcat_vae_prepad_f32_kernel<<<blk_x, 256>>>(
            d_x, (float *)sc->d_pre, c_in, in_t, pad_t, plane_in);
        x_ptr = sc->d_pre;
    }
    /* When !use_nhwc && pad_t == 0: zero-copy directly from d_x! */

    void *xd = g_cdnn.xd, *wd = g_cdnn.wd, *yd = g_cdnn.yd, *cd = g_cdnn.cd;
    int st = 0;
#define LCDNN_TRY(tag, expr)                                                   \
    do {                                                                       \
        st = (expr);                                                           \
        if (st != 0) {                                                         \
            set_error_msg("cudnn %s: %s", tag,                                  \
                          g_cdnn.get_error_string                              \
                              ? g_cdnn.get_error_string(st) : "?");            \
            return 0;                                                          \
        }                                                                      \
    } while (0)

    {
        const int dims_x[5] = {1, c_in, in_t2, in_h, in_w};
        const int dims_y[5] = {1, c_out, out_t, out_h, out_w};
        const int dims_w[5] = {c_out, c_in, desc->kernel_t,
                               desc->kernel_h, desc->kernel_w};
        int stride_x[5], stride_y[5];
        if (use_nhwc) {
            stride_x[4] = c_in;
            stride_x[3] = in_w * c_in;
            stride_x[2] = (int)(plane_in * (size_t)c_in);
            stride_x[1] = 1;
            stride_x[0] = (int)pre_elems;
            stride_y[4] = c_out;
            stride_y[3] = out_w * c_out;
            stride_y[2] = (int)(plane_out * (size_t)c_out);
            stride_y[1] = 1;
            stride_y[0] = (int)out_elems;
        } else {
            stride_x[0] = (int)pre_elems;
            stride_x[1] = (int)((size_t)in_t2 * plane_in);
            stride_x[2] = (int)plane_in;
            stride_x[3] = in_w;
            stride_x[4] = 1;
            stride_y[0] = (int)out_elems;
            stride_y[1] = (int)((size_t)out_t * plane_out);
            stride_y[2] = (int)plane_out;
            stride_y[3] = out_w;
            stride_y[4] = 1;
        }
        const int pads[3] = {0, pad_s, pad_s};
        const int strides[3] = {desc->stride_t, desc->stride_h, desc->stride_w};
        const int dilations[3] = {1, 1, 1};
        LCDNN_TRY("set x", g_cdnn.set_tensor_nd(xd, dtype, 5,
                                                dims_x, stride_x));
        LCDNN_TRY("set w", g_cdnn.set_filter_nd(wd, dtype,
                                                use_nhwc ? LCDNN_TENSOR_NHWC
                                                         : LCDNN_TENSOR_NCHW,
                                                5, dims_w));
        LCDNN_TRY("set y", g_cdnn.set_tensor_nd(yd, dtype, 5,
                                                dims_y, stride_y));
        LCDNN_TRY("set conv", g_cdnn.set_conv_nd(cd, 3, pads, strides,
                                                 dilations,
                                                 LCDNN_CROSS_CORRELATION,
                                                 LCDNN_DATA_FLOAT));
        LCDNN_TRY("set math", g_cdnn.set_conv_math(cd, math));
    }
    {
        size_t ws = 0;
        st = g_cdnn.get_ws_size(g_cdnn.handle, xd, wd, cd, yd, algo, &ws);
        /* Cap workspace at 512 MB so large 480x832 convs never trigger WDDM
         * paging; fall back cleanly to 0-workspace IMPLICIT_GEMM if exceeded. */
        if ((st != 0 || ws > (size_t)512 * 1024 * 1024) &&
            algo != LCDNN_FWD_IMPLICIT_GEMM) {
            algo = LCDNN_FWD_IMPLICIT_GEMM;
            ws = 0;
            st = g_cdnn.get_ws_size(g_cdnn.handle, xd, wd, cd, yd, algo, &ws);
        }
        LCDNN_TRY("workspace query", st);
        if (ws > 0 && !attn_sc_reserve((void **)&sc->d_ws, &sc->ws_cap, ws,
                                       "cudaMalloc(cudnn conv3d workspace)"))
            return 0;
        const float alpha = 1.0f, beta = 0.0f;
        LCDNN_TRY("convolution forward",
                  g_cdnn.conv_fwd(g_cdnn.handle, &alpha, xd, x_ptr,
                                  wd, w_ptr, cd, algo,
                                  ws ? sc->d_ws : NULL, ws,
                                  &beta, yd, y_ptr));
    }
    if (use_nhwc) {
        const size_t S_out = (size_t)out_t * plane_out;
        dim3 grid_y((unsigned)((S_out + 31u) / 32u),
                    (unsigned)((c_out + 31) / 32));
        dim3 blk_t(32, 8);
        if (prec == 1)
            lcat_vae_ndhwc_to_ncdhw_bias_tiled_kernel<__half><<<grid_y, blk_t>>>(
                (const __half *)sc->d_yb, d_b, d_out, c_out, S_out);
        else
            lcat_vae_ndhwc_to_ncdhw_bias_tiled_kernel<__nv_bfloat16><<<grid_y, blk_t>>>(
                (const __nv_bfloat16 *)sc->d_yb, d_b, d_out, c_out, S_out);
    } else if (d_b) {
        int blk_y = (int)((out_elems + 255) / 256);
        if (blk_y > 65535) blk_y = 65535;
        lcat_vae_add_bias_inplace_kernel<<<blk_y, 256>>>(
            d_out, d_b, c_out, (long)((size_t)out_t * plane_out));
    }
#undef LCDNN_TRY
    return set_cuda_error("cudnn conv3d", cudaGetLastError());
}

/* ------------------------------------------------------------------------ */
/* C-2: Native NDHWC FP16 VAE streaming kernels & cuDNN 9 direct wrapper     */
/* ------------------------------------------------------------------------ */
__global__ void lcat_vae_ndhwc_bias_res_f16_h2_kernel(
    __half2 *__restrict__ out, const float *__restrict__ bias,
    const __half2 *__restrict__ res, int hC, size_t total_h2) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total_h2;
         i += (size_t)gridDim.x * blockDim.x) {
        int hc = (int)(i % (size_t)hC);
        float2 v = __half22float2(out[i]);
        if (bias) {
            v.x += __ldg(bias + (hc << 1));
            v.y += __ldg(bias + (hc << 1) + 1);
        }
        if (res) {
            float2 r = __half22float2(res[i]);
            v.x += r.x;
            v.y += r.y;
        }
        out[i] = __floats2half2_rn(v.x, v.y);
    }
}

__global__ void lcat_vae_ndhwc_bias_res_f16_scalar_kernel(
    __half *__restrict__ out, const float *__restrict__ bias,
    const __half *__restrict__ res, int c_out, size_t total) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)gridDim.x * blockDim.x) {
        int c = (int)(i % (size_t)c_out);
        float v = __half2float(out[i]);
        if (bias) v += __ldg(bias + c);
        if (res) v += __half2float(res[i]);
        out[i] = __float2half_rn(v);
    }
}

/* Fused NDHWC FP16 RMSNorm + SiLU: 1 warp (32 lanes) per pixel.
 * All C channels of a pixel are contiguous in memory, and for C <= 384
 * (all Wan2.1 VAE layers: 96, 192, 384) the entire pixel stays in registers
 * (<= 6 half2 loads per lane), requiring only 1 HBM read and 1 HBM write. */
__global__ void lcat_vae_rms_norm_silu_ndhwc_f16_kernel(
    const __half *__restrict__ x, const float *__restrict__ gamma,
    int channels, size_t n_pix, float eps, __half *__restrict__ out) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = blockDim.x >> 5;
    const size_t stride = (size_t)gridDim.x * (size_t)warps_per_blk;
    const float sqrt_c = sqrtf((float)channels);

    if ((channels & 1) == 0 && channels <= 384) {
        const int hC = channels >> 1;
        for (size_t p = (size_t)blockIdx.x * (size_t)warps_per_blk + (size_t)warp_id;
             p < n_pix; p += stride) {
            const __half2 *xp = (const __half2 *)(x + p * (size_t)channels);
            __half2 *op = (__half2 *)(out + p * (size_t)channels);
            float rx[6], ry[6];
            float ss = 0.0f;
            int k = 0;
            for (int idx = lane; idx < hC; idx += 32, ++k) {
                float2 v = __half22float2(xp[idx]);
                rx[k] = v.x;
                ry[k] = v.y;
                ss += v.x * v.x + v.y * v.y;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                ss += __shfl_xor_sync(0xffffffffu, ss, off);
            float norm = sqrtf(ss);
            if (norm < eps) norm = eps;
            float sc = sqrt_c / norm;
            k = 0;
            for (int idx = lane; idx < hC; idx += 32, ++k) {
                float y0 = rx[k] * sc * __ldg(gamma + (idx << 1));
                float y1 = ry[k] * sc * __ldg(gamma + (idx << 1) + 1);
                y0 = y0 / (1.0f + __expf(-y0));
                y1 = y1 / (1.0f + __expf(-y1));
                op[idx] = __floats2half2_rn(y0, y1);
            }
        }
    } else {
        for (size_t p = (size_t)blockIdx.x * (size_t)warps_per_blk + (size_t)warp_id;
             p < n_pix; p += stride) {
            const __half *xp = x + p * (size_t)channels;
            __half *op = out + p * (size_t)channels;
            float ss = 0.0f;
            for (int c = lane; c < channels; c += 32) {
                float v = __half2float(xp[c]);
                ss += v * v;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                ss += __shfl_xor_sync(0xffffffffu, ss, off);
            float norm = sqrtf(ss);
            if (norm < eps) norm = eps;
            float sc = sqrt_c / norm;
            for (int c = lane; c < channels; c += 32) {
                float y = __half2float(xp[c]) * sc * __ldg(gamma + c);
                y = y / (1.0f + __expf(-y));
                op[c] = __float2half_rn(y);
            }
        }
    }
}

__global__ void lcat_vae_nearest2x_ndhwc_f16_v8_kernel(
    const uint4 *__restrict__ src, uint4 *__restrict__ dst,
    int t, int h, int w, int c8) {
    const size_t total = (size_t)t * (size_t)h * (size_t)w * (size_t)c8;
    const int h2 = h << 1, w2 = w << 1;
    const size_t row_stride = (size_t)w2 * (size_t)c8;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int ch8 = (int)(idx % (size_t)c8);
        size_t q = idx / (size_t)c8;
        const int x = (int)(q % (size_t)w); q /= (size_t)w;
        const int y = (int)(q % (size_t)h);
        const int f = (int)(q / (size_t)h);
        const uint4 v = src[idx];
        const size_t r0 = (((size_t)f * (size_t)h2 + (size_t)(y << 1)) * (size_t)w2
                           + (size_t)(x << 1)) * (size_t)c8 + (size_t)ch8;
        const size_t r1 = r0 + row_stride;
        dst[r0] = v;
        dst[r0 + (size_t)c8] = v;
        dst[r1] = v;
        dst[r1 + (size_t)c8] = v;
    }
}

__global__ void lcat_vae_nearest2x_ndhwc_f16_scalar_kernel(
    const __half *__restrict__ src, __half *__restrict__ dst,
    int t, int h, int w, int c) {
    const size_t total = (size_t)t * (size_t)h * (size_t)w * (size_t)c;
    const int h2 = h << 1, w2 = w << 1;
    const size_t row_stride = (size_t)w2 * (size_t)c;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int ch = (int)(idx % (size_t)c);
        size_t q = idx / (size_t)c;
        const int x = (int)(q % (size_t)w); q /= (size_t)w;
        const int y = (int)(q % (size_t)h);
        const int f = (int)(q / (size_t)h);
        const __half v = src[idx];
        const size_t r0 = (((size_t)f * (size_t)h2 + (size_t)(y << 1)) * (size_t)w2
                           + (size_t)(x << 1)) * (size_t)c + (size_t)ch;
        const size_t r1 = r0 + row_stride;
        dst[r0] = v;
        dst[r0 + (size_t)c] = v;
        dst[r1] = v;
        dst[r1 + (size_t)c] = v;
    }
}

__global__ void lcat_vae_time_deinterleave_n2x_ndhwc_f16_v8_kernel(
    const uint4 *__restrict__ tc_out, uint4 *__restrict__ dst,
    int nc, int h, int w, int c8) {
    const size_t total = (size_t)nc * (size_t)h * (size_t)w * 2u * (size_t)c8;
    const int h2 = h << 1, w2 = w << 1;
    const size_t row_stride = (size_t)w2 * (size_t)c8;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int ch8 = (int)(idx % (size_t)c8);
        size_t q = idx / (size_t)c8;
        const int b = (int)(q & 1u); q >>= 1;
        const int x = (int)(q % (size_t)w); q /= (size_t)w;
        const int y = (int)(q % (size_t)h);
        const int k = (int)(q / (size_t)h);
        const size_t src_i = ((((size_t)k * (size_t)h + (size_t)y) * (size_t)w + (size_t)x)
                              * 2u + (size_t)b) * (size_t)c8 + (size_t)ch8;
        const uint4 v = tc_out[src_i];
        const int f_out = (k << 1) + b;
        const size_t r0 = (((size_t)f_out * (size_t)h2 + (size_t)(y << 1)) * (size_t)w2
                           + (size_t)(x << 1)) * (size_t)c8 + (size_t)ch8;
        const size_t r1 = r0 + row_stride;
        dst[r0] = v;
        dst[r0 + (size_t)c8] = v;
        dst[r1] = v;
        dst[r1 + (size_t)c8] = v;
    }
}

__global__ void lcat_vae_time_deinterleave_n2x_ndhwc_f16_scalar_kernel(
    const __half *__restrict__ tc_out, __half *__restrict__ dst,
    int nc, int h, int w, int res_out) {
    const size_t total = (size_t)nc * (size_t)h * (size_t)w * 2u * (size_t)res_out;
    const int h2 = h << 1, w2 = w << 1;
    const size_t row_stride = (size_t)w2 * (size_t)res_out;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int ch = (int)(idx % (size_t)res_out);
        size_t q = idx / (size_t)res_out;
        const int b = (int)(q & 1u); q >>= 1;
        const int x = (int)(q % (size_t)w); q /= (size_t)w;
        const int y = (int)(q % (size_t)h);
        const int k = (int)(q / (size_t)h);
        const size_t src_i = ((((size_t)k * (size_t)h + (size_t)y) * (size_t)w + (size_t)x)
                              * 2u + (size_t)b) * (size_t)res_out + (size_t)ch;
        const __half v = tc_out[src_i];
        const int f_out = (k << 1) + b;
        const size_t r0 = (((size_t)f_out * (size_t)h2 + (size_t)(y << 1)) * (size_t)w2
                           + (size_t)(x << 1)) * (size_t)res_out + (size_t)ch;
        const size_t r1 = r0 + row_stride;
        dst[r0] = v;
        dst[r0 + (size_t)res_out] = v;
        dst[r1] = v;
        dst[r1 + (size_t)res_out] = v;
    }
}

int lcat_cuda_vae_nhwc_f16_available(void) {
    const char *ce = getenv("LCAT_VAE_CUDNN");
    if (ce && (!strcmp(ce, "0") || !strcmp(ce, "off"))) return 0;
    const char *ne = getenv("LCAT_VAE_NHWC");
    if (ne && (!strcmp(ne, "0") || !strcmp(ne, "off"))) return 0;
    const char *pe = getenv("LCAT_VAE_CUDNN_PREC");
    if (pe && (!strcmp(pe, "f32") || !strcmp(pe, "fp32"))) return 0;
    return lcat_cudnn_init();
}

int lcat_cuda_vae_filter_to_kdhwc_f16(const float *d_w, void *d_w_f16,
                                      int c_out, int c_in, int kvol) {
    if (!d_w || !d_w_f16 || c_out < 1 || c_in < 1 || kvol < 1)
        return set_error_msg("vae_filter_to_kdhwc_f16: bad args");
    const size_t total = (size_t)c_out * (size_t)c_in * (size_t)kvol;
    int blk = (int)((total + 255u) / 256u);
    if (blk > 65535) blk = 65535;
    lcat_vae_filter_kdhwc_kernel<__half><<<blk, 256>>>(
        d_w, (__half *)d_w_f16, c_out, c_in, kvol);
    return set_cuda_error("vae_filter_to_kdhwc_f16", cudaGetLastError());
}

int lcat_cuda_vae_ncdhw_to_ndhwc_f16(const float *d_src, void *d_dst,
                                     int c, int t, size_t plane) {
    if (!d_src || !d_dst || c < 1 || t < 1 || !plane)
        return set_error_msg("vae_ncdhw_to_ndhwc_f16: bad args");
    const size_t S = (size_t)t * plane;
    dim3 grid((unsigned)((S + 31u) / 32u), (unsigned)((c + 31) / 32));
    dim3 blk(32, 8);
    lcat_vae_prepad_ndhwc_tiled_kernel<__half><<<grid, blk>>>(
        d_src, (__half *)d_dst, c, t, 0, plane);
    return set_cuda_error("vae_ncdhw_to_ndhwc_f16", cudaGetLastError());
}

int lcat_cuda_vae_ndhwc_f16_to_ncdhw(const void *d_src, float *d_dst,
                                     int c, int t, size_t plane) {
    if (!d_src || !d_dst || c < 1 || t < 1 || !plane)
        return set_error_msg("vae_ndhwc_f16_to_ncdhw: bad args");
    const size_t S = (size_t)t * plane;
    dim3 grid((unsigned)((S + 31u) / 32u), (unsigned)((c + 31) / 32));
    dim3 blk(32, 8);
    lcat_vae_ndhwc_to_ncdhw_bias_tiled_kernel<__half><<<grid, blk>>>(
        (const __half *)d_src, NULL, d_dst, c, S);
    return set_cuda_error("vae_ndhwc_f16_to_ncdhw", cudaGetLastError());
}

int lcat_cuda_vae_conv3d_ndhwc_f16(const lcat_conv3d_desc *desc,
                                   int in_t, int in_h, int in_w, int pad_t,
                                   const void *d_x_f16,
                                   const void *d_w_kdhwc_f16,
                                   const float *d_b_f32,
                                   const void *d_res_f16,
                                   void *d_out_f16) {
    if (!desc || !d_x_f16 || !d_w_kdhwc_f16 || !d_out_f16 ||
        in_t < 1 || in_h < 1 || in_w < 1 || pad_t < 0)
        return set_error_msg("vae_conv3d_ndhwc_f16: bad args");
    if (!lcat_cudnn_init()) return 0;

    const int c_in = desc->in_channels, c_out = desc->out_channels;
    const int pad_s = desc->pad_spatial;
    const int in_t2 = in_t + pad_t;
    const int out_t = (in_t2 - desc->kernel_t) / desc->stride_t + 1;
    const int out_h = (in_h + 2 * pad_s - desc->kernel_h) / desc->stride_h + 1;
    const int out_w = (in_w + 2 * pad_s - desc->kernel_w) / desc->stride_w + 1;
    if (out_t < 1 || out_h < 1 || out_w < 1)
        return set_error_msg("vae_conv3d_ndhwc_f16: invalid output shape");

    const size_t plane_in = (size_t)in_h * (size_t)in_w;
    const size_t plane_out = (size_t)out_h * (size_t)out_w;
    const size_t pre_elems = (size_t)c_in * (size_t)in_t2 * plane_in;
    const size_t out_elems = (size_t)c_out * (size_t)out_t * plane_out;

    vae_conv_scratch *sc = &g_vae_sc;
    const void *x_ptr = d_x_f16;
    if (pad_t > 0) {
        if (!attn_sc_reserve((void **)&sc->d_pre, &sc->pre_cap,
                             pre_elems * sizeof(uint16_t),
                             "cudaMalloc(cudnn nhwc prepad)"))
            return 0;
        const size_t pad_bytes = (size_t)pad_t * plane_in * (size_t)c_in * sizeof(uint16_t);
        const size_t body_bytes = (size_t)in_t * plane_in * (size_t)c_in * sizeof(uint16_t);
        if (!set_cuda_error("cudaMemsetAsync(nhwc prepad)",
                            cudaMemsetAsync(sc->d_pre, 0, pad_bytes, 0)) ||
            !set_cuda_error("cudaMemcpyAsync(nhwc prepad)",
                            cudaMemcpyAsync((uint8_t *)sc->d_pre + pad_bytes, d_x_f16,
                                            body_bytes, cudaMemcpyDeviceToDevice, 0)))
            return 0;
        x_ptr = sc->d_pre;
    }

    int algo = LCDNN_FWD_IMPLICIT_PRECOMP_GEMM;
    const char *ae = getenv("LCAT_VAE_CUDNN_ALGO");
    if (ae) algo = atoi(ae);

    void *xd = g_cdnn.xd, *wd = g_cdnn.wd, *yd = g_cdnn.yd, *cd = g_cdnn.cd;
    int st = 0;
#define LCDNN_NHWC_TRY(tag, expr)                                              \
    do {                                                                       \
        st = (expr);                                                           \
        if (st != 0) {                                                         \
            set_error_msg("cudnn nhwc %s: %s", tag,                            \
                          g_cdnn.get_error_string                              \
                              ? g_cdnn.get_error_string(st) : "?");            \
            return 0;                                                          \
        }                                                                      \
    } while (0)

    const int dims_x[5] = {1, c_in, in_t2, in_h, in_w};
    const int dims_y[5] = {1, c_out, out_t, out_h, out_w};
    const int dims_w[5] = {c_out, c_in, desc->kernel_t,
                           desc->kernel_h, desc->kernel_w};
    const int stride_x[5] = {(int)pre_elems, 1, (int)(plane_in * (size_t)c_in),
                             in_w * c_in, c_in};
    const int stride_y[5] = {(int)out_elems, 1, (int)(plane_out * (size_t)c_out),
                             out_w * c_out, c_out};
    const int pads[3] = {0, pad_s, pad_s};
    const int strides[3] = {desc->stride_t, desc->stride_h, desc->stride_w};
    const int dilations[3] = {1, 1, 1};

    LCDNN_NHWC_TRY("set x", g_cdnn.set_tensor_nd(xd, LCDNN_DATA_HALF, 5,
                                                 dims_x, stride_x));
    LCDNN_NHWC_TRY("set w", g_cdnn.set_filter_nd(wd, LCDNN_DATA_HALF,
                                                 LCDNN_TENSOR_NHWC, 5, dims_w));
    LCDNN_NHWC_TRY("set y", g_cdnn.set_tensor_nd(yd, LCDNN_DATA_HALF, 5,
                                                 dims_y, stride_y));
    LCDNN_NHWC_TRY("set conv", g_cdnn.set_conv_nd(cd, 3, pads, strides,
                                                  dilations,
                                                  LCDNN_CROSS_CORRELATION,
                                                  LCDNN_DATA_FLOAT));
    LCDNN_NHWC_TRY("set math", g_cdnn.set_conv_math(cd, LCDNN_TENSOR_OP_MATH));

    size_t ws = 0;
    st = g_cdnn.get_ws_size(g_cdnn.handle, xd, wd, cd, yd, algo, &ws);
    if ((st != 0 || ws > (size_t)512 * 1024 * 1024) &&
        algo != LCDNN_FWD_IMPLICIT_GEMM) {
        algo = LCDNN_FWD_IMPLICIT_GEMM;
        ws = 0;
        st = g_cdnn.get_ws_size(g_cdnn.handle, xd, wd, cd, yd, algo, &ws);
    }
    LCDNN_NHWC_TRY("workspace query", st);
    if (ws > 0 && !attn_sc_reserve((void **)&sc->d_ws, &sc->ws_cap, ws,
                                   "cudaMalloc(cudnn nhwc workspace)"))
        return 0;
    const float alpha = 1.0f, beta = 0.0f;
    LCDNN_NHWC_TRY("convolution forward",
                   g_cdnn.conv_fwd(g_cdnn.handle, &alpha, xd, x_ptr,
                                   wd, d_w_kdhwc_f16, cd, algo,
                                   ws ? sc->d_ws : NULL, ws,
                                   &beta, yd, d_out_f16));
#undef LCDNN_NHWC_TRY

    if (d_b_f32 || d_res_f16) {
        if ((c_out & 1) == 0) {
            const size_t total_h2 = out_elems >> 1;
            int blk = (int)((total_h2 + 255u) / 256u);
            if (blk > 65535) blk = 65535;
            lcat_vae_ndhwc_bias_res_f16_h2_kernel<<<blk, 256>>>(
                (__half2 *)d_out_f16, d_b_f32, (const __half2 *)d_res_f16,
                c_out >> 1, total_h2);
        } else {
            int blk = (int)((out_elems + 255u) / 256u);
            if (blk > 65535) blk = 65535;
            lcat_vae_ndhwc_bias_res_f16_scalar_kernel<<<blk, 256>>>(
                (__half *)d_out_f16, d_b_f32, (const __half *)d_res_f16,
                c_out, out_elems);
        }
    }
    return set_cuda_error("vae_conv3d_ndhwc_f16", cudaGetLastError());
}

int lcat_cuda_vae_rms_norm_silu_ndhwc_f16(const void *d_x_f16,
                                          const float *d_gamma_f32,
                                          int channels, size_t n_pix,
                                          float eps, void *d_out_f16) {
    if (!d_x_f16 || !d_gamma_f32 || !d_out_f16 || channels < 1 || !n_pix ||
        eps <= 0.0f)
        return set_error_msg("vae_rms_norm_silu_ndhwc_f16: bad args");
    const int warps_per_blk = 8;
    int blk = (int)((n_pix + (size_t)warps_per_blk - 1u) / (size_t)warps_per_blk);
    if (blk > 65535) blk = 65535;
    lcat_vae_rms_norm_silu_ndhwc_f16_kernel<<<blk, warps_per_blk * 32>>>(
        (const __half *)d_x_f16, d_gamma_f32, channels, n_pix, eps,
        (__half *)d_out_f16);
    return set_cuda_error("vae_rms_norm_silu_ndhwc_f16", cudaGetLastError());
}

int lcat_cuda_vae_nearest2x_ndhwc_f16(const void *d_src_f16, void *d_dst_f16,
                                      int t, int h, int w, int c) {
    if (!d_src_f16 || !d_dst_f16 || t < 1 || h < 1 || w < 1 || c < 1)
        return set_error_msg("vae_nearest2x_ndhwc_f16: bad args");
    if ((c & 7) == 0) {
        const int c8 = c >> 3;
        const size_t total = (size_t)t * (size_t)h * (size_t)w * (size_t)c8;
        int blk = (int)((total + 255u) / 256u);
        if (blk > 65535) blk = 65535;
        lcat_vae_nearest2x_ndhwc_f16_v8_kernel<<<blk, 256>>>(
            (const uint4 *)d_src_f16, (uint4 *)d_dst_f16, t, h, w, c8);
    } else {
        const size_t total = (size_t)t * (size_t)h * (size_t)w * (size_t)c;
        int blk = (int)((total + 255u) / 256u);
        if (blk > 65535) blk = 65535;
        lcat_vae_nearest2x_ndhwc_f16_scalar_kernel<<<blk, 256>>>(
            (const __half *)d_src_f16, (__half *)d_dst_f16, t, h, w, c);
    }
    return set_cuda_error("vae_nearest2x_ndhwc_f16", cudaGetLastError());
}

int lcat_cuda_vae_time_deinterleave_n2x_ndhwc_f16(const void *d_tc_out_f16,
                                                  void *d_n2x_f16,
                                                  int nc, int h, int w,
                                                  int res_out) {
    if (!d_tc_out_f16 || !d_n2x_f16 || nc < 1 || h < 1 || w < 1 || res_out < 1)
        return set_error_msg("vae_time_deinterleave_n2x_ndhwc_f16: bad args");
    if ((res_out & 7) == 0) {
        const int c8 = res_out >> 3;
        const size_t total = (size_t)nc * (size_t)h * (size_t)w * 2u * (size_t)c8;
        int blk = (int)((total + 255u) / 256u);
        if (blk > 65535) blk = 65535;
        lcat_vae_time_deinterleave_n2x_ndhwc_f16_v8_kernel<<<blk, 256>>>(
            (const uint4 *)d_tc_out_f16, (uint4 *)d_n2x_f16, nc, h, w, c8);
    } else {
        const size_t total = (size_t)nc * (size_t)h * (size_t)w * 2u * (size_t)res_out;
        int blk = (int)((total + 255u) / 256u);
        if (blk > 65535) blk = 65535;
        lcat_vae_time_deinterleave_n2x_ndhwc_f16_scalar_kernel<<<blk, 256>>>(
            (const __half *)d_tc_out_f16, (__half *)d_n2x_f16, nc, h, w, res_out);
    }
    return set_cuda_error("vae_time_deinterleave_n2x_ndhwc_f16", cudaGetLastError());
}

int lcat_cuda_vae_memcpy_bytes_dev(void *d_dst, const void *d_src,
                                   size_t bytes) {
    if (!d_dst || !d_src || !bytes)
        return set_error_msg("vae_memcpy_bytes_dev: bad args");
    return set_cuda_error("cudaMemcpyAsync(vae bytes d2d)",
        cudaMemcpyAsync(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice, 0));
}

int lcat_cuda_vae_memset_zero_dev(void *d_dst, size_t bytes) {
    if (!d_dst || !bytes)
        return set_error_msg("vae_memset_zero_dev: bad args");
    return set_cuda_error("cudaMemsetAsync(vae bytes zero)",
        cudaMemsetAsync(d_dst, 0, bytes, 0));
}

__global__ void lcat_vae_add_bias_inplace_kernel(
    float *__restrict__ out, const float *__restrict__ bias,
    int out_c, long n_total) {
    long total = (long)out_c * n_total;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        int c = (int)(idx / n_total);
        out[idx] += bias[c];
    }
}

/* Device-resident form: d_x / d_weight / d_bias / d_out all live on the GPU.
 * Uses persistent scratch, TF32 Tensor Cores (LCAT_VAE_F32=1 restores strict
 * F32 SGEMM), single-chunk direct output, and zero per-chunk sync stalls. */
static int vae_conv3d_sgemm_dev(const lcat_conv3d_desc *desc,
                                int in_t, int in_h, int in_w,
                                const float *d_x, const float *d_weight,
                                const float *d_bias, float *d_out,
                                int out_t, int out_h, int out_w) {
    /* C-2: cuDNN 9 NDHWC FP16 Tensor-Core Conv3d is now default-on whenever
     * cudnn64_9.dll is available (4.3x-6.2x tighter precision than im2col BF16
     * and 1.65x-2.0x faster on Wan2.1 VAE decode/encode).  Set LCAT_VAE_CUDNN=0
     * to force the legacy im2col + cuBLAS path; any load/runtime failure falls
     * back cleanly without breaking decode. */
    static int cudnn_want = -1;
    if (cudnn_want < 0) {
        const char *ce = getenv("LCAT_VAE_CUDNN");
        cudnn_want = (ce && (!strcmp(ce, "0") || !strcmp(ce, "off"))) ? 0 : 1;
    }
    if (cudnn_want) {
        if (vae_conv3d_cudnn_dev(desc, in_t, in_h, in_w, d_x, d_weight,
                                 d_bias, d_out, out_t, out_h, out_w))
            return 1;
        if (getenv("LCAT_VAE_CUDNN_DBG"))
            fprintf(stderr, "cudnn conv3d fallback: %s\n", g_last_error);
        (void)cudaGetLastError(); /* clear a half-built cuDNN attempt */
    }
    const long k_total = (long)desc->in_channels * desc->kernel_t *
                         desc->kernel_h * desc->kernel_w;
    const long n_total = (long)out_t * out_h * out_w;
    const long out_c = desc->out_channels;
    /* M9j: bf16 is now the default for the decoder's im2col GEMM.
     *
     * TF32 halves the tensor-core rate for no accuracy the VAE can use: the
     * decoder's convs measured 11.7 TFLOPS, i.e. 7% of the bf16 roof, and the
     * per-stage split (LCAT_VAE_PROF) put 15.0 s of a 37.4 s segment in them.
     * Switching to bf16 takes a segment to 28.5 s (up2 14.9 -> 10.7 s,
     * up3 16.2 -> 11.9 s), i.e. -17.8 s on a two-segment job.
     *
     * It is not bit-exact: against the TF32 decode the finished MP4 measures
     * PSNR y 46.41 dB (min 44.75), and lcat_l5_vae_test still reports
     * cosine > 0.999.  LCAT_VAE_CONV_BF16=0 restores the TF32 path exactly. */
    const char *be = getenv("LCAT_VAE_CONV_BF16");
    int use_bf16 = !(be && (be[0] == '0' || !strcmp(be, "off")));
    const char *fe = getenv("LCAT_VAE_F32");
    int use_tf32 = !use_bf16 && !(fe && (!strcmp(fe, "1") || !strcmp(fe, "true")));

    long n_chunk = (long)(LCAT_VAE_COL_BYTES /
                    ((use_bf16 ? sizeof(__nv_bfloat16) : sizeof(float)) *
                     (size_t)k_total));
    if (n_chunk < 1) n_chunk = 1;
    if (n_chunk > n_total) n_chunk = n_total;
    const int single_chunk = (n_chunk == n_total);

    vae_conv_scratch *sc = &g_vae_sc;
    const float alpha = 1.0f, beta = 0.0f;
    const int conv_prof = getenv("LCAT_VAE_CONV_PROF") != NULL;
    double t_im = 0, t_gemm = 0, t_sc = 0, t_mark = conv_prof ? lcat_now_ms() : 0;

    if (!attn_sc_reserve(&sc->dcol, &sc->col_cap,
                         (size_t)k_total * (size_t)n_chunk *
                         (use_bf16 ? sizeof(__nv_bfloat16) : sizeof(float)),
                         "cudaMalloc(conv3d col)"))
        return 0;
    if (!single_chunk &&
        !attn_sc_reserve((void **)&sc->dtmp, &sc->tmp_cap,
                         (size_t)out_c * (size_t)n_chunk * sizeof(float),
                         "cudaMalloc(conv3d tmp)"))
        return 0;
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;

    if (use_bf16) {
        size_t wb = (size_t)out_c * (size_t)k_total;
        if (!attn_sc_reserve((void **)&sc->d_wb, &sc->wb_cap,
                             wb * sizeof(*sc->d_wb), "cudaMalloc(conv3d wb)"))
            return 0;
        int wb_blocks = (int)((wb + 255) / 256);
        if (wb_blocks > 65535) wb_blocks = 65535;
        lcat_f32_to_bf16_kernel<<<wb_blocks, 256>>>(d_weight, sc->d_wb, (int64_t)wb);
    }

#define CONV_MARK(acc) do { if (conv_prof) { finish_kernel(); double n_ = lcat_now_ms(); acc += n_ - t_mark; t_mark = n_; } } while (0)
    for (long begin = 0; begin < n_total; begin += n_chunk) {
        long count = n_total - begin < n_chunk ? n_total - begin : n_chunk;
        int n_count = (int)count;
        long col_elems = k_total * count;
        int blocks = (int)((col_elems + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        if (use_bf16) {
            /* M10b: one block per (k, ox-tile, ot) so the tap and coordinate
             * decomposition costs nothing per element.  Falls back to the
             * flat kernel if a grid dimension would overflow, or when
             * LCAT_VAE_IM2COL=flat asks for the old schedule (A/B tests). */
            const char *ime = getenv("LCAT_VAE_IM2COL");
            const int flat_im = ime && !strcmp(ime, "flat");
            if (!flat_im && k_total <= 65535 && out_t <= 65535) {
                const long frame = (long)out_h * out_w;
                const int ot_first = (int)(begin / frame);
                long last = begin + count - 1;
                int ot_last = (int)(last / frame);
                if (ot_last >= out_t) ot_last = out_t - 1;
                dim3 g((unsigned)((out_w + 255) / 256), (unsigned)k_total,
                       (unsigned)(ot_last - ot_first + 1));
                lcat_vae_im2col_bf16_tiled_kernel<<<g, 256>>>(
                    d_x, (__nv_bfloat16 *)sc->dcol, in_t, in_h, in_w,
                    desc->kernel_t, desc->kernel_h, desc->kernel_w,
                    desc->stride_t, desc->stride_h, desc->stride_w,
                    desc->pad_front, desc->pad_spatial,
                    out_t, out_h, out_w, (int)begin, n_count, ot_first);
            } else {
                lcat_vae_im2col_bf16_kernel<<<blocks, 256>>>(
                    d_x, (__nv_bfloat16 *)sc->dcol, desc->in_channels, in_t,
                    in_h, in_w,
                    desc->kernel_t, desc->kernel_h, desc->kernel_w,
                    desc->stride_t, desc->stride_h, desc->stride_w,
                    desc->pad_front, desc->pad_spatial,
                    out_t, out_h, out_w, k_total, (int)begin, n_count);
            }
        } else
            lcat_vae_im2col_kernel<<<blocks, 256>>>(
                d_x, (float *)sc->dcol, desc->in_channels, in_t, in_h, in_w,
                desc->kernel_t, desc->kernel_h, desc->kernel_w,
                desc->stride_t, desc->stride_h, desc->stride_w,
                desc->pad_front, desc->pad_spatial,
                out_t, out_h, out_w, k_total, (int)begin, n_count);
        CONV_MARK(t_im);
        if (getenv("LCAT_VAE_CONV_DBG")) {
            cudaError_t e_ = cudaGetLastError();
            fprintf(stderr, "conv-dbg im2col %s x=%p w=%p out=%p k=%ld n=%ld\n",
                    cudaGetErrorString(e_), (const void *)d_x,
                    (const void *)d_weight, (void *)d_out, k_total, n_total);
        }

        float *gemm_dst = single_chunk ? d_out : sc->dtmp;
        if (use_bf16) {
            if (!set_cublas_error("cublasGemmEx(vae conv3d bf16)",
                    cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                 n_count, (int)out_c, (int)k_total, &alpha,
                                 sc->dcol, CUDA_R_16BF, n_count,
                                 sc->d_wb, CUDA_R_16BF, (int)k_total,
                                 &beta, gemm_dst, CUDA_R_32F, n_count,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
                return 0;
        } else if (use_tf32) {
            if (!set_cublas_error("cublasGemmEx(vae conv3d tf32)",
                    cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                 n_count, (int)out_c, (int)k_total, &alpha,
                                 sc->dcol, CUDA_R_32F, n_count,
                                 d_weight, CUDA_R_32F, (int)k_total,
                                 &beta, gemm_dst, CUDA_R_32F, n_count,
                                 CUBLAS_COMPUTE_32F_FAST_TF32,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP)))
                return 0;
        } else {
            if (!set_cublas_error("cublasSgemm(vae conv3d)",
                    cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                n_count, (int)out_c, (int)k_total,
                                &alpha, (float *)sc->dcol, n_count, d_weight,
                                (int)k_total, &beta, gemm_dst, n_count)))
                return 0;
        }
        CONV_MARK(t_gemm);

        if (single_chunk) {
            if (d_bias) {
                long out_elems = out_c * count;
                blocks = (int)((out_elems + 255) / 256);
                if (blocks > 65535) blocks = 65535;
                lcat_vae_add_bias_inplace_kernel<<<blocks, 256>>>(
                    d_out, d_bias, (int)out_c, n_total);
            }
        } else {
            long out_elems = out_c * count;
            blocks = (int)((out_elems + 255) / 256);
            if (blocks > 65535) blocks = 65535;
            lcat_vae_conv_scatter_kernel<<<blocks, 256>>>(
                sc->dtmp, d_bias, d_out, (int)out_c, n_total, (int)begin, n_count);
        }
        CONV_MARK(t_sc);
    }
    if (conv_prof) {
        fprintf(stderr, "conv-prof %s kt*kh*kw=%d in=%d out=%d K=%ld  "
                "im2col %8.1f  gemm %8.1f  scatter %8.1f ms  chunks=%ld\n",
                use_bf16 ? "bf16" : (use_tf32 ? "tf32" : "f32"),
                desc->kernel_t * desc->kernel_h * desc->kernel_w,
                desc->in_channels, (int)out_c, k_total,
                t_im, t_gemm, t_sc, (n_total + n_chunk - 1) / n_chunk);
        fflush(stderr);
    }
#undef CONV_MARK
    return set_cuda_error("vae_conv3d_sgemm_dev", cudaGetLastError());
}

/* ------------------------------------------------------------------------ */
/* Device-resident RealESRGAN x2 (RRDBNet) primitives                       */
/* ------------------------------------------------------------------------ */
__global__ void lcat_sr_pixel_unshuffle2_kernel(const float *__restrict__ in,
                                                float *__restrict__ out,
                                                int C, int H, int W) {
    int h2 = H / 2, w2 = W / 2;
    long total = (long)C * 4 * h2 * w2;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        int x = (int)(idx % w2);
        long r = idx / w2;
        int y = (int)(r % h2);
        int oc = (int)(r / h2);
        int c = oc >> 2;
        int dy = (oc >> 1) & 1;
        int dx = oc & 1;
        out[idx] = in[((long)c * H + 2 * y + dy) * W + 2 * x + dx];
    }
}

int lcat_cuda_sr_pixel_unshuffle2_dev(const float *d_in, float *d_out,
                                      int C, int H, int W) {
    if (!d_in || !d_out || C < 1 || H < 2 || W < 2 || (H & 1) || (W & 1))
        return set_error_msg("sr_pixel_unshuffle2_dev: bad arguments");
    long total = (long)C * H * W;
    int blocks = (int)((total + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_sr_pixel_unshuffle2_kernel<<<blocks, 256>>>(d_in, d_out, C, H, W);
    return set_cuda_error("sr_pixel_unshuffle2_dev", cudaGetLastError());
}

__global__ void lcat_sr_im2col_3x3_kernel(const float *__restrict__ x,
                                          float *__restrict__ col,
                                          int in_c, int H, int W,
                                          int p_begin, int p_count) {
    long k_total = (long)in_c * 9;
    long total = k_total * (long)p_count;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        int k = (int)(idx / p_count);
        int p = (int)(idx % p_count);
        int pg = p_begin + p;
        int ox = pg % W;
        int oy = pg / W;
        int ic = k / 9;
        int kr = k % 9;
        int dy = kr / 3 - 1;
        int dx = kr % 3 - 1;
        int iy = oy + dy;
        int ix = ox + dx;
        float v = 0.0f;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W)
            v = x[((long)ic * H + iy) * W + ix];
        col[idx] = v;
    }
}

__global__ void lcat_sr_post_inplace_kernel(float *__restrict__ out,
                                            const float *__restrict__ bias,
                                            int out_c, long hw,
                                            float lrelu_slope,
                                            float bias_scale) {
    long total = (long)out_c * hw;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        int c = (int)(idx / hw);
        float v = out[idx] + (bias ? bias[c] * bias_scale : 0.0f);
        if (lrelu_slope != 0.0f && v < 0.0f) v *= lrelu_slope;
        out[idx] = v;
    }
}

__global__ void lcat_sr_post_scatter_kernel(const float *__restrict__ src,
                                            const float *__restrict__ bias,
                                            float *__restrict__ out,
                                            int out_c, long hw,
                                            int p_begin, int p_count,
                                            float lrelu_slope,
                                            float res_scale) {
    long total = (long)out_c * p_count;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        int c = (int)(idx / p_count);
        int p = (int)(idx % p_count);
        long dst_i = (long)c * hw + p_begin + p;
        float v = src[idx] + (bias ? bias[c] : 0.0f);
        if (res_scale != 0.0f) {
            out[dst_i] += res_scale * v;
        } else {
            if (lrelu_slope != 0.0f && v < 0.0f) v *= lrelu_slope;
            out[dst_i] = v;
        }
    }
}

__global__ void lcat_sr_rrdb_res_kernel(float *__restrict__ feat,
                                        const float *__restrict__ in,
                                        float scale, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (size_t)gridDim.x * blockDim.x)
        feat[i] = in[i] + scale * feat[i];
}

int lcat_cuda_sr_rrdb_res_dev(float *d_feat, const float *d_in,
                              float scale, size_t n) {
    if (!d_feat || !d_in || !n) return set_error_msg("sr_rrdb_res: bad args");
    int blocks = (int)((n + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_sr_rrdb_res_kernel<<<blocks, 256>>>(d_feat, d_in, scale, n);
    return set_cuda_error("sr_rrdb_res", cudaGetLastError());
}

int lcat_cuda_sr_conv2d_3x3_dev(const float *d_in, const float *d_w,
                                const float *d_b, float *d_out,
                                int in_c, int out_c, int H, int W,
                                float lrelu_slope, float residual_scale) {
    if (!d_in || !d_w || !d_out || in_c < 1 || out_c < 1 || H < 1 || W < 1)
        return set_error_msg("sr_conv2d_3x3_dev: bad arguments");
    const long k_total = (long)in_c * 9;
    const long hw = (long)H * W;
    /* 351-layer RRDBNet compounds 10-bit TF32 truncation to ~3/255; default to
     * full IEEE-754 F32 cuBLAS (82.6 TFLOPS on RTX 4090, exact byte match with
     * spandrel) and keep TF32 as an explicit opt-in via LCAT_SR_TF32=1. */
    const char *te = getenv("LCAT_SR_TF32");
    int use_tf32 = (te && (!strcmp(te, "1") || !strcmp(te, "true")));
    /* im2col chunk budget.  The col buffer is written once and read once per
     * conv; keeping the chunk resident in L2 (72 MB on AD102) turns both legs
     * into L2 hits instead of DRAM round-trips.  LCAT_SR_COL_MB overrides the
     * default for A/B. */
    long col_mb = 128;
    {
        const char *cm = getenv("LCAT_SR_COL_MB");
        if (cm && *cm) {
            long v = atol(cm);
            if (v > 0) col_mb = v;
        }
    }
    long p_chunk = (long)(((size_t)col_mb * 1024u * 1024u) / (sizeof(float) * (size_t)k_total));

    if (p_chunk < 1) p_chunk = 1;
    if (p_chunk > hw) p_chunk = hw;
    const int single_chunk = (p_chunk == hw);

    vae_conv_scratch *sc = &g_vae_sc;
    if (!attn_sc_reserve(&sc->dcol, &sc->col_cap,
                         (size_t)k_total * (size_t)p_chunk * sizeof(float),
                         "sr im2col"))
        return 0;
    if (!single_chunk &&
        !attn_sc_reserve((void **)&sc->dtmp, &sc->tmp_cap,
                         (size_t)out_c * (size_t)p_chunk * sizeof(float),
                         "sr tmp"))
        return 0;
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;

    const cublasComputeType_t ctype = use_tf32
        ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    const cublasGemmAlgo_t algo = use_tf32
        ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;

    /* In-place callers (the RDB's 5th conv folds x5 back into the feat slice of
     * the same [192,H/2,W/2] buffer) are only safe when the whole im2col is
     * materialised before the GEMM writes: with chunking, chunk k+1 re-reads the
     * 1-row halo that chunk k already overwrote.  Those six corrupted rows then
     * ride the 0.2 residual through 69 RDBs and spread over the whole frame, so
     * stage the input when the ranges overlap. */
    const uintptr_t in_lo = (uintptr_t)d_in;
    const uintptr_t in_hi = in_lo + (uintptr_t)in_c * (uintptr_t)hw * sizeof(float);
    const uintptr_t out_lo = (uintptr_t)d_out;
    const uintptr_t out_hi = out_lo + (uintptr_t)out_c * (uintptr_t)hw * sizeof(float);
    const int overlaps = (out_lo < in_hi && in_lo < out_hi);
    static float *s_sr_alias_stage = NULL;
    static size_t s_sr_alias_cap = 0;
    const float *d_src = d_in;
    if (overlaps && !single_chunk) {
        size_t need = (size_t)in_c * (size_t)hw * sizeof(float);
        if (s_sr_alias_cap < need) {
            if (s_sr_alias_stage) { lcat_cuda_vae_dev_free(s_sr_alias_stage); s_sr_alias_stage = NULL; s_sr_alias_cap = 0; }
            s_sr_alias_stage = (float *)lcat_cuda_vae_dev_alloc(need);
            if (!s_sr_alias_stage)
                return set_error_msg("sr_conv2d_3x3_dev: alias stage OOM");
            s_sr_alias_cap = need;
        }
        if (!lcat_cuda_vae_copy_dev(s_sr_alias_stage, d_in, (size_t)in_c * (size_t)hw))
            return set_error_msg("sr_conv2d_3x3_dev: alias stage copy failed");
        d_src = s_sr_alias_stage;
    }

    for (long begin = 0; begin < hw; begin += p_chunk) {
        int count = (int)(hw - begin < p_chunk ? hw - begin : p_chunk);
        long col_elems = k_total * count;
        int blocks = (int)((col_elems + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_sr_im2col_3x3_kernel<<<blocks, 256>>>(
            d_src, (float *)sc->dcol, in_c, H, W, (int)begin, count);

        float alpha = (single_chunk && residual_scale != 0.0f) ? residual_scale : 1.0f;
        float beta = (single_chunk && residual_scale != 0.0f) ? 1.0f : 0.0f;
        float *gemm_dst = single_chunk ? d_out : sc->dtmp;
        if (!set_cublas_error("cublasGemmEx(sr conv2d)",
                cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             count, out_c, (int)k_total, &alpha,
                             sc->dcol, CUDA_R_32F, count,
                             d_w, CUDA_R_32F, (int)k_total,
                             &beta, gemm_dst, CUDA_R_32F, count,
                             ctype, algo)))
            return 0;

        long out_elems = (long)out_c * count;
        blocks = (int)((out_elems + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        if (single_chunk) {
            if (d_b || (residual_scale == 0.0f && lrelu_slope != 0.0f)) {
                lcat_sr_post_inplace_kernel<<<blocks, 256>>>(
                    d_out, d_b, out_c, hw,
                    residual_scale != 0.0f ? 0.0f : lrelu_slope,
                    residual_scale != 0.0f ? residual_scale : 1.0f);
            }
        } else {
            lcat_sr_post_scatter_kernel<<<blocks, 256>>>(
                sc->dtmp, d_b, d_out, out_c, hw, (int)begin, count,
                lrelu_slope, residual_scale);
        }
    }
    return set_cuda_error("sr_conv2d_3x3_dev", cudaGetLastError());
}

/* ------------------------------------------------------------------------ */
/* SR 3x3 conv without an im2col buffer ("shift GEMM").                     */
/*                                                                          */
/* The im2col path materialises in_c*9 rows and makes cuBLAS read every     */
/* input pixel nine times: ~104 GB of write + ~104 GB of read per 384x672   */
/* frame, which is what made the SR stage 2.7x slower than spandrel.        */
/*                                                                          */
/* Here the three horizontal taps are folded into the *output channel*      */
/* dimension, and the three vertical taps are handled by shifting the A     */
/* pointer by one image row and accumulating (beta=1) into the same C':     */
/*     C'[p, (dx,o)] += sum_ic x[ic, p + dy*W] * W[ic, (dy,dx,o)]           */
/* so a single input buffer is read three times from L2 instead of being    */
/* replicated nine times into DRAM.  C' is 3*out_c planes instead of 9, and */
/* because every out_c < in_c that is 3-4.5x less traffic than the im2col.  */
/*                                                                          */
/* The vertical shift is applied by offsetting *both* the A pointer and the */
/* C' pointer so the GEMM never reads outside the activation buffer:        */
/*   dy=0 : A=d_in,      m=HW,   C'=C'         (initialises the whole array) */
/*   dy=-1: A=d_in,      m=HW-W, C'=C'+W       (source rows 0..H-2)         */
/*   dy=+1: A=d_in+W,    m=HW-W, C'=C'         (source rows 1..H-1)         */
/* Rows that a tap cannot reach simply never receive its contribution,      */
/* which is exactly the zero padding the reference conv applies.            */
/*                                                                          */
/* The final gather sums the three horizontal planes:                       */
/*     out[o,y,x] = bias[o] + sum_{dx in bounds} C'[y*W+x+dx, (dx,o)]       */
/* ------------------------------------------------------------------------ */
__global__ void lcat_sr_shift_reduce_kernel(const float *__restrict__ c3,
                                            const float *__restrict__ bias,
                                            float *__restrict__ out,
                                            int out_c, int H, int W,
                                            float lrelu_slope,
                                            float res_scale) {
    const long hw = (long)H * (long)W;
    const long total = (long)out_c * hw;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        const int o = (int)(idx / hw);
        const long p = idx % hw;
        const int y = (int)(p / W);
        const int x = (int)(p % W);
        float acc = bias ? bias[o] : 0.0f;
#pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            const int ix = x + dx;
            if (ix < 0 || ix >= W) continue;
            acc += c3[(long)((dx + 1) * out_c + o) * hw + (long)y * W + ix];
        }
        if (res_scale != 0.0f) {
            out[idx] += res_scale * acc;
        } else {
            if (lrelu_slope != 0.0f && acc < 0.0f) acc *= lrelu_slope;
            out[idx] = acc;
        }
    }
}

static float *g_sr_c9 = NULL;
static size_t g_sr_c9_cap = 0;

int lcat_cuda_sr_conv3x3_shift_dev(const float *d_in, const float *d_w9,
                                   const float *d_b, float *d_out,
                                   int in_c, int out_c, int H, int W,
                                   float lrelu_slope, float residual_scale) {
    if (!d_in || !d_w9 || !d_out || in_c < 1 || out_c < 1 || H < 1 || W < 1)
        return set_error_msg("sr_conv3x3_shift_dev: bad arguments");
    const long hw = (long)H * (long)W;
    const long n = (long)out_c * 3;
    const char *te = getenv("LCAT_SR_TF32");
    const int use_tf32 = (te && (!strcmp(te, "1") || !strcmp(te, "true")));

    if (!attn_sc_reserve((void **)&g_sr_c9, &g_sr_c9_cap,
                         (size_t)n * (size_t)hw * sizeof(float),
                         "sr shift C'"))
        return 0;
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;

    const cublasComputeType_t ctype = use_tf32
        ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    const cublasGemmAlgo_t algo = use_tf32
        ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
    const float alpha = 1.0f;

    /* dy = 0 first: it is the only pass that covers every row, so it also
     * initialises C' (beta=0).  The two shifted passes then accumulate. */
    static const int dy_order[3] = {1, 0, 2};  /* index into dy = dyi - 1 */
    for (int pass = 0; pass < 3; ++pass) {
        const int dyi = dy_order[pass];
        const int dy = dyi - 1;
        const int m = (dy == 0) ? (int)hw : (int)(hw - W);
        const float *a_ptr = (dy > 0) ? d_in + W : d_in;
        float *c_ptr = (dy < 0) ? g_sr_c9 + W : g_sr_c9;
        const float *b_ptr = d_w9 + (size_t)dyi * (size_t)3 * out_c * in_c;
        const float beta = (pass == 0) ? 0.0f : 1.0f;
        if (!set_cublas_error("cublasGemmEx(sr shift)",
                cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             m, (int)n, in_c, &alpha,
                             a_ptr, CUDA_R_32F, (int)hw,
                             b_ptr, CUDA_R_32F, in_c,
                             &beta, c_ptr, CUDA_R_32F, (int)hw,
                             ctype, algo)))
            return 0;
    }

    long blocks = ((long)out_c * hw + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    lcat_sr_shift_reduce_kernel<<<(int)blocks, 256>>>(
        g_sr_c9, d_b, d_out, out_c, H, W, lrelu_slope, residual_scale);
    return set_cuda_error("sr_conv3x3_shift_dev", cudaGetLastError());
}

/* ------------------------------------------------------------------------ */
/* Device-weight MuseTalk UNet & SD-VAE fast path                           */
/* ------------------------------------------------------------------------ */
typedef struct {
    float *d_x, *d_col, *d_mm, *d_out;
    size_t x_cap, col_cap, mm_cap, out_cap;
} mt_conv_scratch;
static mt_conv_scratch g_mt_sc = {0};

__global__ void lcat_mt_im2col_nchw_kernel(const float *__restrict__ x,
                                           float *__restrict__ col,
                                           int B, int I, int H, int W,
                                           int oh, int ow, int kh, int kw,
                                           int pad, int stride) {
    int K = I * kh * kw;
    int64_t M = (int64_t)B * oh * ow;
    int64_t total = M * K;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
        int k = (int)(idx % K);
        int64_t m = idx / K;
        int ox = (int)(m % ow);
        int64_t tmp = m / ow;
        int oy = (int)(tmp % oh);
        int b = (int)(tmp / oh);
        int kx = k % kw;
        int kt = k / kw;
        int ky = kt % kh;
        int c = kt / kh;
        int iy = oy * stride + ky - pad;
        int ix = ox * stride + kx - pad;
        float v = 0.0f;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W)
            v = x[(((int64_t)b * I + c) * H + iy) * W + ix];
        col[idx] = v;
    }
}

__global__ void lcat_mt_scatter_nchw_kernel(const float *__restrict__ mm,
                                            const float *__restrict__ bias,
                                            float *__restrict__ out,
                                            int B, int O, int oh, int ow) {
    int64_t hw = (int64_t)oh * ow;
    int64_t total = (int64_t)B * O * hw;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (int64_t)gridDim.x * blockDim.x) {
        int p = (int)(idx % hw);
        int64_t tmp = idx / hw;
        int o = (int)(tmp % O);
        int b = (int)(tmp / O);
        float v = mm[((int64_t)b * hw + p) * O + o];
        if (bias) v += bias[o];
        out[idx] = v;
    }
}

int lcat_cuda_matmul_host_a_dev_b(const float *a_host, int m, int k,
                                  const float *d_b, const float *d_bias, int n,
                                  float *out_host) {
    if (!a_host || !d_b || !out_host || m <= 0 || k <= 0 || n <= 0)
        return set_error_msg("matmul_host_a_dev_b: bad arguments");
    mt_conv_scratch *sc = &g_mt_sc;
    size_t a_bytes = (size_t)m * (size_t)k * sizeof(float);
    size_t o_bytes = (size_t)m * (size_t)n * sizeof(float);
    if (!attn_sc_reserve((void **)&sc->d_x, &sc->x_cap, a_bytes, "mt d_a") ||
        !attn_sc_reserve((void **)&sc->d_out, &sc->out_cap, o_bytes, "mt d_out"))
        return 0;
    if (!set_cuda_error("mt upload a",
                        cudaMemcpy(sc->d_x, a_host, a_bytes, cudaMemcpyHostToDevice)))
        return 0;
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    const float one = 1.0f, zero = 0.0f;
    if (!set_cublas_error("cublasSgemm(mt_dev_b)",
            cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        n, m, k, &one, d_b, n, sc->d_x, k, &zero, sc->d_out, n)))
        return 0;
    if (d_bias) {
        int64_t total = (int64_t)m * n;
        int blocks = (int)((total + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_add_bias_kernel<<<blocks, 256>>>(sc->d_out, d_bias, sc->d_out, (int)total, n);
    }
    return set_cuda_error("mt download out",
                          cudaMemcpy(out_host, sc->d_out, o_bytes, cudaMemcpyDeviceToHost));
}

int lcat_cuda_conv2d_nchw_host_dev_w(const float *x_host, int B, int I,
                                     int H, int W, const float *d_wt,
                                     const float *d_bias, int O,
                                     int kh, int kw, int pad, int stride,
                                     float *out_host) {
    if (!x_host || !d_wt || !out_host || B <= 0 || I <= 0 || H <= 0 || W <= 0 ||
        O <= 0 || kh <= 0 || kw <= 0 || stride <= 0)
        return set_error_msg("conv2d_nchw_host_dev_w: bad arguments");
    int oh = (H + 2 * pad - kh) / stride + 1;
    int ow = (W + 2 * pad - kw) / stride + 1;
    if (oh <= 0 || ow <= 0) return set_error_msg("conv2d_nchw: bad output shape");
    int K = I * kh * kw;
    int64_t M = (int64_t)B * oh * ow;
    size_t x_bytes = (size_t)B * I * H * W * sizeof(float);
    size_t col_bytes = (size_t)M * (size_t)K * sizeof(float);
    size_t out_bytes = (size_t)M * (size_t)O * sizeof(float);
    mt_conv_scratch *sc = &g_mt_sc;
    if (!attn_sc_reserve((void **)&sc->d_x, &sc->x_cap, x_bytes, "mt conv x") ||
        !attn_sc_reserve((void **)&sc->d_col, &sc->col_cap, col_bytes, "mt conv col") ||
        !attn_sc_reserve((void **)&sc->d_mm, &sc->mm_cap, out_bytes, "mt conv mm") ||
        !attn_sc_reserve((void **)&sc->d_out, &sc->out_cap, out_bytes, "mt conv out"))
        return 0;
    if (!set_cuda_error("mt conv upload x",
                        cudaMemcpy(sc->d_x, x_host, x_bytes, cudaMemcpyHostToDevice)))
        return 0;
    {
        int64_t total = M * K;
        int blocks = (int)((total + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_mt_im2col_nchw_kernel<<<blocks, 256>>>(
            sc->d_x, sc->d_col, B, I, H, W, oh, ow, kh, kw, pad, stride);
    }
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    const float one = 1.0f, zero = 0.0f;
    if (!set_cublas_error("cublasSgemm(mt_conv)",
            cublasSgemm(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        O, (int)M, K, &one, d_wt, O, sc->d_col, K, &zero, sc->d_mm, O)))
        return 0;
    {
        int64_t total = M * O;
        int blocks = (int)((total + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_mt_scatter_nchw_kernel<<<blocks, 256>>>(
            sc->d_mm, d_bias, sc->d_out, B, O, oh, ow);
    }
    return set_cuda_error("mt conv download out",
                          cudaMemcpy(out_host, sc->d_out, out_bytes, cudaMemcpyDeviceToHost));
}

/* defined below next to the VAE frame-copy helpers */
static float *vae_stage_get(size_t elems);
static int vae_bulk_copy(float *host, float *dev, size_t elems, int download);

/* Host wrapper: upload the activation, run the device kernel, copy back.
 *
 * M9c: this is the path every host-side resblock/upsample conv takes (up1 in
 * the real job is ~11 convs per chunk, 132 per segment).  It used to
 * cudaMalloc/cudaFree both ends per call -- and cudaFree implicitly syncs the
 * device -- and to copy through pageable memory at ~2.3 GB/s.  Reuse the
 * device pool and the pinned staging buffer instead; the numbers are bitwise
 * identical, only the transport changes. */
static int vae_conv3d_sgemm(const lcat_conv3d_desc *desc,
                            int in_t, int in_h, int in_w,
                            const float *x, const float *d_weight,
                            const float *d_bias, float *out,
                            int out_t, int out_h, int out_w) {
    const long out_c = desc->out_channels;
    const long n_total = (long)out_t * out_h * out_w;
    const size_t in_elems = (size_t)desc->in_channels * in_t * in_h * in_w;
    const size_t out_elems = (size_t)out_c * (size_t)n_total;
    float *dx = NULL, *dout = NULL;
    int ok = 0;
    dx = (float *)lcat_cuda_dev_alloc_bytes(in_elems * sizeof(float));
    dout = (float *)lcat_cuda_dev_alloc_bytes(out_elems * sizeof(float));
    if (!dx || !dout) {
        set_error_msg("vae_conv3d_sgemm: device OOM");
        goto cleanup;
    }
    {
        if (!vae_bulk_copy((float *)x, dx, in_elems, 0)) goto cleanup;
    }
    if (!vae_conv3d_sgemm_dev(desc, in_t, in_h, in_w, dx, d_weight, d_bias,
                              dout, out_t, out_h, out_w)) goto cleanup;
    {
        if (!vae_bulk_copy(out, dout, out_elems, 1)) goto cleanup;
    }
    ok = 1;
cleanup:
    lcat_cuda_dev_free(dx);
    lcat_cuda_dev_free(dout);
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
    /* M9k: the encoder calls this ~20x per 2-frame chunk, so the activation
     * dominates: 306 MB each way at 480x832/96ch.  Route it through the same
     * pinned staging as the conv path and take the buffers from the device
     * pool instead of cudaMalloc/cudaFree per call. */
    dx = (float *)lcat_cuda_dev_alloc_bytes(xn * sizeof(float));
    if (!dx) goto fail;
    if (!vae_bulk_copy((float *)x, dx, xn, 0)) goto fail;
    if (!upload_array(gamma, (size_t)channels, &dg)) goto fail;
    dout = (float *)lcat_cuda_dev_alloc_bytes(xn * sizeof(float));
    if (!dout) goto fail;
    lcat_vae_rms_norm_kernel<<<blocks, 256>>>(
        dx, dg, channels, pixels, eps, dout);
    if (!finish_kernel()) goto fail;
    if (!vae_bulk_copy(out, dout, xn, 1)) goto fail;
    lcat_cuda_dev_free(dx); cudaFree(dg); lcat_cuda_dev_free(dout);
    return 1;
fail:
    lcat_cuda_dev_free(dx); cudaFree(dg); lcat_cuda_dev_free(dout);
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
    const float one = 1.0f, zero = 0.0f;
    const float scale = 1.0f / sqrtf((float)channels);
    int gblocks = (int)((nc + 255) / 256);
    if (gblocks > 65535) gblocks = 65535;
    int sblocks = gblocks;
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

/* M9c: the strided chunk copies used to go straight from the caller's pageable
 * malloc buffer.  cudaMemcpy2D on pageable memory stages every row through the
 * driver, so the 35 GB the streaming decoder moves ran at ~2.3 GB/s (15.5 s of
 * "io" in the real job).  Gathering into a bounded pinned staging buffer first
 * turns that into one DMA per channel batch and reaches PCIe speed.  The cap
 * keeps the non-pageable footprint at LCAT_VAE_STAGE_MB (default 512) no
 * matter how large the chunk is. */
static float *g_vae_stage = NULL;
static size_t g_vae_stage_elems = 0;

static size_t vae_stage_cap_elems(void) {
    static long v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_VAE_STAGE_MB");
        long mb = 512;
        if (e && *e) { long t = strtol(e, NULL, 10); if (t >= 0) mb = t; }
        v = mb * 1024L * 1024L / (long)sizeof(float);
    }
    return (size_t)v;
}

/* Returns a pinned buffer of at least `elems` floats, or NULL when pinned
 * staging is disabled or the allocation fails (caller falls back to the old
 * pageable path, which is slower but always works). */
static float *vae_stage_get(size_t elems) {
    const size_t cap = vae_stage_cap_elems();
    if (!cap || elems > cap) return NULL;
    if (g_vae_stage && g_vae_stage_elems >= elems) return g_vae_stage;
    if (g_vae_stage) {
        cudaFreeHost(g_vae_stage);
        g_vae_stage = NULL;
        g_vae_stage_elems = 0;
    }
    float *p = NULL;
    if (cudaHostAlloc((void **)&p, elems * sizeof(float), cudaHostAllocDefault)
        != cudaSuccess) {
        cudaGetLastError();
        return NULL;
    }
    g_vae_stage = p;
    g_vae_stage_elems = elems;
    return p;
}

/* Copies `channels` rows of `row` floats between the host [C,frames,H,W] tensor
 * and the compact device [C,n,H,W] buffer, in channel batches that fit the
 * staging cap.  `hbuf` is the host side and `dbuf` the device side for both
 * directions; download == 0 uploads, 1 downloads. */
static int vae_frames_staged(const float *hbuf, float *dbuf, int channels,
                             int frames, int offset, int n, size_t plane,
                             int download) {
    const size_t row = (size_t)n * plane;
    const size_t src_stride = (size_t)frames * plane;
    const size_t cap = vae_stage_cap_elems();
    size_t batch = cap / row;
    if (batch > (size_t)channels) batch = (size_t)channels;
    if (!batch) return 0;
    /* M9h probe: split the CPU gather from the H2D/D2H transfer.  The staging
     * path costs one pageable memcpy plus one bulk copy per batch, so knowing
     * which half dominates decides whether the fix is threads or pinning. */
    const int io_prof = getenv("LCAT_VAE_IO_PROF") != NULL;
    double t_cpu = 0.0, t_xfer = 0.0, t_m = io_prof ? lcat_now_ms() : 0.0;
    for (int c0 = 0; c0 < channels; c0 += (int)batch) {
        int cnt = channels - c0 < (int)batch ? channels - c0 : (int)batch;
        const size_t elems = (size_t)cnt * row;
        float *st = vae_stage_get(elems);
        if (!st) return 0;
        const float *hs = hbuf + (size_t)offset * plane + (size_t)c0 * src_stride;
        float *dv = dbuf + (size_t)c0 * row;
        if (!download) {
            for (int c = 0; c < cnt; ++c)
                memcpy(st + (size_t)c * row, hs + (size_t)c * src_stride,
                       row * sizeof(float));
            if (io_prof) { double n_ = lcat_now_ms(); t_cpu += n_ - t_m; t_m = n_; }
            if (!set_cuda_error("cudaMemcpy(vae staged upload)",
                    cudaMemcpy(dv, st, elems * sizeof(float),
                               cudaMemcpyHostToDevice)))
                return 0;
            if (io_prof) { double n_ = lcat_now_ms(); t_xfer += n_ - t_m; t_m = n_; }
        } else {
            if (!set_cuda_error("cudaMemcpy(vae staged download)",
                    cudaMemcpy(st, dv, elems * sizeof(float),
                               cudaMemcpyDeviceToHost)))
                return 0;
            if (io_prof) { double n_ = lcat_now_ms(); t_xfer += n_ - t_m; t_m = n_; }
            for (int c = 0; c < cnt; ++c)
                memcpy((float *)hs + (size_t)c * src_stride,
                       st + (size_t)c * row, row * sizeof(float));
            if (io_prof) { double n_ = lcat_now_ms(); t_cpu += n_ - t_m; t_m = n_; }
        }
    }
    if (io_prof) {
        double mb = (double)channels * row * sizeof(float) / (1024.0 * 1024.0);
        fprintf(stderr, "vae-io %s %6.1f MB  cpu %7.1f ms (%5.2f GB/s)  "
                "xfer %7.1f ms (%5.2f GB/s)  [C=%d T=%d off=%d n=%d]\n",
                download ? "down" : "up  ", mb,
                t_cpu, t_cpu > 0 ? mb / t_cpu / 1.048576 : 0.0,
                t_xfer, t_xfer > 0 ? mb / t_xfer / 1.048576 : 0.0,
                channels, frames, offset, n);
    }
    return 1;
}

/* Bulk copy of a whole activation array between a pageable host buffer and the
 * device, sliced through the bounded pinned staging buffer.
 *
 * The decoder's chunk transfers already stage this way, but the VAE encoder's
 * conv path called cudaMemcpy straight on a multi-GB pageable array.  For
 * pageable memory the driver stages 64 KB at a time and blocks per chunk, which
 * measures ~3 GB/s here; vae_encode_prev moved ~84 GB that way and spent 28 s
 * on it.  Slicing through pinned memory costs one host memcpy (8.5 GB/s) plus
 * one DMA (21 GB/s) per slice, i.e. ~5.5 GB/s end to end, and still holds no
 * more than LCAT_VAE_STAGE_MB of non-pageable memory.
 *
 * Bit-exact: this only changes how the bytes travel, not their order or value.
 * Falls back to the plain cudaMemcpy when pinning is unavailable. */
static int vae_bulk_copy(float *host, float *dev, size_t elems, int download) {
    const size_t cap = vae_stage_cap_elems();
    if (!host || !dev || !elems) return set_error_msg("vae_bulk_copy: bad args");
    if (cap) {
        const size_t slice = cap < elems ? cap : elems;
        float *st = vae_stage_get(slice);
        if (st) {
            for (size_t off = 0; off < elems; off += slice) {
                const size_t n = elems - off < slice ? elems - off : slice;
                if (download) {
                    if (!set_cuda_error("cudaMemcpy(vae bulk down)",
                            cudaMemcpy(st, dev + off, n * sizeof(float),
                                       cudaMemcpyDeviceToHost)))
                        return 0;
                    memcpy(host + off, st, n * sizeof(float));
                } else {
                    memcpy(st, host + off, n * sizeof(float));
                    if (!set_cuda_error("cudaMemcpy(vae bulk up)",
                            cudaMemcpy(dev + off, st, n * sizeof(float),
                                       cudaMemcpyHostToDevice)))
                        return 0;
                }
            }
            return 1;
        }
    }
    return set_cuda_error(download ? "cudaMemcpy(vae bulk down)"
                                   : "cudaMemcpy(vae bulk up)",
        cudaMemcpy(download ? (void *)host : (void *)dev,
                   download ? (const void *)dev : (const void *)host,
                   elems * sizeof(float),
                   download ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice));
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
    if (vae_frames_staged(host, dev, channels, frames, offset, n, plane, 0))
        return 1;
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
    if (vae_frames_staged((const float *)host, (float *)dev, channels, frames,
                          offset, n, plane, 1))
        return 1;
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
    return set_cuda_error("vae_rms_norm_dev", cudaGetLastError());
}

__global__ void lcat_vae_nearest2x_kernel(const float *__restrict__ src,
                                          float *__restrict__ out,
                                          int c, int h, int w,
                                          long src_stride,
                                          long dst_stride) {
    int h2 = h * 2, w2 = w * 2;
    long total = (long)c * h2 * w2;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long)gridDim.x * blockDim.x) {
        int ch = (int)(idx / ((long)h2 * w2));
        long rem = idx % ((long)h2 * w2);
        int y = (int)(rem / w2);
        int x = (int)(rem % w2);
        out[(long)ch * dst_stride + rem] =
            src[(long)ch * src_stride + (long)(y >> 1) * w + (x >> 1)];
    }
}

/* dst_stride lets the caller scatter the result into a channel-major
 * [C][T][plane] volume one frame at a time, which is the layout every conv3d
 * expects.  Writing the frames contiguously instead produces [T][C][plane];
 * that is indistinguishable for a single frame, which is why the per-frame
 * callers never noticed. */
int lcat_cuda_vae_nearest2x_dev_strided(const float *d_src, size_t src_stride,
                                        float *d_out, size_t dst_stride,
                                        int c, int h, int w) {
    if (!d_src || !d_out || c < 1 || h < 1 || w < 1)
        return set_error_msg("vae_nearest2x: bad arguments");
    long total = (long)c * (h * 2) * (w * 2);
    int blocks = (int)((total + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_vae_nearest2x_kernel<<<blocks, 256>>>(
        d_src, d_out, c, h, w, (long)src_stride, (long)dst_stride);
    return set_cuda_error("vae_nearest2x_dev", cudaGetLastError());
}

int lcat_cuda_vae_nearest2x_dev(const float *d_src, size_t src_stride,
                                float *d_out, int c, int h, int w) {
    return lcat_cuda_vae_nearest2x_dev_strided(d_src, src_stride, d_out,
                                               (size_t)(h * 2) * (size_t)(w * 2),
                                               c, h, w);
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
    return set_cuda_error("vae_silu_dev", cudaGetLastError());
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
    return set_cuda_error("vae_add_dev", cudaGetLastError());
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
/* M8p: the old version decoded (ch, f, p) out of a flat index with two 64-bit
 * divides per element and measured 33 GB/s on a 4090 -- 10x slower per byte
 * than the elementwise kernels next to it.  (ch, f) now come straight from the
 * grid, so the inner path is one add plus a load/store pair. */
__global__ void lcat_vae_frames_copy_kernel(const float *__restrict__ src,
                                            float *__restrict__ dst,
                                            int src_f, int dst_f,
                                            int src_off, int dst_off,
                                            long plane) {
    const long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= plane) return;
    const long o = ((long)blockIdx.y * dst_f + dst_off + blockIdx.z) * plane + p;
    const long i = ((long)blockIdx.y * src_f + src_off + blockIdx.z) * plane + p;
    dst[o] = src[i];
}

/* float4 form: 4x fewer blocks and 16 B transactions.  Requires plane % 4 == 0
 * and 16 B-aligned pointers, which holds for every device buffer in this file
 * (cudaMalloc base + whole-frame offsets). */
__global__ void lcat_vae_frames_copy_v4_kernel(const float4 *__restrict__ src,
                                               float4 *__restrict__ dst,
                                               int src_f, int dst_f,
                                               int src_off, int dst_off,
                                               long plane4) {
    const long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= plane4) return;
    const long o = ((long)blockIdx.y * dst_f + dst_off + blockIdx.z) * plane4 + p;
    const long i = ((long)blockIdx.y * src_f + src_off + blockIdx.z) * plane4 + p;
    dst[o] = src[i];
}

int lcat_cuda_vae_frames_copy_dev(const float *d_src, float *d_dst,
                                  int channels, int src_frames, int dst_frames,
                                  int src_off, int dst_off, int n,
                                  size_t plane) {
    if (!d_src || !d_dst || channels < 1 || n < 1 || !plane ||
        src_off < 0 || dst_off < 0 || src_off + n > src_frames ||
        dst_off + n > dst_frames)
        return set_error_msg("vae_frames_copy: bad arguments");
    const long plane_l = (long)plane;
    if ((plane_l & 3) == 0 &&
        (((uintptr_t)d_src | (uintptr_t)d_dst) & 15u) == 0) {
        const long plane4 = plane_l >> 2;
        dim3 grid((unsigned)((plane4 + 255) / 256), (unsigned)channels,
                  (unsigned)n);
        lcat_vae_frames_copy_v4_kernel<<<grid, 256>>>(
            (const float4 *)d_src, (float4 *)d_dst, src_frames, dst_frames,
            src_off, dst_off, plane4);
    } else {
        dim3 grid((unsigned)((plane_l + 255) / 256), (unsigned)channels,
                  (unsigned)n);
        lcat_vae_frames_copy_kernel<<<grid, 256>>>(
            d_src, d_dst, src_frames, dst_frames, src_off, dst_off, plane_l);
    }
    return set_cuda_error("vae_frames_copy_dev", cudaGetLastError());
}

int lcat_cuda_vae_zero_dev(float *d_x, size_t n) {
    if (!d_x || !n) return set_error_msg("vae_zero: bad arguments");
    return set_cuda_error("cudaMemset(vae zero)",
                          cudaMemset(d_x, 0, n * sizeof(float)));
}

/* Right/bottom zero pad of a channel-major [C,T,h,w] volume into [C,T,hp,wp].
 * One pass, no host staging. Uses size_t so 64-bit Windows (LLP64) never
 * overflows 32-bit long on high-res or long-clip volumes. */
__global__ void lcat_vae_pad_hw_kernel(const float *__restrict__ src,
                                       float *__restrict__ dst,
                                       int c, int t, int h, int w,
                                       int hp, int wp) {
    const size_t plane = (size_t)hp * (size_t)wp;
    const size_t total = (size_t)c * (size_t)t * plane;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int x = (int)(idx % (size_t)wp);
        size_t r = idx / (size_t)wp;
        const int y = (int)(r % (size_t)hp);
        r /= (size_t)hp;
        const int f = (int)(r % (size_t)t);
        const int ch = (int)(r / (size_t)t);
        float v = 0.0f;
        if (y < h && x < w)
            v = src[((size_t)ch * (size_t)t + (size_t)f) * (size_t)h * (size_t)w +
                    (size_t)y * (size_t)w + (size_t)x];
        dst[idx] = v;
    }
}

int lcat_cuda_vae_pad_hw_dev(const float *d_src, float *d_dst,
                             int c, int t, int h, int w, int hp, int wp) {
    if (!d_src || !d_dst || c < 1 || t < 1 || h < 1 || w < 1 ||
        hp < h || wp < w)
        return set_error_msg("vae_pad_hw: bad arguments");
    const size_t total = (size_t)c * (size_t)t * (size_t)hp * (size_t)wp;
    size_t blk = (total + 255) / 256;
    int blocks = blk > 65535 ? 65535 : (int)blk;
    lcat_vae_pad_hw_kernel<<<blocks, 256>>>(d_src, d_dst, c, t, h, w, hp, wp);
    return set_cuda_error("vae_pad_hw_dev", cudaGetLastError());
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
    return set_cuda_error("vae_conv3d_dev", cudaGetLastError());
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
/* D-1: Head-major [H, N, 128] layout for block centroids kc/vc/qc so every
 * per-head sweep across n=0..N-1 hits contiguous 512 B rows instead of 16 KB
 * head-interleaved strides. */
__device__ __forceinline__ size_t sol_bidx(int n, int h, int d, int N) {
    return (((size_t)h * N + n) * SOL_D + d);
}
__device__ __forceinline__ size_t sol_eidx(int nb, int h, int n, int H, int N) {
    return ((size_t)nb * H + h) * N + n;
}
__device__ __forceinline__ int sol_block_len(int n, int T) {
    int len = T - n * 64;
    return len > 64 ? 64 : len;
}

template<typename InT>
__global__ void sol_pool_kernel(const InT *q, const InT *k, const InT *v,
                                float *kc, float *vc, float *qc,
                                float *block_vmax,
                                int T, int H, int N, int off) {
    __shared__ float svm[SOL_D];
    int n = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (d >= SOL_D) return;
    int len = sol_block_len(n, T);
    float sk = 0.0f, sv = 0.0f, sq = 0.0f, vm = 0.0f;
    for (int r = 0; r < len; ++r) {
        int t = n * 64 + r;
        size_t i = sol_tidx(t, h, d, H);
        sk += lcat_to_f32(k[i]);
        float vv = lcat_to_f32(v[i]);
        sv += vv;
        vm = fmaxf(vm, fabsf(vv));
        if (t >= off) sq += lcat_to_f32(q[i - (size_t)off * H * SOL_D]);
    }
    size_t b = sol_bidx(n, h, d, N);
    kc[b] = sk / (float)len;
    vc[b] = sv;
    qc[b] = sq / (float)len;
    if (block_vmax) {
        svm[d] = vm;
        __syncthreads();
        for (int sh = SOL_D >> 1; sh > 0; sh >>= 1) {
            if (d < sh) svm[d] = fmaxf(svm[d], svm[d + sh]);
            __syncthreads();
        }
        if (d == 0) block_vmax[(size_t)h * (size_t)N + (size_t)n] = svm[0];
    }
}

__global__ void sol_stats_kernel(const float *kc, float *kmean, float *kvar,
                                 const float *block_vmax, float *v_head_scales,
                                 int H, int N) {
    __shared__ float svm[SOL_D];
    int h = blockIdx.x, d = threadIdx.x;
    if (d >= SOL_D) return;
    double sum = 0.0;
    for (int n = 0; n < N; ++n) sum += kc[sol_bidx(n, h, d, N)];
    float mean = (float)(sum / (double)N);
    kmean[(size_t)h * SOL_D + d] = mean;
    double var = 0.0;
    for (int n = 0; n < N; ++n) {
        float x = kc[sol_bidx(n, h, d, N)] - mean;
        var += (double)x * x;
    }
    kvar[(size_t)h * SOL_D + d] = (float)(var / (double)N);
    if (block_vmax && v_head_scales) {
        const float *bv = block_vmax + (size_t)h * (size_t)N;
        float vm = 0.0f;
        for (int n = d; n < N; n += SOL_D) vm = fmaxf(vm, bv[n]);
        svm[d] = vm;
        __syncthreads();
        for (int sh = SOL_D >> 1; sh > 0; sh >>= 1) {
            if (d < sh) svm[d] = fmaxf(svm[d], svm[d + sh]);
            __syncthreads();
        }
        if (d == 0) v_head_scales[h] = fmaxf(svm[0] / 32.0f, 1.0f);
    }
}

__global__ void sol_route_kernel(const float *qc, const float *kc,
                                 const float *kmean, const float *kvar,
                                 float *colmean, float *thr, uint8_t *exact,
                                 int H, int N, float tau, int token_aug,
                                 int s0, int s1, int sq0, int sq1, int q_off) {
    __shared__ float sqc[SOL_D];
    __shared__ float skmean[SOL_D];
    __shared__ float svar_part[SOL_D];
    __shared__ float sbest[SOL_D];
    __shared__ int sidx[SOL_D];
    int nb = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    if ((nb + 1) * 64 <= q_off) {
        /* A-4: leading condition query blocks are never consumed by
         * sol_fa2 / sol_out; zero exact[] cleanly (keeps LCAT_SOL_PROBE valid)
         * and skip all dot products and token_aug passes. */
        size_t e0 = sol_eidx(nb, h, 0, H, N);
        for (int n = tid; n < N; n += (int)blockDim.x) exact[e0 + n] = 0;
        if (tid == 0) thr[(size_t)nb * H + h] = 0.0f;
        return;
    }
    const float log2s = rsqrtf((float)SOL_D) * 1.4426950408889634f;

    /* Cache query centroid and kmean in shared memory (eliminates N*128 global loads). */
    if (tid < SOL_D) {
        float qd = qc[sol_bidx(nb, h, tid, N)];
        sqc[tid] = qd;
        skmean[tid] = kmean[(size_t)h * SOL_D + tid];
        svar_part[tid] = qd * qd * kvar[(size_t)h * SOL_D + tid];
    }
    __syncthreads();
    for (int off = SOL_D / 2; off > 0; off >>= 1) {
        if (tid < off) svar_part[tid] += svar_part[tid + off];
        __syncthreads();
    }
    float t = tau * sqrtf(svar_part[0] * log2s * log2s + 1e-6f);
    if (tid == 0) thr[(size_t)nb * H + h] = t;

    /* M11f: keep the serial accumulation order, fix the transaction count.
     *
     * Every thread walks its own key block's 128 contiguous floats, so the
     * *bytes* fetched are not amplified -- successive d reuse the same 32-byte
     * sector.  What is amplified is the transaction count: at a fixed d the
     * 32 lanes sit 512 bytes apart, so one warp instruction touches 32
     * sectors instead of 1.  Reading through shared memory fixes that without
     * touching the arithmetic: the staging sweep is coalesced, and the dot
     * product still runs one thread per block in exactly the reference order,
     * so colmean and the exact bitmap are bit-identical.
     *
     * Rows are padded from 128 to 132 floats: 132*4 = 528 bytes keeps the
     * float4 staging stores 16-byte aligned, and it spreads the row walk over
     * four banks instead of collapsing 32 threads onto one. */
    #define SOL_KC_GROUP 32
    #define SOL_KC_STRIDE (SOL_D + 4)
    __shared__ float skc[SOL_KC_GROUP * SOL_KC_STRIDE];
    for (int n0 = 0; n0 < N; n0 += SOL_KC_GROUP) {
        const int cnt = (N - n0) < SOL_KC_GROUP ? (N - n0) : SOL_KC_GROUP;
        for (int i = tid; i < cnt * (SOL_D / 4); i += (int)blockDim.x) {
            const int nbk = i >> 5;          /* i / (SOL_D/4) */
            const int d4 = i & 31;           /* i % (SOL_D/4) */
            *reinterpret_cast<float4 *>(skc + nbk * SOL_KC_STRIDE + d4 * 4) =
                *reinterpret_cast<const float4 *>(
                    kc + sol_bidx(n0 + nbk, h, d4 * 4, N));
        }
        __syncthreads();
        if (tid < cnt) {
            const int n = n0 + tid;
            const float *kcp = skc + tid * SOL_KC_STRIDE;
            float dot = 0.0f;
            #pragma unroll 8
            for (int d = 0; d < SOL_D; ++d)
                dot += sqc[d] * (kcp[d] - skmean[d]);
            float s = dot * log2s;
            size_t e = sol_eidx(nb, h, n, H, N);
            colmean[e] = s;
            int diff = nb - n;
            if (diff < 0) diff = -diff;
            int forced = diff <= 1 || (n >= s0 && n < s1) || (nb >= sq0 && nb < sq1);
            exact[e] = (uint8_t)((forced || s > t) ? 1 : 0);
        }
        __syncthreads();
    }
    #undef SOL_KC_GROUP
    #undef SOL_KC_STRIDE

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

/* Pack centered K = (k - kmean[h]) and V into [H, T, 128] BF16 for the
 * Tensor-Core Block-Sparse FlashAttention-2 Sol-Attn kernel. */
__global__ void sol_pack_centered_kv_kernel(const float *__restrict__ dk,
                                            const float *__restrict__ dv,
                                            const float *__restrict__ kmean,
                                            __nv_bfloat16 *__restrict__ dk_bf16,
                                            __nv_bfloat16 *__restrict__ dv_bf16,
                                            int T, int H) {
    int64_t total_vec = (int64_t)T * H * 32;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_vec;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int d4 = (int)(idx & 31);
        int64_t rest = idx >> 5;
        int h = (int)(rest % H);
        int t = (int)(rest / H);
        int64_t dst_off = ((int64_t)h * T + t) * 128 + d4 * 4;
        float4 fk = reinterpret_cast<const float4 *>(dk)[idx];
        float4 fv = reinterpret_cast<const float4 *>(dv)[idx];
        float4 fm = reinterpret_cast<const float4 *>(kmean + (size_t)h * 128)[d4];
        uint2 pk, pv;
        pk.x = fa_pack_bf16x2(fk.x - fm.x, fk.y - fm.y);
        pk.y = fa_pack_bf16x2(fk.z - fm.z, fk.w - fm.w);
        pv.x = fa_pack_bf16x2(fv.x, fv.y);
        pv.y = fa_pack_bf16x2(fv.z, fv.w);
        *reinterpret_cast<uint2 *>(dk_bf16 + dst_off) = pk;
        *reinterpret_cast<uint2 *>(dv_bf16 + dst_off) = pv;
    }
}

/* C-1: pack ONLY centered K = (k_bf16 - kmean[h]) into [H, T, 128] BF16.
 * V stays in-place in [T, H, 128] BF16 and is loaded via strided cp.async,
 * saving 409 MB of scratch VRAM and 818 MB of HBM copy per SOL layer. */
__global__ void sol_pack_centered_kv_bf16_kernel(
    const __nv_bfloat16 *__restrict__ dk,
    const __nv_bfloat16 *__restrict__ dv,
    const float *__restrict__ kmean,
    __nv_bfloat16 *__restrict__ dk_bf16,
    __nv_bfloat16 *__restrict__ dv_bf16,
    int T, int H) {
    int64_t total_vec = (int64_t)T * H * 32; /* 128 / 4 */
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_vec;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int d4 = (int)(idx & 31);
        int64_t rest = idx >> 5;
        int h = (int)(rest % H);
        int t = (int)(rest / H);
        int64_t dst_off = ((int64_t)h * T + t) * 128 + d4 * 4;
        uint2 rawk = reinterpret_cast<const uint2 *>(dk)[idx];
        uint2 rawv = reinterpret_cast<const uint2 *>(dv)[idx];
        float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&rawk.x));
        float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&rawk.y));
        float4 fm = *reinterpret_cast<const float4 *>(kmean + (size_t)h * 128 + d4 * 4);
        uint2 pk;
        pk.x = fa_pack_bf16x2(k01.x - fm.x, k01.y - fm.y);
        pk.y = fa_pack_bf16x2(k23.x - fm.z, k23.y - fm.w);
        *reinterpret_cast<uint2 *>(dk_bf16 + dst_off) = pk;
        *reinterpret_cast<uint2 *>(dv_bf16 + dst_off) = rawv;
    }
}

__device__ __forceinline__ int sol_next_exact(const uint8_t *ex_row, int start, int N) {
    for (int n = start; n < N; ++n) {
        if (ex_row[n]) return n;
    }
    return N;
}

/* SM89 Tensor-Core Block-Sparse FlashAttention-2 for Sol-Attn (BR=BC=64, HD=128).
 * IO_BF16=false: legacy F32 Q/O + packed [H,T,128] K and V.
 * IO_BF16=true:  native BF16 Q/O + packed centered K + strided [T,H,128] BF16 V. */
template<bool IO_BF16>
__global__ __launch_bounds__(128, 3)
void sol_fa2_bf16_d128_kernel(const void *__restrict__ dq_v,
                              const __nv_bfloat16 *__restrict__ dk_bf16,
                              const __nv_bfloat16 *__restrict__ dv_bf16,
                              const float *__restrict__ vc,
                              const float *__restrict__ colmean,
                              const uint8_t *__restrict__ exact,
                              void *__restrict__ dout_v,
                              int T, int H, int N, int off) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(128) __nv_bfloat16 sK[64 * 128];
    __shared__ __align__(128) __nv_bfloat16 sV[64 * 128];
    __shared__ float s_vpool[128];
    __shared__ float s_red[128];
    __shared__ float s_w[128];
    __shared__ uint8_t s_ex[128];
    __shared__ uint16_t s_ex_list[1024];
    __shared__ float s_mpool;
    __shared__ float s_lpool;
    __shared__ int s_n_exact;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int nb = blockIdx.x;
    const int h = blockIdx.y;
    /* A-4: skip entire leading condition blocks whose rows are all < off.
     * On Segment 1 (cond_kv=7800) this skips 15.6% of all CTAs immediately. */
    if ((nb + 1) * 64 <= off) return;

    const int q_base = nb * 64 + warp * 16;
    const int row0 = q_base + g;
    const int row1 = q_base + g + 8;

    const size_t e_base = ((size_t)nb * H + h) * N;
    const uint8_t *ex_row = exact + e_base;
    const float *cm_row = colmean + e_base;

    /* 1. Compute shared pooled contribution from all non-exact key blocks
     *    (coalesced 128-wide parallel exp2f + head-contiguous vc) and build
     *    compact exact-block index list s_ex_list for O(1) MMA loop indexing. */
    float local_m = -INFINITY;
    for (int n = tid; n < N; n += 128) {
        if (!ex_row[n]) {
            float s = cm_row[n];
            if (s > local_m) local_m = s;
        }
    }
    s_red[tid] = local_m;
    __syncthreads();
    for (int sh = 64; sh > 0; sh >>= 1) {
        if (tid < sh && s_red[tid + sh] > s_red[tid]) s_red[tid] = s_red[tid + sh];
        __syncthreads();
    }
    const float mpool = s_red[0];
    if (tid == 0) { s_mpool = mpool; s_n_exact = 0; }
    __syncthreads();

    const int use_compact = (N <= 1024);
    const float *vc_h = vc + (size_t)h * (size_t)N * SOL_D;
    float l_acc_p = 0.0f;
    float v_acc_p = 0.0f;
    for (int n0 = 0; n0 < N; n0 += 128) {
        const int cnt = (N - n0) < 128 ? (N - n0) : 128;
        const int n = n0 + tid;
        uint8_t ex = (tid < cnt) ? ex_row[n] : 1u;
        s_ex[tid] = ex;
        s_w[tid] = (!ex && mpool > -1e30f) ? exp2f(cm_row[n] - mpool) : 0.0f;
        __syncthreads();
        if (use_compact && tid == 0) {
            int ne = s_n_exact;
            for (int i = 0; i < cnt; ++i)
                if (s_ex[i]) s_ex_list[ne++] = (uint16_t)(n0 + i);
            s_n_exact = ne;
        }
        if (mpool > -1e30f) {
            for (int i = 0; i < cnt; ++i) {
                float w = s_w[i];
                if (w > 0.0f) {
                    int ni = n0 + i;
                    l_acc_p += w * (float)sol_block_len(ni, T);
                    v_acc_p += w * vc_h[(size_t)ni * SOL_D + tid];
                }
            }
        }
        __syncthreads();
    }
    s_vpool[tid] = v_acc_p;
    if (tid == 0) s_lpool = l_acc_p;
    __syncthreads();

    const __nv_bfloat16 *k_head = dk_bf16 + (int64_t)h * T * 128;
    const __nv_bfloat16 *v_head = dv_bf16 + (int64_t)h * T * 128;

    const int n_exact = s_n_exact;
    int ei = 0;
    int cur_n = use_compact ? (ei < n_exact ? (int)s_ex_list[0] : N)
                            : sol_next_exact(ex_row, 0, N);
    if (cur_n < N) {
        fa_load_tile_async(sK, k_head, cur_n * 64, T, tid);
    }

    /* 2. Load Q into BF16 registers and seed (m, l, O) with the pooled term. */
    uint32_t q_reg[8][4];
    if constexpr (IO_BF16) {
        const __nv_bfloat16 *dq = (const __nv_bfloat16 *)dq_v;
        const __nv_bfloat16 *q0_ptr = (row0 >= off && row0 < T)
            ? (dq + ((int64_t)(row0 - off) * H + h) * 128) : nullptr;
        const __nv_bfloat16 *q1_ptr = (row1 >= off && row1 < T)
            ? (dq + ((int64_t)(row1 - off) * H + h) * 128) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int col0 = ks * 16 + c * 2;
            int col1 = col0 + 8;
            if (q0_ptr) {
                q_reg[ks][0] = *reinterpret_cast<const uint32_t *>(q0_ptr + col0);
                q_reg[ks][2] = *reinterpret_cast<const uint32_t *>(q0_ptr + col1);
            } else {
                q_reg[ks][0] = 0u; q_reg[ks][2] = 0u;
            }
            if (q1_ptr) {
                q_reg[ks][1] = *reinterpret_cast<const uint32_t *>(q1_ptr + col0);
                q_reg[ks][3] = *reinterpret_cast<const uint32_t *>(q1_ptr + col1);
            } else {
                q_reg[ks][1] = 0u; q_reg[ks][3] = 0u;
            }
        }
    } else {
        const float *dq = (const float *)dq_v;
        const float *q0_ptr = (row0 >= off && row0 < T)
            ? (dq + ((int64_t)(row0 - off) * H + h) * 128) : nullptr;
        const float *q1_ptr = (row1 >= off && row1 < T)
            ? (dq + ((int64_t)(row1 - off) * H + h) * 128) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int col0 = ks * 16 + c * 2;
            int col1 = col0 + 8;
            if (q0_ptr) {
                float2 v0 = *reinterpret_cast<const float2 *>(q0_ptr + col0);
                float2 v1 = *reinterpret_cast<const float2 *>(q0_ptr + col1);
                q_reg[ks][0] = fa_pack_bf16x2(v0.x, v0.y);
                q_reg[ks][2] = fa_pack_bf16x2(v1.x, v1.y);
            } else {
                q_reg[ks][0] = 0u; q_reg[ks][2] = 0u;
            }
            if (q1_ptr) {
                float2 v0 = *reinterpret_cast<const float2 *>(q1_ptr + col0);
                float2 v1 = *reinterpret_cast<const float2 *>(q1_ptr + col1);
                q_reg[ks][1] = fa_pack_bf16x2(v0.x, v0.y);
                q_reg[ks][3] = fa_pack_bf16x2(v1.x, v1.y);
            } else {
                q_reg[ks][1] = 0u; q_reg[ks][3] = 0u;
            }
        }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        float vp0 = s_vpool[nt * 8 + c * 2];
        float vp1 = s_vpool[nt * 8 + c * 2 + 1];
        o_acc[nt][0] = vp0; o_acc[nt][1] = vp1;
        o_acc[nt][2] = vp0; o_acc[nt][3] = vp1;
    }
    float m0 = s_mpool, m1 = s_mpool;
    float l0 = s_lpool, l1 = s_lpool;

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    const int ld_sub = lane >> 3;
    const int ld_rin = lane & 7;

    /* 3. Pipelined Tensor-Core FlashAttention-2 over exact key blocks only. */
    while (cur_n < N) {
        const int k_base = cur_n * 64;
        fa_cp_async_wait_all();
        __syncthreads();

        fa_load_tile_async(sV, v_head, k_base, T, tid);

        float s_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k_col = ks * 16 + ((ld_sub & 1) << 3);
            #pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                const int s_row = nt2 * 16 + ((ld_sub >> 1) << 3) + ld_rin;
                uint32_t b0, b1, b2, b3;
                fa_ldmatrix_x4(b0, b1, b2, b3, &sK[fa_swizzle(s_row, k_col)]);
                fa_mma_m16n8k16_bf16(
                    s_acc[nt2 * 2][0], s_acc[nt2 * 2][1],
                    s_acc[nt2 * 2][2], s_acc[nt2 * 2][3],
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    b0, b1,
                    s_acc[nt2 * 2][0], s_acc[nt2 * 2][1],
                    s_acc[nt2 * 2][2], s_acc[nt2 * 2][3]);
                fa_mma_m16n8k16_bf16(
                    s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                    s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3],
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    b2, b3,
                    s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                    s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3]);
            }
        }

        const int need_mask = (k_base + 64 > T);
        float rm0 = -INFINITY, rm1 = -INFINITY;
        if (!need_mask) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_acc[nt][0] *= scale_log2; s_acc[nt][1] *= scale_log2;
                s_acc[nt][2] *= scale_log2; s_acc[nt][3] *= scale_log2;
                rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col0 = k_base + nt * 8 + c * 2;
                int col1 = col0 + 1;
                s_acc[nt][0] = (col0 < T) ? (s_acc[nt][0] * scale_log2) : -INFINITY;
                s_acc[nt][1] = (col1 < T) ? (s_acc[nt][1] * scale_log2) : -INFINITY;
                s_acc[nt][2] = (col0 < T) ? (s_acc[nt][2] * scale_log2) : -INFINITY;
                s_acc[nt][3] = (col1 < T) ? (s_acc[nt][3] * scale_log2) : -INFINITY;
                rm0 = fmaxf(rm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

        if (rm0 > -1e30f) {
            float m0_new = fmaxf(m0, rm0);
            float corr0 = (m0 > -1e30f) ? exp2f(m0 - m0_new) : 0.0f;
            l0 *= corr0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                o_acc[d][0] *= corr0;
                o_acc[d][1] *= corr0;
            }
            m0 = m0_new;
        }
        if (rm1 > -1e30f) {
            float m1_new = fmaxf(m1, rm1);
            float corr1 = (m1 > -1e30f) ? exp2f(m1 - m1_new) : 0.0f;
            l1 *= corr1;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                o_acc[d][2] *= corr1;
                o_acc[d][3] *= corr1;
            }
            m1 = m1_new;
        }

        uint32_t p_reg[4][4];
        float rl0 = 0.0f, rl1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float p00 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks][0] - m0) : 0.0f;
            float p01 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks][1] - m0) : 0.0f;
            float p02 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks + 1][0] - m0) : 0.0f;
            float p03 = (m0 > -1e30f) ? exp2f(s_acc[2 * ks + 1][1] - m0) : 0.0f;
            float p10 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks][2] - m1) : 0.0f;
            float p11 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks][3] - m1) : 0.0f;
            float p12 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks + 1][2] - m1) : 0.0f;
            float p13 = (m1 > -1e30f) ? exp2f(s_acc[2 * ks + 1][3] - m1) : 0.0f;
            rl0 += (p00 + p01) + (p02 + p03);
            rl1 += (p10 + p11) + (p12 + p13);
            p_reg[ks][0] = fa_pack_bf16x2(p00, p01);
            p_reg[ks][1] = fa_pack_bf16x2(p10, p11);
            p_reg[ks][2] = fa_pack_bf16x2(p02, p03);
            p_reg[ks][3] = fa_pack_bf16x2(p12, p13);
        }
        rl0 += __shfl_xor_sync(0xffffffff, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffff, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffff, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffff, rl1, 2);
        l0 += rl0;
        l1 += rl1;

        ++ei;
        int nxt_n = use_compact ? (ei < n_exact ? (int)s_ex_list[ei] : N)
                                : sol_next_exact(ex_row, cur_n + 1, N);
        fa_cp_async_wait_all();
        __syncthreads();

        if (nxt_n < N) {
            fa_load_tile_async(sK, k_head, nxt_n * 64, T, tid);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int v_row = ks * 16 + ((ld_sub & 1) << 3) + ld_rin;
            #pragma unroll
            for (int nt2 = 0; nt2 < 8; ++nt2) {
                const int v_col = nt2 * 16 + ((ld_sub >> 1) << 3);
                uint32_t b0, b1, b2, b3;
                fa_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[fa_swizzle(v_row, v_col)]);
                fa_mma_m16n8k16_bf16(
                    o_acc[nt2 * 2][0], o_acc[nt2 * 2][1],
                    o_acc[nt2 * 2][2], o_acc[nt2 * 2][3],
                    p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                    b0, b1,
                    o_acc[nt2 * 2][0], o_acc[nt2 * 2][1],
                    o_acc[nt2 * 2][2], o_acc[nt2 * 2][3]);
                fa_mma_m16n8k16_bf16(
                    o_acc[nt2 * 2 + 1][0], o_acc[nt2 * 2 + 1][1],
                    o_acc[nt2 * 2 + 1][2], o_acc[nt2 * 2 + 1][3],
                    p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                    b2, b3,
                    o_acc[nt2 * 2 + 1][0], o_acc[nt2 * 2 + 1][1],
                    o_acc[nt2 * 2 + 1][2], o_acc[nt2 * 2 + 1][3]);
            }
        }
        cur_n = nxt_n;
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (row0 >= off && row0 < T) {
        int64_t off0 = ((int64_t)(row0 - off) * H + h) * 128;
        if constexpr (IO_BF16) {
            __nv_bfloat16 *o0 = (__nv_bfloat16 *)dout_v + off0;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int col = nt * 8 + c * 2;
                *reinterpret_cast<uint32_t *>(o0 + col) =
                    fa_pack_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            }
        } else {
            float *o0 = (float *)dout_v + off0;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int col = nt * 8 + c * 2;
                float2 v = make_float2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
                *reinterpret_cast<float2 *>(o0 + col) = v;
            }
        }
    }
    if (row1 >= off && row1 < T) {
        int64_t off1 = ((int64_t)(row1 - off) * H + h) * 128;
        if constexpr (IO_BF16) {
            __nv_bfloat16 *o1 = (__nv_bfloat16 *)dout_v + off1;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int col = nt * 8 + c * 2;
                *reinterpret_cast<uint32_t *>(o1 + col) =
                    fa_pack_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            }
        } else {
            float *o1 = (float *)dout_v + off1;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int col = nt * 8 + c * 2;
                float2 v = make_float2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
                *reinterpret_cast<float2 *>(o1 + col) = v;
            }
        }
    }
#endif
}

/* D-1: SM89 SageAttention2 Block-Sparse Sol-Attn (HD=128, BR=BC=64):
 *   - Compact s_ex_list + 128-wide parallel pooled exp2f + head-contiguous vc
 *   - Smooth-K INT8 Q @ K^T via mma.sync.m16n8k32.s8 (660 TOPS on RTX 4090)
 *   - FP16 P @ FP16 V via mma.sync.m16n8k16.f16.f16 (330 TFLOPS) per tile +
 *     FP32 outer online-softmax accumulation. */
template<bool IO_BF16>
__global__ __launch_bounds__(128, 3)
void sol_fa2_sage_d128_kernel(const void *__restrict__ dq_v,
                              const int8_t *__restrict__ dk_i8,
                              const __half *__restrict__ dv_f16,
                              const float *__restrict__ k_scales,
                              const float *__restrict__ v_scales,
                              const float *__restrict__ vc,
                              const float *__restrict__ colmean,
                              const uint8_t *__restrict__ exact,
                              void *__restrict__ dout_v,
                              int T, int H, int N, int off) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(128) int8_t sK[64 * 128];
    __shared__ __align__(128) __half sV[64 * 128];
    __shared__ float s_vpool[128];
    __shared__ float s_red[128];
    __shared__ float s_w[128];
    __shared__ uint8_t s_ex[128];
    __shared__ uint16_t s_ex_list[1024];
    __shared__ float s_mpool;
    __shared__ float s_lpool;
    __shared__ int s_n_exact;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int nb = blockIdx.x;
    const int h = blockIdx.y;
    if ((nb + 1) * 64 <= off) return;

    const int q_base = nb * 64 + warp * 16;
    const int row0 = q_base + g;
    const int row1 = q_base + g + 8;

    const size_t e_base = ((size_t)nb * H + h) * N;
    const uint8_t *ex_row = exact + e_base;
    const float *cm_row = colmean + e_base;

    float local_m = -INFINITY;
    for (int n = tid; n < N; n += 128) {
        if (!ex_row[n]) {
            float s = cm_row[n];
            if (s > local_m) local_m = s;
        }
    }
    s_red[tid] = local_m;
    __syncthreads();
    for (int sh = 64; sh > 0; sh >>= 1) {
        if (tid < sh && s_red[tid + sh] > s_red[tid]) s_red[tid] = s_red[tid + sh];
        __syncthreads();
    }
    const float mpool = s_red[0];
    if (tid == 0) { s_mpool = mpool; s_n_exact = 0; }
    __syncthreads();

    const int use_compact = (N <= 1024);
    const float *vc_h = vc + (size_t)h * (size_t)N * SOL_D;
    float l_acc_p = 0.0f;
    float v_acc_p = 0.0f;
    for (int n0 = 0; n0 < N; n0 += 128) {
        const int cnt = (N - n0) < 128 ? (N - n0) : 128;
        const int n = n0 + tid;
        uint8_t ex = (tid < cnt) ? ex_row[n] : 1u;
        s_ex[tid] = ex;
        s_w[tid] = (!ex && mpool > -1e30f) ? exp2f(cm_row[n] - mpool) : 0.0f;
        __syncthreads();
        if (use_compact && tid == 0) {
            int ne = s_n_exact;
            for (int i = 0; i < cnt; ++i)
                if (s_ex[i]) s_ex_list[ne++] = (uint16_t)(n0 + i);
            s_n_exact = ne;
        }
        if (mpool > -1e30f) {
            for (int i = 0; i < cnt; ++i) {
                float w = s_w[i];
                if (w > 0.0f) {
                    int ni = n0 + i;
                    l_acc_p += w * (float)sol_block_len(ni, T);
                    v_acc_p += w * vc_h[(size_t)ni * SOL_D + tid];
                }
            }
        }
        __syncthreads();
    }
    s_vpool[tid] = v_acc_p;
    if (tid == 0) s_lpool = l_acc_p;
    __syncthreads();

    const int8_t *k_head = dk_i8 + (int64_t)h * T * 128;
    const __half *v_head = dv_f16 + (int64_t)h * T * 128;
    const float *ks_head = k_scales + (int64_t)h * N;
    const float vsc = v_scales[h];
    const float inv_vsc = 1.0f / vsc;

    const int n_exact = s_n_exact;
    int ei = 0;
    int cur_n = use_compact ? (ei < n_exact ? (int)s_ex_list[0] : N)
                            : sol_next_exact(ex_row, 0, N);
    if (cur_n < N) {
        fa_load_tile_i8_async(sK, k_head, cur_n * 64, T, tid);
    }

    /* Load Q and quantize per-row to INT8 in registers. */
    float q0_buf[4][8], q1_buf[4][8];
    float qmax0 = 0.0f, qmax1 = 0.0f;
    if constexpr (IO_BF16) {
        const __nv_bfloat16 *dq = (const __nv_bfloat16 *)dq_v;
        const __nv_bfloat16 *q0p = (row0 >= off && row0 < T)
            ? (dq + ((int64_t)(row0 - off) * H + h) * 128) : nullptr;
        const __nv_bfloat16 *q1p = (row1 >= off && row1 < T)
            ? (dq + ((int64_t)(row1 - off) * H + h) * 128) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int col0 = ks * 32 + c * 4;
            int col1 = col0 + 16;
            if (q0p) {
                uint2 r0 = *reinterpret_cast<const uint2 *>(q0p + col0);
                uint2 r1 = *reinterpret_cast<const uint2 *>(q0p + col1);
                float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r0.x));
                float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r0.y));
                float2 c2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r1.x));
                float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r1.y));
                q0_buf[ks][0] = a.x; q0_buf[ks][1] = a.y; q0_buf[ks][2] = b2.x; q0_buf[ks][3] = b2.y;
                q0_buf[ks][4] = c2.x; q0_buf[ks][5] = c2.y; q0_buf[ks][6] = d2.x; q0_buf[ks][7] = d2.y;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) q0_buf[ks][j] = 0.0f;
            }
            if (q1p) {
                uint2 r0 = *reinterpret_cast<const uint2 *>(q1p + col0);
                uint2 r1 = *reinterpret_cast<const uint2 *>(q1p + col1);
                float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r0.x));
                float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r0.y));
                float2 c2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r1.x));
                float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r1.y));
                q1_buf[ks][0] = a.x; q1_buf[ks][1] = a.y; q1_buf[ks][2] = b2.x; q1_buf[ks][3] = b2.y;
                q1_buf[ks][4] = c2.x; q1_buf[ks][5] = c2.y; q1_buf[ks][6] = d2.x; q1_buf[ks][7] = d2.y;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) q1_buf[ks][j] = 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                qmax0 = fmaxf(qmax0, fabsf(q0_buf[ks][j]));
                qmax1 = fmaxf(qmax1, fabsf(q1_buf[ks][j]));
            }
        }
    } else {
        const float *dq = (const float *)dq_v;
        const float *q0p = (row0 >= off && row0 < T)
            ? (dq + ((int64_t)(row0 - off) * H + h) * 128) : nullptr;
        const float *q1p = (row1 >= off && row1 < T)
            ? (dq + ((int64_t)(row1 - off) * H + h) * 128) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int col0 = ks * 32 + c * 4;
            int col1 = col0 + 16;
            if (q0p) {
                float4 a = *reinterpret_cast<const float4 *>(q0p + col0);
                float4 b2 = *reinterpret_cast<const float4 *>(q0p + col1);
                q0_buf[ks][0] = a.x; q0_buf[ks][1] = a.y; q0_buf[ks][2] = a.z; q0_buf[ks][3] = a.w;
                q0_buf[ks][4] = b2.x; q0_buf[ks][5] = b2.y; q0_buf[ks][6] = b2.z; q0_buf[ks][7] = b2.w;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) q0_buf[ks][j] = 0.0f;
            }
            if (q1p) {
                float4 a = *reinterpret_cast<const float4 *>(q1p + col0);
                float4 b2 = *reinterpret_cast<const float4 *>(q1p + col1);
                q1_buf[ks][0] = a.x; q1_buf[ks][1] = a.y; q1_buf[ks][2] = a.z; q1_buf[ks][3] = a.w;
                q1_buf[ks][4] = b2.x; q1_buf[ks][5] = b2.y; q1_buf[ks][6] = b2.z; q1_buf[ks][7] = b2.w;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) q1_buf[ks][j] = 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                qmax0 = fmaxf(qmax0, fabsf(q0_buf[ks][j]));
                qmax1 = fmaxf(qmax1, fabsf(q1_buf[ks][j]));
            }
        }
    }
    qmax0 = fmaxf(qmax0, __shfl_xor_sync(0xffffffff, qmax0, 1));
    qmax0 = fmaxf(qmax0, __shfl_xor_sync(0xffffffff, qmax0, 2));
    qmax1 = fmaxf(qmax1, __shfl_xor_sync(0xffffffff, qmax1, 1));
    qmax1 = fmaxf(qmax1, __shfl_xor_sync(0xffffffff, qmax1, 2));
    const float qs0 = fmaxf(qmax0 / 127.0f, 1e-30f);
    const float qs1 = fmaxf(qmax1 / 127.0f, 1e-30f);
    const float inv_qs0 = 1.0f / qs0;
    const float inv_qs1 = 1.0f / qs1;
    uint32_t q_reg[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        q_reg[ks][0] = fa_quant_i8_pack4(q0_buf[ks][0], q0_buf[ks][1], q0_buf[ks][2], q0_buf[ks][3], inv_qs0);
        q_reg[ks][1] = fa_quant_i8_pack4(q1_buf[ks][0], q1_buf[ks][1], q1_buf[ks][2], q1_buf[ks][3], inv_qs1);
        q_reg[ks][2] = fa_quant_i8_pack4(q0_buf[ks][4], q0_buf[ks][5], q0_buf[ks][6], q0_buf[ks][7], inv_qs0);
        q_reg[ks][3] = fa_quant_i8_pack4(q1_buf[ks][4], q1_buf[ks][5], q1_buf[ks][6], q1_buf[ks][7], inv_qs1);
    }

    /* Seed FP32 o_acc[16][4] with pooled V / vsc (exact FP32 outer accum). */
    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        float vp0 = s_vpool[nt * 8 + c * 2] * inv_vsc;
        float vp1 = s_vpool[nt * 8 + c * 2 + 1] * inv_vsc;
        o_acc[nt][0] = vp0; o_acc[nt][1] = vp1;
        o_acc[nt][2] = vp0; o_acc[nt][3] = vp1;
    }
    float m0 = s_mpool, m1 = s_mpool;
    float l0 = s_lpool, l1 = s_lpool;

    const float scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
    const float qs0_log2 = qs0 * scale_log2;
    const float qs1_log2 = qs1 * scale_log2;
    const int ld_sub = lane >> 3;
    const int ld_rin = lane & 7;

    while (cur_n < N) {
        const int k_base = cur_n * 64;
        fa_cp_async_wait_all();
        __syncthreads();

        fa_load_tile_f16_async(sV, v_head, k_base, T, tid);

        union { int32_t i[8][4]; float f[8][4]; } s_u;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_u.i[nt][0] = 0; s_u.i[nt][1] = 0;
            s_u.i[nt][2] = 0; s_u.i[nt][3] = 0;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_col_b = ks * 32 + ((ld_sub & 1) << 4);
            #pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                const int s_row = nt2 * 16 + ((ld_sub >> 1) << 3) + ld_rin;
                uint32_t b0, b1, b2, b3;
                fa_ldmatrix_x4(b0, b1, b2, b3, &sK[fa_swizzle_i8(s_row, k_col_b)]);
                fa_mma_m16n8k32_s8(
                    s_u.i[nt2 * 2][0], s_u.i[nt2 * 2][1],
                    s_u.i[nt2 * 2][2], s_u.i[nt2 * 2][3],
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    b0, b1,
                    s_u.i[nt2 * 2][0], s_u.i[nt2 * 2][1],
                    s_u.i[nt2 * 2][2], s_u.i[nt2 * 2][3]);
                fa_mma_m16n8k32_s8(
                    s_u.i[nt2 * 2 + 1][0], s_u.i[nt2 * 2 + 1][1],
                    s_u.i[nt2 * 2 + 1][2], s_u.i[nt2 * 2 + 1][3],
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    b2, b3,
                    s_u.i[nt2 * 2 + 1][0], s_u.i[nt2 * 2 + 1][1],
                    s_u.i[nt2 * 2 + 1][2], s_u.i[nt2 * 2 + 1][3]);
            }
        }

        const float ksc = __ldg(ks_head + cur_n);
        const float sc0 = qs0_log2 * ksc;
        const float sc1 = qs1_log2 * ksc;
        const int need_mask = (k_base + 64 > T);
        float rm0 = -INFINITY, rm1 = -INFINITY;
        if (!need_mask) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float f0 = (float)s_u.i[nt][0] * sc0;
                float f1 = (float)s_u.i[nt][1] * sc0;
                float f2 = (float)s_u.i[nt][2] * sc1;
                float f3 = (float)s_u.i[nt][3] * sc1;
                s_u.f[nt][0] = f0; s_u.f[nt][1] = f1;
                s_u.f[nt][2] = f2; s_u.f[nt][3] = f3;
                rm0 = fmaxf(rm0, fmaxf(f0, f1));
                rm1 = fmaxf(rm1, fmaxf(f2, f3));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col0 = k_base + nt * 8 + c * 2;
                int col1 = col0 + 1;
                float f0 = (col0 < T) ? ((float)s_u.i[nt][0] * sc0) : -INFINITY;
                float f1 = (col1 < T) ? ((float)s_u.i[nt][1] * sc0) : -INFINITY;
                float f2 = (col0 < T) ? ((float)s_u.i[nt][2] * sc1) : -INFINITY;
                float f3 = (col1 < T) ? ((float)s_u.i[nt][3] * sc1) : -INFINITY;
                s_u.f[nt][0] = f0; s_u.f[nt][1] = f1;
                s_u.f[nt][2] = f2; s_u.f[nt][3] = f3;
                rm0 = fmaxf(rm0, fmaxf(f0, f1));
                rm1 = fmaxf(rm1, fmaxf(f2, f3));
            }
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

        if (rm0 > -1e30f) {
            float m0_new = fmaxf(m0, rm0);
            if (m0_new != m0) {
                float corr0 = (m0 > -1e30f) ? exp2f(m0 - m0_new) : 0.0f;
                l0 *= corr0;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    o_acc[d][0] *= corr0;
                    o_acc[d][1] *= corr0;
                }
                m0 = m0_new;
            }
        }
        if (rm1 > -1e30f) {
            float m1_new = fmaxf(m1, rm1);
            if (m1_new != m1) {
                float corr1 = (m1 > -1e30f) ? exp2f(m1 - m1_new) : 0.0f;
                l1 *= corr1;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    o_acc[d][2] *= corr1;
                    o_acc[d][3] *= corr1;
                }
                m1 = m1_new;
            }
        }

        uint32_t p_reg[4][4];
        float rl0 = 0.0f, rl1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float p00 = (m0 > -1e30f) ? exp2f(s_u.f[2 * ks][0] - m0) : 0.0f;
            float p01 = (m0 > -1e30f) ? exp2f(s_u.f[2 * ks][1] - m0) : 0.0f;
            float p02 = (m0 > -1e30f) ? exp2f(s_u.f[2 * ks + 1][0] - m0) : 0.0f;
            float p03 = (m0 > -1e30f) ? exp2f(s_u.f[2 * ks + 1][1] - m0) : 0.0f;
            float p10 = (m1 > -1e30f) ? exp2f(s_u.f[2 * ks][2] - m1) : 0.0f;
            float p11 = (m1 > -1e30f) ? exp2f(s_u.f[2 * ks][3] - m1) : 0.0f;
            float p12 = (m1 > -1e30f) ? exp2f(s_u.f[2 * ks + 1][2] - m1) : 0.0f;
            float p13 = (m1 > -1e30f) ? exp2f(s_u.f[2 * ks + 1][3] - m1) : 0.0f;
            rl0 += (p00 + p01) + (p02 + p03);
            rl1 += (p10 + p11) + (p12 + p13);
            p_reg[ks][0] = fa_pack_f16x2(p00, p01);
            p_reg[ks][1] = fa_pack_f16x2(p10, p11);
            p_reg[ks][2] = fa_pack_f16x2(p02, p03);
            p_reg[ks][3] = fa_pack_f16x2(p12, p13);
        }
        rl0 += __shfl_xor_sync(0xffffffff, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffff, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffff, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffff, rl1, 2);
        l0 += rl0;
        l1 += rl1;

        ++ei;
        int nxt_n = use_compact ? (ei < n_exact ? (int)s_ex_list[ei] : N)
                                : sol_next_exact(ex_row, cur_n + 1, N);
        fa_cp_async_wait_all();
        __syncthreads();

        if (nxt_n < N) {
            fa_load_tile_i8_async(sK, k_head, nxt_n * 64, T, tid);
        }

        #pragma unroll
        for (int nt2 = 0; nt2 < 8; ++nt2) {
            const int v_col = nt2 * 16 + ((ld_sub >> 1) << 3);
            uint32_t ot00 = 0u, ot01 = 0u, ot10 = 0u, ot11 = 0u;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int v_row = ks * 16 + ((ld_sub & 1) << 3) + ld_rin;
                uint32_t b0, b1, b2, b3;
                fa_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[fa_swizzle(v_row, v_col)]);
                fa_mma_m16n8k16_f16_f16(
                    ot00, ot01,
                    p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                    b0, b1, ot00, ot01);
                fa_mma_m16n8k16_f16_f16(
                    ot10, ot11,
                    p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                    b2, b3, ot10, ot11);
            }
            float2 f00 = __half22float2(*reinterpret_cast<const __half2 *>(&ot00));
            float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&ot01));
            float2 f10 = __half22float2(*reinterpret_cast<const __half2 *>(&ot10));
            float2 f11 = __half22float2(*reinterpret_cast<const __half2 *>(&ot11));
            o_acc[nt2 * 2][0]     += f00.x; o_acc[nt2 * 2][1]     += f00.y;
            o_acc[nt2 * 2][2]     += f01.x; o_acc[nt2 * 2][3]     += f01.y;
            o_acc[nt2 * 2 + 1][0] += f10.x; o_acc[nt2 * 2 + 1][1] += f10.y;
            o_acc[nt2 * 2 + 1][2] += f11.x; o_acc[nt2 * 2 + 1][3] += f11.y;
        }
        cur_n = nxt_n;
    }

    const float inv0 = (l0 > 0.0f) ? (vsc / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (vsc / l1) : 0.0f;
    if (row0 >= off && row0 < T) {
        int64_t off0 = ((int64_t)(row0 - off) * H + h) * 128;
        if constexpr (IO_BF16) {
            __nv_bfloat16 *o0 = (__nv_bfloat16 *)dout_v + off0;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<uint32_t *>(o0 + nt * 8 + c * 2) =
                    fa_pack_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            }
        } else {
            float *o0 = (float *)dout_v + off0;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2 *>(o0 + nt * 8 + c * 2) =
                    make_float2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            }
        }
    }
    if (row1 >= off && row1 < T) {
        int64_t off1 = ((int64_t)(row1 - off) * H + h) * 128;
        if constexpr (IO_BF16) {
            __nv_bfloat16 *o1 = (__nv_bfloat16 *)dout_v + off1;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<uint32_t *>(o1 + nt * 8 + c * 2) =
                    fa_pack_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            }
        } else {
            float *o1 = (float *)dout_v + off1;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                *reinterpret_cast<float2 *>(o1 + nt * 8 + c * 2) =
                    make_float2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            }
        }
    }
#endif
}

__global__ void sol_out_kernel(const float *q, const float *k, const float *v,
                               const float *vc, const float *kmean,
                               const float *colmean, const uint8_t *exact,
                               float *out, int T, int H, int N, int off) {
    __shared__ float scratch[128];
    int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, nb = t / 64;
    /* Cached condition rows are not queries here: the reference layout has
     * zeros there and their output is discarded, so skip the block entirely. */
    if (t < off) return;
    const int qr = t - off;
    const float *qrow = q + sol_tidx(qr, h, 0, H);
    const float log2s = rsqrtf((float)SOL_D) * 1.4426950408889634f;

    float local_max = -INFINITY;
    for (int n = 0; n < N; ++n) {
        if (exact[sol_eidx(nb, h, n, H, N)]) {
            int len = sol_block_len(n, T);
            for (int r = 0; r < len; ++r) {
                int j = n * 64 + r;
                float dot = 0.0f;
                for (int d = 0; d < SOL_D; ++d)
                    dot += qrow[d] *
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
                    dot += qrow[d] *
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
                        dot += qrow[d] *
                               (k[sol_tidx(j, h, d, H)] - kmean[(size_t)h * SOL_D + d]);
                    acc += exp2f(dot * log2s - maxv) * v[sol_tidx(j, h, tid, H)];
                }
            } else {
                acc += exp2f(colmean[sol_eidx(nb, h, n, H, N)] - maxv) *
                       vc[sol_bidx(n, h, tid, N)];
            }
        }
        out[sol_tidx(qr, h, tid, H)] = acc * inv;
    }
}

/* M9h probe: how much of the routing bitmap is exact.  Sol-Attn's cost is
 * linear in this fraction, so it is the number to look at before blaming the
 * kernel -- and it is the only way to tell "the sparse path is slow" from
 * "the routing keeps too much". */
__global__ void sol_count_kernel(const uint8_t *__restrict__ exact, size_t n,
                                 unsigned long long *__restrict__ out) {
    unsigned long long c = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        c += exact[i] ? 1ull : 0ull;
    if (c) atomicAdd(out, c);
}

typedef struct {
    float *kc, *vc, *qc, *kmean, *kvar, *colmean, *thr, *vmax;
    uint8_t *exact;
    unsigned long long *cnt;
    size_t kc_cap, vc_cap, qc_cap, kmean_cap, kvar_cap, colmean_cap, thr_cap,
           vmax_cap, exact_cap, cnt_cap;
} sol_attn_scratch;
static sol_attn_scratch g_sol_sc = {0};

static int sol_tc_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("LCAT_SOL_F32");
        v = !(e && (!strcmp(e, "1") || !strcmp(e, "true")));
    }
    return v;
}

typedef struct {
    __nv_bfloat16 *x_bf16, *h_bf16;
    size_t x_cap, h_bf16_cap;
} lora_bf16_scratch;
static lora_bf16_scratch g_lora_sc = {0};
static void dev_pool_purge_free(void);

void lcat_cuda_release_scratch(void) {
    cudaFree(g_attn_sc.q); cudaFree(g_attn_sc.k); cudaFree(g_attn_sc.v);
    cudaFree(g_attn_sc.p); cudaFree(g_attn_sc.s); cudaFree(g_attn_sc.acc);
    cudaFree(g_attn_sc.m); cudaFree(g_attn_sc.l); cudaFree(g_attn_sc.inv);
    cudaFree(g_attn_sc.sage_ks); cudaFree(g_attn_sc.sage_vs); cudaFree(g_attn_sc.sage_kmean);
    cudaFree(g_attn_sc.sage_pkm); cudaFree(g_attn_sc.sage_pvm);
    memset(&g_attn_sc, 0, sizeof(g_attn_sc));
    cudaFree(g_sol_sc.kc); cudaFree(g_sol_sc.vc); cudaFree(g_sol_sc.qc);
    cudaFree(g_sol_sc.kmean); cudaFree(g_sol_sc.kvar);
    cudaFree(g_sol_sc.colmean); cudaFree(g_sol_sc.thr); cudaFree(g_sol_sc.vmax);
    cudaFree(g_sol_sc.exact);
    cudaFree(g_sol_sc.cnt);
    memset(&g_sol_sc, 0, sizeof(g_sol_sc));
    cudaFree(g_lora_sc.x_bf16); cudaFree(g_lora_sc.h_bf16);
    memset(&g_lora_sc, 0, sizeof(g_lora_sc));
    cudaFree(g_vae_sc.dcol); cudaFree(g_vae_sc.dtmp); cudaFree(g_vae_sc.d_wb);
    cudaFree(g_vae_sc.d_pre); cudaFree(g_vae_sc.d_yb); cudaFree(g_vae_sc.d_ws);
    memset(&g_vae_sc, 0, sizeof(g_vae_sc));
    cudaFree(g_mt_sc.d_x); cudaFree(g_mt_sc.d_col);
    cudaFree(g_mt_sc.d_mm); cudaFree(g_mt_sc.d_out);
    memset(&g_mt_sc, 0, sizeof(g_mt_sc));
    dev_pool_purge_free();
}

static int sol_attn_dev_core(const float *dq, const float *dk, const float *dv,
                             int T, int H, float tau, int token_aug,
                             int sink0, int sink1, int sink_q0, int sink_q1,
                             int off, float *dout) {
    int N = (T + 63) / 64;
    size_t blocks = (size_t)N * H * SOL_D;
    size_t route = (size_t)N * H * N;
    sol_attn_scratch *sc = &g_sol_sc;
    if (!attn_sc_reserve((void **)&sc->kc, &sc->kc_cap, blocks * sizeof(float), "sol kc") ||
        !attn_sc_reserve((void **)&sc->vc, &sc->vc_cap, blocks * sizeof(float), "sol vc") ||
        !attn_sc_reserve((void **)&sc->qc, &sc->qc_cap, blocks * sizeof(float), "sol qc") ||
        !attn_sc_reserve((void **)&sc->kmean, &sc->kmean_cap, (size_t)H * SOL_D * sizeof(float), "sol kmean") ||
        !attn_sc_reserve((void **)&sc->kvar, &sc->kvar_cap, (size_t)H * SOL_D * sizeof(float), "sol kvar") ||
        !attn_sc_reserve((void **)&sc->colmean, &sc->colmean_cap, route * sizeof(float), "sol colmean") ||
        !attn_sc_reserve((void **)&sc->thr, &sc->thr_cap, (size_t)N * H * sizeof(float), "sol thr") ||
        !attn_sc_reserve((void **)&sc->exact, &sc->exact_cap, route, "sol exact"))
        return 0;

    const int use_sage = (sol_tc_enabled() && H <= 65535 && attn_sage_enabled(T));
    attn_tc_scratch *asc = &g_attn_sc;
    if (use_sage) {
        if (!attn_sc_reserve((void **)&sc->vmax, &sc->vmax_cap, (size_t)H * (size_t)N * sizeof(float), "sol vmax") ||
            !attn_sc_reserve((void **)&asc->sage_vs, &asc->sage_vs_cap, (size_t)H * sizeof(float), "sol sage vs"))
            return 0;
    }

    const int sol_prof = getenv("LCAT_SOL_PROF") != NULL;
    double sp0 = sol_prof ? lcat_now_ms() : 0.0, sp1 = 0.0;
    sol_pool_kernel<float><<<dim3(N, H), SOL_D>>>(dq, dk, dv, sc->kc, sc->vc, sc->qc,
                                                  use_sage ? sc->vmax : NULL, T, H, N, off);
    sol_stats_kernel<<<H, SOL_D>>>(sc->kc, sc->kmean, sc->kvar,
                                   use_sage ? sc->vmax : NULL,
                                   use_sage ? asc->sage_vs : NULL, H, N);
    sol_route_kernel<<<dim3(N, H), SOL_D>>>(sc->qc, sc->kc, sc->kmean, sc->kvar,
        sc->colmean, sc->thr, sc->exact, H, N, tau, token_aug,
        sink0, sink1, sink_q0, sink_q1, off);
    if (sol_prof) { lcat_cuda_dev_sync(); sp1 = lcat_now_ms();
                    fprintf(stderr, "sol-prof pool+route %6.1f ms\n", sp1 - sp0); }

    if (getenv("LCAT_SOL_PROBE")) {
        if (attn_sc_reserve((void **)&sc->cnt, &sc->cnt_cap,
                            sizeof(unsigned long long), "sol cnt")) {
            cudaMemsetAsync(sc->cnt, 0, sizeof(unsigned long long));
            sol_count_kernel<<<256, 256>>>(sc->exact, route, sc->cnt);
            unsigned long long h = 0;
            cudaMemcpy(&h, sc->cnt, sizeof(h), cudaMemcpyDeviceToHost);
            fprintf(stderr, "sol-probe T=%d H=%d  exact %llu / %llu = %.1f%%\n",
                    T, H, h, (unsigned long long)route,
                    100.0 * (double)h / (double)route);
            fflush(stderr);
        }
    }
    if (sol_tc_enabled() && H <= 65535) {
        size_t kv_elems = (size_t)T * H * SOL_D;
        if (use_sage) {
            const size_t sc_elems = (size_t)H * (size_t)N;
            if (!attn_sc_reserve((void **)&asc->k, &asc->k_cap, kv_elems, "sol sage k") ||
                !attn_sc_reserve((void **)&asc->v, &asc->v_cap, kv_elems * sizeof(__half), "sol sage v") ||
                !attn_sc_reserve((void **)&asc->sage_ks, &asc->sage_ks_cap, sc_elems * sizeof(float), "sol sage ks"))
                return 0;
            lcat_fa2_sage_pack_kv_kernel<float><<<dim3((unsigned)N, (unsigned)H, 1u), 128>>>(
                dk, dv, sc->kmean, asc->sage_vs, (int8_t *)asc->k, (__half *)asc->v,
                asc->sage_ks, T, H, N);
            if (sol_prof) { lcat_cuda_dev_sync(); double p1 = lcat_now_ms();
                            fprintf(stderr, "sol-prof pack-sage   %6.1f ms\n", p1 - sp1);
                            sp1 = p1; }
            sol_fa2_sage_d128_kernel<false><<<dim3(N, H), 128>>>(
                dq, (const int8_t *)asc->k, (const __half *)asc->v,
                asc->sage_ks, asc->sage_vs, sc->vc, sc->colmean, sc->exact,
                dout, T, H, N, off);
            if (sol_prof) { lcat_cuda_dev_sync(); double p2 = lcat_now_ms();
                            fprintf(stderr, "sol-prof fa2-sage    %6.1f ms\n", p2 - sp1); }
        } else {
            if (!attn_sc_reserve((void **)&asc->k, &asc->k_cap,
                                 kv_elems * sizeof(*asc->k), "sol bf16 k") ||
                !attn_sc_reserve((void **)&asc->v, &asc->v_cap,
                                 kv_elems * sizeof(*asc->v), "sol bf16 v"))
                return 0;
            int64_t vecs = (int64_t)T * H * 32;
            int pack_blocks = (int)((vecs + 255) / 256);
            if (pack_blocks > 65535) pack_blocks = 65535;
            sol_pack_centered_kv_kernel<<<pack_blocks, 256>>>(
                dk, dv, sc->kmean, asc->k, asc->v, T, H);
            if (sol_prof) { lcat_cuda_dev_sync(); double p1 = lcat_now_ms();
                            fprintf(stderr, "sol-prof pack        %6.1f ms\n", p1 - sp1);
                            sp1 = p1; }
            sol_fa2_bf16_d128_kernel<false><<<dim3(N, H), 128>>>(
                dq, asc->k, asc->v, sc->vc, sc->colmean, sc->exact, dout, T, H, N, off);
            if (sol_prof) { lcat_cuda_dev_sync(); double p2 = lcat_now_ms();
                            fprintf(stderr, "sol-prof fa2         %6.1f ms\n", p2 - sp1); }
        }
    } else {
        sol_out_kernel<<<dim3(T, H), 128>>>(dq, dk, dv, sc->vc, sc->kmean,
                                            sc->colmean, sc->exact, dout, T, H, N, off);
    }
    return finish_kernel();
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

    int T = (int)q->shape[0], H = (int)q->shape[1];
    size_t elems = (size_t)T * H * SOL_D;
    float *dq = NULL, *dk = NULL, *dv = NULL, *dout = NULL;
    lcat_f32_tensor host = {0};
    int64_t shape[3] = {T, H, SOL_D};
    if (!alloc_output(&host, 3, shape, elems)) return 0;

    if (cudaMalloc((void **)&dq, elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&dk, elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&dv, elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **)&dout, elems * sizeof(float)) != cudaSuccess) {
        set_cuda_error("sol_attn cudaMalloc", cudaGetLastError());
        goto fail;
    }
    if (!set_cuda_error("sol_attn q upload", cudaMemcpy(dq, q->data, elems * sizeof(float), cudaMemcpyHostToDevice)) ||
        !set_cuda_error("sol_attn k upload", cudaMemcpy(dk, k->data, elems * sizeof(float), cudaMemcpyHostToDevice)) ||
        !set_cuda_error("sol_attn v upload", cudaMemcpy(dv, v->data, elems * sizeof(float), cudaMemcpyHostToDevice)))
        goto fail;

    if (!sol_attn_dev_core(dq, dk, dv, T, H, tau, token_aug,
                           sink0, sink1, sink_q0, sink_q1, 0, dout) ||
        !download_output(dout, &host, elems))
        goto fail;

    *out = host;
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    return 1;
fail:
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    lcat_f32_free(&host);
    return 0;
}

/* M9: device-resident entry point for the block-sparse self-attention.
 * `off` is the number of leading rows of the key/value stream that belong to
 * the cached condition prefix: dq/dout hold only the T-off query rows, so the
 * caller no longer has to zero-pad a [cond | noise] query buffer and copy the
 * attention output back out of it. */
int lcat_cuda_sol_attn_dev(const float *dq, const float *dk, const float *dv,
                           int T, int H, float tau, int token_aug,
                           int sink0, int sink1, int sink_q0, int sink_q1,
                           int off, float *dout) {
    if (!dq || !dk || !dv || !dout || T <= 0 || H <= 0) {
        return set_error_msg("sol_attn_dev: bad arguments");
    }
    if (off < 0 || off >= T)
        return set_error_msg("sol_attn_dev: off must be in [0, T)");
    if (token_aug < 0 || token_aug > 256 || token_aug % 64)
        return set_error_msg("sol_attn_dev: token_aug must be 0/64/128/256");
    return sol_attn_dev_core(dq, dk, dv, T, H, tau, token_aug,
                             sink0, sink1, sink_q0, sink_q1, off, dout);
}

int lcat_cuda_sol_attn_bf16_dev(const void *dq_bf16, const void *dk_bf16,
                                const void *dv_bf16, int T, int H, float tau,
                                int token_aug, int sink0, int sink1,
                                int sink_q0, int sink_q1, int off,
                                void *dout_bf16) {
    if (!dq_bf16 || !dk_bf16 || !dv_bf16 || !dout_bf16 || T <= 0 || H <= 0 ||
        H > 65535 || off < 0 || off >= T)
        return set_error_msg("sol_attn_bf16_dev: bad arguments");
    if (token_aug < 0 || token_aug > 256 || token_aug % 64)
        return set_error_msg("sol_attn_bf16_dev: token_aug must be 0/64/128/256");

    int N = (T + 63) / 64;
    size_t blocks = (size_t)N * H * SOL_D;
    size_t route = (size_t)N * H * N;
    sol_attn_scratch *sc = &g_sol_sc;
    if (!attn_sc_reserve((void **)&sc->kc, &sc->kc_cap, blocks * sizeof(float), "sol kc") ||
        !attn_sc_reserve((void **)&sc->vc, &sc->vc_cap, blocks * sizeof(float), "sol vc") ||
        !attn_sc_reserve((void **)&sc->qc, &sc->qc_cap, blocks * sizeof(float), "sol qc") ||
        !attn_sc_reserve((void **)&sc->kmean, &sc->kmean_cap, (size_t)H * SOL_D * sizeof(float), "sol kmean") ||
        !attn_sc_reserve((void **)&sc->kvar, &sc->kvar_cap, (size_t)H * SOL_D * sizeof(float), "sol kvar") ||
        !attn_sc_reserve((void **)&sc->colmean, &sc->colmean_cap, route * sizeof(float), "sol colmean") ||
        !attn_sc_reserve((void **)&sc->thr, &sc->thr_cap, (size_t)N * H * sizeof(float), "sol thr") ||
        !attn_sc_reserve((void **)&sc->exact, &sc->exact_cap, route, "sol exact"))
        return 0;

    const int use_sage = attn_sage_enabled(T);
    attn_tc_scratch *asc = &g_attn_sc;
    if (use_sage) {
        if (!attn_sc_reserve((void **)&sc->vmax, &sc->vmax_cap, (size_t)H * (size_t)N * sizeof(float), "sol vmax") ||
            !attn_sc_reserve((void **)&asc->sage_vs, &asc->sage_vs_cap, (size_t)H * sizeof(float), "sol sage vs"))
            return 0;
    }

    sol_pool_kernel<__nv_bfloat16><<<dim3(N, H), SOL_D>>>(
        (const __nv_bfloat16 *)dq_bf16, (const __nv_bfloat16 *)dk_bf16,
        (const __nv_bfloat16 *)dv_bf16, sc->kc, sc->vc, sc->qc,
        use_sage ? sc->vmax : NULL, T, H, N, off);
    sol_stats_kernel<<<H, SOL_D>>>(sc->kc, sc->kmean, sc->kvar,
                                   use_sage ? sc->vmax : NULL,
                                   use_sage ? asc->sage_vs : NULL, H, N);
    sol_route_kernel<<<dim3(N, H), SOL_D>>>(sc->qc, sc->kc, sc->kmean, sc->kvar,
        sc->colmean, sc->thr, sc->exact, H, N, tau, token_aug,
        sink0, sink1, sink_q0, sink_q1, off);

    size_t kv_elems = (size_t)T * H * SOL_D;
    if (use_sage) {
        const size_t sc_elems = (size_t)H * (size_t)N;
        if (!attn_sc_reserve((void **)&asc->k, &asc->k_cap, kv_elems, "sol sage bf16 k") ||
            !attn_sc_reserve((void **)&asc->v, &asc->v_cap, kv_elems * sizeof(__half), "sol sage bf16 v") ||
            !attn_sc_reserve((void **)&asc->sage_ks, &asc->sage_ks_cap, sc_elems * sizeof(float), "sol sage ks"))
            return 0;
        lcat_fa2_sage_pack_kv_kernel<__nv_bfloat16><<<dim3((unsigned)N, (unsigned)H, 1u), 128>>>(
            (const __nv_bfloat16 *)dk_bf16, (const __nv_bfloat16 *)dv_bf16,
            sc->kmean, asc->sage_vs, (int8_t *)asc->k, (__half *)asc->v,
            asc->sage_ks, T, H, N);
        sol_fa2_sage_d128_kernel<true><<<dim3(N, H), 128>>>(
            dq_bf16, (const int8_t *)asc->k, (const __half *)asc->v,
            asc->sage_ks, asc->sage_vs, sc->vc, sc->colmean, sc->exact,
            dout_bf16, T, H, N, off);
    } else {
        if (!attn_sc_reserve((void **)&asc->k, &asc->k_cap,
                             kv_elems * sizeof(*asc->k), "sol bf16 k") ||
            !attn_sc_reserve((void **)&asc->v, &asc->v_cap,
                             kv_elems * sizeof(*asc->v), "sol bf16 v"))
            return 0;
        int64_t vecs = (int64_t)T * H * 32;
        int pack_blocks = (int)((vecs + 255) / 256);
        if (pack_blocks > 65535) pack_blocks = 65535;
        sol_pack_centered_kv_bf16_kernel<<<pack_blocks, 256>>>(
            (const __nv_bfloat16 *)dk_bf16, (const __nv_bfloat16 *)dv_bf16,
            sc->kmean, asc->k, asc->v, T, H);
        sol_fa2_bf16_d128_kernel<true><<<dim3(N, H), 128>>>(
            dq_bf16, asc->k, asc->v,
            sc->vc, sc->colmean, sc->exact, dout_bf16, T, H, N, off);
    }
    return set_cuda_error("sol_attn_bf16_dev", cudaGetLastError());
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

__global__ void lcat_rope_1d_pos_batched_kernel(float *q, const float *pos,
                                                int total_rows, int pos_mod,
                                                int heads, int dim) {
    int64_t half = (int64_t)total_rows * heads * (dim / 2);
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < half;
         idx += (int64_t)gridDim.x * blockDim.x) {
        int j = (int)(idx % (dim / 2));
        int64_t rest = idx / (dim / 2);
        int h = (int)(rest % heads);
        int r = (int)(rest / heads);
        int pr = pos_mod > 0 ? (r % pos_mod) : r;
        double omega = 1.0 / pow(10000.0, (double)(2 * j) / (double)dim);
        double angle = (double)pos[pr] * omega;
        float c = cosf((float)angle), s = sinf((float)angle);
        float *p = q + ((int64_t)r * heads + h) * dim;
        float x0 = p[2 * j], x1 = p[2 * j + 1];
        p[2 * j] = x0 * c - x1 * s;
        p[2 * j + 1] = x0 * s + x1 * c;
    }
}

int lcat_cuda_dev_rope_1d(float *q, const float *pos, int64_t rows, int heads,
                          int dim) {
    if (!q || !pos || rows <= 0 || heads <= 0 || dim <= 0 || (dim & 1))
        return set_error_msg("dev_rope_1d: bad arguments");
    int64_t half = rows * (int64_t)heads * (dim / 2);
    int64_t blocks = (half + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    lcat_rope_1d_pos_batched_kernel<<<(int)blocks, 256>>>(q, pos, (int)rows, 0, heads, dim);
    return set_cuda_error("dev_rope_1d", cudaGetLastError());
}

int lcat_cuda_dev_rope_1d_batched(float *q, const float *pos, int64_t batch,
                                  int64_t rows, int heads, int dim) {
    if (!q || !pos || batch <= 0 || rows <= 0 || heads <= 0 || dim <= 0 || (dim & 1))
        return set_error_msg("dev_rope_1d_batched: bad arguments");
    int64_t total_rows = batch * rows;
    int64_t half = total_rows * (int64_t)heads * (dim / 2);
    int64_t blocks = (half + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    lcat_rope_1d_pos_batched_kernel<<<(int)blocks, 256>>>(
        q, pos, (int)total_rows, (int)rows, heads, dim);
    return set_cuda_error("dev_rope_1d_batched", cudaGetLastError());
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
static long g_pool_oom_reclaims = 0, g_pool_reclaimed_blocks = 0;
static long g_pool_cap_frees = 0;
static size_t g_pool_idle_bytes = 0, g_pool_cap_bytes = 0;
/* Live/peak bytes of the pooled scratch set.  M1 (route A) drives
 * cudaMalloc-per-sample to zero, so these two numbers are the direct
 * before/after signal: peak tells us how big the persistent workspace has to
 * be, live-at-dump tells us whether anything leaked. */
static size_t g_pool_live_bytes = 0, g_pool_peak_live_bytes = 0;
static size_t g_pool_sampling_peak_live = 0;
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

/* M1/A1: sampling-phase idle cap.
 *
 * Outside sampling the 4 GB default cap is a reasonable way to keep scratch
 * from accumulating.  Inside the sampling loop it is actively harmful: a
 * single DiT block allocates ~6 GB of activations in two phases (FFN first,
 * then self-attention), so an idle cap below that peak makes the pool free
 * the FFN buffers right before attention asks for the same bytes again.  That
 * is a cudaFree/cudaMalloc pair per layer per step, and every one of them is
 * an implicit device-wide sync.
 *
 * So at the first forward we size the cap from the VRAM that is actually
 * free (minus a reserve for the kernels' own scratch), which is large enough
 * to hold the whole per-layer working set and never triggers a free in steady
 * state.  LCAT_DEV_POOL_CAP_MB still overrides, 0 means unlimited. */
static int g_pool_sampling = 0;
static size_t g_pool_sampling_cap = 0;
static int g_pool_sampling_cap_init = 0;

static size_t dev_pool_sampling_cap(void) {
    if (g_pool_sampling_cap_init) return g_pool_sampling_cap;
    g_pool_sampling_cap_init = 1;
    const char *e = getenv("LCAT_DEV_POOL_CAP_MB");
    if (e && *e) {
        unsigned long long mb = strtoull(e, NULL, 10);
        g_pool_sampling_cap = mb ? (size_t)(mb * 1024ULL * 1024ULL) : (size_t)-1;
        return g_pool_sampling_cap;
    }
    size_t reserve = 1536ULL * 1024ULL * 1024ULL;
    const char *re = getenv("LCAT_POOL_RESERVE_MB");
    if (re && *re) {
        long v = strtol(re, NULL, 10);
        if (v >= 0) reserve = (size_t)v * 1024ULL * 1024ULL;
    }
    size_t fb = 0, tb = 0;
    if (!lcat_cuda_mem_info(&fb, &tb) || !fb) {
        g_pool_sampling_cap = (size_t)-1;   /* unknown: never free */
        return g_pool_sampling_cap;
    }
    g_pool_sampling_cap = fb > reserve ? fb - reserve : fb / 2;
    if (getenv("LCAT_ALLOC_STAT"))
        fprintf(stderr, "alloc-pool: sampling cap %llu MB (free %llu MB, reserve %llu MB)\n",
                (unsigned long long)(g_pool_sampling_cap / (1024ULL * 1024ULL)),
                (unsigned long long)(fb / (1024ULL * 1024ULL)),
                (unsigned long long)(reserve / (1024ULL * 1024ULL)));
    return g_pool_sampling_cap;
}

void lcat_cuda_pool_enter_sampling(size_t act_hint_bytes) {
    if (!dev_pool_enabled()) return;
    g_pool_sampling = 1;
    if (!g_pool_sampling_cap_init) {
        /* Bound the warm set by the working set the caller expects, not by
         * "all free VRAM".  A permissive cap looks harmless but lets the pool
         * hoard one idle block per distinct size across FFN / attention /
         * cross / VAE phases, which on a 24 GB card is enough to push the
         * driver into paging and make every kernel 10x slower. */
        const char *e = getenv("LCAT_DEV_POOL_CAP_MB");
        if ((!e || !*e) && act_hint_bytes) {
            size_t slack = 2048ULL * 1024ULL * 1024ULL;
            size_t want = act_hint_bytes + slack;
            size_t reserve = 1536ULL * 1024ULL * 1024ULL;
            const char *re = getenv("LCAT_POOL_RESERVE_MB");
            if (re && *re) {
                long v = strtol(re, NULL, 10);
                if (v >= 0) reserve = (size_t)v * 1024ULL * 1024ULL;
            }
            size_t fb = 0, tb = 0;
            if (lcat_cuda_mem_info(&fb, &tb) && fb > reserve) {
                size_t ceiling = fb - reserve;
                if (want > ceiling) want = ceiling;
            }
            if (want < (1024ULL * 1024ULL * 1024ULL))
                want = 1024ULL * 1024ULL * 1024ULL;
            g_pool_sampling_cap = want;
            g_pool_sampling_cap_init = 1;
            if (getenv("LCAT_ALLOC_STAT"))
                fprintf(stderr, "alloc-pool: sampling cap %llu MB (hint %llu MB)\n",
                        (unsigned long long)(want / (1024ULL * 1024ULL)),
                        (unsigned long long)(act_hint_bytes / (1024ULL * 1024ULL)));
            return;
        }
        (void)dev_pool_sampling_cap();
    }
}

void lcat_cuda_pool_leave_sampling(void) {
    if (g_pool_sampling && getenv("LCAT_ALLOC_STAT"))
        fprintf(stderr, "alloc-pool: sampling done, peak live %llu MB, idle %llu MB\n",
                (unsigned long long)(g_pool_sampling_peak_live / (1024ULL * 1024ULL)),
                (unsigned long long)(g_pool_idle_bytes / (1024ULL * 1024ULL)));
    g_pool_sampling = 0;
}

size_t lcat_cuda_pool_sampling_peak(void) { return g_pool_sampling_peak_live; }

size_t lcat_cuda_pool_live_bytes(void) { return g_pool_live_bytes; }

/* WDDM can page out device allocations when resident weights, the cond cache
 * and pooled scratch collectively exceed VRAM.  Keeping only a bounded amount
 * of idle scratch avoids that cliff while still recycling the hot per-layer
 * buffers. */
static void dev_pool_enforce_cap(void) {
    if (g_pool_sampling) {
        /* Sampling: hold on to idle scratch only while the card can spare it.
         * A fixed idle cap cannot know that the I8 residency, the cond cache
         * and the activation set have already consumed the card, so on a 24 GB
         * GPU it happily kept 8 GB idle on top of 20 GB live and pushed the
         * driver into paging.  Asking cudaMemGetInfo on each free is cheap and
         * makes the decision on the only number that matters. */
        size_t reserve = 2560ULL * 1024ULL * 1024ULL;
        const char *re = getenv("LCAT_POOL_RESERVE_MB");
        if (re && *re) {
            long v = strtol(re, NULL, 10);
            if (v >= 0) reserve = (size_t)v * 1024ULL * 1024ULL;
        }
        size_t fb = 0, tb = 0;
        int under_pressure = lcat_cuda_mem_info(&fb, &tb) && fb < reserve;
        size_t cap = g_pool_sampling_cap;
        if (!under_pressure && (cap == (size_t)-1 || g_pool_idle_bytes <= cap))
            return;
        while (g_pool_idle_bytes > 0) {
            if (!under_pressure && g_pool_idle_bytes <= cap) break;
            size_t best = g_dev_pool_count, i;
            for (i = 0; i < g_dev_pool_count; ++i) {
                if (g_dev_pool_blocks[i].in_use || !g_dev_pool_blocks[i].ptr) continue;
                if (best == g_dev_pool_count ||
                    g_dev_pool_blocks[i].bytes > g_dev_pool_blocks[best].bytes)
                    best = i;
            }
            if (best == g_dev_pool_count) break;
            dev_free_raw(g_dev_pool_blocks[best].ptr);
            g_pool_idle_bytes -= g_dev_pool_blocks[best].bytes;
            g_dev_pool_blocks[best].ptr = NULL;
            g_dev_pool_blocks[best].bytes = 0;
            g_pool_cap_frees++;
            if (under_pressure) {
                if (lcat_cuda_mem_info(&fb, &tb) && fb >= reserve) break;
            }
        }
        return;
    }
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

/* M1/A1: reclaim only as much idle scratch as the failed request needs.
 *
 * The old OOM path purged *every* idle block and retried, which throws away
 * the whole warm working set for one oversized request and guarantees that
 * the next layer re-mallocs all of it.  Freeing the largest idle blocks one
 * at a time keeps the rest of the set warm and usually needs a single block. */
static int dev_pool_reclaim_idle(size_t need) {
    size_t freed = 0;
    int rounds = 0;
    while (freed < need) {
        size_t best = g_dev_pool_count, i;
        for (i = 0; i < g_dev_pool_count; ++i) {
            if (g_dev_pool_blocks[i].in_use || !g_dev_pool_blocks[i].ptr) continue;
            if (best == g_dev_pool_count ||
                g_dev_pool_blocks[i].bytes > g_dev_pool_blocks[best].bytes)
                best = i;
        }
        if (best == g_dev_pool_count) break;
        freed += g_dev_pool_blocks[best].bytes;
        dev_free_raw(g_dev_pool_blocks[best].ptr);
        g_pool_idle_bytes -= g_dev_pool_blocks[best].bytes;
        g_dev_pool_blocks[best].ptr = NULL;
        g_dev_pool_blocks[best].bytes = 0;
        g_pool_reclaimed_blocks++;
        rounds++;
    }
    if (rounds) g_pool_oom_reclaims++;
    return freed >= need;
}

static void *dev_alloc_impl(size_t bytes, const char *tag) {
    void *p = NULL;
    cudaError_t err;
    if (g_alloc_stat < 0) g_alloc_stat = getenv("LCAT_ALLOC_STAT") ? 1 : 0;
    if (dev_pool_enabled()) {
        /* Cap best-fit over-allocation so tiny permanent allocations (e.g. 1 MB
         * LoRA weights) never hijack 140-400 MB idle activation buffers. */
        const size_t max_bytes = bytes <= (4u << 20) ? (bytes + (4u << 20))
                                                     : (bytes + (bytes >> 1));
        size_t best = g_dev_pool_count, i;
        for (i = 0; i < g_dev_pool_count; ++i) {
            if (!g_dev_pool_blocks[i].in_use && g_dev_pool_blocks[i].ptr &&
                g_dev_pool_blocks[i].bytes >= bytes &&
                g_dev_pool_blocks[i].bytes <= max_bytes &&
                (best == g_dev_pool_count ||
                 g_dev_pool_blocks[i].bytes < g_dev_pool_blocks[best].bytes))
                best = i;
        }
        if (best < g_dev_pool_count) {
            g_dev_pool_blocks[best].in_use = 1;
            g_pool_idle_bytes -= g_dev_pool_blocks[best].bytes;
            g_pool_live_bytes += g_dev_pool_blocks[best].bytes;
            if (g_pool_live_bytes > g_pool_peak_live_bytes)
                g_pool_peak_live_bytes = g_pool_live_bytes;
            if (g_pool_sampling && g_pool_live_bytes > g_pool_sampling_peak_live)
                g_pool_sampling_peak_live = g_pool_live_bytes;
            g_pool_hits++;
            return g_dev_pool_blocks[best].ptr;
        }
    }

    double t0 = g_alloc_stat ? lcat_now_ms() : 0.0;
    err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess && dev_pool_enabled()) {
        /* Drop a small buffer so cudaMalloc's own error state is cleared
         * before we start reclaiming; then take back exactly what we need. */
        cudaGetLastError();
        if (dev_pool_reclaim_idle(bytes)) {
            err = cudaMalloc(&p, bytes);
            if (err == cudaSuccess) g_pool_oom_retries++;
        }
        if (err != cudaSuccess) {
            cudaGetLastError();
            dev_pool_purge_free();
            err = cudaMalloc(&p, bytes);
            if (err == cudaSuccess) g_pool_oom_retries++;
        }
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
            else {
                g_pool_unknown_frees++;
                if (g_pool_live_bytes >= g_dev_pool_blocks[i].bytes)
                    g_pool_live_bytes -= g_dev_pool_blocks[i].bytes;
                else
                    g_pool_live_bytes = 0;
            }
            g_dev_pool_blocks[i].ptr = NULL;
            g_dev_pool_blocks[i].bytes = 0;
            g_dev_pool_blocks[i].in_use = 0;
        }
        g_dev_pool_blocks[g_dev_pool_count].ptr = p;
        g_dev_pool_blocks[g_dev_pool_count].bytes = bytes;
        g_dev_pool_blocks[g_dev_pool_count].in_use = 1;
        g_dev_pool_count++;
        g_pool_live_bytes += bytes;
        if (g_pool_live_bytes > g_pool_peak_live_bytes)
            g_pool_peak_live_bytes = g_pool_live_bytes;
        if (g_pool_sampling && g_pool_live_bytes > g_pool_sampling_peak_live)
            g_pool_sampling_peak_live = g_pool_live_bytes;
        g_pool_misses++;
    }
    return p;
}

/* Size of the pool block that owns `p`, or 0 when it is not pool-managed.
 * Used to refuse a fold whose [in,out] bf16 footprint would not fit the
 * weight buffer (a model whose block dims differ from the adapter's). */
size_t lcat_cuda_dev_block_bytes(const void *p) {
    if (!p || !dev_pool_enabled()) return 0;
    for (size_t i = 0; i < g_dev_pool_count; ++i)
        if (g_dev_pool_blocks[i].ptr == p) return g_dev_pool_blocks[i].bytes;
    return 0;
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
            if (g_pool_live_bytes >= g_dev_pool_blocks[i].bytes)
                g_pool_live_bytes -= g_dev_pool_blocks[i].bytes;
            else
                g_pool_live_bytes = 0;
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
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { free_b = total_b = 0; }
    fprintf(stderr,
            "alloc-stat malloc %.1f ms (%ld calls)  free %.1f ms (%ld calls)  "
            "pool hit %ld miss %ld recycle %ld unknown-free %ld double-free %ld  "
            "oom-purge %ld retry-ok %ld purged-blocks %ld  "
            "oom-reclaim %ld reclaimed-blocks %ld  "
            "cap-free %ld idle %llu MB live %llu MB peak %llu MB  "
            "dev used %llu MB / %llu MB\n",
            g_alloc_ms, g_alloc_calls, g_free_ms, g_free_calls,
            g_pool_hits, g_pool_misses, g_pool_recycles,
            g_pool_unknown_frees, g_pool_double_frees,
            g_pool_oom_purges, g_pool_oom_retries, g_pool_purged,
            g_pool_oom_reclaims, g_pool_reclaimed_blocks,
            g_pool_cap_frees,
            (unsigned long long)(g_pool_idle_bytes / (1024ULL * 1024ULL)),
            (unsigned long long)(g_pool_live_bytes / (1024ULL * 1024ULL)),
            (unsigned long long)(g_pool_peak_live_bytes / (1024ULL * 1024ULL)),
            (unsigned long long)((total_b - free_b) / (1024ULL * 1024ULL)),
            (unsigned long long)(total_b / (1024ULL * 1024ULL)));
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

static void xfer_account(size_t bytes, double ms, const char *what) {
    if (g_xfer_stat < 0) g_xfer_stat = getenv("LCAT_XFER_STAT") ? 1 : 0;
    if (!g_xfer_stat) return;
    g_xfer_bytes += (long long)bytes;
    g_xfer_ms += ms;
    g_xfer_calls += 1;
    /* LCAT_XFER_VERBOSE=1 logs every hop.  The aggregate only says "658 MB per
     * layer"; the size of each call is what identifies which chain moved it,
     * because the activation (rows*4096*4) and the cond stream (cond_len*4096*4)
     * differ by an order of magnitude. */
    static int verbose = -1;
    if (verbose < 0) verbose = getenv("LCAT_XFER_VERBOSE") ? 1 : 0;
    if (verbose)
        fprintf(stderr, "xfer-call %-18s %8.1f MB  %7.2f ms\n", what,
                (double)bytes / (1024.0 * 1024.0), ms);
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
    xfer_account(n * sizeof(float), xfer_now_ms() - t0, "dev_upload");
    return rc;
}

int lcat_cuda_bf16_to_f32_dev(const uint16_t *src, float *dst, size_t n) {
    if (!src || !dst || !n) return set_error_msg("bf16_to_f32: bad arguments");
    int blocks = (int)((n + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_bf16_to_f32_kernel<<<blocks, 256>>>(
        (const unsigned short *)src, dst, (long)n);
    return set_cuda_error("bf16_to_f32_dev", cudaGetLastError());
}

/* M9h tried hopping pageable uploads through a pinned buffer on the theory
 * that the driver's bounce buffer was the 1.6 GB/s bottleneck.  A/B says no:
 * once the file pages are in the OS cache the direct copy already runs at
 * ~9 GB/s, and the extra memcpy made it 37 ms vs 30 ms per layer.  The slow
 * first read is disk, not PCIe -- see plan 27.9. */

int lcat_cuda_dev_upload_bytes(void *dev, const void *host, size_t bytes) {
    if (!dev || !host || !bytes) return set_error_msg("dev_upload_bytes: bad arguments");
    double t0 = xfer_now_ms();
    int rc = set_cuda_error("cudaMemcpy(dev_upload_bytes)",
                            cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice));
    xfer_account(bytes, xfer_now_ms() - t0, "dev_upload_bytes");
    return rc;
}

int lcat_cuda_dev_upload_async_bytes(void *dev, const void *host, size_t bytes) {
    if (!dev || !host || !bytes) return set_error_msg("dev_upload_async_bytes: bad arguments");
    return set_cuda_error("cudaMemcpyAsync(dev_upload_async_bytes)",
                          cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, 0));
}

int lcat_cuda_dev_download_bytes(void *host, const void *dev, size_t bytes) {
    if (!dev || !host || !bytes) return set_error_msg("dev_download_bytes: bad arguments");
    double t0 = xfer_now_ms();
    int rc = set_cuda_error("cudaMemcpy(dev_download_bytes)",
                            cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost));
    xfer_account(bytes, xfer_now_ms() - t0, "dev_download_bytes");
    return rc;
}

/* M11j: same delta, but the caller has already cast x to bf16.  The DiT's
 * q/k/v read one activation and the FFN's w1/w3 read another, so casting once
 * per group removes three redundant passes over the activation per block. */
int lcat_cuda_dev_lora_bf16_add_pre(const void *x_bf16, int64_t rows,
                                    int64_t in_dim, const void *down_bf16,
                                    int64_t rank, const void *up_bf16,
                                    int64_t out_dim, float scale,
                                    float *out_dev) {
    if (!x_bf16 || !down_bf16 || !up_bf16 || !out_dev ||
        rows <= 0 || in_dim <= 0 || rank <= 0 || out_dim <= 0)
        return set_error_msg("dev_lora_bf16_add_pre: bad arguments");
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    const size_t h_elems = (size_t)rows * (size_t)rank;
    lora_bf16_scratch *sc = &g_lora_sc;
    if (!attn_sc_reserve((void **)&sc->h_bf16, &sc->h_bf16_cap,
                         h_elems * sizeof(__nv_bfloat16), "lora h_bf16"))
        return 0;
    const float one = 1.0f, zero = 0.0f;
    /* H[rows, rank] = X[rows, in_dim] @ down[rank, in_dim]^T */
    if (!set_cublas_error("cublasGemmEx(lora down)",
            cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         (int)rank, (int)rows, (int)in_dim, &one,
                         down_bf16, CUDA_R_16BF, (int)in_dim,
                         x_bf16, CUDA_R_16BF, (int)in_dim,
                         &zero, sc->h_bf16, CUDA_R_16BF, (int)rank,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
        return 0;
    /* Out[rows, out_dim] += scale * (H[rows, rank] @ up[out_dim, rank]^T) */
    if (!set_cublas_error("cublasGemmEx(lora up)",
            cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         (int)out_dim, (int)rows, (int)rank, &scale,
                         up_bf16, CUDA_R_16BF, (int)rank,
                         sc->h_bf16, CUDA_R_16BF, (int)rank,
                         &one, out_dev, CUDA_R_32F, (int)out_dim,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
        return 0;
    return 1;
}

int lcat_cuda_dev_lora_down_bf16(const void *x_bf16, int64_t rows,
                                 int64_t in_dim, const void *down_bf16,
                                 int64_t total_rank, float scale,
                                 const void **out_h_bf16) {
    if (!x_bf16 || !down_bf16 || !out_h_bf16 ||
        rows <= 0 || in_dim <= 0 || total_rank <= 0)
        return set_error_msg("dev_lora_down_bf16: bad arguments");
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    const size_t h_elems = (size_t)rows * (size_t)total_rank;
    lora_bf16_scratch *sc = &g_lora_sc;
    if (!attn_sc_reserve((void **)&sc->h_bf16, &sc->h_bf16_cap,
                         h_elems * sizeof(__nv_bfloat16), "lora h_bf16"))
        return 0;
    const float zero = 0.0f;
    if (!set_cublas_error("cublasGemmEx(lora down batched)",
            cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         (int)total_rank, (int)rows, (int)in_dim, &scale,
                         down_bf16, CUDA_R_16BF, (int)in_dim,
                         x_bf16, CUDA_R_16BF, (int)in_dim,
                         &zero, sc->h_bf16, CUDA_R_16BF, (int)total_rank,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
        return 0;
    *out_h_bf16 = sc->h_bf16;
    return 1;
}

int lcat_cuda_dev_lora_bf16_add_bf16_out(const void *x_bf16, int64_t rows,
                                         int64_t in_dim, const void *down_bf16,
                                         int64_t rank, const void *up_bf16,
                                         int64_t out_dim, float scale,
                                         void *out_bf16) {
    if (!x_bf16 || !down_bf16 || !up_bf16 || !out_bf16 ||
        rows <= 0 || in_dim <= 0 || rank <= 0 || out_dim <= 0)
        return set_error_msg("dev_lora_bf16_add_bf16_out: bad arguments");
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    const size_t h_elems = (size_t)rows * (size_t)rank;
    lora_bf16_scratch *sc = &g_lora_sc;
    if (!attn_sc_reserve((void **)&sc->h_bf16, &sc->h_bf16_cap,
                         h_elems * sizeof(__nv_bfloat16), "lora h_bf16"))
        return 0;
    const float one = 1.0f, zero = 0.0f;
    if (!set_cublas_error("cublasGemmEx(lora down bf16)",
            cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         (int)rank, (int)rows, (int)in_dim, &one,
                         down_bf16, CUDA_R_16BF, (int)in_dim,
                         x_bf16, CUDA_R_16BF, (int)in_dim,
                         &zero, sc->h_bf16, CUDA_R_16BF, (int)rank,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
        return 0;
    if (!set_cublas_error("cublasGemmEx(lora up bf16)",
            cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         (int)out_dim, (int)rows, (int)rank, &scale,
                         up_bf16, CUDA_R_16BF, (int)rank,
                         sc->h_bf16, CUDA_R_16BF, (int)rank,
                         &one, out_bf16, CUDA_R_16BF, (int)out_dim,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
        return 0;
    return 1;
}

/* Single-module entry: cast x, then run the two GEMMs. */
int lcat_cuda_dev_lora_bf16_add(const float *x_dev, int64_t rows, int64_t in_dim,
                                const void *down_bf16, int64_t rank,
                                const void *up_bf16, int64_t out_dim,
                                float scale, float *out_dev) {
    if (!x_dev || !down_bf16 || !up_bf16 || !out_dev ||
        rows <= 0 || in_dim <= 0 || rank <= 0 || out_dim <= 0)
        return set_error_msg("dev_lora_bf16_add: bad arguments");
    const size_t x_elems = (size_t)rows * (size_t)in_dim;
    lora_bf16_scratch *sc = &g_lora_sc;
    if (!attn_sc_reserve((void **)&sc->x_bf16, &sc->x_cap,
                         x_elems * sizeof(__nv_bfloat16), "lora x_bf16"))
        return 0;
    if (!lcat_cuda_dev_cast_bf16(sc->x_bf16, x_dev, x_elems)) return 0;
    return lcat_cuda_dev_lora_bf16_add_pre(sc->x_bf16, rows, in_dim, down_bf16,
                                           rank, up_bf16, out_dim, scale,
                                           out_dev);
}

/* M9e: fold a bypass-LoRA delta into the bf16 weight itself, once per layer.
 *
 * W' = W + scale * up * down, evaluated in the exact layout the DiT GEMMs
 * consume: the bf16 weight buffer is [in][out] row-major, i.e. [out][in]
 * column-major with ld = out_dim, so the fold is a single beta=1 GEMM
 *   C[out][in] += scale * up[out][rank] * down[rank][in].
 * down/up are the raw safetensors payloads ([rank][in] and [out][rank]
 * row-major), which is why A needs OP_T.  One GEMM per module per layer
 * replaces two GEMMs per module per chunk in lcat_cuda_dev_lora_bf16_add. */
int lcat_cuda_dev_lora_fold_bf16(void *w_bf16, int64_t in_dim, int64_t out_dim,
                                 const void *down_bf16, int64_t rank,
                                 const void *up_bf16, float scale) {
    if (!w_bf16 || !down_bf16 || !up_bf16 || in_dim <= 0 || out_dim <= 0 ||
        rank <= 0)
        return set_error_msg("dev_lora_fold_bf16: bad arguments");
    if (scale == 0.0f) return 1;
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    const float one = 1.0f;
    /* Both payloads are stored [rank][in] / [out][rank] row-major, i.e.
     * [in][rank] / [rank][out] column-major, so cuBLAS must transpose both:
     * A is (k,m) = (rank,out) with lda=rank, B is (n,k) = (in,rank) with
     * ldb=in_dim. */
    return set_cublas_error("cublasGemmEx(lora fold)",
        cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_T,
                     (int)out_dim, (int)in_dim, (int)rank, &scale,
                     up_bf16, CUDA_R_16BF, (int)rank,
                     down_bf16, CUDA_R_16BF, (int)in_dim,
                     &one, w_bf16, CUDA_R_16BF, (int)out_dim,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

int lcat_cuda_dev_download(float *host, const float *dev, size_t n) {
    if (!host || !dev || !n) return set_error_msg("dev_download: bad arguments");
    double t0 = xfer_now_ms();
    int rc = set_cuda_error("cudaMemcpy(dev_download)",
                            cudaMemcpy(host, dev, n * sizeof(float),
                                       cudaMemcpyDeviceToHost));
    xfer_account(n * sizeof(float), xfer_now_ms() - t0, "dev_download");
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
/* M9f: split lcat_cuda_dev_linear_wbf16 so a caller that reuses the same
 * activation for several weights (FFN w1/w3) casts it once. */
__global__ void lcat_widen_bf16_to_f32_kernel(const __nv_bfloat16 *__restrict__ src,
                                              float *__restrict__ dst, int64_t n) {
    if ((n & 1) == 0) {
        const __nv_bfloat162 *s2 = (const __nv_bfloat162 *)src;
        float2 *d2 = (float2 *)dst;
        int64_t n2 = n >> 1;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < n2; i += (int64_t)gridDim.x * blockDim.x)
            d2[i] = __bfloat1622float2(s2[i]);
    } else {
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < n; i += (int64_t)gridDim.x * blockDim.x)
            dst[i] = __bfloat162float(src[i]);
    }
}

int lcat_cuda_dev_cast_bf16(void *dst_bf16, const float *src, size_t n) {
    if (!dst_bf16 || !src || !n)
        return set_error_msg("dev_cast_bf16: bad arguments");
    launch_f32_to_bf16(src, (__nv_bfloat16 *)dst_bf16, (int64_t)n);
    return set_cuda_error("dev_cast_bf16", cudaGetLastError());
}

int lcat_cuda_dev_widen_bf16(float *dst_f32, const void *src_bf16, size_t n) {
    if (!dst_f32 || !src_bf16 || !n)
        return set_error_msg("dev_widen_bf16: bad arguments");
    int64_t work = (n & 1) == 0 ? ((int64_t)n >> 1) : (int64_t)n;
    int blocks = (int)((work + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_widen_bf16_to_f32_kernel<<<blocks, 256>>>(
        (const __nv_bfloat16 *)src_bf16, dst_f32, (int64_t)n);
    return set_cuda_error("dev_widen_bf16", cudaGetLastError());
}

__global__ void lcat_f32_to_f16_kernel(const float *__restrict__ src,
                                       __half *__restrict__ dst, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        dst[i] = __float2half_rn(src[i]);
    }
}

int lcat_cuda_dev_cast_f16(void *dst_f16, const float *src, size_t n) {
    if (!dst_f16 || !src || !n)
        return set_error_msg("dev_cast_f16: bad arguments");
    int blocks = (int)((n + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_f32_to_f16_kernel<<<blocks, 256>>>(src, (__half *)dst_f16, (int64_t)n);
    return set_cuda_error("dev_cast_f16", cudaGetLastError());
}

int lcat_cuda_dev_gemm_f16_nt(const void *a_f16, int64_t m, int64_t k,
                              const void *w_nk_f16, int64_t n,
                              const float *bias, float *out) {
    if (!a_f16 || !w_nk_f16 || !out || m <= 0 || k <= 0 || n <= 0)
        return set_error_msg("dev_gemm_f16_nt: bad arguments");
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    const float alpha = 1.0f, beta = 0.0f;
    /* Row-major Out[m,n] = A[m,k] @ W[n,k]^T  <=>  col-major Out^T[n,m] =
     * W^T[n,k] @ A^T[k,m].  W stored [n,k] row-major is [k,n] col-major, so
     * CUBLAS_OP_T gives [n,k] without any host transpose. */
    if (!set_cublas_error("cublasGemmEx(dev_gemm_f16_nt)",
            cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         (int)n, (int)m, (int)k, &alpha,
                         w_nk_f16, CUDA_R_16F, (int)k,
                         a_f16, CUDA_R_16F, (int)k,
                         &beta, out, CUDA_R_32F, (int)n,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
        return 0;
    if (bias) {
        int64_t total = m * n;
        if (total <= INT_MAX)
            lcat_add_bias_kernel<<<(int)((total + 255) / 256), 256>>>(
                out, bias, out, (int)total, (int)n);
    }
    return 1;
}

int lcat_cuda_dev_gemm_bf16(const void *a_bf16, int64_t m, int64_t k,
                            const void *w, int64_t n, const float *bias,
                            float *out) {
    if (!a_bf16 || !w || !out || m <= 0 || k <= 0 || n <= 0)
        return set_error_msg("dev_gemm_bf16: bad arguments");
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    const float alpha = 1.0f, beta = 0.0f;
    if (!set_cublas_error("cublasGemmEx(dev_gemm_bf16)",
            cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                         (int)n, (int)m, (int)k, &alpha,
                         w, CUDA_R_16BF, (int)n,
                         a_bf16, CUDA_R_16BF, (int)k,
                         &beta, out, CUDA_R_32F, (int)n,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
        return 0;
    if (bias) {
        int64_t total = m * n;
        if (total <= INT_MAX)
            lcat_add_bias_kernel<<<(int)((total + 255) / 256), 256>>>(
                out, bias, out, (int)total, (int)n);
    }
    return 1;
}

__global__ void lcat_add_bias_bf16_inplace_kernel(__nv_bfloat16 *__restrict__ out,
                                                  const float *__restrict__ bias,
                                                  int64_t total, int dim) {
    if ((dim & 1) == 0) {
        const int hdim = dim >> 1;
        const int64_t total2 = total >> 1;
        __nv_bfloat162 *o2 = (__nv_bfloat162 *)out;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < total2; i += (int64_t)gridDim.x * blockDim.x) {
            int hd = (int)(i % hdim);
            float2 v = __bfloat1622float2(o2[i]);
            v.x += __ldg(bias + (hd << 1));
            v.y += __ldg(bias + (hd << 1) + 1);
            o2[i] = __floats2bfloat162_rn(v.x, v.y);
        }
    } else {
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < total; i += (int64_t)gridDim.x * blockDim.x) {
            int d = (int)(i % dim);
            out[i] = __float2bfloat16(__bfloat162float(out[i]) + __ldg(bias + d));
        }
    }
}

int lcat_cuda_dev_gemm_bf16_out(const void *a_bf16, int64_t m, int64_t k,
                                const void *w_bf16, int64_t n,
                                const float *bias, void *out_bf16) {
    if (!a_bf16 || !w_bf16 || !out_bf16 || m <= 0 || k <= 0 || n <= 0)
        return set_error_msg("dev_gemm_bf16_out: bad arguments");
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    const float alpha = 1.0f, beta = 0.0f;
    if (!set_cublas_error("cublasGemmEx(dev_gemm_bf16_out)",
            cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                         (int)n, (int)m, (int)k, &alpha,
                         w_bf16, CUDA_R_16BF, (int)n,
                         a_bf16, CUDA_R_16BF, (int)k,
                         &beta, out_bf16, CUDA_R_16BF, (int)n,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)))
        return 0;
    if (bias) {
        int64_t total = m * n;
        int64_t work = (n & 1) == 0 ? (total >> 1) : total;
        int blocks = (int)((work + 255) / 256);
        if (blocks > 65535) blocks = 65535;
        lcat_add_bias_bf16_inplace_kernel<<<blocks, 256>>>(
            (__nv_bfloat16 *)out_bf16, bias, total, (int)n);
        return set_cuda_error("dev_gemm_bf16_out bias", cudaGetLastError());
    }
    return 1;
}

int lcat_cuda_dev_linear_wbf16(const float *x, int64_t m, int64_t k,
                               const void *w, int64_t n, const float *bias,
                               float *out, void *scratch) {
    __nv_bfloat16 *cast = (__nv_bfloat16 *)scratch;
    if (!x || !w || !out || !cast || m <= 0 || k <= 0 || n <= 0)
        return set_error_msg("dev_linear_wbf16: bad arguments");
    const size_t x_elems = (size_t)m * (size_t)k;
    {
        launch_f32_to_bf16(x, cast, (int64_t)x_elems);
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

/* ==========================================================================
 * M11a: int8 ConvRot W8A8 GEMM.
 *
 * ComfyUI never dequantises a ConvRot int8 weight for the DiT.  The Linear's
 * weight stays a QuantizedTensor, so F.linear dispatches to
 * comfy_kitchen.int8_linear (comfy_kitchen/backends/eager/quantization.py),
 * whose maths is
 *
 *   x_rot = rotate(x, H_norm, 256)        grouped Hadamard, applied on the fly
 *   xs    = rowmax|x_rot| / 127
 *   xq    = round(x_rot / xs)             int8, one scale per token
 *   acc   = xq @ wq^T                     int32 tensor-core GEMM
 *   y     = acc * (xs[:,None] * ws[None,:]) + bias
 *
 * with wq the stored *rotated* int8 weight [n,k] and ws its per-output-channel
 * scale [n].  The native path dequantised wq back to bf16 (un-rotating it) and
 * ran a bf16 GEMM, which is where the 2.7x gap to Python came from: int8
 * tensor cores are ~330 TOPS on this card against 174 TFLOPS of bf16, and the
 * rotation + quantisation the bf16 path avoids cost far less than the GEMM
 * saves.
 *
 * The rotation is the same regular Hadamard that lcat_convrot_hadamard_256
 * applies on the host (H4 kron H4 kron H4 kron H4, scaled by 1/16), so the
 * activation lands in the same basis the weight was rotated into.
 * ======================================================================== */
#define LCAT_ROT_GROUP 256

/* Rotate one 256-long group held in shared memory with the radix-4 butterfly.
 * `stride` doubles each pass; 256/(4*stride) groups x stride lanes = 64 work
 * items per pass, all disjoint, so a warp covers them with __syncwarp. */
__device__ __forceinline__ void lcat_hadamard_group(float *blk, int lane) {
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int stride = 1 << (2 * pass);
        for (int idx = lane; idx < 64; idx += 32) {
            const int grp = idx / stride;
            const int off = idx - grp * stride;
            float *b = blk + (size_t)grp * 4 * stride + off;
            const float x0 = b[0], x1 = b[stride];
            const float x2 = b[2 * stride], x3 = b[3 * stride];
            const float sum = (x0 + x1) + (x2 + x3);
            b[0] = sum - 2.0f * x3;
            b[stride] = sum - 2.0f * x2;
            b[2 * stride] = sum - 2.0f * x1;
            b[3 * stride] = sum - 2.0f * x0;
        }
        __syncwarp();
    }
}

/* One block per row: read x once into shared, rotate in place, take the row
 * abs-max, then emit int8 + the per-row scale.  Doing rotation and
 * quantisation in one kernel keeps the activation read to a single pass
 * (0.59 GB per layer at production shape instead of 2.4 GB). */
template<typename InT>
__global__ void lcat_rotquant_row_kernel(const InT *__restrict__ x,
                                         signed char *__restrict__ q,
                                         float *__restrict__ xs,
                                         int k, int groups) {
    extern __shared__ float s[];
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = nthr >> 5;
    const int row = blockIdx.x;

    const InT *src = x + (size_t)row * (size_t)k;
    for (int i = tid; i < k; i += nthr) s[i] = lcat_to_f32(src[i]);
    __syncthreads();

    for (int g = warp; g < groups; g += nwarp)
        lcat_hadamard_group(s + (size_t)g * LCAT_ROT_GROUP, lane);
    __syncthreads();

    float mx = 0.0f;
    for (int i = tid; i < k; i += nthr) {
        const float a = fabsf(s[i]);
        if (a > mx) mx = a;
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    __shared__ float red[32];
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        mx = (lane < nwarp) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off; off >>= 1)
            mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();

    /* The butterfly produces the un-normalised H, i.e. 16x the normalised
     * rotation the weight was built with.  Folding the 1/16 into the scale
     * instead of into the values leaves the int8 codes identical (they only
     * depend on the ratio) and saves a pass over the row. */
    const float qscale = fmaxf(red[0] / 127.0f, 1e-30f);
    const float inv = 1.0f / qscale;
    signed char *dst = q + (size_t)row * (size_t)k;
    for (int i = tid; i < k; i += nthr) {
        /* rintf is round-half-to-even, matching torch.round in the reference */
        float v = rintf(s[i] * inv);
        v = fminf(fmaxf(v, -128.0f), 127.0f);
        dst[i] = (signed char)(int)v;
    }
    if (tid == 0) xs[row] = qscale * 0.0625f;
}

/* C-4: fused SwiGLU (silu(h1) * h3) + 256-pt Hadamard rotation + int8 row
 * quantisation.  Optionally emits BF16 SwiGLU into out_bf16 for bypass LoRA W2
 * so F32 d_g (402 MB-1.58 GB) is never materialised in HBM. */
template<typename InT>
__global__ void lcat_swiglu_rotquant_row_kernel(const InT *__restrict__ h1,
                                                const InT *__restrict__ h3,
                                                signed char *__restrict__ q,
                                                float *__restrict__ xs,
                                                __nv_bfloat16 *__restrict__ out_bf16,
                                                int k, int groups) {
    extern __shared__ float s[];
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = nthr >> 5;
    const int row = blockIdx.x;

    const InT *a = h1 + (size_t)row * (size_t)k;
    const InT *b = h3 + (size_t)row * (size_t)k;
    __nv_bfloat16 *gb = out_bf16 ? (out_bf16 + (size_t)row * (size_t)k) : NULL;
    for (int i = tid; i < k; i += nthr) {
        const float x = lcat_to_f32(a[i]);
        const float v = (x / (1.0f + __expf(-x))) * lcat_to_f32(b[i]);
        s[i] = v;
        if (gb) gb[i] = __float2bfloat16(v);
    }
    __syncthreads();

    for (int g = warp; g < groups; g += nwarp)
        lcat_hadamard_group(s + (size_t)g * LCAT_ROT_GROUP, lane);
    __syncthreads();

    float mx = 0.0f;
    for (int i = tid; i < k; i += nthr) {
        const float av = fabsf(s[i]);
        if (av > mx) mx = av;
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    __shared__ float red[32];
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        mx = (lane < nwarp) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off; off >>= 1)
            mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();

    const float qscale = fmaxf(red[0] / 127.0f, 1e-30f);
    const float inv = 1.0f / qscale;
    signed char *dst = q + (size_t)row * (size_t)k;
    for (int i = tid; i < k; i += nthr) {
        float v = rintf(s[i] * inv);
        v = fminf(fmaxf(v, -128.0f), 127.0f);
        dst[i] = (signed char)(int)v;
    }
    if (tid == 0) xs[row] = qscale * 0.0625f;
}

/* out[m,n] = acc[m,n] * (xs[m] * ws[n]) + bias[n] */
__global__ void lcat_i32_scale_kernel(const int32_t *__restrict__ acc,
                                      const float *__restrict__ xs,
                                      const float *__restrict__ ws,
                                      const float *__restrict__ bias,
                                      float *__restrict__ out, int n) {
    const int row = blockIdx.y;
    const float s = xs[row];
    const int32_t *a = acc + (size_t)row * (size_t)n;
    float *o = out + (size_t)row * (size_t)n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        const float sc = ws ? (s * ws[i]) : s;
        float v = (float)a[i] * sc;
        if (bias) v += bias[i];
        o[i] = v;
    }
}

/* M11i: re-quantise a ConvRot weight back to int8 + per-row scale.
 *
 * `w` holds the *effective* weight W in f32, i.e. the butterfly already
 * applied, so the stored form has to be H_norm(W) again -- the rotation is an
 * involution, so running the same butterfly is exactly the inverse.
 *
 * One block per row, 256-group at a time, so the row length is unbounded and
 * the shared footprint is one group.  Two passes over the row: max, then
 * write.  The f32 source stays untouched.
 */
#define LCAT_FOLD_GRP 256
__global__ void lcat_convrot_requant_i8_kernel(const float *__restrict__ w,
                                               signed char *__restrict__ q,
                                               float *__restrict__ sc,
                                               int n, int k) {
    __shared__ float sd[LCAT_FOLD_GRP];
    __shared__ float sw[32];
    __shared__ float smax;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float *wr = w + (size_t)row * (size_t)k;
    signed char *qr = q + (size_t)row * (size_t)k;

    /* rotate one group into sd, in place, normalised by 1/16 */
#define REQ_ROTATE(g)                                                        \
    do {                                                                     \
        sd[tid] = wr[(g) + tid];                                             \
        __syncthreads();                                                     \
        for (int pass = 0; pass < 4; ++pass) {                               \
            const int stride = 1 << (2 * pass);                              \
            const int groups = LCAT_FOLD_GRP / (4 * stride);                 \
            for (int gi = tid; gi < groups * stride; gi += blockDim.x) {     \
                const int grp = gi / stride, lane = gi - grp * stride;       \
                float *b = sd + grp * 4 * stride;                            \
                const float x0 = b[lane];                                    \
                const float x1 = b[stride + lane];                           \
                const float x2 = b[2 * stride + lane];                       \
                const float x3 = b[3 * stride + lane];                       \
                const float sum = (x0 + x1) + (x2 + x3);                     \
                b[lane] = sum - 2.0f * x3;                                   \
                b[stride + lane] = sum - 2.0f * x2;                          \
                b[2 * stride + lane] = sum - 2.0f * x1;                      \
                b[3 * stride + lane] = sum - 2.0f * x0;                      \
            }                                                                \
            __syncthreads();                                                 \
        }                                                                    \
        sd[tid] *= 0.0625f;                                                  \
        __syncthreads();                                                     \
    } while (0)

    float lmax = 0.0f;
    for (int g = 0; g < k; g += LCAT_FOLD_GRP) {
        REQ_ROTATE(g);
        const float av = fabsf(sd[tid]);
        if (av > lmax) lmax = av;
        __syncthreads();
    }
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) sw[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
        lmax = (lane < (int)(blockDim.x >> 5)) ? sw[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, off));
        if (lane == 0) smax = lmax;
    }
    __syncthreads();
    const float mx = smax;
    /* An all-zero row would divide by zero; a unit scale keeps the result
     * finite and the caller's GEMM then contributes exactly zero. */
    const float s1 = mx > 0.0f ? mx / 127.0f : 1.0f;
    const float inv = 1.0f / s1;

    for (int g = 0; g < k; g += LCAT_FOLD_GRP) {
        REQ_ROTATE(g);
        int iv = __float2int_rn(sd[tid] * inv);
        iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
        qr[g + tid] = (signed char)iv;
        __syncthreads();
    }
#undef REQ_ROTATE
    if (tid == 0) sc[row] = s1;
}

/* Transpose an int8 matrix: src [rows,cols] -> dst [cols,rows].  The ConvRot
 * payload is stored [out,in] (PyTorch Linear layout) but the GEMM wants the
 * [in,out] matrix, so residency keeps the transposed copy and the per-forward
 * path never touches it again. */
__global__ void lcat_i8_transpose_kernel(const signed char *__restrict__ src,
                                         signed char *__restrict__ dst,
                                         int rows, int cols) {
    __shared__ signed char tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8)
        if (x < cols && y + j < rows)
            tile[threadIdx.y + j][threadIdx.x] = src[(size_t)(y + j) * cols + x];
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8)
        if (x < rows && y + j < cols)
            dst[(size_t)(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}

/* D-2: Fused LayerNorm (+ optional gain/bias + optional AdaLN scale/shift) +
 * 256-pt Walsh-Hadamard rotation + per-row INT8 quantization.  Reads x_bf16
 * once into shared memory (no second HBM pass), optionally writes out_bf16 for
 * bypass LoRA, then rotates and quantizes directly in shared memory. */
__global__ void lcat_layernorm_affine_rotquant_bf16_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ ln_gain, const float *__restrict__ ln_bias,
    const float *__restrict__ scale, const float *__restrict__ shift,
    signed char *__restrict__ q, float *__restrict__ xs,
    __nv_bfloat16 *__restrict__ out_bf16, int k, int groups, float eps) {
    extern __shared__ float s[];
    __shared__ float red[32];
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarp = nthr >> 5;
    const int row = blockIdx.x;

    const __nv_bfloat16 *src = x + (size_t)row * (size_t)k;
    float sum = 0.0f;
    for (int i = tid; i < k; i += nthr) {
        const float v = __bfloat162float(src[i]);
        s[i] = v;
        sum += v;
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = (lane < nwarp) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off; off >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) red[0] = sum / (float)k;
    }
    __syncthreads();
    const float mean = red[0];

    float var = 0.0f;
    for (int i = tid; i < k; i += nthr) {
        const float d = s[i] - mean;
        s[i] = d;
        var += d * d;
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1)
        var += __shfl_down_sync(0xffffffffu, var, off);
    if (lane == 0) red[warp] = var;
    __syncthreads();
    if (warp == 0) {
        var = (lane < nwarp) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off; off >>= 1)
            var += __shfl_down_sync(0xffffffffu, var, off);
        if (lane == 0) red[0] = rsqrtf(var / (float)k + eps);
    }
    __syncthreads();
    const float inv = red[0];

    __nv_bfloat16 *ob = out_bf16 ? (out_bf16 + (size_t)row * (size_t)k) : NULL;
    for (int i = tid; i < k; i += nthr) {
        float v = s[i] * inv;
        if (ln_gain) v *= __ldg(ln_gain + i);
        if (ln_bias) v += __ldg(ln_bias + i);
        if (scale && shift) v = v * (1.0f + __ldg(scale + i)) + __ldg(shift + i);
        s[i] = v;
        if (ob) ob[i] = __float2bfloat16(v);
    }
    __syncthreads();

    for (int g = warp; g < groups; g += nwarp)
        lcat_hadamard_group(s + (size_t)g * LCAT_ROT_GROUP, lane);
    __syncthreads();

    float mx = 0.0f;
    for (int i = tid; i < k; i += nthr) {
        const float av = fabsf(s[i]);
        if (av > mx) mx = av;
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        mx = (lane < nwarp) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off; off >>= 1)
            mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();

    const float qscale = fmaxf(red[0] / 127.0f, 1e-30f);
    const float qinv = 1.0f / qscale;
    signed char *dst = q + (size_t)row * (size_t)k;
    for (int i = tid; i < k; i += nthr) {
        float v = rintf(s[i] * qinv);
        v = fminf(fmaxf(v, -128.0f), 127.0f);
        dst[i] = (signed char)(int)v;
    }
    if (tid == 0) xs[row] = qscale * 0.0625f;
}

static int rotquant_ready(void) {
    static int done = 0;
    if (done) return 1;
    /* k can reach LCAT_DIT_FFN (11008) -> 44 KB of dynamic shared memory. */
    cudaError_t e = cudaFuncSetAttribute(
        lcat_rotquant_row_kernel<float>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        96 * 1024);
    if (e != cudaSuccess) return set_cuda_error("rotquant attr", e);
    e = cudaFuncSetAttribute(
        lcat_rotquant_row_kernel<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        96 * 1024);
    if (e != cudaSuccess) return set_cuda_error("rotquant_bf16 attr", e);
    e = cudaFuncSetAttribute(
        lcat_swiglu_rotquant_row_kernel<float>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    if (e != cudaSuccess) return set_cuda_error("swiglu_rotquant attr", e);
    e = cudaFuncSetAttribute(
        lcat_swiglu_rotquant_row_kernel<__nv_bfloat16>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    if (e != cudaSuccess) return set_cuda_error("swiglu_rotquant_bf16 attr", e);
    e = cudaFuncSetAttribute(
        lcat_layernorm_affine_rotquant_bf16_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    if (e != cudaSuccess) return set_cuda_error("ln_affine_rotquant attr", e);
    done = 1;
    return 1;
}

int lcat_cuda_dev_rotquant(const float *x, int64_t m, int64_t k,
                           void *q_i8, float *xs) {
    if (!x || !q_i8 || !xs || m <= 0 || k <= 0 || (k % LCAT_ROT_GROUP) ||
        m > INT_MAX)
        return set_error_msg("dev_rotquant: bad arguments");
    if (!rotquant_ready()) return 0;
    lcat_rotquant_row_kernel<float><<<(int)m, 256, (size_t)k * sizeof(float)>>>(
        x, (signed char *)q_i8, xs, (int)k, (int)(k / LCAT_ROT_GROUP));
    return set_cuda_error("dev_rotquant", cudaGetLastError());
}

int lcat_cuda_dev_rotquant_bf16(const void *x_bf16, int64_t m, int64_t k,
                                void *q_i8, float *xs) {
    if (!x_bf16 || !q_i8 || !xs || m <= 0 || k <= 0 || (k % LCAT_ROT_GROUP) ||
        m > INT_MAX)
        return set_error_msg("dev_rotquant_bf16: bad arguments");
    if (!rotquant_ready()) return 0;
    lcat_rotquant_row_kernel<__nv_bfloat16><<<(int)m, 256, (size_t)k * sizeof(float)>>>(
        (const __nv_bfloat16 *)x_bf16, (signed char *)q_i8, xs,
        (int)k, (int)(k / LCAT_ROT_GROUP));
    return set_cuda_error("dev_rotquant_bf16", cudaGetLastError());
}

int lcat_cuda_dev_swiglu_rotquant(const float *h1, const float *h3,
                                  int64_t m, int64_t k, void *q_i8,
                                  float *xs, void *out_bf16) {
    if (!h1 || !h3 || !q_i8 || !xs || m <= 0 || k <= 0 ||
        (k % LCAT_ROT_GROUP) || m > INT_MAX)
        return set_error_msg("dev_swiglu_rotquant: bad arguments");
    if (!rotquant_ready()) return 0;
    lcat_swiglu_rotquant_row_kernel<float><<<(int)m, 256, (size_t)k * sizeof(float)>>>(
        h1, h3, (signed char *)q_i8, xs, (__nv_bfloat16 *)out_bf16,
        (int)k, (int)(k / LCAT_ROT_GROUP));
    return set_cuda_error("dev_swiglu_rotquant", cudaGetLastError());
}

int lcat_cuda_dev_swiglu_rotquant_bf16(const void *h1_bf16, const void *h3_bf16,
                                       int64_t m, int64_t k, void *q_i8,
                                       float *xs, void *out_bf16) {
    if (!h1_bf16 || !h3_bf16 || !q_i8 || !xs || m <= 0 || k <= 0 ||
        (k % LCAT_ROT_GROUP) || m > INT_MAX)
        return set_error_msg("dev_swiglu_rotquant_bf16: bad arguments");
    if (!rotquant_ready()) return 0;
    lcat_swiglu_rotquant_row_kernel<__nv_bfloat16><<<(int)m, 256, (size_t)k * sizeof(float)>>>(
        (const __nv_bfloat16 *)h1_bf16, (const __nv_bfloat16 *)h3_bf16,
        (signed char *)q_i8, xs, (__nv_bfloat16 *)out_bf16,
        (int)k, (int)(k / LCAT_ROT_GROUP));
    return set_cuda_error("dev_swiglu_rotquant_bf16", cudaGetLastError());
}

__global__ void lcat_i32_scale_bf16_kernel(const int32_t *__restrict__ acc,
                                           const float *__restrict__ xs,
                                           const float *__restrict__ ws,
                                           const float *__restrict__ bias,
                                           __nv_bfloat16 *__restrict__ out,
                                           int n) {
    const int row = blockIdx.y;
    const float s = xs[row];
    const int32_t *a = acc + (size_t)row * (size_t)n;
    __nv_bfloat16 *o = out + (size_t)row * (size_t)n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        const float sc = ws ? (s * ws[i]) : s;
        float v = __fmul_rn((float)a[i], sc);
        if (bias) v = __fadd_rn(v, bias[i]);
        o[i] = __float2bfloat16(v);
    }
}

int lcat_cuda_dev_scale_i32_bf16(const void *acc_i32, const float *xs,
                                 const float *w_scale, const float *bias,
                                 int64_t m, int64_t n, void *out_bf16) {
    if (!acc_i32 || !xs || !out_bf16 || m <= 0 || n <= 0 ||
        m > INT_MAX || n > INT_MAX)
        return set_error_msg("dev_scale_i32_bf16: bad arguments");
    dim3 grid((unsigned)((n + 255) / 256), (unsigned)m);
    lcat_i32_scale_bf16_kernel<<<grid, 256>>>(
        (const int32_t *)acc_i32, xs, w_scale, bias,
        (__nv_bfloat16 *)out_bf16, (int)n);
    return set_cuda_error("dev_scale_i32_bf16", cudaGetLastError());
}

int lcat_cuda_i8_transpose_into(const void *src_i8, int64_t rows, int64_t cols,
                                void *dst_i8) {
    if (!src_i8 || !dst_i8 || rows <= 0 || cols <= 0 ||
        rows > INT_MAX || cols > INT_MAX)
        return set_error_msg("i8_transpose: bad arguments");
    dim3 blk(32, 8);
    dim3 grid((unsigned)((cols + 31) / 32), (unsigned)((rows + 31) / 32));
    lcat_i8_transpose_kernel<<<grid, blk>>>((const signed char *)src_i8,
                                            (signed char *)dst_i8,
                                            (int)rows, (int)cols);
    return set_cuda_error("i8_transpose", cudaGetLastError());
}

int lcat_cuda_dev_gemm_i8(const void *a_i8, int64_t m, int64_t k,
                          const void *w_i8, int64_t n, void *acc_i32) {
    if (!a_i8 || !w_i8 || !acc_i32 || m <= 0 || k <= 0 || n <= 0 ||
        m > INT_MAX || k > INT_MAX || n > INT_MAX)
        return set_error_msg("dev_gemm_i8: bad arguments");
    if (!g_cublas && !set_cublas_error("cublasCreate", cublasCreate(&g_cublas)))
        return 0;
    const int32_t alpha = 1, beta = 0;
    if (!set_cublas_error("cublasGemmEx(dev_gemm_i8)",
            cublasGemmEx(g_cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                         (int)n, (int)m, (int)k, &alpha,
                         w_i8, CUDA_R_8I, (int)n,
                         a_i8, CUDA_R_8I, (int)k,
                         &beta, acc_i32, CUDA_R_32I, (int)n,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT)))
        return 0;
    return 1;
}

/* ========================================================================
 * M11g: int8 TN GEMM on the tensor cores.
 *
 *   C[m,n] (int32) = A[m,k] * B[n,k]^T      A, B int8, row-major, k contiguous
 *
 * That is exactly the ConvRot checkpoint layout: the stored weight is
 * [n,k] int8 with a per-output-channel scale, and the activation rotquant
 * output is [m,k] int8, so neither operand needs a transpose.  The previous
 * cuBLAS route had to transpose the weight first (lcat_cuda_i8_transpose_into)
 * because cublasGemmEx only takes the k-major form.
 *
 * Why this exists: cuBLAS reaches 162 TOPS on these shapes (49% of the 330
 * dense int8 peak on a 4090) which is barely ahead of the 150 TFLOPS the bf16
 * path already gets, so §39.4 concluded int8 was not worth it.  The tensor
 * core can do better than that; this kernel is the attempt.
 *
 * Tiling: 128x128 block, BK=64, 8 warps in a 4x2 grid (warp tile 32x64),
 * two cp.async stages.  Each warp holds 2x8 mma accumulators (64 int32) and
 * issues mma.sync.aligned.m16n8k32.s8.s8.s32.
 * ======================================================================== */
#define I8MM_BM 128
#define I8MM_BN 128
#define I8MM_BK 64
/* Zero-bank-conflict XOR swizzle for 64-byte rows (4 x 16B chunks):
 *   swiz_col = col ^ (((row >> 1) & 3) << 4)
 * Maps 8 consecutive rows at the same col onto all 8 16B bank-groups (32 banks)
 * for both cp.async.cg writes and ldmatrix.m8n8.x4 reads, shrinking each stage
 * from 20 KB -> 16 KB so a 3-stage pipeline fits cleanly in 48 KB static SMEM. */
__device__ __forceinline__ int i8mm_swiz(int r, int c) {
    return (r << 6) | (c ^ ((r & 6) << 3));
}

__device__ __forceinline__ void i8mm_cp16(void *dst, const void *src, int bytes) {
    unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(bytes));
}

__device__ __forceinline__ void i8mm_cp16_full(void *dst, const void *src) {
    unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(s), "l"(src));
}

__device__ __forceinline__ void i8mm_ldm4(uint32_t &r0, uint32_t &r1,
                                          uint32_t &r2, uint32_t &r3,
                                          const void *smem_ptr) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void i8mm_mma(int32_t *c, const uint32_t *a,
                                         const uint32_t *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void i8mm_mma_bf16(float *c, const uint32_t *a,
                                              const uint32_t *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

/* SM89 v2 INT8 TN GEMM with compile-time fused epilogue + optional fused BF16
 * LoRA-Up accumulation (reuses As[3]/Bs[3] SMEM and in-place FP32 acc registers,
 * zero extra SMEM and zero extra registers!). */
template<bool FUSED, bool OUT_BF16 = false, bool HAS_LORA = false>
__global__ void __launch_bounds__(256, 2)
lcat_i8mm_kernel(const int8_t *__restrict__ A, const int8_t *__restrict__ B,
                 int32_t *__restrict__ C, int M, int N, int K,
                 const float *__restrict__ xs, const float *__restrict__ ws,
                 const float *__restrict__ bias, void *__restrict__ out_v,
                 const __nv_bfloat16 *__restrict__ lora_h = NULL,
                 const __nv_bfloat16 *__restrict__ lora_up = NULL,
                 int lora_rank = 0, int lora_ld_h = 0) {
    __shared__ __align__(128) int8_t As[3][I8MM_BM * I8MM_BK];
    __shared__ __align__(128) int8_t Bs[3][I8MM_BN * I8MM_BK];

    const int tid = threadIdx.x;
    /* 8-row L2 CTA swizzling: keep B tiles hot across 8 concurrent M tiles. */
    const int num_m = gridDim.y;
    const int num_n = gridDim.x;
    const int bid = blockIdx.y * num_n + blockIdx.x;
    const int group_size = 8 * num_n;
    const int group_id = bid / group_size;
    const int first_m = group_id * 8;
    const int gm_size = (num_m - first_m < 8) ? (num_m - first_m) : 8;
    const int rem = bid - group_id * group_size;
    const int bm = first_m + (rem % gm_size);
    const int bn = rem / gm_size;
    const int m0 = bm * I8MM_BM;
    const int n0 = bn * I8MM_BN;
    const int nk = K / I8MM_BK;
    const int full_m = (m0 + I8MM_BM <= M);
    const int full_n = (n0 + I8MM_BN <= N);

    /* Each thread copies 2 x 16B for A and 2 x 16B for B per BK=64 stage. */
    const int lr0 = tid >> 2;
    const int lr1 = lr0 + 64;
    const int lc = (tid & 3) << 4;
    const int sw_off0 = i8mm_swiz(lr0, lc);
    const int sw_off1 = i8mm_swiz(lr1, lc);
    const int8_t *A_p0 = A + (size_t)(m0 + lr0 < M ? m0 + lr0 : M - 1) * (size_t)K + lc;
    const int8_t *A_p1 = A + (size_t)(m0 + lr1 < M ? m0 + lr1 : M - 1) * (size_t)K + lc;
    const int8_t *B_p0 = B + (size_t)(n0 + lr0 < N ? n0 + lr0 : N - 1) * (size_t)K + lc;
    const int8_t *B_p1 = B + (size_t)(n0 + lr1 < N ? n0 + lr1 : N - 1) * (size_t)K + lc;
    const int ok_a0 = (m0 + lr0 < M) ? 16 : 0;
    const int ok_a1 = (m0 + lr1 < M) ? 16 : 0;
    const int ok_b0 = (n0 + lr0 < N) ? 16 : 0;
    const int ok_b1 = (n0 + lr1 < N) ? 16 : 0;

    #define I8MM_PREFETCH(stage, kb)                                          \
        do {                                                                  \
            const size_t koff = (size_t)(kb) * I8MM_BK;                       \
            if (full_m) {                                                     \
                i8mm_cp16_full(&As[stage][sw_off0], A_p0 + koff);             \
                i8mm_cp16_full(&As[stage][sw_off1], A_p1 + koff);             \
            } else {                                                          \
                i8mm_cp16(&As[stage][sw_off0], A_p0 + koff, ok_a0);           \
                i8mm_cp16(&As[stage][sw_off1], A_p1 + koff, ok_a1);           \
            }                                                                 \
            if (full_n) {                                                     \
                i8mm_cp16_full(&Bs[stage][sw_off0], B_p0 + koff);             \
                i8mm_cp16_full(&Bs[stage][sw_off1], B_p1 + koff);             \
            } else {                                                          \
                i8mm_cp16(&Bs[stage][sw_off0], B_p0 + koff, ok_b0);           \
                i8mm_cp16(&Bs[stage][sw_off1], B_p1 + koff, ok_b1);           \
            }                                                                 \
        } while (0)

    #define I8MM_COMMIT() asm volatile("cp.async.commit_group;\n" ::)
    #define I8MM_WAIT(n)  asm volatile("cp.async.wait_group %0;\n" :: "n"(n))

    /* Prologue: prime stages 0 and 1. */
    I8MM_PREFETCH(0, 0);
    I8MM_COMMIT();
    if (nk > 1) {
        I8MM_PREFETCH(1, 1);
        I8MM_COMMIT();
    }

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 1;          /* 0..3 -> 32 rows each */
    const int wn = warp & 1;           /* 0..1 -> 64 cols each */
    const int g = lane >> 2;           /* fragment row inside a 16x8 tile */
    const int t = lane & 3;            /* fragment 4-byte column group */
    const int ld_sub = lane >> 3;      /* 0..3 sub-matrix selector for ldmatrix.x4 */
    const int ld_rin = lane & 7;       /* 0..7 row within 8x16B sub-matrix */

    /* Precompute swizzled SMEM offsets for A (2 mt x 2 ks) and B (4 nt2 x 2 ks). */
    const int a_r0 = wm * 32 + ((ld_sub & 1) << 3) + ld_rin;
    const int a_r1 = a_r0 + 16;
    const int a_c0 = (ld_sub >> 1) << 4;
    const int a_c1 = a_c0 + 32;
    const int a_off[2][2] = {
        { i8mm_swiz(a_r0, a_c0), i8mm_swiz(a_r1, a_c0) },
        { i8mm_swiz(a_r0, a_c1), i8mm_swiz(a_r1, a_c1) }
    };
    const int b_base_r = wn * 64 + ((ld_sub >> 1) << 3) + ld_rin;
    const int b_c0 = (ld_sub & 1) << 4;
    const int b_c1 = b_c0 + 32;
    int b_off[2][4];
    #pragma unroll
    for (int nt2 = 0; nt2 < 4; ++nt2) {
        b_off[0][nt2] = i8mm_swiz(b_base_r + nt2 * 16, b_c0);
        b_off[1][nt2] = i8mm_swiz(b_base_r + nt2 * 16, b_c1);
    }

    union {
        int32_t i[2][8][4];
        float f[2][8][4];
    } acc;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) acc.i[i][j][kk] = 0;

    int stage = 0;
    for (int kb = 0; kb < nk; ++kb) {
        if (kb + 1 < nk) {
            I8MM_WAIT(1);
        } else {
            I8MM_WAIT(0);
        }
        __syncthreads();

        if (kb + 2 < nk) {
            int pstage = stage + 2;
            if (pstage >= 3) pstage -= 3;
            I8MM_PREFETCH(pstage, kb + 2);
            I8MM_COMMIT();
        }

        const int8_t *As_cur = As[stage];
        const int8_t *Bs_cur = Bs[stage];

        /* Double-buffer ks=0 and ks=1 fragments to overlap ldmatrix with MMA. */
        uint32_t af0[2][4], af1[2][4];
        i8mm_ldm4(af0[0][0], af0[0][1], af0[0][2], af0[0][3], &As_cur[a_off[0][0]]);
        i8mm_ldm4(af0[1][0], af0[1][1], af0[1][2], af0[1][3], &As_cur[a_off[0][1]]);

        #pragma unroll
        for (int nt2 = 0; nt2 < 4; ++nt2) {
            uint32_t bf[4];
            i8mm_ldm4(bf[0], bf[1], bf[2], bf[3], &Bs_cur[b_off[0][nt2]]);
            if (nt2 == 0) {
                i8mm_ldm4(af1[0][0], af1[0][1], af1[0][2], af1[0][3], &As_cur[a_off[1][0]]);
                i8mm_ldm4(af1[1][0], af1[1][1], af1[1][2], af1[1][3], &As_cur[a_off[1][1]]);
            }
            i8mm_mma(acc.i[0][nt2 * 2],     af0[0], &bf[0]);
            i8mm_mma(acc.i[0][nt2 * 2 + 1], af0[0], &bf[2]);
            i8mm_mma(acc.i[1][nt2 * 2],     af0[1], &bf[0]);
            i8mm_mma(acc.i[1][nt2 * 2 + 1], af0[1], &bf[2]);
        }
        #pragma unroll
        for (int nt2 = 0; nt2 < 4; ++nt2) {
            uint32_t bf[4];
            i8mm_ldm4(bf[0], bf[1], bf[2], bf[3], &Bs_cur[b_off[1][nt2]]);
            i8mm_mma(acc.i[0][nt2 * 2],     af1[0], &bf[0]);
            i8mm_mma(acc.i[0][nt2 * 2 + 1], af1[0], &bf[2]);
            i8mm_mma(acc.i[1][nt2 * 2],     af1[1], &bf[0]);
            i8mm_mma(acc.i[1][nt2 * 2 + 1], af1[1], &bf[2]);
        }

        stage++;
        if (stage == 3) stage = 0;
    }

    /* --- epilogue: int32 -> C, or scaled+bias (+ optional fused LoRA-Up) - */
    const int even_n = ((N & 1) == 0);
    if constexpr (FUSED && OUT_BF16 && HAS_LORA) {
        /* Step A: convert acc from int32 -> scaled+bias float IN-PLACE. */
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int row0 = m0 + wm * 32 + mt * 16 + g;
            const int row1 = row0 + 8;
            const float xs0 = (row0 < M) ? xs[row0] : 0.0f;
            const float xs1 = (row1 < M) ? xs[row1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col0 = n0 + wn * 64 + nt * 8 + t * 2;
                const int has0 = (col0 < N);
                const int has1 = (col0 + 1 < N);
                const float w0 = (has0 && ws) ? ws[col0] : 1.0f;
                const float w1 = (has1 && ws) ? ws[col0 + 1] : 1.0f;
                const float b0 = (has0 && bias) ? bias[col0] : 0.0f;
                const float b1 = (has1 && bias) ? bias[col0 + 1] : 0.0f;
                const float sc00 = ws ? (xs0 * w0) : xs0;
                const float sc01 = ws ? (xs0 * w1) : xs0;
                const float sc10 = ws ? (xs1 * w0) : xs1;
                const float sc11 = ws ? (xs1 * w1) : xs1;
                acc.f[mt][nt][0] = __fmaf_rn((float)acc.i[mt][nt][0], sc00, b0);
                acc.f[mt][nt][1] = __fmaf_rn((float)acc.i[mt][nt][1], sc01, b1);
                acc.f[mt][nt][2] = __fmaf_rn((float)acc.i[mt][nt][2], sc10, b0);
                acc.f[mt][nt][3] = __fmaf_rn((float)acc.i[mt][nt][3], sc11, b1);
            }
        }
        /* Step B: sync before reusing As[3]/Bs[3] for 32-BF16 (=64B) LoRA-Up! */
        __syncthreads();
        const int nr = lora_rank >> 5; /* rank / 32 BF16 (= 64B/stage) */
        const int lc_bf = lc >> 1;     /* byte offset -> BF16 offset (0,8,16,24) */
        const __nv_bfloat16 *H_p0 = lora_h + (size_t)(m0 + lr0 < M ? m0 + lr0 : M - 1) * (size_t)lora_ld_h + lc_bf;
        const __nv_bfloat16 *H_p1 = lora_h + (size_t)(m0 + lr1 < M ? m0 + lr1 : M - 1) * (size_t)lora_ld_h + lc_bf;
        const __nv_bfloat16 *U_p0 = lora_up + (size_t)(n0 + lr0 < N ? n0 + lr0 : N - 1) * (size_t)lora_rank + lc_bf;
        const __nv_bfloat16 *U_p1 = lora_up + (size_t)(n0 + lr1 < N ? n0 + lr1 : N - 1) * (size_t)lora_rank + lc_bf;

        #define I8MM_LORA_PREFETCH(st, rk)                                    \
            do {                                                              \
                const size_t roff = (size_t)(rk) * 32;                        \
                if (full_m) {                                                 \
                    i8mm_cp16_full(&As[st][sw_off0], H_p0 + roff);            \
                    i8mm_cp16_full(&As[st][sw_off1], H_p1 + roff);            \
                } else {                                                      \
                    i8mm_cp16(&As[st][sw_off0], H_p0 + roff, ok_a0);          \
                    i8mm_cp16(&As[st][sw_off1], H_p1 + roff, ok_a1);          \
                }                                                             \
                if (full_n) {                                                 \
                    i8mm_cp16_full(&Bs[st][sw_off0], U_p0 + roff);            \
                    i8mm_cp16_full(&Bs[st][sw_off1], U_p1 + roff);            \
                } else {                                                      \
                    i8mm_cp16(&Bs[st][sw_off0], U_p0 + roff, ok_b0);          \
                    i8mm_cp16(&Bs[st][sw_off1], U_p1 + roff, ok_b1);          \
                }                                                             \
            } while (0)

        if (nr > 0) {
            I8MM_LORA_PREFETCH(0, 0);
            I8MM_COMMIT();
        }
        if (nr > 1) {
            I8MM_LORA_PREFETCH(1, 1);
            I8MM_COMMIT();
        }
        int rstage = 0;
        for (int rkb = 0; rkb < nr; ++rkb) {
            if (rkb + 1 < nr) { I8MM_WAIT(1); } else { I8MM_WAIT(0); }
            __syncthreads();
            if (rkb + 2 < nr) {
                int pstage = rstage + 2;
                if (pstage >= 3) pstage -= 3;
                I8MM_LORA_PREFETCH(pstage, rkb + 2);
                I8MM_COMMIT();
            }
            const int8_t *As_cur = As[rstage];
            const int8_t *Bs_cur = Bs[rstage];
            uint32_t af0[2][4], af1[2][4];
            i8mm_ldm4(af0[0][0], af0[0][1], af0[0][2], af0[0][3], &As_cur[a_off[0][0]]);
            i8mm_ldm4(af0[1][0], af0[1][1], af0[1][2], af0[1][3], &As_cur[a_off[0][1]]);
            #pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                uint32_t bf[4];
                i8mm_ldm4(bf[0], bf[1], bf[2], bf[3], &Bs_cur[b_off[0][nt2]]);
                if (nt2 == 0) {
                    i8mm_ldm4(af1[0][0], af1[0][1], af1[0][2], af1[0][3], &As_cur[a_off[1][0]]);
                    i8mm_ldm4(af1[1][0], af1[1][1], af1[1][2], af1[1][3], &As_cur[a_off[1][1]]);
                }
                i8mm_mma_bf16(acc.f[0][nt2 * 2],     af0[0], &bf[0]);
                i8mm_mma_bf16(acc.f[0][nt2 * 2 + 1], af0[0], &bf[2]);
                i8mm_mma_bf16(acc.f[1][nt2 * 2],     af0[1], &bf[0]);
                i8mm_mma_bf16(acc.f[1][nt2 * 2 + 1], af0[1], &bf[2]);
            }
            #pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                uint32_t bf[4];
                i8mm_ldm4(bf[0], bf[1], bf[2], bf[3], &Bs_cur[b_off[1][nt2]]);
                i8mm_mma_bf16(acc.f[0][nt2 * 2],     af1[0], &bf[0]);
                i8mm_mma_bf16(acc.f[0][nt2 * 2 + 1], af1[0], &bf[2]);
                i8mm_mma_bf16(acc.f[1][nt2 * 2],     af1[1], &bf[0]);
                i8mm_mma_bf16(acc.f[1][nt2 * 2 + 1], af1[1], &bf[2]);
            }
            rstage++;
            if (rstage == 3) rstage = 0;
        }
        #undef I8MM_LORA_PREFETCH

        /* Step C: write final BF16 tile once (ZERO separate LoRA-Up HBM pass!). */
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int row0 = m0 + wm * 32 + mt * 16 + g;
            const int row1 = row0 + 8;
            const int ok0 = row0 < M;
            const int ok1 = row1 < M;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col0 = n0 + wn * 64 + nt * 8 + t * 2;
                if (col0 >= N) continue;
                const int has1 = (col0 + 1 < N);
                if (ok0) {
                    __nv_bfloat16 *dst0 = (__nv_bfloat16 *)out_v + (size_t)row0 * (size_t)N + col0;
                    if (even_n && has1) {
                        *reinterpret_cast<__nv_bfloat162 *>(dst0) =
                            __floats2bfloat162_rn(acc.f[mt][nt][0], acc.f[mt][nt][1]);
                    } else {
                        dst0[0] = __float2bfloat16(acc.f[mt][nt][0]);
                        if (has1) dst0[1] = __float2bfloat16(acc.f[mt][nt][1]);
                    }
                }
                if (ok1) {
                    __nv_bfloat16 *dst1 = (__nv_bfloat16 *)out_v + (size_t)row1 * (size_t)N + col0;
                    if (even_n && has1) {
                        *reinterpret_cast<__nv_bfloat162 *>(dst1) =
                            __floats2bfloat162_rn(acc.f[mt][nt][2], acc.f[mt][nt][3]);
                    } else {
                        dst1[0] = __float2bfloat16(acc.f[mt][nt][2]);
                        if (has1) dst1[1] = __float2bfloat16(acc.f[mt][nt][3]);
                    }
                }
            }
        }
    } else {
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int row0 = m0 + wm * 32 + mt * 16 + g;
        const int row1 = row0 + 8;
        const int ok0 = row0 < M;
        const int ok1 = row1 < M;
        if constexpr (!FUSED) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col0 = n0 + wn * 64 + nt * 8 + t * 2;
                if (col0 >= N) continue;
                if (ok0) {
                    int32_t *dst0 = C + (size_t)row0 * (size_t)N + col0;
                    if (even_n && col0 + 1 < N) {
                        *reinterpret_cast<int2 *>(dst0) =
                            make_int2(acc.i[mt][nt][0], acc.i[mt][nt][1]);
                    } else {
                        dst0[0] = acc.i[mt][nt][0];
                        if (col0 + 1 < N) dst0[1] = acc.i[mt][nt][1];
                    }
                }
                if (ok1) {
                    int32_t *dst1 = C + (size_t)row1 * (size_t)N + col0;
                    if (even_n && col0 + 1 < N) {
                        *reinterpret_cast<int2 *>(dst1) =
                            make_int2(acc.i[mt][nt][2], acc.i[mt][nt][3]);
                    } else {
                        dst1[0] = acc.i[mt][nt][2];
                        if (col0 + 1 < N) dst1[1] = acc.i[mt][nt][3];
                    }
                }
            }
        } else {
            const float xs0 = ok0 ? xs[row0] : 0.0f;
            const float xs1 = ok1 ? xs[row1] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int col0 = n0 + wn * 64 + nt * 8 + t * 2;
                if (col0 >= N) continue;
                const int has1 = (col0 + 1 < N);
                const float w0 = ws ? ws[col0] : 1.0f;
                const float w1 = (has1 && ws) ? ws[col0 + 1] : 1.0f;
                if (ok0) {
                    const float sc0 = ws ? (xs0 * w0) : xs0;
                    float v0 = __fmul_rn((float)acc.i[mt][nt][0], sc0);
                    if (bias) v0 = __fadd_rn(v0, bias[col0]);
                    if constexpr (OUT_BF16) {
                        __nv_bfloat16 *dst0 = (__nv_bfloat16 *)out_v + (size_t)row0 * (size_t)N + col0;
                        if (even_n && has1) {
                            const float sc1 = ws ? (xs0 * w1) : xs0;
                            float v1 = __fmul_rn((float)acc.i[mt][nt][1], sc1);
                            if (bias) v1 = __fadd_rn(v1, bias[col0 + 1]);
                            *reinterpret_cast<__nv_bfloat162 *>(dst0) = __floats2bfloat162_rn(v0, v1);
                        } else {
                            dst0[0] = __float2bfloat16(v0);
                            if (has1) {
                                const float sc1 = ws ? (xs0 * w1) : xs0;
                                float v1 = __fmul_rn((float)acc.i[mt][nt][1], sc1);
                                if (bias) v1 = __fadd_rn(v1, bias[col0 + 1]);
                                dst0[1] = __float2bfloat16(v1);
                            }
                        }
                    } else {
                        float *dst0 = (float *)out_v + (size_t)row0 * (size_t)N + col0;
                        if (even_n && has1) {
                            const float sc1 = ws ? (xs0 * w1) : xs0;
                            float v1 = __fmul_rn((float)acc.i[mt][nt][1], sc1);
                            if (bias) v1 = __fadd_rn(v1, bias[col0 + 1]);
                            *reinterpret_cast<float2 *>(dst0) = make_float2(v0, v1);
                        } else {
                            dst0[0] = v0;
                            if (has1) {
                                const float sc1 = ws ? (xs0 * w1) : xs0;
                                float v1 = __fmul_rn((float)acc.i[mt][nt][1], sc1);
                                if (bias) v1 = __fadd_rn(v1, bias[col0 + 1]);
                                dst0[1] = v1;
                            }
                        }
                    }
                }
                if (ok1) {
                    const float sc0 = ws ? (xs1 * w0) : xs1;
                    float v0 = __fmul_rn((float)acc.i[mt][nt][2], sc0);
                    if (bias) v0 = __fadd_rn(v0, bias[col0]);
                    if constexpr (OUT_BF16) {
                        __nv_bfloat16 *dst1 = (__nv_bfloat16 *)out_v + (size_t)row1 * (size_t)N + col0;
                        if (even_n && has1) {
                            const float sc1 = ws ? (xs1 * w1) : xs1;
                            float v1 = __fmul_rn((float)acc.i[mt][nt][3], sc1);
                            if (bias) v1 = __fadd_rn(v1, bias[col0 + 1]);
                            *reinterpret_cast<__nv_bfloat162 *>(dst1) = __floats2bfloat162_rn(v0, v1);
                        } else {
                            dst1[0] = __float2bfloat16(v0);
                            if (has1) {
                                const float sc1 = ws ? (xs1 * w1) : xs1;
                                float v1 = __fmul_rn((float)acc.i[mt][nt][3], sc1);
                                if (bias) v1 = __fadd_rn(v1, bias[col0 + 1]);
                                dst1[1] = __float2bfloat16(v1);
                            }
                        }
                    } else {
                        float *dst1 = (float *)out_v + (size_t)row1 * (size_t)N + col0;
                        if (even_n && has1) {
                            const float sc1 = ws ? (xs1 * w1) : xs1;
                            float v1 = __fmul_rn((float)acc.i[mt][nt][3], sc1);
                            if (bias) v1 = __fadd_rn(v1, bias[col0 + 1]);
                            *reinterpret_cast<float2 *>(dst1) = make_float2(v0, v1);
                        } else {
                            dst1[0] = v0;
                            if (has1) {
                                const float sc1 = ws ? (xs1 * w1) : xs1;
                                float v1 = __fmul_rn((float)acc.i[mt][nt][3], sc1);
                                if (bias) v1 = __fadd_rn(v1, bias[col0 + 1]);
                                dst1[1] = v1;
                            }
                        }
                    }
                }
            }
        }
    }
    }
    #undef I8MM_PREFETCH
    #undef I8MM_COMMIT
    #undef I8MM_WAIT
}

static int i8mm_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("LCAT_I8MMA");
        cached = (e && (!strcmp(e, "0") || !strcmp(e, "off"))) ? 0 : 1;
    }
    return cached;
}

int lcat_cuda_dev_gemm_i8_mma(const void *a_i8, int64_t m, int64_t k,
                              const void *b_i8, int64_t n, void *acc_i32) {
    if (!a_i8 || !b_i8 || !acc_i32 || m <= 0 || k <= 0 || n <= 0 ||
        m > INT_MAX || k > INT_MAX || n > INT_MAX)
        return set_error_msg("dev_gemm_i8_mma: bad arguments");
    if (!i8mm_enabled())
        return set_error_msg("dev_gemm_i8_mma: disabled by LCAT_I8MMA=0");
    /* The k-major B layout this kernel wants is the checkpoint layout, so a
     * caller that cannot supply it has to stay on the cuBLAS path (which
     * needs a transposed weight) rather than silently getting a wrong answer. */
    if (k % I8MM_BK)
        return set_error_msg("dev_gemm_i8_mma: k must be a multiple of 64");
    dim3 grid((unsigned)((n + I8MM_BN - 1) / I8MM_BN),
              (unsigned)((m + I8MM_BM - 1) / I8MM_BM));
    lcat_i8mm_kernel<false><<<grid, 256>>>((const int8_t *)a_i8, (const int8_t *)b_i8,
                                           (int32_t *)acc_i32, (int)m, (int)n, (int)k,
                                           NULL, NULL, NULL, NULL);
    return set_cuda_error("dev_gemm_i8_mma", cudaGetLastError());
}

/* P1-2: same MMA kernel, but the writeback already applies xs/ws/bias and
 * stores F32.  No int32 accumulator or second HBM pass is needed. */
int lcat_cuda_dev_gemm_i8_mma_fused(const void *a_i8, int64_t m, int64_t k,
                                    const void *b_i8, int64_t n,
                                    const float *xs, const float *w_scale,
                                    const float *bias, float *out) {
    if (!a_i8 || !b_i8 || !xs || !out || m <= 0 || k <= 0 || n <= 0 ||
        m > INT_MAX || k > INT_MAX || n > INT_MAX)
        return set_error_msg("dev_gemm_i8_mma_fused: bad arguments");
    if (!i8mm_enabled())
        return set_error_msg("dev_gemm_i8_mma_fused: disabled by LCAT_I8MMA=0");
    if (k % I8MM_BK)
        return set_error_msg("dev_gemm_i8_mma_fused: k must be a multiple of 64");
    dim3 grid((unsigned)((n + I8MM_BN - 1) / I8MM_BN),
              (unsigned)((m + I8MM_BM - 1) / I8MM_BM));
    lcat_i8mm_kernel<true, false><<<grid, 256>>>((const int8_t *)a_i8, (const int8_t *)b_i8,
                                          NULL, (int)m, (int)n, (int)k,
                                          xs, w_scale, bias, out);
    return set_cuda_error("dev_gemm_i8_mma_fused", cudaGetLastError());
}

int lcat_cuda_dev_gemm_i8_mma_fused_bf16(const void *a_i8, int64_t m, int64_t k,
                                         const void *b_i8, int64_t n,
                                         const float *xs, const float *w_scale,
                                         const float *bias, void *out_bf16) {
    if (!a_i8 || !b_i8 || !xs || !out_bf16 || m <= 0 || k <= 0 || n <= 0 ||
        m > INT_MAX || k > INT_MAX || n > INT_MAX)
        return set_error_msg("dev_gemm_i8_mma_fused_bf16: bad arguments");
    if (!i8mm_enabled())
        return set_error_msg("dev_gemm_i8_mma_fused_bf16: disabled by LCAT_I8MMA=0");
    if (k % I8MM_BK)
        return set_error_msg("dev_gemm_i8_mma_fused_bf16: k must be a multiple of 64");
    dim3 grid((unsigned)((n + I8MM_BN - 1) / I8MM_BN),
              (unsigned)((m + I8MM_BM - 1) / I8MM_BM));
    lcat_i8mm_kernel<true, true, false><<<grid, 256>>>(
        (const int8_t *)a_i8, (const int8_t *)b_i8,
        NULL, (int)m, (int)n, (int)k,
        xs, w_scale, bias, out_bf16);
    return set_cuda_error("dev_gemm_i8_mma_fused_bf16", cudaGetLastError());
}

int lcat_cuda_dev_gemm_i8_mma_fused_bf16_lora(
    const void *a_i8, int64_t m, int64_t k,
    const void *b_i8, int64_t n,
    const float *xs, const float *w_scale,
    const float *bias,
    const void *lora_h_bf16, int64_t lora_ld_h,
    const void *lora_up_bf16, int64_t lora_rank,
    void *out_bf16) {
    if (!a_i8 || !b_i8 || !xs || !out_bf16 || !lora_h_bf16 || !lora_up_bf16 ||
        m <= 0 || k <= 0 || n <= 0 || lora_rank <= 0 || lora_ld_h < lora_rank ||
        m > INT_MAX || k > INT_MAX || n > INT_MAX)
        return set_error_msg("dev_gemm_i8_mma_fused_bf16_lora: bad arguments");
    if (!i8mm_enabled())
        return set_error_msg("dev_gemm_i8_mma_fused_bf16_lora: disabled by LCAT_I8MMA=0");
    if ((k % I8MM_BK) || (lora_rank % 32) || (lora_ld_h % 8) ||
        (((uintptr_t)lora_h_bf16) & 15u) || (((uintptr_t)lora_up_bf16) & 15u))
        return set_error_msg("dev_gemm_i8_mma_fused_bf16_lora: bad alignment");
    dim3 grid((unsigned)((n + I8MM_BN - 1) / I8MM_BN),
              (unsigned)((m + I8MM_BM - 1) / I8MM_BM));
    lcat_i8mm_kernel<true, true, true><<<grid, 256>>>(
        (const int8_t *)a_i8, (const int8_t *)b_i8,
        NULL, (int)m, (int)n, (int)k,
        xs, w_scale, bias, out_bf16,
        (const __nv_bfloat16 *)lora_h_bf16,
        (const __nv_bfloat16 *)lora_up_bf16,
        (int)lora_rank, (int)lora_ld_h);
    return set_cuda_error("dev_gemm_i8_mma_fused_bf16_lora", cudaGetLastError());
}

/* M11h: the whole W8A8 linear in one call, against the checkpoint layout.
 * Same contract as lcat_cuda_dev_linear_w8a8 but the weight stays [n,k] (no
 * transpose pass) and the GEMM runs on the mma.sync kernel. */
int lcat_cuda_dev_linear_i8_mma(const float *x, int64_t m, int64_t k,
                                const void *w_i8, const float *w_scale,
                                int64_t n, const float *bias, void *q_i8,
                                float *xs, void *acc_i32, float *out) {
    if (!lcat_cuda_dev_rotquant(x, m, k, q_i8, xs)) return 0;
    if (!lcat_cuda_dev_gemm_i8_mma(q_i8, m, k, w_i8, n, acc_i32)) return 0;
    if (!lcat_cuda_dev_scale_i32(acc_i32, xs, w_scale, bias, m, n, out))
        return 0;
    return 1;
}

/* P1-2: rotquant + one MMA launch, no int32 scratch and no scale kernel. */
int lcat_cuda_dev_linear_i8_mma_fused(const float *x, int64_t m, int64_t k,
                                      const void *w_i8, const float *w_scale,
                                      int64_t n, const float *bias, void *q_i8,
                                      float *xs, float *out) {
    if (!lcat_cuda_dev_rotquant(x, m, k, q_i8, xs)) return 0;
    if (!lcat_cuda_dev_gemm_i8_mma_fused(q_i8, m, k, w_i8, n, xs, w_scale,
                                         bias, out)) return 0;
    return 1;
}

/* M11i: in-place LoRA fold on a ConvRot int8 weight.
 *
 * Dequantise -> add the rank-r delta -> requantise, in row chunks.  Chunking
 * bounds the f32 staging: the DiT's widest matrix is 11008 wide, so a full
 * [n,k] f32 pair would be 360 MB of transient VRAM on a card already running
 * at 60% weight residency.  512 rows caps the pair at 45 MB.
 *
 * The delta is computed in the [n,k] orientation the ConvRot payload uses, so
 * `lcat_cuda_dev_lora_fold_bf16` is not reusable here -- it folds into the
 * [in,out] layout of the bf16 weight slots.
 */
static void *g_fold_i8_w = NULL, *g_fold_i8_d = NULL;
static size_t g_fold_i8_cap = 0;

int lcat_cuda_convrot_fold_i8(void *q_i8, float *sc, int64_t n, int64_t k,
                              const float *up_f32, const float *down_f32,
                              int64_t r, float alpha) {
    if (!q_i8 || !sc || !up_f32 || !down_f32 || n <= 0 || k <= 0 || r <= 0 ||
        n > INT_MAX || k > INT_MAX)
        return set_error_msg("convrot_fold_i8: bad arguments");
    if (k % LCAT_FOLD_GRP)
        return set_error_msg("convrot_fold_i8: k must be a multiple of 256");

    const int64_t chunk = 512;
    const size_t need = (size_t)chunk * (size_t)k * sizeof(float);
    if (!g_fold_i8_w || g_fold_i8_cap < need) {
        if (g_fold_i8_w) lcat_cuda_dev_free((float *)g_fold_i8_w);
        if (g_fold_i8_d) lcat_cuda_dev_free((float *)g_fold_i8_d);
        g_fold_i8_w = lcat_cuda_dev_alloc_bytes(need);
        g_fold_i8_d = lcat_cuda_dev_alloc_bytes(need);
        g_fold_i8_cap = (g_fold_i8_w && g_fold_i8_d) ? need : 0;
        if (!g_fold_i8_cap)
            return set_error_msg("convrot_fold_i8: staging OOM");
    }

    int8_t *q = (int8_t *)q_i8;
    float *W = (float *)g_fold_i8_w, *D = (float *)g_fold_i8_d;
    for (int64_t start = 0; start < n; start += chunk) {
        const int64_t rows = (n - start) < chunk ? (n - start) : chunk;
        if (!lcat_cuda_convrot_dequantize_f32_into(q + start * k, sc + start,
                                                   (uint64_t)rows, (uint64_t)k,
                                                   0, W))
            return 0;
        /* D = up[start..start+rows] @ down, both already [rows,r] and [r,k] */
        if (!lcat_cuda_dev_linear(up_f32 + start * r, rows, r,
                                  down_f32, k, NULL, D))
            return 0;
        if (!lcat_cuda_dev_scale_add(W, D, alpha, (size_t)rows * (size_t)k))
            return 0;
        lcat_convrot_requant_i8_kernel<<<(unsigned)rows, LCAT_FOLD_GRP>>>(
            W, q + start * k, sc + start, (int)rows, (int)k);
        if (cudaGetLastError() != cudaSuccess)
            return set_cuda_error("convrot_fold_i8", cudaGetLastError());
    }
    return 1;
}

int lcat_cuda_dev_scale_i32(const void *acc_i32, const float *xs,
                            const float *w_scale, const float *bias,
                            int64_t m, int64_t n, float *out) {
    if (!acc_i32 || !xs || !out || m <= 0 || n <= 0 || m > 65535 || n > INT_MAX)
        return set_error_msg("dev_scale_i32: bad arguments");
    dim3 grid((unsigned)((n + 255) / 256), (unsigned)m);
    if (grid.x > 1024) grid.x = 1024;
    lcat_i32_scale_kernel<<<grid, 256>>>((const int32_t *)acc_i32, xs, w_scale,
                                         bias, out, (int)n);
    return set_cuda_error("dev_scale_i32", cudaGetLastError());
}

int lcat_cuda_dev_linear_w8a8(const float *x, int64_t m, int64_t k,
                              const void *w_i8, const float *w_scale,
                              int64_t n, const float *bias, void *q_i8,
                              float *xs, void *acc_i32, float *out) {
    if (!lcat_cuda_dev_rotquant(x, m, k, q_i8, xs)) return 0;
    if (!lcat_cuda_dev_gemm_i8(q_i8, m, k, w_i8, n, acc_i32)) return 0;
    if (!lcat_cuda_dev_scale_i32(acc_i32, xs, w_scale, bias, m, n, out))
        return 0;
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

int lcat_cuda_dev_layernorm_eps(const float *x, const float *gain,
                                const float *bias, int64_t rows, int64_t dim,
                                float eps, float *out) {
    if (!x || !out || rows <= 0 || dim <= 0 || rows > INT_MAX || eps <= 0.0f)
        return set_error_msg("dev_layernorm: bad arguments");
    lcat_layernorm_kernel<<<(int)rows, 256>>>(x, gain, bias, out, (int)dim,
                                              eps, gain != NULL, bias != NULL);
    return 1;
}

/* DiT default (eps 1e-6). Whisper's LayerNorm uses 1e-5, so it calls the
 * _eps form directly; the two epsilons are NOT interchangeable (measured: the
 * 10x difference alone pushed Whisper's max abs error to 1.9 vs a 1.36 gate). */
int lcat_cuda_dev_layernorm(const float *x, const float *gain,
                            const float *bias, int64_t rows, int64_t dim,
                            float *out) {
    return lcat_cuda_dev_layernorm_eps(x, gain, bias, rows, dim, 1e-6f, out);
}

int lcat_cuda_dev_layernorm_affine(const float *x, const float *gain,
                                   const float *bias, const float *scale,
                                   const float *shift, int64_t rows,
                                   int64_t dim, float *out) {
    if (!x || !scale || !shift || !out || rows <= 0 || dim <= 0 ||
        rows > INT_MAX)
        return set_error_msg("dev_layernorm_affine: bad arguments");
    lcat_layernorm_affine_kernel<<<(int)rows, 256>>>(
        x, gain, bias, scale, shift, out, (int)dim, 1e-6f,
        gain != NULL, bias != NULL);
    return set_cuda_error("dev_layernorm_affine", cudaGetLastError());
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
int lcat_cuda_dev_apply_rope_heads(float *q, float *k, const float *cos,
                                   const float *sin, int64_t rows, int64_t dim,
                                   int64_t head_dim, int64_t heads, int has_k) {
    if (!q || !cos || !sin || rows <= 0 || dim <= 0 || (dim & 1) ||
        head_dim < 2 || (head_dim & 1) || heads < 1 || dim % head_dim != 0 ||
        rows % heads != 0)
        return set_error_msg("dev_apply_rope_heads: bad arguments");
    int64_t pairs = rows * (dim / 2);
    if (pairs > INT_MAX) return set_error_msg("dev_apply_rope: too many pairs");
    lcat_apply_rope_kernel<<<(int)((pairs + 255) / 256), 256>>>(
        q, has_k ? k : NULL, cos, sin, (int)pairs, (int)dim, (int)head_dim,
        (int)heads, has_k);
    return 1;
}

/* Legacy form: the table repeats the same rotation for every head, so the
 * row width is one head's width. */
int lcat_cuda_dev_apply_rope(float *q, float *k, const float *cos,
                             const float *sin, int64_t rows, int64_t dim,
                             int has_k) {
    return lcat_cuda_dev_apply_rope_heads(q, k, cos, sin, rows, dim, dim, 1,
                                          has_k);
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

/* ======================================================================== */
/* C-1: Native BF16 DiT / Audio activation kernels (FP32 internal math)     */
/* ======================================================================== */
__global__ void lcat_layernorm_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                           const float *__restrict__ gain,
                                           const float *__restrict__ bias,
                                           __nv_bfloat16 *__restrict__ out,
                                           int dim, float eps,
                                           int has_gain, int has_bias) {
    __shared__ float scratch[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16 *src = x + (int64_t)row * dim;
    __nv_bfloat16 *dst = out + (int64_t)row * dim;

    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x)
        sum += __bfloat162float(src[i]);
    scratch[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) scratch[tid] += scratch[tid + off];
        __syncthreads();
    }
    float mean = scratch[0] / (float)dim;
    __syncthreads();

    float var = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float d = __bfloat162float(src[i]) - mean;
        var += d * d;
    }
    scratch[tid] = var;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) scratch[tid] += scratch[tid + off];
        __syncthreads();
    }
    float inv = rsqrtf(scratch[0] / (float)dim + eps);
    __syncthreads();

    for (int i = tid; i < dim; i += blockDim.x) {
        float v = (__bfloat162float(src[i]) - mean) * inv;
        if (has_gain) v *= __ldg(gain + i);
        if (has_bias) v += __ldg(bias + i);
        dst[i] = __float2bfloat16(v);
    }
}

__global__ void lcat_layernorm_affine_bf16_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const float *__restrict__ gain, const float *__restrict__ bias,
    const float *__restrict__ scale, const float *__restrict__ shift,
    __nv_bfloat16 *__restrict__ out, int dim, float eps,
    int has_gain, int has_bias) {
    __shared__ float scratch[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16 *src = x + (int64_t)row * dim;
    __nv_bfloat16 *dst = out + (int64_t)row * dim;

    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x)
        sum += __bfloat162float(src[i]);
    scratch[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) scratch[tid] += scratch[tid + off];
        __syncthreads();
    }
    float mean = scratch[0] / (float)dim;
    __syncthreads();

    float var = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float d = __bfloat162float(src[i]) - mean;
        var += d * d;
    }
    scratch[tid] = var;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) scratch[tid] += scratch[tid + off];
        __syncthreads();
    }
    float inv = rsqrtf(scratch[0] / (float)dim + eps);
    __syncthreads();

    for (int i = tid; i < dim; i += blockDim.x) {
        float v = (__bfloat162float(src[i]) - mean) * inv;
        if (has_gain) v *= __ldg(gain + i);
        if (has_bias) v += __ldg(bias + i);
        v = v * (1.0f + __ldg(scale + i)) + __ldg(shift + i);
        dst[i] = __float2bfloat16(v);
    }
}

__global__ void lcat_rmsnorm_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                         const float *__restrict__ gain,
                                         __nv_bfloat16 *__restrict__ out,
                                         int dim) {
    __shared__ float scratch[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16 *src = x + (int64_t)row * dim;
    __nv_bfloat16 *dst = out + (int64_t)row * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = __bfloat162float(src[i]);
        ss += v * v;
    }
    scratch[tid] = ss;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) scratch[tid] += scratch[tid + off];
        __syncthreads();
    }
    if (tid == 0) scratch[0] = rsqrtf(scratch[0] / (float)dim + 1e-6f);
    __syncthreads();
    float inv = scratch[0];
    for (int i = tid; i < dim; i += blockDim.x)
        dst[i] = __float2bfloat16(__bfloat162float(src[i]) * inv * __ldg(gain + i));
}

__global__ void lcat_apply_rope_heads_bf16_kernel(
    __nv_bfloat162 *__restrict__ q2, __nv_bfloat162 *__restrict__ k2,
    const float *__restrict__ cos_t, const float *__restrict__ sin_t,
    int64_t pairs, int half_dim, int half_hd, int heads, int has_k) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         i < pairs; i += (int64_t)gridDim.x * blockDim.x) {
        int pair_index = (int)(i % half_dim);
        int64_t row = i / half_dim;
        int64_t cbase = (row / heads) * ((int64_t)half_hd * 2) +
                        (int64_t)(pair_index % half_hd) * 2;
        float c = __ldg(cos_t + cbase);
        float s = __ldg(sin_t + cbase);
        float2 qv = __bfloat1622float2(q2[i]);
        q2[i] = __floats2bfloat162_rn(qv.x * c - qv.y * s, qv.x * s + qv.y * c);
        if (has_k) {
            float2 kv = __bfloat1622float2(k2[i]);
            k2[i] = __floats2bfloat162_rn(kv.x * c - kv.y * s, kv.x * s + kv.y * c);
        }
    }
}

__global__ void lcat_silu_mul_bf16_io_kernel(const __nv_bfloat16 *__restrict__ a,
                                             const __nv_bfloat16 *__restrict__ b,
                                             __nv_bfloat16 *__restrict__ out,
                                             int64_t n) {
    if ((n & 1) == 0) {
        const __nv_bfloat162 *a2 = (const __nv_bfloat162 *)a;
        const __nv_bfloat162 *b2 = (const __nv_bfloat162 *)b;
        __nv_bfloat162 *o2 = (__nv_bfloat162 *)out;
        int64_t n2 = n >> 1;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < n2; i += (int64_t)gridDim.x * blockDim.x) {
            float2 va = __bfloat1622float2(a2[i]);
            float2 vb = __bfloat1622float2(b2[i]);
            float r0 = (va.x / (1.0f + __expf(-va.x))) * vb.x;
            float r1 = (va.y / (1.0f + __expf(-va.y))) * vb.y;
            o2[i] = __floats2bfloat162_rn(r0, r1);
        }
    } else {
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < n; i += (int64_t)gridDim.x * blockDim.x) {
            float va = __bfloat162float(a[i]);
            float vb = __bfloat162float(b[i]);
            out[i] = __float2bfloat16((va / (1.0f + __expf(-va))) * vb);
        }
    }
}

__global__ void lcat_dev_add_bf16_kernel(__nv_bfloat16 *__restrict__ dst,
                                         const __nv_bfloat16 *__restrict__ src,
                                         int64_t n) {
    if ((n & 1) == 0) {
        __nv_bfloat162 *d2 = (__nv_bfloat162 *)dst;
        const __nv_bfloat162 *s2 = (const __nv_bfloat162 *)src;
        int64_t n2 = n >> 1;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < n2; i += (int64_t)gridDim.x * blockDim.x) {
            float2 vd = __bfloat1622float2(d2[i]);
            float2 vs = __bfloat1622float2(s2[i]);
            d2[i] = __floats2bfloat162_rn(vd.x + vs.x, vd.y + vs.y);
        }
    } else {
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < n; i += (int64_t)gridDim.x * blockDim.x)
            dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

__global__ void lcat_gated_residual_bf16_kernel(__nv_bfloat16 *__restrict__ x,
                                                const __nv_bfloat16 *__restrict__ y,
                                                const float *__restrict__ gate,
                                                int64_t n, int dim) {
    if ((dim & 1) == 0) {
        __nv_bfloat162 *x2 = (__nv_bfloat162 *)x;
        const __nv_bfloat162 *y2 = (const __nv_bfloat162 *)y;
        int64_t n2 = n >> 1;
        int hdim = dim >> 1;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < n2; i += (int64_t)gridDim.x * blockDim.x) {
            int hd = (int)(i % hdim);
            float2 vx = __bfloat1622float2(x2[i]);
            float2 vy = __bfloat1622float2(y2[i]);
            float g0 = __ldg(gate + (hd << 1));
            float g1 = __ldg(gate + (hd << 1) + 1);
            x2[i] = __floats2bfloat162_rn(vx.x + vy.x * g0, vx.y + vy.y * g1);
        }
    } else {
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < n; i += (int64_t)gridDim.x * blockDim.x) {
            int d = (int)(i % dim);
            float vx = __bfloat162float(x[i]);
            float vy = __bfloat162float(y[i]);
            x[i] = __float2bfloat16(vx + vy * __ldg(gate + d));
        }
    }
}

__global__ void lcat_split_kv_bf16_kernel(const __nv_bfloat16 *__restrict__ src,
                                          __nv_bfloat16 *__restrict__ k,
                                          __nv_bfloat16 *__restrict__ v,
                                          int rows, int half) {
    if ((half & 1) == 0) {
        int h2 = half >> 1;
        int64_t total2 = (int64_t)rows * h2;
        const __nv_bfloat162 *s2 = (const __nv_bfloat162 *)src;
        __nv_bfloat162 *k2 = (__nv_bfloat162 *)k;
        __nv_bfloat162 *v2 = (__nv_bfloat162 *)v;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < total2; i += (int64_t)gridDim.x * blockDim.x) {
            int64_t r = i / h2;
            int c = (int)(i - r * h2);
            const __nv_bfloat162 *row = s2 + r * 2 * h2;
            k2[i] = row[c];
            v2[i] = row[c + h2];
        }
    } else {
        int64_t total = (int64_t)rows * half;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < total; i += (int64_t)gridDim.x * blockDim.x) {
            int64_t r = i / half;
            int c = (int)(i - r * half);
            const __nv_bfloat16 *row = src + r * 2 * half;
            k[i] = row[c];
            v[i] = row[c + half];
        }
    }
}

__global__ void lcat_rope_1d_pos_batched_bf16_kernel(
    __nv_bfloat162 *__restrict__ q2, const float *__restrict__ pos,
    int total_rows, int pos_mod, int heads, int dim) {
    const int half_d = dim >> 1;
    const int64_t total_pairs = (int64_t)total_rows * heads * half_d;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_pairs; idx += (int64_t)gridDim.x * blockDim.x) {
        int j = (int)(idx % half_d);
        int64_t rest = idx / half_d;
        int r = (int)(rest / heads);
        int pr = pos_mod > 0 ? (r % pos_mod) : r;
        double omega = 1.0 / pow(10000.0, (double)(2 * j) / (double)dim);
        double angle = (double)pos[pr] * omega;
        float c = cosf((float)angle), s = sinf((float)angle);
        float2 v = __bfloat1622float2(q2[idx]);
        q2[idx] = __floats2bfloat162_rn(v.x * c - v.y * s, v.x * s + v.y * c);
    }
}

__global__ void lcat_lerp_bf16_kernel(__nv_bfloat16 *__restrict__ dst,
                                      const __nv_bfloat16 *__restrict__ src,
                                      float t, int64_t n) {
    if ((n & 1) == 0) {
        __nv_bfloat162 *d2 = (__nv_bfloat162 *)dst;
        const __nv_bfloat162 *s2 = (const __nv_bfloat162 *)src;
        int64_t n2 = n >> 1;
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < n2; i += (int64_t)gridDim.x * blockDim.x) {
            float2 vd = __bfloat1622float2(d2[i]);
            float2 vs = __bfloat1622float2(s2[i]);
            d2[i] = __floats2bfloat162_rn(vd.x + t * (vs.x - vd.x),
                                          vd.y + t * (vs.y - vd.y));
        }
    } else {
        for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
             i < n; i += (int64_t)gridDim.x * blockDim.x) {
            float vd = __bfloat162float(dst[i]);
            float vs = __bfloat162float(src[i]);
            dst[i] = __float2bfloat16(vd + t * (vs - vd));
        }
    }
}

int lcat_cuda_dev_layernorm_bf16(const void *x_bf16, const float *gain,
                                 const float *bias, int64_t rows, int64_t dim,
                                 void *out_bf16) {
    if (!x_bf16 || !out_bf16 || rows <= 0 || dim <= 0 || rows > INT_MAX)
        return set_error_msg("dev_layernorm_bf16: bad arguments");
    lcat_layernorm_bf16_kernel<<<(int)rows, 256>>>(
        (const __nv_bfloat16 *)x_bf16, gain, bias, (__nv_bfloat16 *)out_bf16,
        (int)dim, 1e-6f, gain != NULL, bias != NULL);
    return set_cuda_error("dev_layernorm_bf16", cudaGetLastError());
}

int lcat_cuda_dev_layernorm_affine_bf16(const void *x_bf16, const float *gain,
                                        const float *bias, const float *scale,
                                        const float *shift, int64_t rows,
                                        int64_t dim, void *out_bf16) {
    if (!x_bf16 || !scale || !shift || !out_bf16 || rows <= 0 || dim <= 0 ||
        rows > INT_MAX)
        return set_error_msg("dev_layernorm_affine_bf16: bad arguments");
    lcat_layernorm_affine_bf16_kernel<<<(int)rows, 256>>>(
        (const __nv_bfloat16 *)x_bf16, gain, bias, scale, shift,
        (__nv_bfloat16 *)out_bf16, (int)dim, 1e-6f, gain != NULL, bias != NULL);
    return set_cuda_error("dev_layernorm_affine_bf16", cudaGetLastError());
}

int lcat_cuda_dev_rmsnorm_bf16(const void *x_bf16, const float *gain,
                               int64_t rows, int64_t dim, void *out_bf16) {
    if (!x_bf16 || !gain || !out_bf16 || rows <= 0 || dim <= 0 || rows > INT_MAX)
        return set_error_msg("dev_rmsnorm_bf16: bad arguments");
    int thr = dim <= 128 ? 128 : 256;
    lcat_rmsnorm_bf16_kernel<<<(int)rows, thr>>>(
        (const __nv_bfloat16 *)x_bf16, gain, (__nv_bfloat16 *)out_bf16, (int)dim);
    return set_cuda_error("dev_rmsnorm_bf16", cudaGetLastError());
}

int lcat_cuda_dev_apply_rope_heads_bf16(void *q_bf16, void *k_bf16,
                                        const float *cos, const float *sin,
                                        int64_t rows, int64_t dim,
                                        int64_t head_dim, int64_t heads,
                                        int has_k) {
    if (!q_bf16 || !cos || !sin || rows <= 0 || dim <= 0 || (dim & 1) ||
        head_dim < 2 || (head_dim & 1) || heads < 1 || dim % head_dim != 0 ||
        rows % heads != 0)
        return set_error_msg("dev_apply_rope_heads_bf16: bad arguments");
    int64_t pairs = rows * (dim / 2);
    int blocks = (int)((pairs + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_apply_rope_heads_bf16_kernel<<<blocks, 256>>>(
        (__nv_bfloat162 *)q_bf16, has_k ? (__nv_bfloat162 *)k_bf16 : NULL,
        cos, sin, pairs, (int)(dim / 2), (int)(head_dim / 2),
        (int)heads, has_k);
    return set_cuda_error("dev_apply_rope_heads_bf16", cudaGetLastError());
}

int lcat_cuda_dev_silu_mul_bf16_io(const void *a_bf16, const void *b_bf16,
                                   int64_t n, void *out_bf16) {
    if (!a_bf16 || !b_bf16 || !out_bf16 || n <= 0)
        return set_error_msg("dev_silu_mul_bf16_io: bad arguments");
    int64_t work = (n & 1) == 0 ? (n >> 1) : n;
    int blocks = (int)((work + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_silu_mul_bf16_io_kernel<<<blocks, 256>>>(
        (const __nv_bfloat16 *)a_bf16, (const __nv_bfloat16 *)b_bf16,
        (__nv_bfloat16 *)out_bf16, n);
    return set_cuda_error("dev_silu_mul_bf16_io", cudaGetLastError());
}

int lcat_cuda_dev_add_bf16(void *dst_bf16, const void *src_bf16, int64_t n) {
    if (!dst_bf16 || !src_bf16 || n <= 0)
        return set_error_msg("dev_add_bf16: bad arguments");
    int64_t work = (n & 1) == 0 ? (n >> 1) : n;
    int blocks = (int)((work + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_dev_add_bf16_kernel<<<blocks, 256>>>(
        (__nv_bfloat16 *)dst_bf16, (const __nv_bfloat16 *)src_bf16, n);
    return set_cuda_error("dev_add_bf16", cudaGetLastError());
}

int lcat_cuda_dev_gated_residual_bf16(void *x_bf16, const void *y_bf16,
                                      const float *gate, int64_t n,
                                      int64_t dim) {
    if (!x_bf16 || !y_bf16 || !gate || n <= 0 || dim <= 0)
        return set_error_msg("dev_gated_residual_bf16: bad arguments");
    int64_t work = (dim & 1) == 0 ? (n >> 1) : n;
    int blocks = (int)((work + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_gated_residual_bf16_kernel<<<blocks, 256>>>(
        (__nv_bfloat16 *)x_bf16, (const __nv_bfloat16 *)y_bf16,
        gate, n, (int)dim);
    return set_cuda_error("dev_gated_residual_bf16", cudaGetLastError());
}

int lcat_cuda_dev_split_kv_bf16(const void *kv_bf16, void *k_bf16, void *v_bf16,
                                int64_t rows, int64_t half) {
    if (!kv_bf16 || !k_bf16 || !v_bf16 || rows <= 0 || half <= 0 ||
        rows > INT_MAX || half > INT_MAX)
        return set_error_msg("dev_split_kv_bf16: bad arguments");
    int64_t total = rows * half;
    int64_t work = (half & 1) == 0 ? (total >> 1) : total;
    int blocks = (int)((work + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_split_kv_bf16_kernel<<<blocks, 256>>>(
        (const __nv_bfloat16 *)kv_bf16, (__nv_bfloat16 *)k_bf16,
        (__nv_bfloat16 *)v_bf16, (int)rows, (int)half);
    return set_cuda_error("dev_split_kv_bf16", cudaGetLastError());
}

int lcat_cuda_dev_rope_1d_batched_bf16(void *q_bf16, const float *pos,
                                       int64_t batch, int64_t rows, int heads,
                                       int dim) {
    if (!q_bf16 || !pos || batch <= 0 || rows <= 0 || heads <= 0 || dim <= 0 ||
        (dim & 1))
        return set_error_msg("dev_rope_1d_batched_bf16: bad arguments");
    int64_t total_rows = batch * rows;
    int64_t pairs = total_rows * (int64_t)heads * (dim / 2);
    int blocks = (int)((pairs + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_rope_1d_pos_batched_bf16_kernel<<<blocks, 256>>>(
        (__nv_bfloat162 *)q_bf16, pos, (int)total_rows, (int)rows, heads, dim);
    return set_cuda_error("dev_rope_1d_batched_bf16", cudaGetLastError());
}

int lcat_cuda_dev_lerp_bf16(void *dst_bf16, const void *src_bf16, float t,
                            int64_t n) {
    if (!dst_bf16 || !src_bf16 || n <= 0)
        return set_error_msg("dev_lerp_bf16: bad arguments");
    int64_t work = (n & 1) == 0 ? (n >> 1) : n;
    int blocks = (int)((work + 255) / 256);
    if (blocks > 65535) blocks = 65535;
    lcat_lerp_bf16_kernel<<<blocks, 256>>>(
        (__nv_bfloat16 *)dst_bf16, (const __nv_bfloat16 *)src_bf16, t, n);
    return set_cuda_error("dev_lerp_bf16", cudaGetLastError());
}

/* D-2: Fused head-wise RMSNorm + 3D RoPE for BF16 Q and (optional) K.
 * Specialised for head_dim == 128: 64 threads (2 warps) per (row, head),
 * 1 pair per thread -> 1 coalesced 32-bit load, 1 warp-shuffle reduction,
 * 1 __syncthreads, in-register RoPE rotation, 1 coalesced 32-bit store. */
__global__ void lcat_rmsnorm_rope_hd128_bf16_kernel(
    __nv_bfloat162 *__restrict__ q2, __nv_bfloat162 *__restrict__ k2,
    const float *__restrict__ q_gain, const float *__restrict__ k_gain,
    const float *__restrict__ cos_t, const float *__restrict__ sin_t,
    int heads) {
    __shared__ float sw[2];
    const int row = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int is_k = (int)blockIdx.z;
    const int tid = threadIdx.x; /* 0..63 */
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __nv_bfloat162 *base2 = (is_k ? k2 : q2) + ((int64_t)row * heads + h) * 64;
    const float *gain = is_k ? k_gain : q_gain;
    float2 v = __bfloat1622float2(base2[tid]);
    float ss = v.x * v.x + v.y * v.y;
    #pragma unroll
    for (int off = 16; off; off >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    float inv = rsqrtf((sw[0] + sw[1]) * (1.0f / 128.0f) + 1e-6f);

    float g0 = __ldg(gain + tid * 2);
    float g1 = __ldg(gain + tid * 2 + 1);
    float x0 = v.x * inv * g0;
    float x1 = v.y * inv * g1;
    const int64_t cidx = (int64_t)row * 128 + tid * 2;
    float c = __ldg(cos_t + cidx);
    float s = __ldg(sin_t + cidx);
    base2[tid] = __floats2bfloat162_rn(x0 * c - x1 * s, x0 * s + x1 * c);
}

int lcat_cuda_dev_rmsnorm_rope_heads_bf16(void *q_bf16, void *k_bf16,
                                          const float *q_gain,
                                          const float *k_gain,
                                          const float *cos, const float *sin,
                                          int64_t rows, int64_t heads,
                                          int64_t head_dim) {
    if (!q_bf16 || !q_gain || !cos || !sin || rows <= 0 || heads <= 0 ||
        head_dim != 128 || rows > INT_MAX || heads > 65535 ||
        (k_bf16 && !k_gain))
        return set_error_msg("dev_rmsnorm_rope_heads_bf16: bad arguments");
    dim3 grid((unsigned)rows, (unsigned)heads, k_bf16 ? 2u : 1u);
    lcat_rmsnorm_rope_hd128_bf16_kernel<<<grid, 64>>>(
        (__nv_bfloat162 *)q_bf16, (__nv_bfloat162 *)k_bf16,
        q_gain, k_gain, cos, sin, (int)heads);
    return set_cuda_error("dev_rmsnorm_rope_heads_bf16", cudaGetLastError());
}

int lcat_cuda_dev_layernorm_affine_rotquant_bf16(
    const void *x_bf16, const float *ln_gain, const float *ln_bias,
    const float *scale, const float *shift, int64_t m, int64_t k,
    void *q_i8, float *xs, void *out_bf16) {
    if (!x_bf16 || !q_i8 || !xs || m <= 0 || k <= 0 ||
        (k % LCAT_ROT_GROUP) || m > INT_MAX)
        return set_error_msg("dev_layernorm_affine_rotquant_bf16: bad arguments");
    if (!rotquant_ready()) return 0;
    lcat_layernorm_affine_rotquant_bf16_kernel<<<(int)m, 256, (size_t)k * sizeof(float)>>>(
        (const __nv_bfloat16 *)x_bf16, ln_gain, ln_bias, scale, shift,
        (signed char *)q_i8, xs, (__nv_bfloat16 *)out_bf16,
        (int)k, (int)(k / LCAT_ROT_GROUP), 1e-6f);
    return set_cuda_error("dev_layernorm_affine_rotquant_bf16", cudaGetLastError());
}

int lcat_cuda_dev_copy_bytes(void *dst, const void *src, size_t bytes) {
    if (!dst || !src || !bytes)
        return set_error_msg("dev_copy_bytes: bad arguments");
    return set_cuda_error("dev_copy_bytes",
                          cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice));
}

/* C-6: Non-blocking async H2D copy stream + pinned staging (slots 0/1: streaming
 * weights, slot 2: async cond_cache H2D overlap inside self_attn_bf16_dev). */
static cudaStream_t g_copy_stream = NULL;
static cudaEvent_t g_copy_done[3] = {NULL, NULL, NULL};
static cudaEvent_t g_comp_done[3] = {NULL, NULL, NULL};
static int g_copy_stream_ready = 0;

void *lcat_cuda_host_alloc_pinned(size_t bytes) {
    if (!bytes) return NULL;
    void *p = NULL;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess)
        return NULL;
    return p;
}

void lcat_cuda_host_free_pinned(void *ptr) {
    if (ptr) cudaFreeHost(ptr);
}

int lcat_cuda_copy_stream_init(void) {
    if (g_copy_stream_ready) return 1;
    if (cudaStreamCreateWithFlags(&g_copy_stream, cudaStreamNonBlocking) != cudaSuccess)
        return 0;
    for (int i = 0; i < 3; ++i) {
        if (cudaEventCreateWithFlags(&g_copy_done[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_comp_done[i], cudaEventDisableTiming) != cudaSuccess) {
            for (int j = 0; j < 3; ++j) {
                if (g_copy_done[j]) { cudaEventDestroy(g_copy_done[j]); g_copy_done[j] = NULL; }
                if (g_comp_done[j]) { cudaEventDestroy(g_comp_done[j]); g_comp_done[j] = NULL; }
            }
            cudaStreamDestroy(g_copy_stream);
            g_copy_stream = NULL;
            return 0;
        }
        /* Pre-record compute-done events so the first wait on slot 0/1/2 is a no-op. */
        cudaEventRecord(g_comp_done[i], 0);
        cudaEventRecord(g_copy_done[i], g_copy_stream);
    }
    g_copy_stream_ready = 1;
    return 1;
}

int lcat_cuda_copy_stream_upload_bytes(void *dev_dst, const void *host_src,
                                       size_t bytes) {
    if (!g_copy_stream_ready || !dev_dst || !host_src || !bytes) return 0;
    return cudaMemcpyAsync(dev_dst, host_src, bytes,
                           cudaMemcpyHostToDevice, g_copy_stream) == cudaSuccess;
}

int lcat_cuda_copy_stream_record(int slot) {
    if (!g_copy_stream_ready || slot < 0 || slot > 2) return 0;
    return cudaEventRecord(g_copy_done[slot], g_copy_stream) == cudaSuccess;
}

int lcat_cuda_copy_stream_wait_slot_done(int slot) {
    if (!g_copy_stream_ready || slot < 0 || slot > 2) return 1;
    return cudaEventSynchronize(g_copy_done[slot]) == cudaSuccess;
}

int lcat_cuda_compute_wait_copy(int slot) {
    if (!g_copy_stream_ready || slot < 0 || slot > 2) return 0;
    return cudaStreamWaitEvent(0, g_copy_done[slot], 0) == cudaSuccess;
}

int lcat_cuda_compute_record(int slot) {
    if (!g_copy_stream_ready || slot < 0 || slot > 2) return 0;
    return cudaEventRecord(g_comp_done[slot], 0) == cudaSuccess;
}

int lcat_cuda_copy_wait_compute(int slot) {
    if (!g_copy_stream_ready || slot < 0 || slot > 2) return 0;
    return cudaStreamWaitEvent(g_copy_stream, g_comp_done[slot], 0) == cudaSuccess;
}

int lcat_cuda_copy_stream_sync(void) {
    if (!g_copy_stream_ready) return 1;
    return cudaStreamSynchronize(g_copy_stream) == cudaSuccess;
}

