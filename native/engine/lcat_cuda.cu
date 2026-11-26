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

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

__global__ void lcat_attention_f32_kernel(const float *q, const float *k,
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
    lcat_attention_f32_kernel<<<grid, 128>>>(
        d_q, d_k, d_v, d_o, (int)heads, (int)dim, (int)kv_seq, (int)seq, causal ? 1 : 0);
    if (!finish_kernel() || !download_output(d_o, out, elements)) goto fail;

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    return 1;

fail:
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    lcat_f32_free(out);
    return 0;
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

/* ------------------------------------------------------------------------ */
/* L2: RealESRGAN 3x3 conv2d (zero pad, stride 1).                           */
/* ------------------------------------------------------------------------ */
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
