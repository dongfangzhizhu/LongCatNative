/* lcat_tensor - host-side tensor + safetensors reader with INT8 ConvRot
 * dequantisation. M1 of the Python-free engine roadmap.
 *
 * ConvRot algorithm is the Comfy/WanGP generic format, ported from the MIT
 * licensed h3-spark.c engine (h3_safetensors.c) vendored in h3-dotnet-runtime.
 * See THIRD_PARTY_NOTICES.md and docs/ROADMAP.md.
 */
#ifndef LCAT_TENSOR_H
#define LCAT_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    LCAT_T_DTYPE_UNKNOWN = 0,
    LCAT_T_DTYPE_BOOL, LCAT_T_DTYPE_I8, LCAT_T_DTYPE_U8,
    LCAT_T_DTYPE_I16, LCAT_T_DTYPE_U16,
    LCAT_T_DTYPE_F16, LCAT_T_DTYPE_BF16, LCAT_T_DTYPE_I32,
    LCAT_T_DTYPE_U32, LCAT_T_DTYPE_F32, LCAT_T_DTYPE_I64,
    LCAT_T_DTYPE_U64, LCAT_T_DTYPE_F64,
    LCAT_T_DTYPE_F8_E4M3, LCAT_T_DTYPE_F8_E5M2
} lcat_t_dtype;

typedef struct {
    char     *name;
    lcat_t_dtype dtype;
    int       ndim;
    uint64_t  shape[8];
    uint64_t  data_begin;   /* byte offset into safetensors data block */
    uint64_t  data_end;
} lcat_st_tensor;

typedef struct {
    char           *path;
    uint64_t        file_size;
    uint64_t        header_size;
    uint64_t        data_offset;    /* 8 + header_size */
    lcat_st_tensor *tensors;
    size_t          tensor_count;
    /* F8: whole-file read-only mapping. When non-NULL, tensor bytes are served
     * by memcpy from this view instead of a fresh fopen/fseek/fread per tensor.
     * The mapping is owned by the header and released by lcat_st_close(). */
    unsigned char  *map_base;
    uint64_t        map_size;
} lcat_st_header;

typedef struct {
    int     ndim;
    int64_t shape[4];
    float  *data;              /* row-major F32, owned by this struct */
} lcat_f32_tensor;

/* --- safetensors header (no weights loaded) ----------------------------- */
int  lcat_st_open(const char *path, lcat_st_header *out, char *error, size_t error_size);
void lcat_st_close(lcat_st_header *h);
/* M8v: queue an asynchronous page-in of the whole mapping (hint only; never
 * changes results).  Used once per DiT cache build so the first forward of a
 * segment does not block on 12.9 GB of cold reads. */
void lcat_st_prefetch(const lcat_st_header *h);
const lcat_st_tensor *lcat_st_find(const lcat_st_header *h, const char *name);
uint64_t lcat_st_elements(const lcat_st_tensor *t);
size_t lcat_st_dtype_size(lcat_t_dtype dt);
const char *lcat_st_dtype_name(lcat_t_dtype dt);

/* Load a tensor as row-major F32. Handles F32/F16/BF16 verbatim and I8
 * ConvRot (requires <base>.weight_scale F32 sidecar in the same header). */
int lcat_st_read_f32(const lcat_st_header *h, const char *name,
                     lcat_f32_tensor *out, char *error, size_t error_size);
/* Read an arbitrary tensor's raw bytes (e.g. the embedded SentencePiece
 * protobuf). Caller frees *out with free(). */
int lcat_st_read_bytes(const lcat_st_header *h, const char *name,
                       uint8_t **out, size_t *out_size,
                       char *error, size_t error_size);
/* Zero-copy view into the memory-mapped safetensors file for tensor `name`.
 * Returns 1 with *out_ptr pointing into h->map_base (valid until lcat_st_close)
 * if mmap is active and the tensor lies within the mapping, else 0. */
int lcat_st_tensor_ptr(const lcat_st_header *h, const char *name,
                       const void **out_ptr, size_t *out_bytes);
/* Read only `row_count` rows of an INT8 ConvRot weight and its F32 scale
 * sidecar, dequantised to a row-major F32 tensor [row_count, columns].
 * This avoids materialising the 1 GB embedding table just to look up 512 rows. */
int lcat_st_read_convrot_rows(const lcat_st_header *h, const char *name,
                              uint64_t row_start, uint64_t row_count,
                              lcat_f32_tensor *out, char *error, size_t error_size);
/* Read the raw ConvRot payload without dequantising: `*q` is a malloc'd
 * [rows, cols] int8 block and `*scales` a malloc'd [rows] F32 sidecar.  The
 * caller frees both with free().  This exists so a device consumer can do the
 * butterfly and the transpose on the GPU instead of paying 19.7 M host
 * multiply+butterfly+transpose per layer (PERF_ALIGNMENT_PLAN §42). */
int lcat_st_read_convrot_raw(const lcat_st_header *h, const char *name,
                             int8_t **q, float **scales,
                             uint64_t *rows, uint64_t *cols,
                             char *error, size_t error_size);
void lcat_f32_free(lcat_f32_tensor *t);
/* Row-major transpose of a 2-D tensor (used for PyTorch Linear weights,
 * whose safetensors layout is [out_features, in_features]). */
int lcat_f32_transpose(const lcat_f32_tensor *in, lcat_f32_tensor *out);

/* --- standalone ConvRot primitive (exported for tests) ------------------ */
/* Convert one I8 ConvRot matrix [rows x columns] (columns multiple of 256)
 * and its per-row F32 scales into F32. Returns 1 on success. */
int lcat_convrot_dequantize(const int8_t *quantized, const float *scales,
                            uint64_t rows, uint64_t columns, float *out);
/* The 256-point regular Hadamard transform, in-place on 256 floats. */
void lcat_convrot_hadamard_256(float *block);

/* --- CPU reference operators (correctness baseline) --------------------- */
/* out[m,k] = sum_n a[m,n] * b[n,k]; all row-major F32. */
int lcat_op_matmul_f32(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                       lcat_f32_tensor *out);
/* RMS normalisation over the last dimension; optional per-channel gain. */
int lcat_op_rmsnorm_f32(const lcat_f32_tensor *x, const float *gain,
                        lcat_f32_tensor *out);
/* RoPE rotate half-split q/k at position `pos` (head_dim must be even). */
int lcat_op_rope_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                     int64_t pos, float rope_base);
/* SwiGLU elementwise: out = silu(gate) * up. */
int lcat_op_swiglu_f32(const lcat_f32_tensor *gate, const lcat_f32_tensor *up,
                       lcat_f32_tensor *out);
/* Scaled dot-product attention, causal optional. q/k/v: [seq, heads, dim]. */
int lcat_op_attention_f32(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                          const lcat_f32_tensor *v, int causal,
                          lcat_f32_tensor *out);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_TENSOR_H */
