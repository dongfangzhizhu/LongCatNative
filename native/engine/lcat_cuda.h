/* lcat_cuda - GPU kernels for the Python-free LongCat engine.
 *
 * The public surface is plain C so the runtime and tests do not need to know
 * about CUDA headers. When the project is configured without a working CUDA
 * toolkit, lcat_cuda_stub.c provides the same symbols and reports CPU-only
 * mode, keeping Windows/MinGW and Linux/WSL builds usable.
 */
#ifndef LCAT_CUDA_H
#define LCAT_CUDA_H

#include "lcat_tensor.h"
#include "lcat_vae_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Compile/runtime capability queries. */
int         lcat_cuda_build_enabled(void);
int         lcat_cuda_runtime_available(void);
int         lcat_cuda_device_count(void);
const char *lcat_cuda_device_name(void);
const char *lcat_cuda_last_error(void);

/* Device-backed equivalents of the M1 CPU reference operators. Each call
 * uploads its inputs, launches kernels on the default stream, synchronises,
 * and returns a malloc'd host tensor in `out` (in-place for rope). Return 1
 * on success, 0 on error; details go to lcat_cuda_last_error(). */
int lcat_cuda_convrot_dequantize(const int8_t *quantized, const float *scales,
                                 uint64_t rows, uint64_t columns, float *out);
int lcat_cuda_matmul_f32(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                         lcat_f32_tensor *out);
/* M8e: same contract as lcat_cuda_matmul_f32 but the product runs on bf16
 * tensor cores (F32 accumulate).  Both operands are converted to bf16 on the
 * device; the F32 path measured ~1 TFLOPS on a 4090 while bf16 tensor cores
 * peak at 165, and every DiT linear layer goes through this call. */
int lcat_cuda_matmul_bf16(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                          lcat_f32_tensor *out);
/* M8t: the same product, but B arrives already rounded to bf16 in the GEMM's
 * [k,n] layout.  The DiT modulation projection is [2,512] x [512,24576] and its
 * weight is identical for all 48 blocks on every sampling step, so the host
 * F32->bf16 cast and the 50 MB F32 upload that lcat_cuda_matmul_bf16 performs
 * per call are pure waste there: this variant moves 25 MB and no cast.
 * `b_bf16` must hold k*n values. */
int lcat_cuda_matmul_bf16_bt(const lcat_f32_tensor *a, const uint16_t *b_bf16,
                             int64_t k, int64_t n, lcat_f32_tensor *out);

/* ---- M8e: device-resident DiT ops -------------------------------------
 * The host-facing ops above upload their input and download their output, so
 * one activation of 613 MB crosses PCIe twice per op and a DiT layer runs ~45
 * of them.  These entry points keep the activation on the device; a block only
 * needs one H2D at its entrance and one D2H at its exit. */
float *lcat_cuda_dev_alloc(size_t n_floats);
/* M8r: device scratch is recycled by a pointer-stable pool by default;
 * LCAT_DEV_POOL=0 restores per-scratch cudaMalloc/free, and
 * LCAT_DEV_POOL_CAP_MB bounds retained idle scratch (default 4096).
 * LCAT_ALLOC_STAT=1 prints cumulative allocation/free/pool host cost. */
void lcat_cuda_alloc_stat_dump(void);
/* M1/A1: switch the pool into sampling mode.  Idle scratch is then bounded by
 * `act_hint_bytes` (the caller's estimate of the per-block working set) plus
 * 2 GB of slack, never by the 4 GB idle cap, so a DiT block's FFN and
 * attention buffers both stay warm and steady-state sampling performs no
 * cudaMalloc/cudaFree.  Called around the sampling loop; safe to call
 * repeatedly (the first call fixes the cap). */
void lcat_cuda_pool_enter_sampling(size_t act_hint_bytes);
void lcat_cuda_pool_leave_sampling(void);
/* M1/A3: peak idle scratch reached while sampling was active, in bytes.
 * 0 when sampling never ran.  Used by the residency budget. */
size_t lcat_cuda_pool_sampling_peak(void);
/* Live (in-use) bytes of pooled scratch right now, for profiling. */
size_t lcat_cuda_pool_live_bytes(void);
void *lcat_cuda_dev_alloc_bytes(size_t n_bytes);
void lcat_cuda_dev_free(float *p);
size_t lcat_cuda_dev_block_bytes(const void *p);
int lcat_cuda_dev_upload(float *dev, const float *host, size_t n);
int lcat_cuda_dev_upload_bytes(void *dev, const void *host, size_t bytes);
/* Widen packed bf16 to f32 on the device.  Used to consume the bf16 cond K/V
 * cache without paying a host-side conversion pass. */
int lcat_cuda_bf16_to_f32_dev(const uint16_t *src, float *dst, size_t n);
int lcat_cuda_dev_download(float *host, const float *dev, size_t n);
int lcat_cuda_dev_copy(float *dst, const float *src, size_t n);
/* M9: zero `n` device floats. */
int lcat_cuda_dev_zero(float *dst, size_t n);
int lcat_cuda_dev_sync(void);
/* M8s: LCAT_XFER_STAT=1 accumulates every dev_upload/dev_download byte and
 * wall time so a block can report its real PCIe cost and achieved bandwidth. */
void lcat_cuda_xfer_stat_reset(void);
void lcat_cuda_xfer_stat_dump(const char *tag);
/* M8s: free/total device bytes, used to budget how many layers of I8 weights
 * can stay resident without starving the activation working set. */
int lcat_cuda_mem_info(uint64_t *free_bytes, uint64_t *total_bytes);
/* out[m,n] = x[m,k] * w[k,n] + bias (device pointers, row-major). */
int lcat_cuda_dev_linear(const float *x, int64_t m, int64_t k,
                         const float *w, int64_t n, const float *bias,
                         float *out);
int lcat_cuda_dev_linear_wbf16(const float *x, int64_t m, int64_t k,
                               const void *w, int64_t n, const float *bias,
                               float *out, void *scratch);
/* Upload a [k,n] row-major F32 weight once, kept as bf16 on the device. */
void *lcat_cuda_dev_weight_bf16(const float *host_w, int64_t k, int64_t n);
/* M11a: ConvRot int8 W8A8 path, matching comfy_kitchen.int8_linear.
 * Rotate each row's 256-groups with the normalised Hadamard butterfly and
 * quantise per row (q_i8: m*k bytes, xs: m floats), then int8 tensor-core
 * GEMM against a [k,n] int8 weight and its per-output-channel scale.
 * acc_i32 holds m*n int32 and may alias `out` (same 4-byte element size). */
int lcat_cuda_dev_rotquant(const float *x, int64_t m, int64_t k,
                           void *q_i8, float *xs);
/* C-4: fused SwiGLU (silu(h1) * h3) + 256-pt Hadamard rotation + int8 row
 * quantisation.  Optionally emits BF16 SwiGLU into `out_bf16` (for bypass
 * LoRA W2) so the F32 intermediate `d_g` is never materialised. */
int lcat_cuda_dev_swiglu_rotquant(const float *h1, const float *h3,
                                  int64_t m, int64_t k, void *q_i8,
                                  float *xs, void *out_bf16);
int lcat_cuda_dev_gemm_i8(const void *a_i8, int64_t m, int64_t k,
                          const void *w_i8, int64_t n, void *acc_i32);
/* M11g: same product, but B is the raw checkpoint layout [n,k] (k contiguous)
 * instead of the [k,n] form cuBLAS needs, so no transpose pass is required.
 * Only supports k % 64 == 0 and LCAT_I8MMA != 0. */
int lcat_cuda_dev_gemm_i8_mma(const void *a_i8, int64_t m, int64_t k,
                              const void *b_i8, int64_t n, void *acc_i32);
/* P1-2: fused writeback (xs*ws scale + bias -> F32), no int32 scratch. */
int lcat_cuda_dev_gemm_i8_mma_fused(const void *a_i8, int64_t m, int64_t k,
                                    const void *b_i8, int64_t n,
                                    const float *xs, const float *w_scale,
                                    const float *bias, float *out);
int lcat_cuda_dev_scale_i32(const void *acc_i32, const float *xs,
                            const float *w_scale, const float *bias,
                            int64_t m, int64_t n, float *out);
int lcat_cuda_dev_linear_w8a8(const float *x, int64_t m, int64_t k,
                              const void *w_i8, const float *w_scale,
                              int64_t n, const float *bias, void *q_i8,
                              float *xs, void *acc_i32, float *out);
/* M11h: same, on the mma.sync kernel and the untransposed [n,k] weight. */
int lcat_cuda_dev_linear_i8_mma(const float *x, int64_t m, int64_t k,
                                const void *w_i8, const float *w_scale,
                                int64_t n, const float *bias, void *q_i8,
                                float *xs, void *acc_i32, float *out);
int lcat_cuda_dev_linear_i8_mma_fused(const float *x, int64_t m, int64_t k,
                                      const void *w_i8, const float *w_scale,
                                      int64_t n, const float *bias, void *q_i8,
                                      float *xs, float *out);
int lcat_cuda_i8_transpose_into(const void *src_i8, int64_t rows, int64_t cols,
                                void *dst_i8);
/* M11i: fold a rank-r LoRA delta into a ConvRot int8 weight in place.
 * `q_i8` is [n,k] with per-output-channel `sc`; `up_f32` is [n,r] and
 * `down_f32` is [r,k].  Dequantise -> add the delta -> requantise, so the
 * result keeps the layout and re-derives `sc`. */
int lcat_cuda_convrot_fold_i8(void *q_i8, float *sc, int64_t n, int64_t k,
                              const float *up_f32, const float *down_f32,
                              int64_t r, float alpha);
/* Byte-typed D2H, the counterpart of lcat_cuda_dev_upload_bytes. */
int lcat_cuda_dev_download_bytes(void *host, const void *dev, size_t bytes);
/* Async H2D on the default compute stream (use with pinned host memory). */
int lcat_cuda_dev_upload_async_bytes(void *dev, const void *host, size_t bytes);
int lcat_cuda_dev_rmsnorm(const float *x, const float *gain, int64_t rows,
                          int64_t dim, float *out);
int lcat_cuda_dev_layernorm(const float *x, const float *gain,
                            const float *bias, int64_t rows, int64_t dim,
                            float *out);
/* C-4: fused LayerNorm + AdaLN affine `(ln * (1 + scale) + shift)` in one pass
 * (eliminates 1.64 GB HBM round-trip per DiT self-attn / FFN chain). */
int lcat_cuda_dev_layernorm_affine(const float *x, const float *gain,
                                   const float *bias, const float *scale,
                                   const float *shift, int64_t rows,
                                   int64_t dim, float *out);
int lcat_cuda_dev_layernorm_eps(const float *x, const float *gain,
                                const float *bias, int64_t rows, int64_t dim,
                                float eps, float *out);
int lcat_cuda_dev_affine(const float *x, const float *scale, const float *shift,
                         int64_t n, int64_t dim, float *out);
int lcat_cuda_dev_silu(const float *x, int64_t n, float *out);
int lcat_cuda_dev_silu_mul(const float *a, const float *b, int64_t n,
                           float *out);
/* Same product, rounded to bf16 in the store (see M9i). */
int lcat_cuda_dev_silu_mul_bf16(const float *a, const float *b, int64_t n,
                                void *out_bf16);
int lcat_cuda_dev_gated_residual(float *x, const float *y, const float *gate,
                                 int64_t n, int64_t dim);
/* dst += src, elementwise. */
int lcat_cuda_dev_add(float *dst, const float *src, int64_t n);
/* M8f: dst += src * scale, elementwise (device). Used to fold the bypass
 * LoRA strength*alpha/rank factor into the device-resident delta without a
 * round trip to the host. */
int lcat_cuda_dev_scale_add(float *dst, const float *src, float scale,
                            int64_t n);
/* Fast fused BF16 Tensor-Core LoRA bypass delta:
 *   out_dev[rows, out_dim] += scale * ((x_dev[rows, in_dim] @ down_bf16^T) @ up_bf16^T)
 * where down_bf16 is raw PyTorch [rank, in_dim] BF16 and up_bf16 is raw
 * [out_dim, rank] BF16 (zero CPU transpose, zero intermediate delta buffer). */
int lcat_cuda_dev_lora_bf16_add(const float *x_dev, int64_t rows, int64_t in_dim,
                                const void *down_bf16, int64_t rank,
                                const void *up_bf16, int64_t out_dim,
                                float scale, float *out_dev);
/* Same delta when the caller already holds x as bf16 (one cast can feed the
 * q/k/v group or the ffn w1/w3 pair). */
int lcat_cuda_dev_lora_bf16_add_pre(const void *x_bf16, int64_t rows,
                                    int64_t in_dim, const void *down_bf16,
                                    int64_t rank, const void *up_bf16,
                                    int64_t out_dim, float scale,
                                    float *out_dev);
/* Fold the same delta into the bf16 weight itself (one GEMM per layer). */
/* M9f: cast once, then GEMM with the bf16 operand directly. */
int lcat_cuda_dev_cast_bf16(void *dst_bf16, const float *src, size_t n);
int lcat_cuda_dev_widen_bf16(float *dst_f32, const void *src_bf16, size_t n);
int lcat_cuda_dev_gemm_bf16(const void *a_bf16, int64_t m, int64_t k,
                            const void *w, int64_t n, const float *bias,
                            float *out);
/* C-3: FP16 Tensor Core GEMM (F32 accum) against checkpoint-layout [n,k] FP16
 * weights (zero CPU transpose, 8x finer mantissa than BF16). */
int lcat_cuda_dev_cast_f16(void *dst_f16, const float *src, size_t n);
int lcat_cuda_dev_gemm_f16_nt(const void *a_f16, int64_t m, int64_t k,
                              const void *w_nk_f16, int64_t n,
                              const float *bias, float *out);
int lcat_cuda_dev_lora_fold_bf16(void *w_bf16, int64_t in_dim, int64_t out_dim,
                                 const void *down_bf16, int64_t rank,
                                 const void *up_bf16, float scale);
/* In-place RoPE on device-resident q/k ([rows, dim]); cos/sin are [rows, dim]. */
int lcat_cuda_dev_apply_rope(float *q, float *k, const float *cos,
                             const float *sin, int64_t rows, int64_t dim,
                             int has_k);
/* P0-2: same, but the tables hold one head's rotation per token
 * ([rows/heads, head_dim]) instead of a head-duplicated [rows, dim] copy.
 * dim must equal heads * head_dim. */
int lcat_cuda_dev_apply_rope_heads(float *q, float *k, const float *cos,
                                   const float *sin, int64_t rows, int64_t dim,
                                   int64_t head_dim, int64_t heads, int has_k);
int lcat_cuda_dev_attention(const float *q, const float *k, const float *v,
                            int heads, int dim, int seq, int kv_seq, int causal,
                            float *out);
/* bf16 tensor-core attention over device-resident F32 [seq, heads, dim]. */
int lcat_cuda_attention_tc_dev(const float *q, const float *k, const float *v,
                               int64_t seq, int64_t kseq, int64_t heads,
                               int64_t dim, int causal, float *out);
/* Batched bf16 tensor-core FlashAttention-2 over [batch, seq, heads, dim]. */
int lcat_cuda_attention_tc_batched_dev(const float *q, const float *k, const float *v,
                                       int64_t batch, int64_t seq, int64_t kseq,
                                       int64_t heads, int64_t dim, int causal,
                                       float *out);
/* Release grow-only attention / Sol-Attn / VAE device scratch pools to free
 * VRAM before loading subsequent pipeline stages (VAE / SR / MuseTalk). */
void lcat_cuda_release_scratch(void);
/* G8 streamed-weight path for UMT5: dequantise int8 ConvRot directly on the
 * device (optionally transposed to row-major [in,out]) and use the result as
 * the B operand of a GEMM, avoiding a 21 GB host round-trip per encode.
 * lcat_cuda_free_device() releases the returned pointer. */
int lcat_cuda_convrot_dequantize_device(const int8_t *quantized,
                                        const float *scales, uint64_t rows,
                                        uint64_t columns, int transpose,
                                        float **device_out);
/* M8i: dequantise ConvRot int8 weights directly to the bf16 layout consumed
 * by lcat_cuda_dev_linear_wbf16.  The *_dev variant expects device-resident
 * q/scales (for a persistent DiT weight cache); the other uploads host
 * buffers.  Release the returned pointer with lcat_cuda_free_device(). */
int lcat_cuda_convrot_dequantize_bf16_dev(const int8_t *quantized,
                                          const float *scales, uint64_t rows,
                                          uint64_t columns, int transpose,
                                          void **device_out);
/* M8k: dequantise into a caller-owned device buffer (no cudaMalloc), for the
 * per-forward staging pool that reuses the same 11 bf16 matrices each layer. */
int lcat_cuda_convrot_dequantize_bf16_into(const int8_t *quantized,
                                           const float *scales, uint64_t rows,
                                           uint64_t columns, int transpose,
                                           void *device_out);
/* M11d: F32 butterfly from device-resident int8 + scales into a caller-owned
 * device F32 buffer.  Bit-identical to lcat_convrot_dequantize() but leaves
 * the 19.7 M-element multiply/butterfly/transpose off the host.  transpose=1
 * reproduces the host lcat_f32_transpose() output exactly, which keeps the
 * downstream GEMM bit-identical as well. */
int lcat_cuda_convrot_dequantize_f32_into(const int8_t *quantized,
                                          const float *scales, uint64_t rows,
                                          uint64_t columns, int transpose,
                                          float *device_out);
int lcat_cuda_convrot_dequantize_bf16(const int8_t *quantized,
                                      const float *scales, uint64_t rows,
                                      uint64_t columns, int transpose,
                                      void **device_out);
void lcat_cuda_free_device(float *device_ptr);
int lcat_cuda_matmul_f32_device_b(const lcat_f32_tensor *a,
                                  const float *device_b, int b_rows, int b_cols,
                                  lcat_f32_tensor *out);
int lcat_cuda_rmsnorm_f32(const lcat_f32_tensor *x, const float *gain,
                          lcat_f32_tensor *out);
int lcat_cuda_rope_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                       int64_t pos, float rope_base);
int lcat_cuda_swiglu_f32(const lcat_f32_tensor *gate, const lcat_f32_tensor *up,
                         lcat_f32_tensor *out);
int lcat_cuda_attention_f32(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                            const lcat_f32_tensor *v, int causal,
                            lcat_f32_tensor *out);
/* M8b: tensor-core self-attention.  q/k/v are [tokens, heads, dim] F32 with
 * seq == kv_seq; QK^T and PV run as bf16 cuBLAS GEMMs with F32 accumulation
 * and the softmax stays F32, tiled at 2048x2048 scores so memory is bounded.
 * Mirrors comfy_kitchen's INT8 attention (the method the checkpoint declares
 * for all 48 blocks) at bf16 precision.  Returns 0 when unavailable so the
 * caller can fall back to lcat_cuda_attention_f32. */
int lcat_cuda_attention_tc_f32(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                               const lcat_f32_tensor *v, int causal,
                               lcat_f32_tensor *out);
/* T5 self-attention: q/k/v [seq, heads, dim], bias [heads, seq, seq] (may be
 * NULL), mask [seq] (may be NULL). Scores are unscaled because ComfyUI's T5
 * cancels SDPA's 1/sqrt(dim) by pre-scaling K by sqrt(dim). */
/* M12: biased/masked attention with every operand already on the device. */
int lcat_cuda_dev_attention_bias(const float *dq, const float *dk,
                                 const float *dv, const float *d_bias,
                                 const uint8_t *d_mask, int64_t seq,
                                 int64_t heads, int64_t dim, float *d_out);
int lcat_cuda_attention_bias_f32(const lcat_f32_tensor *q,
                                 const lcat_f32_tensor *k,
                                 const lcat_f32_tensor *v,
                                 const float *bias, const uint8_t *mask,
                                 lcat_f32_tensor *out);
/* L1 Sol-Attn: q/k/v are [tokens, heads, 128], all the same shape.  Sink
 * ranges are key/query block indices [start, end); token_aug must be 0, 64,
 * 128 or 256.  See lcat_sol_attn.h for the algorithm. */
int lcat_cuda_sol_attn_f32(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                           const lcat_f32_tensor *v, float tau, int token_aug,
                           int sink0, int sink1, int sink_q0, int sink_q1,
                           lcat_f32_tensor *out);
/* M9: same kernel with device-resident operands, so the DiT device chain can
 * run mode 2's block-sparse attention without a PCIe round trip.  `off` leading
 * key rows belong to the cached condition prefix; dq/dout hold only the
 * T - off query rows. */
int lcat_cuda_sol_attn_dev(const float *dq, const float *dk, const float *dv,
                           int T, int H, float tau, int token_aug,
                           int sink0, int sink1, int sink_q0, int sink_q1,
                           int off, float *dout);
/* M9: interleaved 1-D RoPE driven by a device-resident position vector, used
 * by the audio cross-attention (replaces a 25 MB/frame cos/sin upload). */
int lcat_cuda_dev_rope_1d(float *q, const float *pos, int64_t rows, int heads,
                          int dim);
/* Batched 1-D RoPE for [batch, rows, heads, dim] sharing one `pos[rows]` vector. */
int lcat_cuda_dev_rope_1d_batched(float *q, const float *pos, int64_t batch,
                                  int64_t rows, int heads, int dim);
/* M10: gather the two halves of a fused [rows, 2*half] k|v projection into
 * separate contiguous [rows, half] operands. */
int lcat_cuda_dev_split_kv(const float *kv, float *k, float *v,
                           int64_t rows, int64_t half);
/* M10: dst += t * (src - dst), the reference's `y[1].lerp_(y[0], t)`. */
int lcat_cuda_dev_lerp(float *dst, const float *src, float t, int64_t n);
/* Elementwise gated GELU: out = gelu_tanh(a) * b. */
int lcat_cuda_gelu_mul_f32(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                           lcat_f32_tensor *out);
/* Exact elementwise GELU used by Whisper: 0.5*x*(1+erf(x/sqrt(2))). */
int lcat_cuda_gelu_f32(const lcat_f32_tensor *x, lcat_f32_tensor *out);
/* Same GELU over device-resident buffers (x may alias out). */
int lcat_cuda_dev_gelu(const float *x, int64_t n, float *out);
/* T5 gated FFN activation: out = gelu_tanh(a) * b, all on the device. */
int lcat_cuda_dev_gelu_mul(const float *a, const float *b, int64_t n, float *out);

/* --- LongCat DiT primitives --------------------------------------------- */
/* LayerNorm over the last dimension. gain/bias may be NULL (no affine). */
int lcat_cuda_layernorm_f32(const lcat_f32_tensor *x, const float *gain,
                            const float *bias, float eps, lcat_f32_tensor *out);
/* out = x * (1 + scale) + shift (adaLN after LayerNorm). */
int lcat_cuda_affine_f32(const lcat_f32_tensor *x, const float *scale,
                         const float *shift, lcat_f32_tensor *out);
/* out = x + bias (bias broadcast over all rows). */
int lcat_cuda_add_bias_f32(const lcat_f32_tensor *x, const float *bias,
                           lcat_f32_tensor *out);
/* In-place gated residual: x += y * gate (gate broadcasts over rows). */
int lcat_cuda_gated_residual_f32(lcat_f32_tensor *x,
                                 const lcat_f32_tensor *y,
                                 const float *gate);
/* out = silu(a) * b (SwiGLU feed-forward). */
int lcat_cuda_silu_mul_f32(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                           lcat_f32_tensor *out);
/* out = silu(x) = x / (1 + exp(-x)). */
int lcat_cuda_silu_f32(const lcat_f32_tensor *x, lcat_f32_tensor *out);
/* Interleaved rotary embedding with per-token cos/sin [n, dim].
 * q and k are [n, heads, dim] and are modified in place. */
int lcat_cuda_apply_rope_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                             const float *cos, const float *sin);
/* P0-2: same, but cos/sin hold one head's rotation per token
 * ([rows/heads, head_dim]) instead of a head-duplicated [rows, dim] table. */
int lcat_cuda_apply_rope_heads_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                                   const float *cos, const float *sin,
                                   int64_t head_dim, int64_t heads);
/* out = max(x, 0), used by MultiTalkAudioProjModel. */
int lcat_cuda_relu_f32(const lcat_f32_tensor *x, lcat_f32_tensor *out);
/* Apply per-token 1-D RoPE to q and k [n, heads, dim] using `pos` [n] floats:
 * omega_j = 1/10000^(2j/dim), angle = pos*omega_j. Runtime builds cos/sin and
 * delegates to lcat_cuda_apply_rope_f32. */
int lcat_cuda_rope_1d_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                          const float *pos, int n);
/* Speaker attention map used by LongCat's audio chain. q is [seq, heads, dim],
 * k is [kv, heads, dim], v is [kv, speakers] (row-major, broadcast over heads).
 * The result is [seq, heads, speakers]: the attention mass each query puts on
 * each speaker's normalised mask, before the head average in speaker_positions. */
int lcat_cuda_attention_speaker_map_f32(const lcat_f32_tensor *q,
                                        const lcat_f32_tensor *k,
                                        const float *v, int speakers,
                                        lcat_f32_tensor *out);
/* Device-resident speaker attention map: reads device q [seq, heads, dim] and
 * k_ref [kv, heads, dim], computes head-averaged attention mass over normalized
 * host masks [speakers, kv], and returns host [speakers, seq] in `out`. */
int lcat_cuda_attention_speaker_map_dev(const float *d_q, const float *d_k_ref,
                                        const float *masks_host,
                                        int64_t seq, int64_t kv,
                                        int64_t heads, int64_t dim,
                                        int speakers,
                                        lcat_f32_tensor *out);

/* L2 RealESRGAN: 2-D 3x3 convolution with zero padding.
 * x is [in_ch,H,W], w is [out_ch,in_ch,3,3], bias is [out_ch] or NULL,
 * out is [out_ch,H,W] (pad=1, stride=1). */
int lcat_cuda_conv2d_f32(const lcat_f32_tensor *x, const lcat_f32_tensor *w,
                         const float *bias, int pad, lcat_f32_tensor *out);
/* Device-resident RealESRGAN x2 primitives.  The im2col variant below is kept
 * only for A/B against the production shift-GEMM path (it costs 285 ms/frame
 * vs 105 ms/frame on a 384x672 base). */
int lcat_cuda_sr_pixel_unshuffle2_dev(const float *d_in, float *d_out,
                                      int C, int H, int W);
int lcat_cuda_sr_conv2d_3x3_dev(const float *d_in, const float *d_w,
                                const float *d_b, float *d_out,
                                int in_c, int out_c, int H, int W,
                                float lrelu_slope, float residual_scale);
/* Same convolution without an im2col buffer.  The nine taps are folded into
 * the output-channel dimension, so the GEMM reads the NCHW input exactly once
 * and a gather kernel sums the nine shifted planes.  d_w9 is the repacked
 * weight matrix [in_c, 9*out_c] (column-major, index (t*out_c+o)*in_c + ic,
 * t = (dy+1)*3 + (dx+1)); see lcat_realesrgan.c for the packing. */
int lcat_cuda_sr_conv3x3_shift_dev(const float *d_in, const float *d_w9,
                                   const float *d_b, float *d_out,
                                   int in_c, int out_c, int H, int W,
                                   float lrelu_slope, float residual_scale);
int lcat_cuda_sr_rrdb_res_dev(float *d_feat, const float *d_in,
                              float scale, size_t n);
/* Device-weight MuseTalk UNet & SD-VAE fast path (persistent scratch,
 * zero weight re-upload, GPU im2col + cuBLAS + fused bias + NCHW scatter). */
int lcat_cuda_matmul_host_a_dev_b(const float *a_host, int m, int k,
                                  const float *d_b, const float *d_bias, int n,
                                  float *out_host);
int lcat_cuda_conv2d_nchw_host_dev_w(const float *x_host, int B, int I,
                                     int H, int W, const float *d_wt,
                                     const float *d_bias, int O,
                                     int kh, int kw, int pad, int stride,
                                     float *out_host);

/* --- Wan VAE K2 primitives ------------------------------------------------ */
/* Host pointers in/out; each call uploads, launches, synchronises and copies
 * the result back. Descriptor and tensor layout are defined in lcat_vae_ops.h. */
int lcat_cuda_vae_conv3d_f32(const lcat_conv3d_desc *desc,
                             int in_t, int in_h, int in_w,
                             const float *x, const float *weight,
                             const float *bias, float *out);
int lcat_cuda_vae_rms_norm_f32(const float *x, const float *gamma,
                               int channels, int frames, int height, int width,
                               float eps, float *out);
/* M8c: single-head spatial self-attention per frame. qkv is channel-major
 * [3C, T, N] (query, key, value stacked on the channel axis); out is
 * [C, T, N]. Scaling is 1/sqrt(C), matching the host reference. */
int lcat_cuda_vae_attention_f32(const float *qkv, int channels, int frames,
                                int tokens, float *out);

/* --- M8c: device-resident Wan VAE path ------------------------------------ */
/* These take pointers that already live on the device, so a decode can keep
 * every intermediate activation in VRAM instead of paying a PCIe round trip
 * per layer.  Allocation is explicit; the caller owns everything. */
void *lcat_cuda_vae_dev_alloc(size_t bytes);
void  lcat_cuda_vae_dev_free(void *p);
int   lcat_cuda_vae_upload(const void *host, size_t bytes, void *dev);
int   lcat_cuda_vae_download(const void *dev, void *host, size_t bytes);
/* Chunk-wise strided [C,frames,H,W] <-> compact [C,n,H,W] transfers. */
int   lcat_cuda_vae_upload_frames_strided(const float *host, float *dev,
          int channels, int frames, int offset, int n, size_t plane);
int   lcat_cuda_vae_download_frames_strided(const float *dev, float *host,
          int channels, int frames, int offset, int n, size_t plane);
int   lcat_cuda_vae_conv3d_dev(const lcat_conv3d_desc *desc,
                               int in_t, int in_h, int in_w,
                               const float *d_x, const float *d_w,
                               const float *d_b, float *d_out);
int   lcat_cuda_vae_rms_norm_dev(const float *d_x, const float *d_gamma,
                                 int channels, int frames, int height, int width,
                                 float eps, float *d_out);
int   lcat_cuda_vae_attention_dev(const float *d_qkv, int channels, int frames,
                                  int tokens, float *d_out);
int   lcat_cuda_vae_nearest2x_dev(const float *d_src, size_t src_stride,
                                  float *d_out, int c, int h, int w);
int   lcat_cuda_vae_nearest2x_dev_strided(const float *d_src, size_t src_stride,
                                          float *d_out, size_t dst_stride,
                                          int c, int h, int w);
int   lcat_cuda_vae_silu_dev(float *d_x, size_t n);
int   lcat_cuda_vae_add_dev(float *d_x, const float *d_y, size_t n);
int   lcat_cuda_vae_copy_dev(float *d_dst, const float *d_src, size_t n);
int   lcat_cuda_vae_zero_dev(float *d_x, size_t n);
/* Zero-pad a channel-major [C,T,h,w] volume into a caller-owned [C,T,hp,wp]
 * device buffer (right/bottom pad only).  The Wan encoder's ZeroPad2d((0,1,0,1))
 * + stride-2 downsample needs it, and doing it on the device keeps the
 * activation resident instead of bouncing it through the host. */
int   lcat_cuda_vae_pad_hw_dev(const float *d_src, float *d_dst,
                               int c, int t, int h, int w, int hp, int wp);
/* M8m: channel-major frame shuffle shared by the device streaming decoder:
 * dst[ch*dst_frames + dst_off + f] = src[ch*src_frames + src_off + f]. */
int   lcat_cuda_vae_frames_copy_dev(const float *d_src, float *d_dst,
                                    int channels, int src_frames, int dst_frames,
                                    int src_off, int dst_off, int n,
                                    size_t plane);
/* C-2 native NDHWC FP16 VAE streaming primitives (zero per-layer transpose,
 * valid-frame pad_t=0 causal conv, fused RMSNorm+SiLU and bias+residual). */
int   lcat_cuda_vae_nhwc_f16_available(void);
int   lcat_cuda_vae_filter_to_kdhwc_f16(const float *d_w, void *d_w_f16,
                                        int c_out, int c_in, int kvol);
int   lcat_cuda_vae_ncdhw_to_ndhwc_f16(const float *d_src, void *d_dst,
                                       int c, int t, size_t plane);
int   lcat_cuda_vae_ndhwc_f16_to_ncdhw(const void *d_src, float *d_dst,
                                       int c, int t, size_t plane);
int   lcat_cuda_vae_conv3d_ndhwc_f16(const lcat_conv3d_desc *desc,
                                     int in_t, int in_h, int in_w, int pad_t,
                                     const void *d_x_f16,
                                     const void *d_w_kdhwc_f16,
                                     const float *d_b_f32,
                                     const void *d_res_f16,
                                     void *d_out_f16);
int   lcat_cuda_vae_rms_norm_silu_ndhwc_f16(const void *d_x_f16,
                                            const float *d_gamma_f32,
                                            int channels, size_t n_pix,
                                            float eps, void *d_out_f16);
int   lcat_cuda_vae_nearest2x_ndhwc_f16(const void *d_src_f16, void *d_dst_f16,
                                        int t, int h, int w, int c);
int   lcat_cuda_vae_time_deinterleave_n2x_ndhwc_f16(const void *d_tc_out_f16,
                                                    void *d_n2x_f16,
                                                    int nc, int h, int w,
                                                    int res_out);
int   lcat_cuda_vae_memcpy_bytes_dev(void *d_dst, const void *d_src,
                                     size_t bytes);
int   lcat_cuda_vae_memset_zero_dev(void *d_dst, size_t bytes);

/* --- C-1: Native BF16 activation primitives for DiT / Audio / LoRA -------- */
int lcat_cuda_dev_gemm_bf16_out(const void *a_bf16, int64_t m, int64_t k,
                                const void *w_bf16, int64_t n,
                                const float *bias, void *out_bf16);
int lcat_cuda_dev_rotquant_bf16(const void *x_bf16, int64_t m, int64_t k,
                                void *q_i8, float *xs);
int lcat_cuda_dev_swiglu_rotquant_bf16(const void *h1_bf16, const void *h3_bf16,
                                       int64_t m, int64_t k, void *q_i8,
                                       float *xs, void *out_bf16);
int lcat_cuda_dev_gemm_i8_mma_fused_bf16(const void *a_i8, int64_t m, int64_t k,
                                         const void *b_i8, int64_t n,
                                         const float *xs, const float *w_scale,
                                         const float *bias, void *out_bf16);
/* Fused I8MMA + BF16 LoRA-Up epilogue: computes
 *   out_bf16 = (a_i8 @ b_i8^T) * xs * w_scale + bias + lora_h @ lora_up^T
 * in registers before writing BF16 (eliminates separate lora_up HBM read+write). */
int lcat_cuda_dev_gemm_i8_mma_fused_bf16_lora(
    const void *a_i8, int64_t m, int64_t k,
    const void *b_i8, int64_t n,
    const float *xs, const float *w_scale,
    const float *bias,
    const void *lora_h_bf16, int64_t lora_ld_h,
    const void *lora_up_bf16, int64_t lora_rank,
    void *out_bf16);
/* Batched LoRA down projection into reusable device scratch:
 *   H[rows, total_rank] = scale * (x_bf16[rows, in_dim] @ down_bf16[total_rank, in_dim]^T). */
int lcat_cuda_dev_lora_down_bf16(const void *x_bf16, int64_t rows,
                                 int64_t in_dim, const void *down_bf16,
                                 int64_t total_rank, float scale,
                                 const void **out_h_bf16);
int lcat_cuda_dev_scale_i32_bf16(const void *acc_i32, const float *xs,
                                 const float *w_scale, const float *bias,
                                 int64_t m, int64_t n, void *out_bf16);
int lcat_cuda_dev_lora_bf16_add_bf16_out(const void *x_bf16, int64_t rows,
                                         int64_t in_dim, const void *down_bf16,
                                         int64_t rank, const void *up_bf16,
                                         int64_t out_dim, float scale,
                                         void *out_bf16);
int lcat_cuda_dev_layernorm_bf16(const void *x_bf16, const float *gain,
                                 const float *bias, int64_t rows, int64_t dim,
                                 void *out_bf16);
int lcat_cuda_dev_layernorm_affine_bf16(const void *x_bf16, const float *gain,
                                        const float *bias, const float *scale,
                                        const float *shift, int64_t rows,
                                        int64_t dim, void *out_bf16);
int lcat_cuda_dev_rmsnorm_bf16(const void *x_bf16, const float *gain,
                               int64_t rows, int64_t dim, void *out_bf16);
int lcat_cuda_dev_apply_rope_heads_bf16(void *q_bf16, void *k_bf16,
                                        const float *cos, const float *sin,
                                        int64_t rows, int64_t dim,
                                        int64_t head_dim, int64_t heads,
                                        int has_k);
int lcat_cuda_dev_silu_mul_bf16_io(const void *a_bf16, const void *b_bf16,
                                   int64_t n, void *out_bf16);
int lcat_cuda_dev_add_bf16(void *dst_bf16, const void *src_bf16, int64_t n);
int lcat_cuda_dev_gated_residual_bf16(void *x_bf16, const void *y_bf16,
                                      const float *gate, int64_t n,
                                      int64_t dim);
int lcat_cuda_dev_split_kv_bf16(const void *kv_bf16, void *k_bf16, void *v_bf16,
                                int64_t rows, int64_t half);
int lcat_cuda_dev_rope_1d_batched_bf16(void *q_bf16, const float *pos,
                                       int64_t batch, int64_t rows, int heads,
                                       int dim);
int lcat_cuda_dev_lerp_bf16(void *dst_bf16, const void *src_bf16, float t,
                            int64_t n);
int lcat_cuda_attention_tc_bf16_dev(const void *q_bf16, const void *k_bf16,
                                    const void *v_bf16, int64_t seq,
                                    int64_t kseq, int64_t heads, int64_t dim,
                                    int causal, void *out_bf16);
int lcat_cuda_attention_tc_batched_bf16_dev(const void *q_bf16,
                                            const void *k_bf16,
                                            const void *v_bf16, int64_t batch,
                                            int64_t seq, int64_t kseq,
                                            int64_t heads, int64_t dim,
                                            int causal, void *out_bf16);
int lcat_cuda_sol_attn_bf16_dev(const void *dq_bf16, const void *dk_bf16,
                                const void *dv_bf16, int T, int H, float tau,
                                int token_aug, int sink0, int sink1,
                                int sink_q0, int sink_q1, int off,
                                void *dout_bf16);
int lcat_cuda_attention_speaker_map_bf16_dev(const void *d_q_bf16,
                                             const void *d_k_ref_bf16,
                                             const float *masks_host,
                                             int64_t seq, int64_t kv,
                                             int64_t heads, int64_t dim,
                                             int speakers,
                                             lcat_f32_tensor *out);
/* D-2: Fused DiT operator kernels & D2D helper. */
int lcat_cuda_dev_rmsnorm_rope_heads_bf16(void *q_bf16, void *k_bf16,
                                          const float *q_gain,
                                          const float *k_gain,
                                          const float *cos, const float *sin,
                                          int64_t rows, int64_t heads,
                                          int64_t head_dim);
int lcat_cuda_dev_layernorm_affine_rotquant_bf16(
    const void *x_bf16, const float *ln_gain, const float *ln_bias,
    const float *scale, const float *shift, int64_t m, int64_t k,
    void *q_i8, float *xs, void *out_bf16);
int lcat_cuda_dev_copy_bytes(void *dst, const void *src, size_t bytes);

/* C-6: Dedicated non-blocking copy stream + pinned host staging for async
 * double-buffered streaming weight prefetch (slot in {0, 1}). */
void *lcat_cuda_host_alloc_pinned(size_t bytes);
void lcat_cuda_host_free_pinned(void *ptr);
int lcat_cuda_copy_stream_init(void);
int lcat_cuda_copy_stream_upload_bytes(void *dev_dst, const void *host_src,
                                       size_t bytes);
int lcat_cuda_copy_stream_record(int slot);
int lcat_cuda_copy_stream_wait_slot_done(int slot);
int lcat_cuda_compute_wait_copy(int slot);
int lcat_cuda_compute_record(int slot);
int lcat_cuda_copy_wait_compute(int slot);
int lcat_cuda_copy_stream_sync(void);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_CUDA_H */
