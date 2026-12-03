/* CPU-only stand-ins for lcat_cuda.cu.
 *
 * Compiled when CMake cannot find a working CUDA toolkit (for example the
 * current WSL Debian image). The M1 CPU reference kernels in lcat_tensor.c
 * remain available, so planning, selftests and model discovery still work.
 */
#include "lcat_cuda.h"

int lcat_cuda_build_enabled(void) { return 0; }
int lcat_cuda_runtime_available(void) { return 0; }
int lcat_cuda_device_count(void) { return 0; }
const char *lcat_cuda_device_name(void) { return "cpu"; }
const char *lcat_cuda_last_error(void) {
    return "CUDA kernels are not compiled into this build; CPU reference kernels are active";
}

int lcat_cuda_convrot_dequantize(const int8_t *q, const float *scales,
                                 uint64_t rows, uint64_t columns, float *out) {
    (void)q; (void)scales; (void)rows; (void)columns; (void)out; return 0;
}
int lcat_cuda_matmul_f32(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                         lcat_f32_tensor *out) {
    (void)a; (void)b; (void)out; return 0;
}
int lcat_cuda_matmul_bf16(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                          lcat_f32_tensor *out) {
    (void)a; (void)b; (void)out; return 0;
}
/* M8e device-resident ops: a CPU-only build has no device, so every entry
 * point reports failure and the callers keep using the host path. */
float *lcat_cuda_dev_alloc(size_t n) { (void)n; return NULL; }
void lcat_cuda_alloc_stat_dump(void) {}
void lcat_cuda_pool_enter_sampling(size_t h) { (void)h; }
void lcat_cuda_pool_leave_sampling(void) {}
size_t lcat_cuda_pool_sampling_peak(void) { return 0; }
size_t lcat_cuda_pool_live_bytes(void) { return 0; }
void *lcat_cuda_dev_alloc_bytes(size_t n) { (void)n; return NULL; }
void lcat_cuda_dev_free(float *p) { (void)p; }
int lcat_cuda_dev_upload(float *d, const float *h, size_t n) {
    (void)d; (void)h; (void)n; return 0;
}
int lcat_cuda_dev_upload_bytes(void *d, const void *h, size_t b) {
    (void)d; (void)h; (void)b; return 0;
}
int lcat_cuda_dev_download(float *h, const float *d, size_t n) {
    (void)h; (void)d; (void)n; return 0;
}
int lcat_cuda_dev_copy(float *d, const float *s, size_t n) {
    (void)d; (void)s; (void)n; return 0;
}
int lcat_cuda_dev_zero(float *d, size_t n) { (void)d; (void)n; return 0; }
int lcat_cuda_dev_sync(void) { return 0; }
void lcat_cuda_xfer_stat_reset(void) {}
void lcat_cuda_xfer_stat_dump(const char *tag) { (void)tag; }
int lcat_cuda_mem_info(uint64_t *f, uint64_t *t) {
    (void)f; (void)t; return 0;
}
int lcat_cuda_dev_linear(const float *x, int64_t m, int64_t k, const float *w,
                         int64_t n, const float *b, float *o) {
    (void)x; (void)m; (void)k; (void)w; (void)n; (void)b; (void)o; return 0;
}
int lcat_cuda_dev_linear_wbf16(const float *x, int64_t m, int64_t k,
                               const void *w, int64_t n, const float *b,
                               float *o, void *s) {
    (void)x; (void)m; (void)k; (void)w; (void)n; (void)b; (void)o; (void)s;
    return 0;
}
void *lcat_cuda_dev_weight_bf16(const float *h, int64_t k, int64_t n) {
    (void)h; (void)k; (void)n; return NULL;
}
int lcat_cuda_dev_rotquant(const float *x, int64_t m, int64_t k,
                           void *q, float *xs) {
    (void)x; (void)m; (void)k; (void)q; (void)xs; return 0;
}
int lcat_cuda_dev_swiglu_rotquant(const float *h1, const float *h3,
                                  int64_t m, int64_t k, void *q,
                                  float *xs, void *out_bf16) {
    (void)h1; (void)h3; (void)m; (void)k; (void)q; (void)xs; (void)out_bf16;
    return 0;
}
int lcat_cuda_dev_gemm_i8(const void *a, int64_t m, int64_t k, const void *w,
                          int64_t n, void *acc) {
    (void)a; (void)m; (void)k; (void)w; (void)n; (void)acc; return 0;
}
int lcat_cuda_dev_scale_i32(const void *acc, const float *xs, const float *ws,
                            const float *b, int64_t m, int64_t n, float *o) {
    (void)acc; (void)xs; (void)ws; (void)b; (void)m; (void)n; (void)o; return 0;
}
int lcat_cuda_dev_linear_w8a8(const float *x, int64_t m, int64_t k,
                              const void *w, const float *ws, int64_t n,
                              const float *b, void *q, float *xs, void *acc,
                              float *o) {
    (void)x; (void)m; (void)k; (void)w; (void)ws; (void)n; (void)b; (void)q;
    (void)xs; (void)acc; (void)o; return 0;
}
int lcat_cuda_i8_transpose_into(const void *s, int64_t r, int64_t c, void *d) {
    (void)s; (void)r; (void)c; (void)d; return 0;
}
int lcat_cuda_convrot_fold_i8(void *q, float *sc, int64_t n, int64_t k,
                              const float *up, const float *dn, int64_t r,
                              float a) {
    (void)q; (void)sc; (void)n; (void)k; (void)up; (void)dn; (void)r; (void)a;
    return 0;
}
int lcat_cuda_dev_download_bytes(void *h, const void *d, size_t n) {
    (void)h; (void)d; (void)n; return 0;
}
int lcat_cuda_dev_rmsnorm(const float *x, const float *g, int64_t r, int64_t d,
                          float *o) {
    (void)x; (void)g; (void)r; (void)d; (void)o; return 0;
}
int lcat_cuda_dev_layernorm(const float *x, const float *g, const float *b,
                            int64_t r, int64_t d, float *o) {
    (void)x; (void)g; (void)b; (void)r; (void)d; (void)o; return 0;
}
int lcat_cuda_dev_layernorm_affine(const float *x, const float *g,
                                   const float *b, const float *s,
                                   const float *t, int64_t r, int64_t d,
                                   float *o) {
    (void)x; (void)g; (void)b; (void)s; (void)t; (void)r; (void)d; (void)o;
    return 0;
}
int lcat_cuda_dev_affine(const float *x, const float *s, const float *h,
                         int64_t n, int64_t d, float *o) {
    (void)x; (void)s; (void)h; (void)n; (void)d; (void)o; return 0;
}
int lcat_cuda_dev_silu(const float *x, int64_t n, float *o) {
    (void)x; (void)n; (void)o; return 0;
}
int lcat_cuda_dev_silu_mul(const float *a, const float *b, int64_t n, float *o) {
    (void)a; (void)b; (void)n; (void)o; return 0;
}
int lcat_cuda_dev_gated_residual(float *x, const float *y, const float *g,
                                 int64_t n, int64_t d) {
    (void)x; (void)y; (void)g; (void)n; (void)d; return 0;
}
int lcat_cuda_dev_add(float *d, const float *s, int64_t n) {
    (void)d; (void)s; (void)n; return 0;
}
int lcat_cuda_dev_scale_add(float *d, const float *s, float scale, int64_t n) {
    (void)d; (void)s; (void)scale; (void)n; return 0;
}
int lcat_cuda_dev_lora_bf16_add(const float *x, int64_t r, int64_t id,
                                const void *dn, int64_t rk,
                                const void *up, int64_t od,
                                float sc, float *o) {
    (void)x; (void)r; (void)id; (void)dn; (void)rk; (void)up; (void)od;
    (void)sc; (void)o; return 0;
}
int lcat_cuda_dev_lora_bf16_add_pre(const void *xb, int64_t r, int64_t id,
                                    const void *dn, int64_t rk,
                                    const void *up, int64_t od,
                                    float sc, float *o) {
    (void)xb; (void)r; (void)id; (void)dn; (void)rk; (void)up; (void)od;
    (void)sc; (void)o; return 0;
}
int lcat_cuda_dev_cast_bf16(void *dst, const float *src, size_t n) {
    (void)dst; (void)src; (void)n; return 0;
}
int lcat_cuda_dev_widen_bf16(float *dst, const void *src, size_t n) {
    (void)dst; (void)src; (void)n; return 0;
}
int lcat_cuda_dev_cast_f16(void *dst, const float *src, size_t n) {
    (void)dst; (void)src; (void)n; return 0;
}
int lcat_cuda_dev_gemm_f16_nt(const void *a, int64_t m, int64_t k,
                              const void *w, int64_t n, const float *b,
                              float *o) {
    (void)a; (void)m; (void)k; (void)w; (void)n; (void)b; (void)o; return 0;
}
int lcat_cuda_dev_attention_bias(const float *dq, const float *dk,
                                 const float *dv, const float *d_bias,
                                 const uint8_t *d_mask, int64_t seq,
                                 int64_t heads, int64_t dim, float *d_out) {
    (void)dq; (void)dk; (void)dv; (void)d_bias; (void)d_mask; (void)seq;
    (void)heads; (void)dim; (void)d_out; return 0;
}
int lcat_cuda_dev_gelu_mul(const float *a, const float *b, int64_t n,
                           float *out) {
    (void)a; (void)b; (void)n; (void)out; return 0;
}
int lcat_cuda_dev_apply_rope(float *q, float *k, const float *c, const float *s,
                             int64_t r, int64_t d, int hk) {
    (void)q; (void)k; (void)c; (void)s; (void)r; (void)d; (void)hk; return 0;
}
int lcat_cuda_dev_apply_rope_heads(float *q, float *k, const float *c,
                                   const float *s, int64_t r, int64_t d,
                                   int64_t hd, int64_t h, int hk) {
    (void)q; (void)k; (void)c; (void)s; (void)r; (void)d; (void)hd; (void)h;
    (void)hk; return 0;
}
int lcat_cuda_dev_attention(const float *q, const float *k, const float *v,
                            int h, int d, int s, int ks, int c, float *o) {
    (void)q; (void)k; (void)v; (void)h; (void)d; (void)s; (void)ks; (void)c;
    (void)o; return 0;
}
int lcat_cuda_attention_tc_dev(const float *q, const float *k, const float *v,
                               int64_t seq, int64_t kseq, int64_t heads,
                               int64_t dim, int causal, float *out) {
    (void)q; (void)k; (void)v; (void)seq; (void)kseq; (void)heads; (void)dim;
    (void)causal; (void)out; return 0;
}
int lcat_cuda_attention_tc_batched_dev(const float *q, const float *k, const float *v,
                                       int64_t batch, int64_t seq, int64_t kseq,
                                       int64_t heads, int64_t dim, int causal,
                                       float *out) {
    (void)q; (void)k; (void)v; (void)batch; (void)seq; (void)kseq;
    (void)heads; (void)dim; (void)causal; (void)out; return 0;
}
void lcat_cuda_release_scratch(void) {}
int lcat_cuda_convrot_dequantize_device(const int8_t *q, const float *scales,
                                        uint64_t rows, uint64_t columns,
                                        int transpose, float **device_out) {
    (void)q; (void)scales; (void)rows; (void)columns; (void)transpose;
    (void)device_out; return 0;
}
int lcat_cuda_convrot_dequantize_bf16_dev(const int8_t *q, const float *scales,
                                          uint64_t rows, uint64_t columns,
                                          int transpose, void **device_out) {
    (void)q; (void)scales; (void)rows; (void)columns; (void)transpose;
    (void)device_out; return 0;
}
int lcat_cuda_convrot_dequantize_bf16_into(const int8_t *q, const float *scales,
                                           uint64_t rows, uint64_t columns,
                                           int transpose, void *device_out) {
    (void)q; (void)scales; (void)rows; (void)columns; (void)transpose;
    (void)device_out; return 0;
}
int lcat_cuda_convrot_dequantize_f32_into(const int8_t *q, const float *scales,
                                          uint64_t rows, uint64_t columns,
                                          int transpose, float *device_out) {
    (void)q; (void)scales; (void)rows; (void)columns; (void)transpose;
    (void)device_out; return 0;
}
int lcat_cuda_convrot_dequantize_bf16(const int8_t *q, const float *scales,
                                      uint64_t rows, uint64_t columns,
                                      int transpose, void **device_out) {
    (void)q; (void)scales; (void)rows; (void)columns; (void)transpose;
    (void)device_out; return 0;
}
void lcat_cuda_free_device(float *device_ptr) { (void)device_ptr; }
int lcat_cuda_matmul_f32_device_b(const lcat_f32_tensor *a,
                                  const float *device_b, int b_rows, int b_cols,
                                  lcat_f32_tensor *out) {
    (void)a; (void)device_b; (void)b_rows; (void)b_cols; (void)out; return 0;
}
int lcat_cuda_rmsnorm_f32(const lcat_f32_tensor *x, const float *gain,
                          lcat_f32_tensor *out) {
    (void)x; (void)gain; (void)out; return 0;
}
int lcat_cuda_rope_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                       int64_t pos, float rope_base) {
    (void)q; (void)k; (void)pos; (void)rope_base; return 0;
}
int lcat_cuda_swiglu_f32(const lcat_f32_tensor *gate, const lcat_f32_tensor *up,
                         lcat_f32_tensor *out) {
    (void)gate; (void)up; (void)out; return 0;
}
int lcat_cuda_attention_f32(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                            const lcat_f32_tensor *v, int causal,
                            lcat_f32_tensor *out) {
    (void)q; (void)k; (void)v; (void)causal; (void)out; return 0;
}

int lcat_cuda_attention_tc_f32(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                               const lcat_f32_tensor *v, int causal,
                               lcat_f32_tensor *out) {
    (void)q; (void)k; (void)v; (void)causal; (void)out; return 0;
}
int lcat_cuda_attention_bias_f32(const lcat_f32_tensor *q,
                                 const lcat_f32_tensor *k,
                                 const lcat_f32_tensor *v,
                                 const float *bias, const uint8_t *mask,
                                 lcat_f32_tensor *out) {
    (void)q; (void)k; (void)v; (void)bias; (void)mask; (void)out; return 0;
}
int lcat_cuda_sol_attn_f32(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                           const lcat_f32_tensor *v, float tau, int token_aug,
                           int sink0, int sink1, int sink_q0, int sink_q1,
                           lcat_f32_tensor *out) {
    (void)q; (void)k; (void)v; (void)tau; (void)token_aug;
    (void)sink0; (void)sink1; (void)sink_q0; (void)sink_q1; (void)out; return 0;
}
int lcat_cuda_sol_attn_dev(const float *dq, const float *dk, const float *dv,
                           int T, int H, float tau, int token_aug,
                           int sink0, int sink1, int sink_q0, int sink_q1,
                           int off, float *dout) {
    (void)dq; (void)dk; (void)dv; (void)T; (void)H; (void)tau; (void)token_aug;
    (void)sink0; (void)sink1; (void)sink_q0; (void)sink_q1; (void)off;
    (void)dout; return 0;
}
int lcat_cuda_dev_rope_1d(float *q, const float *pos, int64_t rows, int heads,
                          int dim) {
    (void)q; (void)pos; (void)rows; (void)heads; (void)dim; return 0;
}
int lcat_cuda_dev_rope_1d_batched(float *q, const float *pos, int64_t batch,
                                  int64_t rows, int heads, int dim) {
    (void)q; (void)pos; (void)batch; (void)rows; (void)heads; (void)dim;
    return 0;
}
int lcat_cuda_dev_split_kv(const float *kv, float *k, float *v,
                           int64_t rows, int64_t half) {
    (void)kv; (void)k; (void)v; (void)rows; (void)half; return 0;
}
int lcat_cuda_dev_lerp(float *dst, const float *src, float t, int64_t n) {
    (void)dst; (void)src; (void)t; (void)n; return 0;
}
int lcat_cuda_gelu_mul_f32(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                           lcat_f32_tensor *out) {
    (void)a; (void)b; (void)out; return 0;
}
int lcat_cuda_gelu_f32(const lcat_f32_tensor *x, lcat_f32_tensor *out) {
    (void)x; (void)out; return 0;
}

int lcat_cuda_layernorm_f32(const lcat_f32_tensor *x, const float *gain,
                            const float *bias, float eps, lcat_f32_tensor *out) {
    (void)x; (void)gain; (void)bias; (void)eps; (void)out; return 0;
}
int lcat_cuda_affine_f32(const lcat_f32_tensor *x, const float *scale,
                         const float *shift, lcat_f32_tensor *out) {
    (void)x; (void)scale; (void)shift; (void)out; return 0;
}
int lcat_cuda_add_bias_f32(const lcat_f32_tensor *x, const float *bias,
                           lcat_f32_tensor *out) {
    (void)x; (void)bias; (void)out; return 0;
}
int lcat_cuda_gated_residual_f32(lcat_f32_tensor *x,
                                 const lcat_f32_tensor *y, const float *gate) {
    (void)x; (void)y; (void)gate; return 0;
}
int lcat_cuda_silu_mul_f32(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                           lcat_f32_tensor *out) {
    (void)a; (void)b; (void)out; return 0;
}
int lcat_cuda_apply_rope_heads_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                                   const float *c, const float *s,
                                   int64_t hd, int64_t h) {
    (void)q; (void)k; (void)c; (void)s; (void)hd; (void)h; return 0;
}
int lcat_cuda_apply_rope_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                             const float *cos, const float *sin) {
    (void)q; (void)k; (void)cos; (void)sin; return 0;
}

int lcat_cuda_silu_f32(const lcat_f32_tensor *x, lcat_f32_tensor *out) {
    (void)x; (void)out; return 0;
}

int lcat_cuda_relu_f32(const lcat_f32_tensor *x, lcat_f32_tensor *out) {
    (void)x; (void)out; return 0;
}
int lcat_cuda_rope_1d_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                          const float *pos, int n) {
    (void)q; (void)k; (void)pos; (void)n; return 0;
}

int lcat_cuda_attention_speaker_map_f32(const lcat_f32_tensor *q,
                                        const lcat_f32_tensor *k,
                                        const float *v, int speakers,
                                        lcat_f32_tensor *out) {
    (void)q; (void)k; (void)v; (void)speakers; (void)out; return 0;
}

int lcat_cuda_attention_speaker_map_dev(const float *d_q, const float *d_k_ref,
                                        const float *masks_host,
                                        int64_t seq, int64_t kv,
                                        int64_t heads, int64_t dim,
                                        int speakers,
                                        lcat_f32_tensor *out) {
    (void)d_q; (void)d_k_ref; (void)masks_host; (void)seq; (void)kv;
    (void)heads; (void)dim; (void)speakers; (void)out; return 0;
}

int lcat_cuda_conv2d_f32(const lcat_f32_tensor *x, const lcat_f32_tensor *w,
                         const float *bias, int pad, lcat_f32_tensor *out) {
    (void)x; (void)w; (void)bias; (void)pad; (void)out; return 0;
}
int lcat_cuda_sr_pixel_unshuffle2_dev(const float *d_in, float *d_out,
                                      int C, int H, int W) {
    (void)d_in; (void)d_out; (void)C; (void)H; (void)W; return 0;
}
int lcat_cuda_sr_conv2d_3x3_dev(const float *d_in, const float *d_w,
                                const float *d_b, float *d_out,
                                int in_c, int out_c, int H, int W,
                                float lrelu_slope, float residual_scale) {
    (void)d_in; (void)d_w; (void)d_b; (void)d_out; (void)in_c; (void)out_c;
    (void)H; (void)W; (void)lrelu_slope; (void)residual_scale; return 0;
}
int lcat_cuda_sr_rrdb_res_dev(float *d_feat, const float *d_in,
                              float scale, size_t n) {
    (void)d_feat; (void)d_in; (void)scale; (void)n; return 0;
}
int lcat_cuda_matmul_host_a_dev_b(const float *a, int m, int k,
                                  const float *db, const float *dbias, int n,
                                  float *o) {
    (void)a; (void)m; (void)k; (void)db; (void)dbias; (void)n; (void)o;
    return 0;
}
int lcat_cuda_conv2d_nchw_host_dev_w(const float *x, int B, int I, int H, int W,
                                     const float *dwt, const float *db, int O,
                                     int kh, int kw, int pad, int stride,
                                     float *o) {
    (void)x; (void)B; (void)I; (void)H; (void)W; (void)dwt; (void)db; (void)O;
    (void)kh; (void)kw; (void)pad; (void)stride; (void)o; return 0;
}

int lcat_cuda_vae_conv3d_f32(const lcat_conv3d_desc *desc,
                             int in_t, int in_h, int in_w,
                             const float *x, const float *weight,
                             const float *bias, float *out) {
    (void)desc; (void)in_t; (void)in_h; (void)in_w;
    (void)x; (void)weight; (void)bias; (void)out; return 0;
}
int lcat_cuda_vae_rms_norm_f32(const float *x, const float *gamma,
                               int channels, int frames, int height, int width,
                               float eps, float *out) {
    (void)x; (void)gamma; (void)channels; (void)frames; (void)height;
    (void)width; (void)eps; (void)out; return 0;
}
int lcat_cuda_vae_attention_f32(const float *qkv, int channels, int frames,
                                int tokens, float *out) {
    (void)qkv; (void)channels; (void)frames; (void)tokens; (void)out;
    return 0;
}
void *lcat_cuda_vae_dev_alloc(size_t bytes) { (void)bytes; return 0; }
void lcat_cuda_vae_dev_free(void *p) { (void)p; }
int lcat_cuda_vae_upload(const void *host, size_t bytes, void *dev) {
    (void)host; (void)bytes; (void)dev; return 0;
}
int lcat_cuda_vae_download(const void *dev, void *host, size_t bytes) {
    (void)dev; (void)host; (void)bytes; return 0;
}
int lcat_cuda_vae_upload_frames_strided(const float *host, float *dev,
                                        int channels, int frames, int offset,
                                        int n, size_t plane) {
    (void)host; (void)dev; (void)channels; (void)frames; (void)offset;
    (void)n; (void)plane; return 0;
}
int lcat_cuda_vae_download_frames_strided(const float *dev, float *host,
                                          int channels, int frames, int offset,
                                          int n, size_t plane) {
    (void)dev; (void)host; (void)channels; (void)frames; (void)offset;
    (void)n; (void)plane; return 0;
}
int lcat_cuda_vae_conv3d_dev(const lcat_conv3d_desc *desc,
                             int in_t, int in_h, int in_w,
                             const float *d_x, const float *d_w,
                             const float *d_b, float *d_out) {
    (void)desc; (void)in_t; (void)in_h; (void)in_w;
    (void)d_x; (void)d_w; (void)d_b; (void)d_out; return 0;
}
int lcat_cuda_vae_rms_norm_dev(const float *d_x, const float *d_gamma,
                               int channels, int frames, int height, int width,
                               float eps, float *d_out) {
    (void)d_x; (void)d_gamma; (void)channels; (void)frames; (void)height;
    (void)width; (void)eps; (void)d_out; return 0;
}
int lcat_cuda_vae_attention_dev(const float *d_qkv, int channels, int frames,
                                int tokens, float *d_out) {
    (void)d_qkv; (void)channels; (void)frames; (void)tokens; (void)d_out;
    return 0;
}
int lcat_cuda_vae_nearest2x_dev(const float *d_src, size_t src_stride,
                                float *d_out, int c, int h, int w) {
    (void)d_src; (void)src_stride; (void)d_out; (void)c; (void)h; (void)w;
    return 0;
}
int lcat_cuda_vae_silu_dev(float *d_x, size_t n) { (void)d_x; (void)n; return 0; }
int lcat_cuda_vae_add_dev(float *d_x, const float *d_y, size_t n) {
    (void)d_x; (void)d_y; (void)n; return 0;
}
int lcat_cuda_vae_copy_dev(float *d_dst, const float *d_src, size_t n) {
    (void)d_dst; (void)d_src; (void)n; return 0;
}
int lcat_cuda_vae_zero_dev(float *d_x, size_t n) { (void)d_x; (void)n; return 0; }
int lcat_cuda_vae_pad_hw_dev(const float *d_src, float *d_dst,
                             int c, int t, int h, int w, int hp, int wp) {
    (void)d_src; (void)d_dst; (void)c; (void)t; (void)h; (void)w;
    (void)hp; (void)wp; return 0;
}
int lcat_cuda_vae_frames_copy_dev(const float *d_src, float *d_dst,
                                  int channels, int src_frames, int dst_frames,
                                  int src_off, int dst_off, int n,
                                  size_t plane) {
    (void)d_src; (void)d_dst; (void)channels; (void)src_frames;
    (void)dst_frames; (void)src_off; (void)dst_off; (void)n; (void)plane;
    return 0;
}
int lcat_cuda_vae_nhwc_f16_available(void) { return 0; }
int lcat_cuda_vae_filter_to_kdhwc_f16(const float *d_w, void *d_w_f16,
                                      int c_out, int c_in, int kvol) {
    (void)d_w; (void)d_w_f16; (void)c_out; (void)c_in; (void)kvol; return 0;
}
int lcat_cuda_vae_ncdhw_to_ndhwc_f16(const float *d_src, void *d_dst,
                                     int c, int t, size_t plane) {
    (void)d_src; (void)d_dst; (void)c; (void)t; (void)plane; return 0;
}
int lcat_cuda_vae_ndhwc_f16_to_ncdhw(const void *d_src, float *d_dst,
                                     int c, int t, size_t plane) {
    (void)d_src; (void)d_dst; (void)c; (void)t; (void)plane; return 0;
}
int lcat_cuda_vae_conv3d_ndhwc_f16(const lcat_conv3d_desc *desc,
                                   int in_t, int in_h, int in_w, int pad_t,
                                   const void *d_x_f16,
                                   const void *d_w_kdhwc_f16,
                                   const float *d_b_f32,
                                   const void *d_res_f16,
                                   void *d_out_f16) {
    (void)desc; (void)in_t; (void)in_h; (void)in_w; (void)pad_t;
    (void)d_x_f16; (void)d_w_kdhwc_f16; (void)d_b_f32; (void)d_res_f16;
    (void)d_out_f16; return 0;
}
int lcat_cuda_vae_rms_norm_silu_ndhwc_f16(const void *d_x_f16,
                                          const float *d_gamma_f32,
                                          int channels, size_t n_pix,
                                          float eps, void *d_out_f16) {
    (void)d_x_f16; (void)d_gamma_f32; (void)channels; (void)n_pix;
    (void)eps; (void)d_out_f16; return 0;
}
int lcat_cuda_vae_nearest2x_ndhwc_f16(const void *d_src_f16, void *d_dst_f16,
                                      int t, int h, int w, int c) {
    (void)d_src_f16; (void)d_dst_f16; (void)t; (void)h; (void)w; (void)c;
    return 0;
}
int lcat_cuda_vae_time_deinterleave_n2x_ndhwc_f16(const void *d_tc_out_f16,
                                                  void *d_n2x_f16,
                                                  int nc, int h, int w,
                                                  int res_out) {
    (void)d_tc_out_f16; (void)d_n2x_f16; (void)nc; (void)h; (void)w;
    (void)res_out; return 0;
}
int lcat_cuda_vae_memcpy_bytes_dev(void *d_dst, const void *d_src,
                                   size_t bytes) {
    (void)d_dst; (void)d_src; (void)bytes; return 0;
}
int lcat_cuda_vae_memset_zero_dev(void *d_dst, size_t bytes) {
    (void)d_dst; (void)bytes; return 0;
}
int lcat_cuda_dev_gemm_bf16_out(const void *a, int64_t m, int64_t k,
                                const void *w, int64_t n, const float *b,
                                void *o) {
    (void)a; (void)m; (void)k; (void)w; (void)n; (void)b; (void)o; return 0;
}
int lcat_cuda_dev_rotquant_bf16(const void *x, int64_t m, int64_t k, void *q,
                                float *xs) {
    (void)x; (void)m; (void)k; (void)q; (void)xs; return 0;
}
int lcat_cuda_dev_swiglu_rotquant_bf16(const void *a, const void *b, int64_t m,
                                       int64_t k, void *q, float *xs, void *o) {
    (void)a; (void)b; (void)m; (void)k; (void)q; (void)xs; (void)o; return 0;
}
int lcat_cuda_dev_gemm_i8_mma_fused_bf16(const void *a, int64_t m, int64_t k,
                                         const void *b, int64_t n,
                                         const float *xs, const float *ws,
                                         const float *bi, void *o) {
    (void)a; (void)m; (void)k; (void)b; (void)n; (void)xs; (void)ws;
    (void)bi; (void)o; return 0;
}
int lcat_cuda_dev_gemm_i8_mma_fused_bf16_lora(
    const void *a, int64_t m, int64_t k,
    const void *b, int64_t n,
    const float *xs, const float *ws, const float *bi,
    const void *lh, int64_t lld, const void *lu, int64_t lr, void *o) {
    (void)a; (void)m; (void)k; (void)b; (void)n; (void)xs; (void)ws;
    (void)bi; (void)lh; (void)lld; (void)lu; (void)lr; (void)o; return 0;
}
int lcat_cuda_dev_lora_down_bf16(const void *x, int64_t rows, int64_t in_dim,
                                 const void *dn, int64_t total_rank,
                                 float scale, const void **out_h) {
    (void)x; (void)rows; (void)in_dim; (void)dn; (void)total_rank;
    (void)scale; (void)out_h; return 0;
}
int lcat_cuda_dev_scale_i32_bf16(const void *a, const float *xs,
                                 const float *ws, const float *bi,
                                 int64_t m, int64_t n, void *o) {
    (void)a; (void)xs; (void)ws; (void)bi; (void)m; (void)n; (void)o; return 0;
}
int lcat_cuda_dev_lora_bf16_add_bf16_out(const void *x, int64_t r, int64_t id,
                                         const void *dn, int64_t rk,
                                         const void *up, int64_t od,
                                         float sc, void *o) {
    (void)x; (void)r; (void)id; (void)dn; (void)rk; (void)up; (void)od;
    (void)sc; (void)o; return 0;
}
int lcat_cuda_dev_layernorm_bf16(const void *x, const float *g, const float *b,
                                 int64_t r, int64_t d, void *o) {
    (void)x; (void)g; (void)b; (void)r; (void)d; (void)o; return 0;
}
int lcat_cuda_dev_layernorm_affine_bf16(const void *x, const float *g,
                                        const float *b, const float *s,
                                        const float *sh, int64_t r, int64_t d,
                                        void *o) {
    (void)x; (void)g; (void)b; (void)s; (void)sh; (void)r; (void)d; (void)o;
    return 0;
}
int lcat_cuda_dev_rmsnorm_bf16(const void *x, const float *g, int64_t r,
                               int64_t d, void *o) {
    (void)x; (void)g; (void)r; (void)d; (void)o; return 0;
}
int lcat_cuda_dev_apply_rope_heads_bf16(void *q, void *k, const float *c,
                                        const float *s, int64_t r, int64_t d,
                                        int64_t hd, int64_t h, int hk) {
    (void)q; (void)k; (void)c; (void)s; (void)r; (void)d; (void)hd; (void)h;
    (void)hk; return 0;
}
int lcat_cuda_dev_silu_mul_bf16_io(const void *a, const void *b, int64_t n,
                                   void *o) {
    (void)a; (void)b; (void)n; (void)o; return 0;
}
int lcat_cuda_dev_add_bf16(void *d, const void *s, int64_t n) {
    (void)d; (void)s; (void)n; return 0;
}
int lcat_cuda_dev_gated_residual_bf16(void *x, const void *y, const float *g,
                                      int64_t n, int64_t d) {
    (void)x; (void)y; (void)g; (void)n; (void)d; return 0;
}
int lcat_cuda_dev_split_kv_bf16(const void *kv, void *k, void *v, int64_t r,
                                int64_t h) {
    (void)kv; (void)k; (void)v; (void)r; (void)h; return 0;
}
int lcat_cuda_dev_rope_1d_batched_bf16(void *q, const float *p, int64_t b,
                                       int64_t r, int h, int d) {
    (void)q; (void)p; (void)b; (void)r; (void)h; (void)d; return 0;
}
int lcat_cuda_dev_lerp_bf16(void *d, const void *s, float t, int64_t n) {
    (void)d; (void)s; (void)t; (void)n; return 0;
}
int lcat_cuda_attention_tc_bf16_dev(const void *q, const void *k, const void *v,
                                    int64_t s, int64_t ks, int64_t h, int64_t d,
                                    int c, void *o) {
    (void)q; (void)k; (void)v; (void)s; (void)ks; (void)h; (void)d; (void)c;
    (void)o; return 0;
}
int lcat_cuda_attention_tc_batched_bf16_dev(const void *q, const void *k,
                                            const void *v, int64_t b, int64_t s,
                                            int64_t ks, int64_t h, int64_t d,
                                            int c, void *o) {
    (void)q; (void)k; (void)v; (void)b; (void)s; (void)ks; (void)h; (void)d;
    (void)c; (void)o; return 0;
}
int lcat_cuda_sol_attn_bf16_dev(const void *q, const void *k, const void *v,
                                int T, int H, float tau, int ta, int s0, int s1,
                                int sq0, int sq1, int off, void *o) {
    (void)q; (void)k; (void)v; (void)T; (void)H; (void)tau; (void)ta;
    (void)s0; (void)s1; (void)sq0; (void)sq1; (void)off; (void)o; return 0;
}
int lcat_cuda_attention_speaker_map_bf16_dev(const void *q, const void *k,
                                             const float *m, int64_t s,
                                             int64_t kv, int64_t h, int64_t d,
                                             int sp, lcat_f32_tensor *o) {
    (void)q; (void)k; (void)m; (void)s; (void)kv; (void)h; (void)d; (void)sp;
    (void)o; return 0;
}
int lcat_cuda_dev_rmsnorm_rope_heads_bf16(void *q, void *k, const float *qg,
                                          const float *kg, const float *c,
                                          const float *s, int64_t r, int64_t h,
                                          int64_t hd) {
    (void)q; (void)k; (void)qg; (void)kg; (void)c; (void)s; (void)r; (void)h;
    (void)hd; return 0;
}
int lcat_cuda_dev_layernorm_affine_rotquant_bf16(
    const void *x, const float *g, const float *b, const float *sc,
    const float *sh, int64_t m, int64_t k, void *qi, float *xs, void *ob) {
    (void)x; (void)g; (void)b; (void)sc; (void)sh; (void)m; (void)k; (void)qi;
    (void)xs; (void)ob; return 0;
}
int lcat_cuda_dev_copy_bytes(void *dst, const void *src, size_t bytes) {
    (void)dst; (void)src; (void)bytes; return 0;
}
void *lcat_cuda_host_alloc_pinned(size_t bytes) { (void)bytes; return NULL; }
void lcat_cuda_host_free_pinned(void *ptr) { (void)ptr; }
int lcat_cuda_copy_stream_init(void) { return 0; }
int lcat_cuda_copy_stream_upload_bytes(void *d, const void *s, size_t b) {
    (void)d; (void)s; (void)b; return 0;
}
int lcat_cuda_copy_stream_record(int slot) { (void)slot; return 0; }
int lcat_cuda_copy_stream_wait_slot_done(int slot) { (void)slot; return 0; }
int lcat_cuda_compute_wait_copy(int slot) { (void)slot; return 0; }
int lcat_cuda_compute_record(int slot) { (void)slot; return 0; }
int lcat_cuda_copy_wait_compute(int slot) { (void)slot; return 0; }
int lcat_cuda_copy_stream_sync(void) { return 0; }
int lcat_cuda_matmul_bf16_bt(const lcat_f32_tensor *a, const uint16_t *b_bf16,
                             int64_t k, int64_t n, lcat_f32_tensor *out) {
    (void)a; (void)b_bf16; (void)k; (void)n; (void)out; return 0;
}
size_t lcat_cuda_dev_block_bytes(const void *p) { (void)p; return 0; }
int lcat_cuda_bf16_to_f32_dev(const uint16_t *src, float *dst, size_t n) {
    (void)src; (void)dst; (void)n; return 0;
}
int lcat_cuda_dev_gemm_i8_mma(const void *a, int64_t m, int64_t k,
                              const void *b, int64_t n, void *acc) {
    (void)a; (void)m; (void)k; (void)b; (void)n; (void)acc; return 0;
}
int lcat_cuda_dev_gemm_i8_mma_fused(const void *a, int64_t m, int64_t k,
                                    const void *b, int64_t n,
                                    const float *xs, const float *ws,
                                    const float *bi, float *o) {
    (void)a; (void)m; (void)k; (void)b; (void)n; (void)xs; (void)ws;
    (void)bi; (void)o; return 0;
}
int lcat_cuda_dev_linear_i8_mma(const float *x, int64_t m, int64_t k,
                                const void *w, const float *ws, int64_t n,
                                const float *b, void *q, float *xs, void *acc,
                                float *o) {
    (void)x; (void)m; (void)k; (void)w; (void)ws; (void)n; (void)b;
    (void)q; (void)xs; (void)acc; (void)o; return 0;
}
int lcat_cuda_dev_linear_i8_mma_fused(const float *x, int64_t m, int64_t k,
                                      const void *w, const float *ws, int64_t n,
                                      const float *b, void *q, float *xs,
                                      float *o) {
    (void)x; (void)m; (void)k; (void)w; (void)ws; (void)n; (void)b;
    (void)q; (void)xs; (void)o; return 0;
}
int lcat_cuda_dev_upload_async_bytes(void *dev, const void *host, size_t bytes) {
    (void)dev; (void)host; (void)bytes; return 0;
}
int lcat_cuda_dev_layernorm_eps(const float *x, const float *g, const float *b,
                                int64_t r, int64_t d, float eps, float *o) {
    (void)x; (void)g; (void)b; (void)r; (void)d; (void)eps; (void)o; return 0;
}
int lcat_cuda_dev_silu_mul_bf16(const float *a, const float *b, int64_t n,
                                void *o) {
    (void)a; (void)b; (void)n; (void)o; return 0;
}
int lcat_cuda_dev_gemm_bf16(const void *a, int64_t m, int64_t k,
                            const void *w, int64_t n, const float *b,
                            float *o) {
    (void)a; (void)m; (void)k; (void)w; (void)n; (void)b; (void)o; return 0;
}
int lcat_cuda_dev_lora_fold_bf16(void *w, int64_t id, int64_t od,
                                 const void *dn, int64_t rk, const void *up,
                                 float sc) {
    (void)w; (void)id; (void)od; (void)dn; (void)rk; (void)up; (void)sc;
    return 0;
}
int lcat_cuda_dev_gelu(const float *x, int64_t n, float *out) {
    (void)x; (void)n; (void)out; return 0;
}
int lcat_cuda_vae_nearest2x_dev_strided(const float *s, size_t ss, float *d,
                                        size_t ds, int c, int h, int w) {
    (void)s; (void)ss; (void)d; (void)ds; (void)c; (void)h; (void)w; return 0;
}
