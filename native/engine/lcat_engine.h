/* lcat_engine - internal inference engine contract.
 *
 * This header defines the operator surface that a full Python-free LongCat
 * engine must implement. The current build provides a working planning/media
 * layer and CPU/device scaffolding; the heavy tensor kernels below are
 * declared here and marked TODO in lcat_engine.c. Keeping this contract
 * explicit is what lets the runtime grow into a complete engine without
 * changing the public C ABI.
 */
#ifndef LCAT_ENGINE_H
#define LCAT_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Tensor descriptor: row-major, dtype tag mirrors safetensors conventions. */
typedef enum {
    LCAT_DTYPE_F32   = 0,
    LCAT_DTYPE_F16   = 1,
    LCAT_DTYPE_BF16  = 2,
    LCAT_DTYPE_INT8  = 3
} lcat_dtype;

typedef struct {
    lcat_dtype dtype;
    int64_t    dims[4];
    int        ndims;
    void      *data;     /* host pinned or device pointer, engine-owned */
} lcat_tensor;

/* Operator function table. Each entry returns 0 on success. */
typedef struct {
    /* Weight loading */
    int (*safetensors_open)(const char *path, void **out_context);
    int (*safetensors_tensor)(void *ctx, const char *name, lcat_tensor *out);
    void (*safetensors_close)(void *ctx);

    /* Model component forward passes */
    int (*umt5_encode)(void *ctx, const char *text, lcat_tensor *out_emb);
    int (*whisper_encode)(const char *audio_path, lcat_tensor *out_emb);
    int (*wan_vae_encode)(const lcat_tensor *video, lcat_tensor *out_latent);
    int (*wan_vae_decode)(const lcat_tensor *latent, lcat_tensor *out_video);

    /* LongCat 1.6 DiT (13.6B, 48 layers) with INT8 convrot weights */
    int (*dit_forward)(void *ctx, const lcat_tensor *noisy_latent,
                       const lcat_tensor *cond, int denoise_step,
                       lcat_tensor *out_pred);

    /* MuseTalk 1.5 lip-sync UNet (FP16) */
    int (*musetalk_unet)(void *ctx, const lcat_tensor *face_latent,
                         const lcat_tensor *audio_chunk, lcat_tensor *out_latent);

    /* RealESRGAN x2 super-resolution (FP16) */
    int (*esrgan_forward)(void *ctx, const lcat_tensor *rgb, lcat_tensor *out_rgb);

    /* Primitive kernels used by all of the above */
    int (*matmul_int8_convrot)(const lcat_tensor *a, const lcat_tensor *b,
                               lcat_tensor *out);
    int (*rmsnorm)(const lcat_tensor *x, lcat_tensor *out);
    int (*rope)(const lcat_tensor *q, const lcat_tensor *k, int64_t pos,
                lcat_tensor *out_q, lcat_tensor *out_k);
    int (*flash_attention)(const lcat_tensor *q, const lcat_tensor *k,
                           const lcat_tensor *v, int is_causal, lcat_tensor *out);
} lcat_ops;

/* Query the operator table available in this build. `todo` receives a JSON
 * array (owned by the engine, valid until the next call) naming operators
 * that are declared but not implemented. Returns 1 when the table is usable
 * for planning, 0 when no engine is compiled in. */
int lcat_engine_available(void);
const char *lcat_engine_todo_json(const char *mode);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_ENGINE_H */
