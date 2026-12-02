/* H6: single-step DiT noise-prediction alignment against ComfyUI.
 *
 * work/reference_dit_step.py writes F32 inputs and the reference noise to
 * work/h6/. This test feeds the same bytes to lcat_dit_forward and compares
 * the predicted (non-condition) frames element by element.
 *
 * Usage:
 *   lcat_dit_align_test [model]
 *   LCAT_H6_DIR=/path/to/h6 H6_LAYERS=1 lcat_dit_align_test [model]
 */
#include "lcat_cuda.h"
#include "lcat_dit.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define T_FRAMES 2
#define TC_FRAMES 1
#define LAT_H 2
#define LAT_W 2
#define CTX_TOKENS 4
#define DIM 4096

static float *read_f32(const char *dir, const char *name, size_t count) {
    char path[1024];
    FILE *f;
    float *data;
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    f = fopen(path, "rb");
    if (!f) { printf("FAIL cannot open %s\n", path); return NULL; }
    data = (float *)malloc(count * sizeof(float));
    if (!data) { fclose(f); printf("FAIL OOM %s\n", name); return NULL; }
    if (fread(data, sizeof(float), count, f) != count) {
        fclose(f); free(data);
        printf("FAIL short read %s\n", path);
        return NULL;
    }
    fclose(f);
    return data;
}

static void init_tensor(lcat_f32_tensor *t, float *data, int ndim,
                        int64_t a, int64_t b, int64_t c, int64_t d) {
    memset(t, 0, sizeof(*t));
    t->ndim = ndim;
    t->shape[0] = a; t->shape[1] = b; t->shape[2] = c; t->shape[3] = d;
    t->data = data;
}

static void report_match(const char *name, const float *ref, const float *got,
                         size_t n) {
    double max_abs = 0.0, ss = 0.0, ss_ref = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        double r = (double)ref[i];
        if (fabs(d) > max_abs) max_abs = fabs(d);
        ss += d * d; ss_ref += r * r; dot += (double)got[i] * r;
    }
    double rms = sqrt(ss / (double)n), ref_rms = sqrt(ss_ref / (double)n);
    double ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        ng += (double)got[i] * got[i];
        nr += (double)ref[i] * ref[i];
    }
    double cos = dot / (sqrt(ng * nr) + 1e-30);
    printf("  %-12s n=%d max=%.6e rms=%.6e ref_rms=%.6e cosine=%.9f\n",
           name, (int)n, max_abs, rms, ref_rms, cos);
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1]
        : "C:/AI_Models/LongCat/diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors";
    const char *dir = getenv("LCAT_H6_DIR");
    if (!dir || !*dir) dir = "D:/AI/convert/digitalhuman/work/h6";
    int layers = 1;
    const char *env_layers = getenv("H6_LAYERS");
    if (env_layers && *env_layers) {
        int v = atoi(env_layers);
        if (v > 0 && v <= 48) layers = v;
    }

    printf("lcatrt H6 DiT alignment\n  model: %s\n  ref:   %s\n  layers: %d\n",
           model, dir, layers);
    if (!lcat_cuda_build_enabled()) {
        printf("SKIP: full DiT requires a CUDA build.\n");
        return 0;
    }

    const size_t n_x = 16 * T_FRAMES * LAT_H * LAT_W;
    const size_t n_cond = 16 * TC_FRAMES * LAT_H * LAT_W;
    const size_t n_ctx = (size_t)CTX_TOKENS * DIM;
    const size_t n_ref = 16 * (T_FRAMES - TC_FRAMES) * LAT_H * LAT_W;

    const char *lora_kind = getenv("H6_LORA");
    int lora_on = lora_kind && *lora_kind;

    float *x_data = read_f32(dir, "x", n_x);
    float *cond_data = read_f32(dir, "cond", n_cond);
    float *ctx_data = read_f32(dir, "context", n_ctx);
    float *sigma_data = read_f32(dir, "sigma", 1);
    /* reference_dit_lora.py writes noise_ref_lora.bin (base + bypass LoRA). */
    float *ref_data = read_f32(dir, lora_on ? "noise_ref_lora" : "noise_ref",
                               n_ref);
    float *te_data = read_f32(dir, "time_emb", 2 * LCAT_DIT_ADALN);
    if (!x_data || !cond_data || !ctx_data || !sigma_data || !ref_data ||
        !te_data) return 1;

    {
        float e_noise[LCAT_DIT_ADALN], e_cond[LCAT_DIT_ADALN];
        char te_error[1024];
        if (!lcat_dit_time_embedding(model, sigma_data[0], e_noise,
                                     te_error, sizeof(te_error)) ||
            !lcat_dit_time_embedding(model, 0.0f, e_cond,
                                     te_error, sizeof(te_error))) {
            printf("FAIL time embedding: %s\n", te_error);
            return 1;
        }
        report_match("time_noise", te_data, e_noise, LCAT_DIT_ADALN);
        report_match("time_cond", te_data + LCAT_DIT_ADALN, e_cond,
                     LCAT_DIT_ADALN);
    }

    lcat_f32_tensor x, cond, ctx, out;
    init_tensor(&x, x_data, 4, 16, T_FRAMES, LAT_H, LAT_W);
    init_tensor(&cond, cond_data, 4, 16, TC_FRAMES, LAT_H, LAT_W);
    init_tensor(&ctx, ctx_data, 2, CTX_TOKENS, DIM, 0, 0);
    memset(&out, 0, sizeof(out));

    lcat_dit_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.num_layers = layers;
    opts.ffn_chunk = 8192;

    /* M2-2: with a cond cache the condition stream runs its device chain
     * instead of the host one, which is what the sampler actually does.  The
     * reference tensors were produced without it, so H6_CACHE=1 turns this
     * test into a device-cond vs reference comparison. */
    lcat_dit_cond_cache cond_cache;
    int cache_on = 0;
    {
        const char *ce = getenv("H6_CACHE");
        if (ce && *ce && *ce != '0') {
            /* H6_CACHE=bf16 exercises the packed cond K/V path (M7). */
            const int bf16 = !strcmp(ce, "bf16");
            memset(&cond_cache, 0, sizeof(cond_cache));
            if (!lcat_dit_cache_init_dtype(&cond_cache, layers,
                                           TC_FRAMES * (LAT_H / 2) * (LAT_W / 2),
                                           bf16 ? LCAT_DIT_CACHE_BF16
                                                : LCAT_DIT_CACHE_F32)) {
                printf("FAIL cond_cache_init\n");
                return 1;
            }
            opts.cond_cache = &cond_cache;
            cache_on = 1;
            printf("  cond cache: on (%d layers x %d tokens, %s)\n", layers,
                   TC_FRAMES * (LAT_H / 2) * (LAT_W / 2), bf16 ? "bf16" : "f32");
        }
    }

    char error[1024];

    /* M8a: optional bypass LoRA, matching ComfyUI's LoraLoaderBypassModelOnly
     * workflow. H6_LORA=dmd|opsd selects the adapter; the reference script
     * applies the same adapter at strength 1.0. */
    lcat_lora_ctx lora_ctx;
    memset(&lora_ctx, 0, sizeof(lora_ctx));
    if (lora_on) {
        const char *dmd = getenv("H6_LORA_DMD");
        if (!dmd || !*dmd)
            dmd = "C:/AI_Models/LongCat/loras/"
                  "longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors";
        const char *opsd = getenv("H6_LORA_OPSD");
        if (!opsd || !*opsd)
            opsd = "C:/AI_Models/LongCat/loras/"
                   "longcat-avatar-1.6_opsd_lora_rank128_bf16.safetensors";
        if (!lcat_lora_init(&lora_ctx, dmd, opsd, error, sizeof(error))) {
            printf("FAIL lora_init: %s\n", error);
            return 1;
        }
        lcat_lora_adapter_id id = !strcmp(lora_kind, "opsd")
                                      ? LCAT_LORA_OPSD : LCAT_LORA_DMD;
        if (!lcat_lora_set_active(&lora_ctx, id, 1.0f, error, sizeof(error))) {
            printf("FAIL lora_set_active: %s\n", error);
            lcat_lora_free(&lora_ctx);
            return 1;
        }
        opts.lora = &lora_ctx;
        printf("  lora: %s strength 1.0\n", lora_kind);
    }

    int ok = lcat_dit_forward(model, &x, sigma_data[0], &ctx, &cond, NULL,
                              &opts, &out, error, sizeof(error));
    if (lora_on) lcat_lora_free(&lora_ctx);
    if (cache_on) lcat_dit_cache_free(&cond_cache);
    if (!ok) {
        printf("FAIL forward: %s\n", error);
        return 1;
    }
    int shape_ok = out.ndim == 4 && out.shape[0] == 16 &&
                   out.shape[1] == T_FRAMES &&
                   out.shape[2] == LAT_H && out.shape[3] == LAT_W;
    if (!shape_ok) {
        printf("FAIL output shape [%lld,%lld,%lld,%lld]\n",
               (long long)out.shape[0], (long long)out.shape[1],
               (long long)out.shape[2], (long long)out.shape[3]);
        return 1;
    }

    double max_abs = 0.0, ss_diff = 0.0, ss_ref = 0.0, ss_out = 0.0;
    double dot = 0.0;
    int finite = 1;
    const size_t plane = (size_t)LAT_H * LAT_W;
    for (int c = 0; c < 16; ++c) {
        for (int f = 0; f < T_FRAMES - TC_FRAMES; ++f) {
            for (size_t s = 0; s < plane; ++s) {
                /* reference is [16, T_noise, H, W]; native is [16, T, H, W]. */
                double r = (double)ref_data[((size_t)c * (T_FRAMES - TC_FRAMES) + f) * plane + s];
                double o = (double)out.data[(size_t)c * T_FRAMES * plane +
                                            (size_t)(TC_FRAMES + f) * plane + s];
                double d = o - r;
                if (!isfinite(o)) finite = 0;
                if (fabs(d) > max_abs) max_abs = fabs(d);
                ss_diff += d * d;
                ss_ref += r * r;
                ss_out += o * o;
                dot += o * r;
            }
        }
    }
    double rms_diff = sqrt(ss_diff / (double)n_ref);
    double rms_ref = sqrt(ss_ref / (double)n_ref);
    double rms_out = sqrt(ss_out / (double)n_ref);
    double cosine = dot / (sqrt(ss_ref * ss_out) + 1e-30);

    printf("  noise pred n=%d max=%.6e rms=%.6e ref_rms=%.6e out_rms=%.6e cosine=%.9f\n",
           (int)n_ref, max_abs, rms_diff, rms_ref, rms_out, cosine);

    /* F32 GEMM accumulation in a 48-layer stack is the known source of small
     * drift. The one-layer reference must already agree to 2% of ref RMS and
     * cosine 0.999; deeper runs are diagnostic (H6_LAYERS>1).
     *
     * With H6_LORA the bar tightens to 0.9999: dropping the adapter entirely
     * still scores 0.999803 against the LoRA reference (2.6% relative L2), so
     * the base threshold alone could not tell the two apart. */
    double min_cos = lora_on ? 0.9999 : 0.999;
    const char *i8e = getenv("LCAT_DIT_I8");
    int i8_on = !(i8e && (!strcmp(i8e, "0") || !strcmp(i8e, "off")));
    int pass = i8_on
        ? (finite && cosine > min_cos && rms_diff < 0.05 * rms_ref)
        : (finite && cosine > min_cos && max_abs < 0.02 * rms_ref);
    lcat_f32_free(&out);
    /* lcat_f32_free owns the buffers handed to init_tensor; only the
     * scratch reads with no owning tensor need an explicit free. */
    lcat_f32_free(&x); lcat_f32_free(&cond); lcat_f32_free(&ctx);
    free(sigma_data); free(ref_data); free(te_data);
    printf("\n%s\n", pass ? "ALL PASS" : "FAILED");
    return pass ? 0 : 1;
}
