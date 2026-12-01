/* H3 smoke: full two-stream LongCat DiT forward on real weights.
 *
 * Usage: lcat_dit_full_test [model] [layers]
 *   layers defaults to 2 (a full 48-layer pass streams ~53 GB of weights and
 *   takes minutes; pass 48 for the complete graph).
 *
 * Verifies patch embedding -> cond/noise streams -> N blocks -> head produce a
 * correctly shaped, finite noise prediction at [16, T, H, W], and that the
 * condition K/V cache yields identical output on a repeated forward.
 */
#include "lcat_cuda.h"
#include "lcat_dit.h"
#include "lcat_lora.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Latent size defaults to T=2 frames of 2x2 (patch_size 1,2,2 -> 1 token per
 * frame), which isolates weight-loading cost.  DIT_T/DIT_H/DIT_W override it
 * so the same harness can measure per-layer compute at realistic token
 * counts. */



#define CTX_TOKENS 4

static double tensor_rms(const lcat_f32_tensor *t) {
    double ss = 0.0;
    for (int64_t i = 0; i < t->shape[0] * t->shape[1] * (t->ndim > 2 ? t->shape[2] : 1) *
                           (t->ndim > 3 ? t->shape[3] : 1); ++i)
        ss += (double)t->data[i] * t->data[i];
    return sqrt(ss);
}

static double now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1]
        : "C:/AI_Models/LongCat/diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors";
    int layers = argc > 2 ? atoi(argv[2]) : 2;
    if (layers < 1 || layers > 48) layers = 2;
    int t_frames = 2, lat_h = 2, lat_w = 2;
    {
        const char *e = getenv("DIT_T"); if (e && *e) t_frames = atoi(e);
        e = getenv("DIT_H"); if (e && *e) lat_h = atoi(e);
        e = getenv("DIT_W"); if (e && *e) lat_w = atoi(e);
        if (t_frames < 2) t_frames = 2;
        if (lat_h < 2 || lat_h % 2) lat_h = 2;
        if (lat_w < 2 || lat_w % 2) lat_w = 2;
    }
    printf("lcatrt H3 full DiT test\n  model: %s\n  layers: %d\n", model, layers);
    if (!lcat_cuda_build_enabled()) {
        printf("SKIP: full DiT requires a CUDA build.\n");
        return 0;
    }

    lcat_f32_tensor x = {0}, cond = {0}, context = {0}, out = {0}, out2 = {0};
    x.ndim = 4; x.shape[0] = 16; x.shape[1] = t_frames; x.shape[2] = lat_h; x.shape[3] = lat_w;
    x.data = (float *)malloc(sizeof(float) * 16 * t_frames * lat_h * lat_w);
    for (int64_t i = 0; i < 16 * t_frames * lat_h * lat_w; ++i)
        x.data[i] = 0.1f * (float)((i * 13) % 21 - 10) / 10.0f;

    /* one clean condition frame */
    cond.ndim = 4; cond.shape[0] = 16; cond.shape[1] = 1; cond.shape[2] = lat_h; cond.shape[3] = lat_w;
    cond.data = (float *)malloc(sizeof(float) * 16 * lat_h * lat_w);
    for (int64_t i = 0; i < 16 * lat_h * lat_w; ++i)
        cond.data[i] = 0.05f * (float)((i * 7) % 11 - 5) / 5.0f;

    context.ndim = 2; context.shape[0] = CTX_TOKENS; context.shape[1] = 4096;
    context.data = (float *)malloc(sizeof(float) * CTX_TOKENS * 4096);
    for (int64_t i = 0; i < CTX_TOKENS * 4096; ++i)
        context.data[i] = 0.01f * (float)((i * 17) % 97 - 48) / 48.0f;

    lcat_dit_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.num_layers = layers;
    opts.ffn_chunk = 8192;

    /* M11b: the production path (lcatrt.c, mode "sol") enables block-sparse
     * Sol-Attn, but this harness never did -- every "attention is cheap"
     * reading taken here was dense attention.  Mirror the production defaults
     * so DIT_SOL=1 measures what a real job pays. */
    lcat_sol_attn_options sol_opts;
    memset(&sol_opts, 0, sizeof(sol_opts));
    {
        const char *e = getenv("DIT_SOL");
        if (e && *e && *e != '0') {
            lcat_sol_attn_defaults(&sol_opts);
            sol_opts.enabled = 1;
            sol_opts.tau = 1.3f;
            {
                const char *ta = getenv("DIT_SOL_AUG");
                sol_opts.token_aug = (ta && *ta) ? atoi(ta) : 256;
            }
            sol_opts.min_tokens = 12288;
            sol_opts.dense_blocks = (1ull << 0) | (1ull << 1) |
                                    (1ull << 46) | (1ull << 47);
            /* production maps start_percent 0.15 .. end_percent 1.0 through
             * the sampler's sigma schedule; this harness runs a single fixed
             * sigma, so leave the window open (negative = unbounded) */
            sol_opts.sigma_start = -1.0f;
            sol_opts.sigma_end = -1.0f;
            opts.sol_attn = &sol_opts;
            printf("  sol_attn: tau %.2f token_aug %d min_tokens %d\n",
                   sol_opts.tau, sol_opts.token_aug, sol_opts.min_tokens);
        }
    }

    /* M8f: optional bypass LoRA so the device-resident chains can be timed
     * with an active adapter (the real sampling default).  DIT_LORA=dmd|opsd. */
    lcat_lora_ctx lora_ctx;
    memset(&lora_ctx, 0, sizeof(lora_ctx));
    const char *lora_kind = getenv("DIT_LORA");
    if (lora_kind && *lora_kind) {
        const char *dmd = getenv("DIT_LORA_DMD");
        if (!dmd || !*dmd)
            dmd = "C:/AI_Models/LongCat/loras/"
                  "longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors";
        const char *opsd = getenv("DIT_LORA_OPSD");
        if (!opsd || !*opsd)
            opsd = "C:/AI_Models/LongCat/loras/"
                   "longcat-avatar-1.6_opsd_lora_rank128_bf16.safetensors";
        char lerr[512] = {0};
        if (!lcat_lora_init(&lora_ctx, dmd, opsd, lerr, sizeof(lerr))) {
            printf("FAIL lora init: %s\n", lerr); return 1;
        }
        lcat_lora_adapter_id id = !strcmp(lora_kind, "opsd")
                                      ? LCAT_LORA_OPSD : LCAT_LORA_DMD;
        if (!lcat_lora_set_active(&lora_ctx, id, 1.0f, lerr, sizeof(lerr))) {
            printf("FAIL lora set active: %s\n", lerr);
            lcat_lora_free(&lora_ctx); return 1;
        }
        opts.lora = &lora_ctx;
        printf("  lora: %s strength 1.0\n", lora_kind);
    }

    /* condition K/V cache: first call populates, second reuses */
    lcat_dit_cond_cache cache;
    memset(&cache, 0, sizeof(cache));
    if (!lcat_dit_cache_init(&cache, layers, (lat_h / 2) * (lat_w / 2))) {
        printf("FAIL cache init\n"); return 1;
    }
    opts.cond_cache = &cache;

    { const char *dd = getenv("LCAT_DIT_DUMP");
      if (dd) { char pth[512];
        snprintf(pth,sizeof(pth),"%s/test_x.bin",dd); FILE*f=fopen(pth,"wb"); if(f){fwrite(x.data,sizeof(float),16*t_frames*lat_h*lat_w,f);fclose(f);}
        snprintf(pth,sizeof(pth),"%s/test_cond.bin",dd); f=fopen(pth,"wb"); if(f){fwrite(cond.data,sizeof(float),16*lat_h*lat_w,f);fclose(f);} } }

    char error[1024];
    /* M8f: DIT_REPEAT=N times the first forward and reports mean wall time so
     * device-vs-host (LCAT_DIT_DEV=0) can be A/B'd at realistic token counts. */
    int repeat = 1;
    { const char *r = getenv("DIT_REPEAT"); if (r && *r) repeat = atoi(r);
      if (repeat < 1) repeat = 1; }
    double t_start = now_ms();
    int ok = 1;
    for (int rep = 0; rep < repeat; ++rep) {
        ok = lcat_dit_forward(model, &x, 1.0f, &context, &cond, NULL,
                              &opts, &out, error, sizeof(error));
        if (!ok) break;
    }
    double elapsed = now_ms() - t_start;
    if (repeat > 1)
        printf("  timing reps=%d total=%.1f ms mean=%.1f ms\n",
               repeat, elapsed, elapsed / repeat);
    if (!ok) { printf("FAIL forward: %s\n", error); lcat_dit_cache_free(&cache); return 1; }

    int shape_ok = out.ndim == 4 && out.shape[0] == 16 &&
                   out.shape[1] == t_frames && out.shape[2] == lat_h && out.shape[3] == lat_w;
    int finite = 1, nonzero = 0;
    int64_t n = 16 * t_frames * lat_h * lat_w;
    for (int64_t i = 0; i < n; ++i) {
        if (!isfinite(out.data[i])) { finite = 0; break; }
        if (fabsf(out.data[i]) > 1e-10f) nonzero++;
    }
    printf("  output shape [%lld,%lld,%lld,%lld] finite=%d nonzero=%lld rms=%.6f\n",
           (long long)out.shape[0], (long long)out.shape[1],
           (long long)out.shape[2], (long long)out.shape[3],
           finite, (long long)nonzero, tensor_rms(&out));
    {   /* Lets a f32-vs-tensor-core run be diffed elementwise outside the test. */
        const char *dd = getenv("LCAT_DIT_DUMP");
        if (dd) {
            char pth[512];
            snprintf(pth, sizeof(pth), "%s/out.bin", dd);
            FILE *f = fopen(pth, "wb");
            if (f) { fwrite(out.data, sizeof(float), (size_t)n, f); fclose(f); }
        }
    }
    if (!shape_ok || !finite || nonzero == 0) {
        printf("FAILED\n"); return 1;
    }

    /* second call reuses the cache -> output should be identical */
    ok = lcat_dit_forward(model, &x, 1.0f, &context, &cond, NULL,
                          &opts, &out2, error, sizeof(error));
    if (!ok) { printf("FAIL cached forward: %s\n", error); lcat_dit_cache_free(&cache); return 1; }
    if (!cache.filled) { printf("FAIL cache not filled\n"); lcat_dit_cache_free(&cache); return 1; }
    double max_diff = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        double d = fabs((double)out.data[i] - (double)out2.data[i]);
        if (d > max_diff) max_diff = d;
    }
    printf("  cond cache reuse max abs diff = %.3g (filled=%d)\n", max_diff, cache.filled);
    /* Cache reuses post-RoPE K/V from step 1; outputs should match closely. */
    int cache_ok = max_diff < 1e-3;

    /* M9: the LongCatCache dtype knob stores the cache as int8 / packed int4
     * with a Hadamard rotation and per-block scales, so the first step already
     * consumes the dequantized K/V.  Both must land near the lossless run. */
    {
        static const int kinds[2] = {LCAT_DIT_CACHE_I8, LCAT_DIT_CACHE_I4};
        static const char *names[2] = {"int8", "int4"};
        static const double tols[2] = {0.05, 0.25};
        const double base_rms = tensor_rms(&out);
        for (int k = 0; k < 2; ++k) {
            lcat_dit_cond_cache qc;
            lcat_f32_tensor qout = {0};
            double rel = 0.0;
            memset(&qc, 0, sizeof(qc));
            if (!lcat_dit_cache_init_dtype(&qc, layers, (lat_h / 2) * (lat_w / 2),
                                           kinds[k])) {
                printf("  cache dtype %-4s FAIL init\n", names[k]);
                cache_ok = 0;
                continue;
            }
            opts.cond_cache = &qc;
            if (!lcat_dit_forward(model, &x, 1.0f, &context, &cond, NULL,
                                  &opts, &qout, error, sizeof(error))) {
                printf("  cache dtype %-4s FAIL forward: %s\n", names[k], error);
                cache_ok = 0;
                lcat_dit_cache_free(&qc);
                continue;
            }
            for (int64_t i = 0; i < n; ++i) {
                double d = fabs((double)qout.data[i] - (double)out.data[i]);
                if (d > rel) rel = d;
            }
            rel = base_rms > 0.0 ? rel / base_rms : rel;
            printf("  cache dtype %-4s max abs diff / rms = %.4f %s\n", names[k],
                   rel, rel <= tols[k] ? "ok" : "FAIL");
            if (rel > tols[k]) cache_ok = 0;
            lcat_f32_free(&qout);
            lcat_dit_cache_free(&qc);
        }
    }
    lcat_dit_cache_free(&cache);

    lcat_f32_free(&x); lcat_f32_free(&cond); lcat_f32_free(&context);
    lcat_f32_free(&out); lcat_f32_free(&out2);
    if (lora_ctx.adapters[0].loaded || lora_ctx.adapters[1].loaded)
        lcat_lora_free(&lora_ctx);
    /* M8r diagnostic: opt-in via LCAT_ALLOC_STAT=1, no-op otherwise. */
    lcat_cuda_alloc_stat_dump();
    int pass = shape_ok && finite && nonzero > 0 && cache_ok;
    printf("\n%s\n", pass ? "ALL PASS" : "FAILED");
    return pass ? 0 : 1;
}
