/* M8e/M8h microbenchmark for the tensor-core self-attention core.
 *
 * Times lcat_cuda_attention_tc_dev directly, so a change in the QK/PV sweep
 * shape is measured without weight loading, LoRA, VAE or FFmpeg noise.  The
 * default geometry is one 8192-token DiT block (32 heads x 128 dim) with a
 * 64-token cond prefix in the K/V stream, matching the noise self-attention
 * case that dominated the device-resident layer profile.
 *
 * Env: ATTN_SEQ, ATTN_KSEQ, ATTN_HEADS, ATTN_DIM, ATTN_REP,
 *      LCAT_ATTN_TC_ONEPASS=0|1.
 */
#include "lcat_cuda.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static int env_int(const char *name, int fallback) {
    const char *e = getenv(name);
    return (e && *e) ? atoi(e) : fallback;
}

static void fill(uint32_t *state, float *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        *state = *state * 1664525u + 1013904223u;
        p[i] = (float)((int)((*state >> 8) % 2001u) - 1000) / 1000.0f;
    }
}

int main(void) {
    int seq = env_int("ATTN_SEQ", 8192);
    int kseq = env_int("ATTN_KSEQ", seq + 64);
    int heads = env_int("ATTN_HEADS", 32);
    int dim = env_int("ATTN_DIM", 128);
    int rep = env_int("ATTN_REP", 3);
    if (seq <= 0 || kseq <= 0 || heads <= 0 || dim <= 0 || rep < 1) {
        printf("FAIL bad geometry\n");
        return 1;
    }
    printf("lcatrt M8h tensor-core attention benchmark\n");
    if (!lcat_cuda_build_enabled()) {
        printf("SKIP: requires a CUDA build.\n");
        return 0;
    }
    const char *one = getenv("LCAT_ATTN_TC_ONEPASS");
    printf("  mode: %s\n", (one && !strcmp(one, "0")) ? "twopass" : "onepass");
    printf("  shape: seq=%d kseq=%d heads=%d dim=%d reps=%d\n",
           seq, kseq, heads, dim, rep);

    size_t qn = (size_t)seq * heads * dim;
    size_t kn = (size_t)kseq * heads * dim;
    float *hq = (float *)malloc(qn * sizeof(float));
    float *hk = (float *)malloc(kn * sizeof(float));
    float *hv = (float *)malloc(kn * sizeof(float));
    float *ho = (float *)malloc(qn * sizeof(float));
    float *dq = NULL, *dk = NULL, *dv = NULL, *d_out = NULL;
    int ok = 0;
    if (!hq || !hk || !hv || !ho) { printf("FAIL host alloc\n"); goto cleanup; }
    uint32_t seed = 123456789u;
    fill(&seed, hq, qn);
    fill(&seed, hk, kn);
    fill(&seed, hv, kn);
    memset(ho, 0, qn * sizeof(float));

    dq = lcat_cuda_dev_alloc(qn);
    dk = lcat_cuda_dev_alloc(kn);
    dv = lcat_cuda_dev_alloc(kn);
    d_out = lcat_cuda_dev_alloc(qn);
    if (!dq || !dk || !dv || !d_out) { printf("FAIL device alloc\n"); goto cleanup; }
    if (!lcat_cuda_dev_upload(dq, hq, qn) ||
        !lcat_cuda_dev_upload(dk, hk, kn) ||
        !lcat_cuda_dev_upload(dv, hv, kn)) {
        printf("FAIL upload: %s\n", lcat_cuda_last_error());
        goto cleanup;
    }

    /* Warm up cuBLAS handle creation and kernel caching before timing. */
    if (!lcat_cuda_attention_tc_dev(dq, dk, dv, seq, kseq, heads, dim, 0,
                                    d_out)) {
        printf("FAIL warmup: %s\n", lcat_cuda_last_error());
        goto cleanup;
    }
    double t0 = now_ms();
    for (int i = 0; i < rep; ++i)
        if (!lcat_cuda_attention_tc_dev(dq, dk, dv, seq, kseq, heads, dim, 0,
                                        d_out)) {
            printf("FAIL rep %d: %s\n", i, lcat_cuda_last_error());
            goto cleanup;
        }
    double elapsed = now_ms() - t0;
    /* M9h: the batched entry is the only one that reaches the fused SM89
     * FlashAttention-2 kernel, so time it too when the geometry allows. */
    double elapsed_b = 0.0;
    int tried_b = 0;
    if (dim == 128) {
        if (!lcat_cuda_attention_tc_batched_dev(dq, dk, dv, 1, seq, kseq, heads,
                                                dim, 0, d_out)) {
            printf("FAIL batched warmup: %s\n", lcat_cuda_last_error());
            goto cleanup;
        }
        double tb = now_ms();
        for (int i = 0; i < rep; ++i)
            if (!lcat_cuda_attention_tc_batched_dev(dq, dk, dv, 1, seq, kseq,
                                                    heads, dim, 0, d_out)) {
                printf("FAIL batched rep %d: %s\n", i, lcat_cuda_last_error());
                goto cleanup;
            }
        elapsed_b = now_ms() - tb;
        tried_b = 1;
    }
    if (!lcat_cuda_dev_download(ho, d_out, qn)) {
        printf("FAIL download: %s\n", lcat_cuda_last_error());
        goto cleanup;
    }

    double ss = 0.0;
    for (size_t i = 0; i < qn; ++i) ss += (double)ho[i] * ho[i];
    printf("  timing reps=%d total=%.1f ms mean=%.1f ms  (tile loop)\n", rep,
           elapsed, elapsed / rep);
    if (tried_b) {
        double gflop = 2.0 * 2.0 * (double)seq * (double)kseq * (double)heads *
                       (double)dim / 1e9;
        printf("  batched (fa2) total=%.1f ms mean=%.1f ms  %.1f TFLOPS\n",
               elapsed_b, elapsed_b / rep,
               gflop / (elapsed_b / rep) * 1000.0);
        printf("  tile loop                    %.1f TFLOPS\n",
               gflop / (elapsed / rep) * 1000.0);
    }
    printf("  checksum rms=%.6f first=[%.6f, %.6f, %.6f, %.6f]\n",
           sqrt(ss / qn), ho[0], ho[1], ho[2], ho[3]);
    printf("ALL PASS\n");
    ok = 1;
cleanup:
    lcat_cuda_dev_free(dq);
    lcat_cuda_dev_free(dk);
    lcat_cuda_dev_free(dv);
    lcat_cuda_dev_free(d_out);
    free(hq); free(hk); free(hv); free(ho);
    return ok ? 0 : 1;
}
