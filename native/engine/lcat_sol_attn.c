/* L1: F32 Sol-Attn block-sparse attention (portable reference path).
 *
 * Algorithm reference: comfy_kitchen/backends/eager/sol_attn.py.  The compiled
 * CUDA/HIP kernel uses INT8 arithmetic and histogram-bin token augmentation;
 * this file implements the same block selection in F32.  L1 alignment tests
 * compare against the eager reference (token_aug=0) and check the compiled
 * backend's token_aug=256 behaviour structurally.
 */
#include "lcat_sol_attn.h"
#include "lcat_cuda.h"

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SOL_LOG2E 1.4426950408889634f
#define SOL_EPS_VAR 1e-6f

static void sol_fail(char *error, size_t size, const char *fmt, ...) {
    if (!error || !size) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
}

void lcat_sol_attn_defaults(lcat_sol_attn_options *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->enabled = 1;
    out->tau = 1.3f;
    out->sigma_start = -1.0f;
    out->sigma_end = -1.0f;
}

int lcat_sol_attn_should_use(const lcat_sol_attn_options *o,
                             int layer, float sigma, int kv_tokens) {
    if (!o || !o->enabled) return 0;
    if (layer >= 0 && layer < LCAT_SOL_MAX_LAYERS &&
        (o->dense_blocks & ((uint64_t)1 << layer))) return 0;
    if (o->sigma_start >= 0.0f && sigma > o->sigma_start) return 0;
    if (o->sigma_end >= 0.0f && sigma < o->sigma_end) return 0;
    if (o->min_tokens > 0 && kv_tokens < o->min_tokens) return 0;
    return 1;
}

/* Shared validation.  Head dim 128 is the compiled kernel's contract and the
 * DiT's head dim; requiring it here keeps CPU and CUDA paths equivalent. */
static int sol_validate(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                        const lcat_f32_tensor *v, lcat_f32_tensor *out,
                        char *error, size_t size, int *tokens, int *heads) {
    if (!q || !k || !v || !out || !q->data || !k->data || !v->data) {
        sol_fail(error, size, "sol_attn: null tensor");
        return 0;
    }
    if (q->ndim != 3 || k->ndim != 3 || v->ndim != 3 ||
        q->shape[2] != LCAT_SOL_HEAD_DIM ||
        q->shape[0] != k->shape[0] || q->shape[0] != v->shape[0] ||
        q->shape[1] != k->shape[1] || q->shape[1] != v->shape[1] ||
        k->shape[2] != LCAT_SOL_HEAD_DIM || v->shape[2] != LCAT_SOL_HEAD_DIM) {
        sol_fail(error, size, "sol_attn: expect q/k/v [tokens,heads,128]");
        return 0;
    }
    if (q->shape[0] <= 0 || q->shape[0] > INT32_MAX ||
        q->shape[1] <= 0 || q->shape[1] > INT32_MAX) {
        sol_fail(error, size, "sol_attn: invalid shape");
        return 0;
    }
    memset(out, 0, sizeof(*out));
    *tokens = (int)q->shape[0];
    *heads = (int)q->shape[1];
    return 1;
}

static int sol_alloc_out(lcat_f32_tensor *out, int tokens, int heads) {
    int64_t shape[3] = {tokens, heads, LCAT_SOL_HEAD_DIM};
    size_t n = (size_t)tokens * (size_t)heads * LCAT_SOL_HEAD_DIM;
    out->data = (float *)malloc(n * sizeof(float));
    if (!out->data) return 0;
    out->ndim = 3;
    out->shape[0] = shape[0];
    out->shape[1] = shape[1];
    out->shape[2] = shape[2];
    return 1;
}

#define SOL_T(t, h, d) ((size_t)(t) * (size_t)H + (size_t)(h)) * D + (size_t)(d)
#define SOL_B(n, h, d) ((size_t)(n) * (size_t)H + (size_t)(h)) * D + (size_t)(d)
#define SOL_E(nb, h, n) (((size_t)(nb) * (size_t)H + (size_t)(h)) * N + (size_t)(n))

int lcat_sol_attn_cpu_f32(const lcat_f32_tensor *q,
                          const lcat_f32_tensor *k,
                          const lcat_f32_tensor *v,
                          const lcat_sol_attn_options *opts,
                          lcat_f32_tensor *out,
                          char *error, size_t error_size) {
    int T = 0, H = 0;
    const int D = LCAT_SOL_HEAD_DIM;
    float *kc = NULL, *vc = NULL, *qc = NULL, *kmean = NULL, *kvar = NULL;
    float *colmean = NULL, *thr = NULL, *logits = NULL;
    int *indices = NULL;
    uint8_t *exact = NULL;
    float *o = NULL;
    int ok = 0;

    if (!sol_validate(q, k, v, out, error, error_size, &T, &H)) return 0;
    int N = (T + LCAT_SOL_BLOCK - 1) / LCAT_SOL_BLOCK;
    float tau = opts && opts->tau > 0.0f ? opts->tau : 1.3f;
    int token_aug = opts && opts->token_aug > 0 ? opts->token_aug : 0;
    if (token_aug > 256) token_aug = 256;
    token_aug = (token_aug / LCAT_SOL_BLOCK) * LCAT_SOL_BLOCK;
    int sink0 = opts ? opts->sink_block0 : 0;
    int sink1 = opts ? opts->sink_block1 : 0;
    int sinkq0 = opts ? opts->sink_q0 : 0;
    int sinkq1 = opts ? opts->sink_q1 : 0;
    if (sink0 < 0) sink0 = 0;
    if (sink1 > N) sink1 = N;
    if (sinkq0 < 0) sinkq0 = 0;
    if (sinkq1 > N) sinkq1 = N;

    size_t plane = (size_t)N * (size_t)H * D;
    kc = (float *)calloc(plane, sizeof(float));
    vc = (float *)calloc(plane, sizeof(float));
    qc = (float *)calloc(plane, sizeof(float));
    kmean = (float *)calloc((size_t)H * D, sizeof(float));
    kvar = (float *)calloc((size_t)H * D, sizeof(float));
    colmean = (float *)calloc((size_t)N * H * N, sizeof(float));
    thr = (float *)calloc((size_t)N * H, sizeof(float));
    exact = (uint8_t *)calloc((size_t)N * H * N, 1);
    logits = (float *)malloc((size_t)T * sizeof(float));
    indices = (int *)malloc((size_t)T * sizeof(int));
    if (!kc || !vc || !qc || !kmean || !kvar || !colmean || !thr ||
        !exact || !logits || !indices) {
        sol_fail(error, error_size, "sol_attn: OOM scratch");
        goto cleanup;
    }

    /* Per-block mean key, summed value and mean query (pool proxies). */
    for (int n = 0; n < N; ++n) {
        int len = T - n * LCAT_SOL_BLOCK;
        if (len > LCAT_SOL_BLOCK) len = LCAT_SOL_BLOCK;
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < D; ++d) {
                float sk = 0.0f, sv = 0.0f, sq = 0.0f;
                for (int r = 0; r < len; ++r) {
                    size_t i = SOL_T(n * LCAT_SOL_BLOCK + r, h, d);
                    sk += k->data[i];
                    sv += v->data[i];
                    sq += q->data[i];
                }
                kc[SOL_B(n, h, d)] = sk / (float)len;
                vc[SOL_B(n, h, d)] = sv;
                qc[SOL_B(n, h, d)] = sq / (float)len;
            }
        }
    }
    /* Centre K: shifts every logit in a row by the same constant. */
    for (int h = 0; h < H; ++h) {
        for (int d = 0; d < D; ++d) {
            double sum = 0.0;
            for (int n = 0; n < N; ++n) sum += kc[SOL_B(n, h, d)];
            float mean = (float)(sum / (double)N);
            kmean[(size_t)h * D + d] = mean;
            double var = 0.0;
            for (int n = 0; n < N; ++n) {
                float v0 = kc[SOL_B(n, h, d)] - mean;
                var += (double)v0 * v0;
            }
            kvar[(size_t)h * D + d] = (float)(var / (double)N);
        }
    }

    float scale = 1.0f / sqrtf((float)D);
    float log2s = scale * SOL_LOG2E;
    for (int nb = 0; nb < N; ++nb) {
        for (int h = 0; h < H; ++h) {
            double var = 0.0;
            for (int d = 0; d < D; ++d) {
                float qd = qc[SOL_B(nb, h, d)];
                var += (double)qd * qd * kvar[(size_t)h * D + d];
            }
            float t = tau * sqrtf((float)var * log2s * log2s + SOL_EPS_VAR);
            thr[(size_t)nb * H + h] = t;
            for (int n = 0; n < N; ++n) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d)
                    dot += (double)qc[SOL_B(nb, h, d)] *
                           (kc[SOL_B(n, h, d)] - kmean[(size_t)h * D + d]);
                float s = (float)(dot * log2s);
                colmean[SOL_E(nb, h, n)] = s;
                int forced = (abs(nb - n) <= 1) ||
                             (n >= sink0 && n < sink1) ||
                             (nb >= sinkq0 && nb < sinkq1);
                exact[SOL_E(nb, h, n)] = (uint8_t)(forced || s > t);
            }
            /* token_aug: route the highest-scoring unrouted whole blocks. */
            int aug_blocks = token_aug / LCAT_SOL_BLOCK;
            for (int a = 0; a < aug_blocks; ++a) {
                int best = -1;
                float best_score = 0.0f;
                for (int n = 0; n < N; ++n) {
                    if (exact[SOL_E(nb, h, n)]) continue;
                    float s = colmean[SOL_E(nb, h, n)];
                    if (best < 0 || s > best_score) { best = n; best_score = s; }
                }
                if (best < 0) break;
                exact[SOL_E(nb, h, best)] = 1;
            }
        }
    }

    if (!sol_alloc_out(out, T, H)) {
        sol_fail(error, error_size, "sol_attn: OOM output");
        goto cleanup;
    }
    o = out->data;

    for (int t = 0; t < T; ++t) {
        int nb = t / LCAT_SOL_BLOCK;
        for (int h = 0; h < H; ++h) {
            int count = 0;
            float maxv = -INFINITY;
            for (int n = 0; n < N; ++n) {
                if (!exact[SOL_E(nb, h, n)]) {
                    float s = colmean[SOL_E(nb, h, n)];
                    if (s > maxv) maxv = s;
                    continue;
                }
                int len = T - n * LCAT_SOL_BLOCK;
                if (len > LCAT_SOL_BLOCK) len = LCAT_SOL_BLOCK;
                for (int r = 0; r < len; ++r) {
                    int j = n * LCAT_SOL_BLOCK + r;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d)
                        dot += (double)q->data[SOL_T(t, h, d)] *
                               (k->data[SOL_T(j, h, d)] - kmean[(size_t)h * D + d]);
                    float s = (float)(dot * log2s);
                    logits[count] = s;
                    indices[count] = j;
                    ++count;
                    if (s > maxv) maxv = s;
                }
            }
            if (!isfinite(maxv)) maxv = 0.0f;
            float sum = 0.0f;
            for (int i = 0; i < count; ++i)
                sum += exp2f(logits[i] - maxv);
            for (int n = 0; n < N; ++n) {
                if (exact[SOL_E(nb, h, n)]) continue;
                int len = T - n * LCAT_SOL_BLOCK;
                if (len > LCAT_SOL_BLOCK) len = LCAT_SOL_BLOCK;
                sum += exp2f(colmean[SOL_E(nb, h, n)] - maxv) * (float)len;
            }
            float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int i = 0; i < count; ++i) {
                    int j = indices[i];
                    acc += (double)exp2f(logits[i] - maxv) * v->data[SOL_T(j, h, d)];
                }
                for (int n = 0; n < N; ++n) {
                    if (exact[SOL_E(nb, h, n)]) continue;
                    acc += (double)exp2f(colmean[SOL_E(nb, h, n)] - maxv) *
                           vc[SOL_B(n, h, d)];
                }
                o[SOL_T(t, h, d)] = (float)(acc * inv);
            }
        }
    }
    ok = 1;

cleanup:
    free(kc); free(vc); free(qc); free(kmean); free(kvar);
    free(colmean); free(thr); free(exact); free(logits); free(indices);
    if (!ok) lcat_f32_free(out);
    return ok;
}

int lcat_sol_attn_cuda_f32(const lcat_f32_tensor *q,
                           const lcat_f32_tensor *k,
                           const lcat_f32_tensor *v,
                           const lcat_sol_attn_options *opts,
                           lcat_f32_tensor *out,
                           char *error, size_t error_size) {
    int T = 0, H = 0;
    if (!sol_validate(q, k, v, out, error, error_size, &T, &H)) return 0;
    float tau = opts && opts->tau > 0.0f ? opts->tau : 1.3f;
    int token_aug = opts && opts->token_aug > 0 ? opts->token_aug : 0;
    if (token_aug > 256) token_aug = 256;
    token_aug = (token_aug / LCAT_SOL_BLOCK) * LCAT_SOL_BLOCK;
    if (!lcat_cuda_sol_attn_f32(q, k, v, tau, token_aug,
                                opts ? opts->sink_block0 : 0,
                                opts ? opts->sink_block1 : 0,
                                opts ? opts->sink_q0 : 0,
                                opts ? opts->sink_q1 : 0, out)) {
        sol_fail(error, error_size, "sol_attn CUDA: %s", lcat_cuda_last_error());
        return 0;
    }
    return 1;
}

int lcat_sol_attn_f32(const lcat_f32_tensor *q,
                      const lcat_f32_tensor *k,
                      const lcat_f32_tensor *v,
                      const lcat_sol_attn_options *opts,
                      lcat_f32_tensor *out,
                      char *error, size_t error_size) {
    if (lcat_cuda_runtime_available() &&
        lcat_sol_attn_cuda_f32(q, k, v, opts, out, error, error_size)) return 1;
    /* A CUDA failure is reported through `error` but the portable path is
     * still usable; clear it so callers do not see a stale message. */
    if (error && error_size) error[0] = 0;
    return lcat_sol_attn_cpu_f32(q, k, v, opts, out, error, error_size);
}
