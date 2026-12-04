/* H4: native LongCat audio chain.
 *
 * Three pieces of comfy/ldm/wan/model_longcat.py and model_multitalk.py:
 *   1. MultiTalkAudioProjModel + project_audio_frames (Whisper features ->
 *      [frame, speakers*32, 768] context tokens),
 *   2. speaker_attn_map / speaker_positions (1-D RoPE positions derived from
 *      the first frame's spatial speaker masks),
 *   3. LongCatAudioAttention + audio_modulation inside one noise-stream block.
 *
 * Every projected Linear weight is transposed once on load (PyTorch stores
 * [out,in]), matching lcat_dit_full.c. Weights are streamed per block so the
 * 48-layer stack never resides in host memory at once.
 */
#include "lcat_dit_audio.h"
#include "lcat_cuda.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AUDIO_EPS    1e-6f
#define AUDIO_DIM    768
#define AUDIO_CTX    32
#define AUDIO_WIN    5
#define AUDIO_LAYERS 5
#define PROJ_DIM     512

static void failf(char *error, size_t size, const char *fmt, ...) {
    if (!error || !size) return;
    va_list args; va_start(args, fmt);
    vsnprintf(error, size, fmt, args);
    va_end(args);
}

/* Only the first projection call is dumped: lcat_dit_forward projects twice
 * (real + null audio) and would otherwise overwrite the debug vectors. */
static int g_proj_dumped = 0;

static void dump_audio(const char *name, const lcat_f32_tensor *t) {
    const char *dir = getenv("LCAT_AUDIO_DUMP");
    if (!dir || g_proj_dumped || !t || !t->data) return;
    char path[768];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    size_t n = 1;
    for (int i = 0; i < t->ndim; ++i) n *= (size_t)t->shape[i];
    fwrite(t->data, sizeof(float), n, f);
    fclose(f);
}

static int load_f32(const lcat_st_header *h, const char *name,
                    lcat_f32_tensor *out, char *error, size_t size,
                    int transpose) {
    char local[512];
    lcat_f32_tensor raw = {0};
    if (!lcat_st_read_f32(h, name, &raw, local, sizeof(local))) {
        failf(error, size, "%s: %s", name, local);
        return 0;
    }
    if (!transpose) { *out = raw; return 1; }
    int ok = lcat_f32_transpose(&raw, out);
    lcat_f32_free(&raw);
    if (!ok) failf(error, size, "%s: transpose failed", name);
    return ok;
}

static int load_linear(const lcat_st_header *h, const char *name,
                       lcat_f32_tensor *w, lcat_f32_tensor *b,
                       char *error, size_t size) {
    if (!load_f32(h, name, w, error, size, 1)) return 0;
    char bname[512];
    size_t len = strlen(name);
    if (len > 7 && !strcmp(name + len - 7, ".weight"))
        snprintf(bname, sizeof(bname), "%.*s.bias", (int)(len - 7), name);
    else
        snprintf(bname, sizeof(bname), "%s.bias", name);
    if (!lcat_st_find(h, bname)) return 1;
    return load_f32(h, bname, b, error, size, 0);
}

static int linear_fwd(const lcat_f32_tensor *x, const lcat_f32_tensor *w,
                      const lcat_f32_tensor *b, lcat_f32_tensor *out,
                      char *error, size_t size, const char *tag) {
    lcat_f32_tensor mm = {0};
    if (!lcat_cuda_matmul_f32(x, w, &mm)) {
        failf(error, size, "%s: matmul: %s", tag, lcat_cuda_last_error());
        return 0;
    }
    if (!b || !b->data) { *out = mm; return 1; }
    int ok = lcat_cuda_add_bias_f32(&mm, b->data, out);
    lcat_f32_free(&mm);
    if (!ok) failf(error, size, "%s: bias: %s", tag, lcat_cuda_last_error());
    return ok;
}

/* ------------------------------------------------------------------------ */
/* MultiTalkAudioProjModel                                                   */
/* ------------------------------------------------------------------------ */
int lcat_dit_audio_project(const char *model_path,
                           const lcat_f32_tensor *raw, int speakers,
                           lcat_f32_tensor *out,
                           char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!model_path || !raw || !raw->data || !out || speakers <= 0) {
        failf(error, error_size, "audio_project: bad arguments"); return 0;
    }
    memset(out, 0, sizeof(*out));
    if (raw->ndim != 4 || raw->shape[0] != speakers ||
        raw->shape[2] != AUDIO_WIN || raw->shape[3] != AUDIO_LAYERS * 1280) {
        failf(error, error_size,
              "audio_project: expect [speakers,frames,5,5*1280]");
        return 0;
    }
    int frames = (int)raw->shape[1];
    if (frames <= 0) {
        failf(error, error_size, "audio_project: empty frame axis");
        return 0;
    }
    if (frames < 1 || (frames - 1) % 4) {
        failf(error, error_size, "audio_project: frames must satisfy (frames-1)%%4==0");
        return 0;
    }
    int n_t = (frames - 1) / 4;  /* four video frames per projection window */

    lcat_st_header h;
    if (!lcat_st_open(model_path, &h, error, error_size)) return 0;

    lcat_f32_tensor w1 = {0}, b1 = {0}, w1v = {0}, b1v = {0};
    lcat_f32_tensor w2 = {0}, b2 = {0}, w3 = {0}, b3 = {0};
    lcat_f32_tensor ng = {0}, nb = {0};
    lcat_f32_tensor first = {0}, latter = {0}, concat = {0};
    lcat_f32_tensor p1 = {0}, r1 = {0}, p1v = {0}, r1v = {0};
    lcat_f32_tensor p2 = {0}, r2 = {0}, p3 = {0};
    int ok = 0;

    if (!load_linear(&h, "multitalk_audio_proj.proj1.weight", &w1, &b1, error, error_size) ||
        !load_linear(&h, "multitalk_audio_proj.proj1_vf.weight", &w1v, &b1v, error, error_size) ||
        !load_linear(&h, "multitalk_audio_proj.proj2.weight", &w2, &b2, error, error_size) ||
        !load_linear(&h, "multitalk_audio_proj.proj3.weight", &w3, &b3, error, error_size) ||
        !load_f32(&h, "multitalk_audio_proj.norm.weight", &ng, error, error_size, 0) ||
        !load_f32(&h, "multitalk_audio_proj.norm.bias", &nb, error, error_size, 0)) goto cleanup;

    /* First video frame: [speakers, 5*5*1280]. */
    first.ndim = 2; first.shape[0] = speakers;
    first.shape[1] = AUDIO_WIN * AUDIO_LAYERS * 1280;
    first.data = (float *)malloc((size_t)first.shape[0] * first.shape[1] * sizeof(float));
    if (!first.data) { failf(error, error_size, "audio_project OOM first"); goto cleanup; }
    for (int s = 0; s < speakers; ++s) {
        const float *src = raw->data + (size_t)s * frames * AUDIO_WIN * AUDIO_LAYERS * 1280;
        memcpy(first.data + (size_t)s * first.shape[1], src,
               (size_t)first.shape[1] * sizeof(float));
    }

    /* Latter frames: project_audio_frames selects windows 0..2 of the first
     * video frame in each group of four, window 2 of the two middle frames,
     * and windows 2..4 of the last frame: 3+1+1+3 = 8 windows of 5*1280. */
    if (n_t > 0) {
        latter.ndim = 2;
        latter.shape[0] = (int64_t)speakers * n_t;
        latter.shape[1] = 8 * AUDIO_WIN * 1280;
        latter.data = (float *)malloc((size_t)latter.shape[0] * latter.shape[1] * sizeof(float));
        if (!latter.data) { failf(error, error_size, "audio_project OOM latter"); goto cleanup; }
        const int starts[4] = {0, 2, 2, 2};
        const int counts[4] = {3, 1, 1, 3};
        for (int s = 0; s < speakers; ++s) {
            for (int t = 0; t < n_t; ++t) {
                float *dst = latter.data + ((size_t)s * n_t + t) * latter.shape[1];
                int out_win = 0;
                for (int n = 0; n < 4; ++n) {
                    int src_frame = 1 + t * 4 + n;
                    const float *src = raw->data +
                        ((size_t)s * frames + src_frame) * AUDIO_WIN * AUDIO_LAYERS * 1280 +
                        (size_t)starts[n] * AUDIO_LAYERS * 1280;
                    for (int w = 0; w < counts[n]; ++w) {
                        memcpy(dst + (size_t)(out_win + w) * AUDIO_WIN * 1280,
                               src + (size_t)w * AUDIO_WIN * 1280,
                               (size_t)AUDIO_WIN * 1280 * sizeof(float));
                    }
                    out_win += counts[n];
                }
            }
        }
    }

    dump_audio("first_native", &first);
    dump_audio("latter_native", &latter);
    if (!linear_fwd(&first, &w1, &b1, &p1, error, error_size, "audio proj1") ||
        !lcat_cuda_relu_f32(&p1, &r1)) {
        failf(error, error_size, "audio proj1: %s", lcat_cuda_last_error()); goto cleanup;
    }
    dump_audio("p1_native", &r1);
    if (n_t > 0) {
        if (!linear_fwd(&latter, &w1v, &b1v, &p1v, error, error_size, "audio proj1_vf") ||
            !lcat_cuda_relu_f32(&p1v, &r1v)) {
            failf(error, error_size, "audio proj1_vf: %s", lcat_cuda_last_error()); goto cleanup;
        }
        dump_audio("p1v_native", &r1v);
    }

    /* ComfyUI concatenates [first_s, vf_s0..vf_sn] per speaker. */
    int out_frames = 1 + n_t;
    int out_rows = speakers * out_frames;
    concat.ndim = 2; concat.shape[0] = out_rows; concat.shape[1] = PROJ_DIM;
    concat.data = (float *)malloc((size_t)out_rows * PROJ_DIM * sizeof(float));
    if (!concat.data) { failf(error, error_size, "audio_project OOM concat"); goto cleanup; }
    for (int s = 0; s < speakers; ++s) {
        size_t row = (size_t)s * out_frames;
        memcpy(concat.data + row * PROJ_DIM, r1.data + (size_t)s * PROJ_DIM,
               PROJ_DIM * sizeof(float));
        if (n_t > 0)
            memcpy(concat.data + (row + 1) * PROJ_DIM,
                   r1v.data + (size_t)s * n_t * PROJ_DIM,
                   (size_t)n_t * PROJ_DIM * sizeof(float));
    }

    dump_audio("concat_native", &concat);
    if (!linear_fwd(&concat, &w2, &b2, &p2, error, error_size, "audio proj2") ||
        !lcat_cuda_relu_f32(&p2, &r2)) {
        failf(error, error_size, "audio proj2: %s", lcat_cuda_last_error()); goto cleanup;
    }
    dump_audio("r2_native", &r2);
    if (!linear_fwd(&r2, &w3, &b3, &p3, error, error_size, "audio proj3")) goto cleanup;
    dump_audio("p3_native", &p3);
    /* proj3: [rows, context_tokens*out_dim] -> [speakers, frames, 32, 768]. */
    p3.ndim = 4; p3.shape[0] = speakers; p3.shape[1] = out_frames;
    p3.shape[2] = AUDIO_CTX; p3.shape[3] = AUDIO_DIM;
    if (!lcat_cuda_layernorm_f32(&p3, ng.data, nb.data, 1e-5f, out)) {
        failf(error, error_size, "audio norm: %s", lcat_cuda_last_error()); goto cleanup;
    }
    ok = 1;

cleanup:
    g_proj_dumped = 1;
    lcat_f32_free(&w1); lcat_f32_free(&b1);
    lcat_f32_free(&w1v); lcat_f32_free(&b1v);
    lcat_f32_free(&w2); lcat_f32_free(&b2);
    lcat_f32_free(&w3); lcat_f32_free(&b3);
    lcat_f32_free(&ng); lcat_f32_free(&nb);
    lcat_f32_free(&first); lcat_f32_free(&latter); lcat_f32_free(&concat);
    lcat_f32_free(&p1); lcat_f32_free(&r1);
    lcat_f32_free(&p1v); lcat_f32_free(&r1v);
    lcat_f32_free(&p2); lcat_f32_free(&r2); lcat_f32_free(&p3);
    lcat_st_close(&h);
    if (!ok) lcat_f32_free(out);
    return ok;
}

/* ------------------------------------------------------------------------ */
/* I3: two-speaker concat after projection                                    */
/* ------------------------------------------------------------------------ */
int lcat_audio_concat_after(const lcat_f32_tensor *a,
                            const lcat_f32_tensor *b,
                            lcat_f32_tensor *out,
                            char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    int fa, fb, ta, tb, da, db;
    if (!a || !b || !out || !a->data || !b->data) goto bad;
    if (a->ndim == 3) { fa = (int)a->shape[0]; ta = (int)a->shape[1]; da = (int)a->shape[2]; }
    else if (a->ndim == 4 && a->shape[0] == 1) {
        fa = (int)a->shape[1]; ta = (int)a->shape[2]; da = (int)a->shape[3];
    } else goto bad;
    if (b->ndim == 3) { fb = (int)b->shape[0]; tb = (int)b->shape[1]; db = (int)b->shape[2]; }
    else if (b->ndim == 4 && b->shape[0] == 1) {
        fb = (int)b->shape[1]; tb = (int)b->shape[2]; db = (int)b->shape[3];
    } else goto bad;
    if (fa != fb || ta != 32 || tb != 32 || da != 768 || db != 768) goto bad;

    memset(out, 0, sizeof(*out));
    out->ndim = 4;
    out->shape[0] = 1;
    out->shape[1] = fa;
    out->shape[2] = 64;
    out->shape[3] = 768;
    out->data = (float *)malloc((size_t)fa * 64 * 768 * sizeof(float));
    if (!out->data) {
        failf(error, error_size, "audio_concat_after: output OOM");
        return 0;
    }
    for (int f = 0; f < fa; ++f) {
        const size_t row_a = (size_t)f * 32 * 768;
        const size_t row_b = (size_t)f * 32 * 768;
        float *dst = out->data + (size_t)f * 64 * 768;
        memcpy(dst, a->data + row_a, 32 * 768 * sizeof(float));
        memcpy(dst + 32 * 768, b->data + row_b, 32 * 768 * sizeof(float));
    }
    return 1;

bad:
    failf(error, error_size,
          "audio_concat_after: expect matching [frames,32,768] tensors");
    return 0;
}

/* ------------------------------------------------------------------------ */
/* speaker_attn_map / speaker_positions                                      */
/* ------------------------------------------------------------------------ */
int lcat_dit_speaker_attn_map(const lcat_f32_tensor *q,
                              const lcat_f32_tensor *k_ref,
                              const float *masks, int speakers,
                              lcat_f32_tensor *out,
                              char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!q || !q->data || !k_ref || !k_ref->data || !masks || !out || speakers <= 0) {
        failf(error, error_size, "speaker_attn_map: bad arguments"); return 0;
    }
    memset(out, 0, sizeof(*out));
    if (q->ndim != 3 || k_ref->ndim != 3 || q->shape[1] != LCAT_DIT_HEADS ||
        k_ref->shape[1] != LCAT_DIT_HEADS || q->shape[2] != LCAT_DIT_HEAD_DIM ||
        k_ref->shape[2] != LCAT_DIT_HEAD_DIM) {
        failf(error, error_size, "speaker_attn_map: expect [n,32,128] q/k"); return 0;
    }
    int hw = (int)k_ref->shape[0], n = (int)q->shape[0];
    if (hw <= 0 || n <= 0) { failf(error, error_size, "speaker_attn_map: empty"); return 0; }

    /* v[..., :S] = (masks / masks.sum(dim=1, keepdim=True) + 1e-8).t() */
    float *v = (float *)malloc((size_t)hw * speakers * sizeof(float));
    if (!v) { failf(error, error_size, "speaker_attn_map OOM"); return 0; }
    for (int s = 0; s < speakers; ++s) {
        double sum = 0.0;
        for (int j = 0; j < hw; ++j) sum += masks[(size_t)s * hw + j];
        for (int j = 0; j < hw; ++j)
            v[(size_t)j * speakers + s] = (float)(masks[(size_t)s * hw + j] / (sum + 1e-8));
    }

    lcat_f32_tensor per_head = {0};
    int ok = 0;
    if (!lcat_cuda_attention_speaker_map_f32(q, k_ref, v, speakers, &per_head)) {
        failf(error, error_size, "speaker attention: %s", lcat_cuda_last_error());
        goto cleanup;
    }
    out->ndim = 2; out->shape[0] = speakers; out->shape[1] = n;
    out->data = (float *)malloc((size_t)speakers * n * sizeof(float));
    if (!out->data) { failf(error, error_size, "speaker_attn_map OOM out"); goto cleanup; }
    for (int t = 0; t < n; ++t) {
        for (int s = 0; s < speakers; ++s) {
            double acc = 0.0;
            for (int h = 0; h < LCAT_DIT_HEADS; ++h)
                acc += per_head.data[((size_t)t * LCAT_DIT_HEADS + h) * speakers + s];
            out->data[(size_t)s * n + t] = (float)(acc / LCAT_DIT_HEADS);
        }
    }
    ok = 1;
cleanup:
    free(v);
    lcat_f32_free(&per_head);
    if (!ok) lcat_f32_free(out);
    return ok;
}

int lcat_dit_speaker_positions(const lcat_f32_tensor *attn_map,
                               int audio_tokens, int audio_speakers,
                               float **q_pos, float **k_pos,
                               char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    *q_pos = *k_pos = NULL;
    if (!attn_map || !attn_map->data || attn_map->ndim != 2 ||
        attn_map->shape[0] < 1 || attn_map->shape[1] < 1 ||
        audio_tokens <= 0 || audio_speakers <= 0) {
        failf(error, error_size, "speaker_positions: bad arguments"); return 0;
    }
    int speakers = (int)attn_map->shape[0], n = (int)attn_map->shape[1];
    float back = speakers <= 3 ? 12.0f : 100.0f;
    float *qp = (float *)malloc((size_t)n * sizeof(float));
    float *kp = (float *)malloc((size_t)audio_tokens * sizeof(float));
    if (!qp || !kp) { free(qp); free(kp); failf(error, error_size, "speaker_positions OOM"); return 0; }

    /* h1: [0,4], h2: [20,24], min/max normalised with eps=1e-8. */
    float *h1 = NULL, *h2 = NULL;
    {
        /* The reference always builds h1 from attn_map[0] and h2 from
         * attn_map[1]; with a single mask only h1 exists.  The old code
         * allocated neither when speakers < 2 and then read h1[t] for every
         * query, so a one-speaker run dereferenced NULL (or, with two masks,
         * skipped the normalisation entirely). */
        h1 = (float *)malloc((size_t)n * sizeof(float));
        if (speakers >= 2) h2 = (float *)malloc((size_t)n * sizeof(float));
        if (!h1 || (speakers >= 2 && !h2)) {
            free(h1); free(h2); free(qp); free(kp);
            failf(error, error_size, "speaker_positions OOM"); return 0;
        }
        int n_scaled = speakers >= 2 ? 2 : 1;
        for (int s = 0; s < n_scaled; ++s) {
            float lo = INFINITY, hi = -INFINITY;
            for (int t = 0; t < n; ++t) {
                float value = attn_map->data[(size_t)s * n + t];
                if (value < lo) lo = value;
                if (value > hi) hi = value;
            }
            float *dst = s == 0 ? h1 : h2;
            float target = s == 0 ? 0.0f : 20.0f;
            for (int t = 0; t < n; ++t)
                dst[t] = (attn_map->data[(size_t)s * n + t] - lo) /
                         (hi - lo + 1e-8f) * 4.0f + target;
        }
    }
    for (int t = 0; t < n; ++t) {
        int best = 0;
        for (int s = 1; s < speakers; ++s)
            if (attn_map->data[(size_t)s * n + t] > attn_map->data[(size_t)best * n + t]) best = s;
        if (best > 2) best = 2;  /* ComfyUI clamps gather to the three slots */
        qp[t] = best == 0 ? h1[t] : (best == 1 ? h2[t] : back);
    }
    int per = audio_tokens / audio_speakers;
    for (int j = 0; j < audio_tokens; ++j)
        kp[j] = j < per ? 2.0f : (j < 2 * per ? 22.0f : back);

    free(h1); free(h2);
    *q_pos = qp; *k_pos = kp;
    return 1;
}

/* ------------------------------------------------------------------------ */
/* 1-D RoPE with separate q/k position vectors                               */
/* ------------------------------------------------------------------------ */
static int apply_1d_rope(lcat_f32_tensor *t, const float *pos, int rows,
                         char *error, size_t size) {
    if (!t || !t->data || !pos || t->ndim != 3 || rows <= 0 ||
        t->shape[0] != rows) {
        failf(error, size, "1d rope: bad shape"); return 0;
    }
    int heads = (int)t->shape[1], dim = (int)t->shape[2];
    if (heads <= 0 || dim <= 0 || (dim & 1) || dim > LCAT_DIT_HEAD_DIM) {
        failf(error, size, "1d rope: bad head dim"); return 0;
    }
    size_t elems = (size_t)rows * heads * dim;
    float *cos = (float *)malloc(elems * sizeof(float));
    float *sin = (float *)malloc(elems * sizeof(float));
    if (!cos || !sin) { free(cos); free(sin); failf(error, size, "1d rope OOM"); return 0; }
    /* lcat_apply_rope_kernel reads the angle pair from the *even* offset of
     * each (c, s) pair: `c = cos[row*dim + 2j]`, `s = sin[row*dim + 2j]`.
     * Both tables therefore have to carry their own value at that offset --
     * the earlier version copied one interleaved [c0,s0,c1,s1,...] array into
     * both, so the sine slot held the cosine and the rotation degenerated into
     * a shear.  Duplicating each value across its pair makes the layout
     * independent of how the kernel pairs the two halves. */
    for (int r = 0; r < rows; ++r) {
        float cv[LCAT_DIT_HEAD_DIM], sv[LCAT_DIT_HEAD_DIM];
        for (int j = 0; j < dim / 2; ++j) {
            double omega = 1.0 / pow(10000.0, (double)(2 * j) / (double)dim);
            double angle = (double)pos[r] * omega;
            cv[2 * j] = cv[2 * j + 1] = cosf((float)angle);
            sv[2 * j] = sv[2 * j + 1] = sinf((float)angle);
        }
        for (int h = 0; h < heads; ++h) {
            size_t off = ((size_t)r * heads + h) * dim;
            memcpy(cos + off, cv, (size_t)dim * sizeof(float));
            memcpy(sin + off, sv, (size_t)dim * sizeof(float));
        }
    }
    int ok = lcat_cuda_apply_rope_f32(t, NULL, cos, sin);
    if (!ok) failf(error, size, "1d rope: %s", lcat_cuda_last_error());
    free(cos); free(sin);
    return ok;
}

/* ------------------------------------------------------------------------ */
/* One block's audio attention + modulation                                  */
/* ------------------------------------------------------------------------ */
static int audio_frame(const lcat_f32_tensor *q,
                       const lcat_f32_tensor *audio,
                       const lcat_f32_tensor *kvw, const lcat_f32_tensor *kvb,
                       const lcat_f32_tensor *kn,
                       const lcat_f32_tensor *pw, const lcat_f32_tensor *pb,
                       const float *k_pos, const float *scale, const float *shift,
                       lcat_f32_tensor *out,
                       char *error, size_t size) {
    int hw = (int)q->shape[0], tokens = (int)audio->shape[0];
    lcat_f32_tensor kv = {0}, kraw = {0}, v = {0}, kflat = {0}, k = {0};
    lcat_f32_tensor att = {0}, flat = {0}, proj = {0}, normed = {0}, moded = {0};
    int ok = 0;

    if (!linear_fwd(audio, kvw, kvb, &kv, error, size, "audio kv")) goto cleanup;
    /* kv: [tokens, 2*4096] = [k | v], each [tokens,32,128]. */
    kraw.ndim = v.ndim = 3;
    kraw.shape[0] = v.shape[0] = tokens;
    kraw.shape[1] = v.shape[1] = LCAT_DIT_HEADS;
    kraw.shape[2] = v.shape[2] = LCAT_DIT_HEAD_DIM;
    kraw.data = (float *)malloc((size_t)tokens * LCAT_DIT_DIM * sizeof(float));
    v.data = (float *)malloc((size_t)tokens * LCAT_DIT_DIM * sizeof(float));
    if (!kraw.data || !v.data) { failf(error, size, "audio attention OOM"); goto cleanup; }
    for (int t = 0; t < tokens; ++t) {
        memcpy(kraw.data + (size_t)t * LCAT_DIT_DIM,
               kv.data + (size_t)t * 2 * LCAT_DIT_DIM,
               LCAT_DIT_DIM * sizeof(float));
        memcpy(v.data + (size_t)t * LCAT_DIT_DIM,
               kv.data + ((size_t)t * 2 + 1) * LCAT_DIT_DIM,
               LCAT_DIT_DIM * sizeof(float));
    }
    kflat = kraw; kflat.ndim = 2;
    kflat.shape[0] = (int64_t)tokens * LCAT_DIT_HEADS;
    kflat.shape[1] = LCAT_DIT_HEAD_DIM;
    if (!lcat_cuda_rmsnorm_f32(&kflat, kn->data, &k)) {
        failf(error, size, "audio k norm: %s", lcat_cuda_last_error()); goto cleanup;
    }
    k.ndim = 3; k.shape[0] = tokens;
    k.shape[1] = LCAT_DIT_HEADS; k.shape[2] = LCAT_DIT_HEAD_DIM;
    if (k_pos && !apply_1d_rope(&k, k_pos, tokens, error, size)) goto cleanup;

    if (!lcat_cuda_attention_f32(q, &k, &v, 0, &att)) {
        failf(error, size, "audio attention: %s", lcat_cuda_last_error()); goto cleanup;
    }
    flat = att; flat.ndim = 2; flat.shape[0] = hw; flat.shape[1] = LCAT_DIT_DIM;
    if (!linear_fwd(&flat, pw, pb, &proj, error, size, "audio proj")) goto cleanup;
    /* modulated_norm(a, norm1, scale, shift): LayerNorm without affine. */
    if (!lcat_cuda_layernorm_f32(&proj, NULL, NULL, AUDIO_EPS, &normed) ||
        !lcat_cuda_affine_f32(&normed, scale, shift, &moded)) {
        failf(error, size, "audio modulation: %s", lcat_cuda_last_error()); goto cleanup;
    }
    *out = moded; memset(&moded, 0, sizeof(moded));
    ok = 1;
cleanup:
    lcat_f32_free(&kv); lcat_f32_free(&kraw); lcat_f32_free(&v);
    lcat_f32_free(&k);  /* kflat is only a view of kraw */
    lcat_f32_free(&att); lcat_f32_free(&proj);
    lcat_f32_free(&normed); lcat_f32_free(&moded);
    if (!ok) lcat_f32_free(out);
    return ok;
}

int lcat_dit_audio_block(const lcat_st_header *h, int layer,
                         lcat_f32_tensor *x,
                         const lcat_f32_tensor *audio,
                         const lcat_f32_tensor *audio_null,
                         float strength,
                         const lcat_f32_tensor *attn_map,
                         int frames, int speakers,
                         const float *e512,
                         char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!h || !x || !x->data || !audio || !audio->data || !e512 ||
        frames <= 0 || speakers <= 0 || x->ndim != 2 ||
        x->shape[1] != LCAT_DIT_DIM || x->shape[0] % frames) {
        failf(error, error_size, "audio_block: bad arguments"); return 0;
    }
    int hw = (int)(x->shape[0] / frames);
    int tokens = (int)audio->shape[1];
    if (hw <= 0 || audio->ndim != 3 || audio->shape[0] != frames ||
        audio->shape[2] != AUDIO_DIM || tokens != speakers * AUDIO_CTX ||
        (audio_null && (audio_null->ndim != 3 || audio_null->shape[0] != frames ||
                        audio_null->shape[1] != tokens || audio_null->shape[2] != AUDIO_DIM)) ||
        (attn_map && (attn_map->ndim != 2 || attn_map->shape[0] < speakers ||
                      attn_map->shape[1] != x->shape[0]))) {
        failf(error, error_size, "audio_block: shape mismatch"); return 0;
    }

    char prefix[64], name[256];
    snprintf(prefix, sizeof(prefix), "blocks.%d.", layer);
    lcat_f32_tensor qw = {0}, qb = {0}, kvw = {0}, kvb = {0};
    lcat_f32_tensor pw = {0}, pb = {0}, qn = {0}, kn = {0};
    lcat_f32_tensor nxg = {0}, nxb = {0}, mw = {0}, mb = {0};
    lcat_f32_tensor *weights[] = {&qw, &qb, &kvw, &kvb, &pw, &pb, &qn, &kn,
                                  &nxg, &nxb, &mw, &mb};
#define LOAD(suffix, var, tr) do {                                           \
        snprintf(name, sizeof(name), "%s%s", prefix, (suffix));              \
        if (!load_f32(h, name, &(var), error, error_size, (tr))) goto cleanup;\
    } while (0)

    lcat_f32_tensor ev = {0}, es = {0}, mod = {0};
    lcat_f32_tensor xn = {0}, qraw = {0}, qflat = {0}, q = {0};
    lcat_f32_tensor y = {0}, yn = {0};
    float *q_pos = NULL, *k_pos = NULL;
    int ok = 0;

    snprintf(name, sizeof(name), "%saudio_modulation.1.weight", prefix);
    if (!load_linear(h, name, &mw, &mb, error, error_size)) goto cleanup;
    LOAD("audio_cross_attn.q_linear.weight", qw, 1);
    LOAD("audio_cross_attn.q_linear.bias", qb, 0);
    LOAD("audio_cross_attn.kv_linear.weight", kvw, 1);
    LOAD("audio_cross_attn.kv_linear.bias", kvb, 0);
    LOAD("audio_cross_attn.proj.weight", pw, 1);
    LOAD("audio_cross_attn.proj.bias", pb, 0);
    LOAD("audio_cross_attn.q_norm.weight", qn, 0);
    LOAD("audio_cross_attn.k_norm.weight", kn, 0);
    LOAD("norm_x.weight", nxg, 0);
    LOAD("norm_x.bias", nxb, 0);

    /* audio_modulation(e_noise): SiLU -> Linear(512 -> 3*4096) */
    ev.ndim = 2; ev.shape[0] = 1; ev.shape[1] = LCAT_DIT_ADALN;
    ev.data = (float *)malloc(LCAT_DIT_ADALN * sizeof(float));
    if (!ev.data) { failf(error, error_size, "audio_block OOM ev"); goto cleanup; }
    memcpy(ev.data, e512, LCAT_DIT_ADALN * sizeof(float));
    if (!lcat_cuda_silu_f32(&ev, &es)) {
        failf(error, error_size, "audio modulation silu: %s", lcat_cuda_last_error());
        goto cleanup;
    }
    if (!linear_fwd(&es, &mw, &mb, &mod, error, error_size, "audio modulation")) goto cleanup;
    if (mod.shape[1] != 3 * LCAT_DIT_DIM) {
        failf(error, error_size, "audio modulation shape"); goto cleanup;
    }
    const float *a_shift = mod.data;
    const float *a_scale = mod.data + LCAT_DIT_DIM;
    const float *a_gate = mod.data + 2 * LCAT_DIT_DIM;

    if (attn_map && !lcat_dit_speaker_positions(attn_map, tokens, speakers,
                                                &q_pos, &k_pos,
                                                error, error_size)) goto cleanup;

    for (int f = 0; f < frames; ++f) {
        lcat_f32_tensor xf = *x, af = {0};
        xf.data = x->data + (size_t)f * hw * LCAT_DIT_DIM;
        xf.shape[0] = hw;  /* view into x; gated_residual updates it in place */

        if (!lcat_cuda_layernorm_f32(&xf, nxg.data, nxb.data, AUDIO_EPS, &xn)) {
            failf(error, error_size, "audio norm_x: %s", lcat_cuda_last_error()); goto cleanup;
        }
        if (!linear_fwd(&xn, &qw, &qb, &qraw, error, error_size, "audio q")) goto cleanup;
        qflat = qraw; qflat.ndim = 2;
        qflat.shape[0] = (int64_t)hw * LCAT_DIT_HEADS;
        qflat.shape[1] = LCAT_DIT_HEAD_DIM;
        if (!lcat_cuda_rmsnorm_f32(&qflat, qn.data, &q)) {
            failf(error, error_size, "audio q norm: %s", lcat_cuda_last_error()); goto cleanup;
        }
        lcat_f32_free(&qraw); memset(&qraw, 0, sizeof(qraw));
        q.ndim = 3; q.shape[0] = hw;
        q.shape[1] = LCAT_DIT_HEADS; q.shape[2] = LCAT_DIT_HEAD_DIM;
        if (q_pos && !apply_1d_rope(&q, q_pos + (size_t)f * hw, hw,
                                    error, error_size)) goto cleanup;

        af = *audio; af.data = audio->data + (size_t)f * tokens * AUDIO_DIM;
        af.ndim = 2; af.shape[0] = tokens; af.shape[1] = AUDIO_DIM;
        if (!audio_frame(&q, &af, &kvw, &kvb, &kn, &pw, &pb, k_pos,
                         a_scale, a_shift, &y, error, error_size)) goto cleanup;
        if (audio_null) {
            af = *audio_null;
            af.data = audio_null->data + (size_t)f * tokens * AUDIO_DIM;
            af.ndim = 2; af.shape[0] = tokens; af.shape[1] = AUDIO_DIM;
            if (!audio_frame(&q, &af, &kvw, &kvb, &kn, &pw, &pb, k_pos,
                             a_scale, a_shift, &yn, error, error_size)) goto cleanup;
            /* ComfyUI: y[1].lerp_(y[0], audio_strength) */
            for (int64_t i = 0; i < (int64_t)hw * LCAT_DIT_DIM; ++i)
                yn.data[i] += strength * (y.data[i] - yn.data[i]);
            lcat_f32_free(&y); y = yn; memset(&yn, 0, sizeof(yn));
        }
        if (!lcat_cuda_gated_residual_f32(&xf, &y, a_gate)) {
            failf(error, error_size, "audio gate: %s", lcat_cuda_last_error()); goto cleanup;
        }
        lcat_f32_free(&xn); memset(&xn, 0, sizeof(xn));
        lcat_f32_free(&q); memset(&q, 0, sizeof(q));
        lcat_f32_free(&y); memset(&y, 0, sizeof(y));
    }
    ok = 1;
cleanup:
#undef LOAD
    for (size_t i = 0; i < sizeof(weights) / sizeof(weights[0]); ++i) lcat_f32_free(weights[i]);
    lcat_f32_free(&ev); lcat_f32_free(&es); lcat_f32_free(&mod);
    lcat_f32_free(&xn); lcat_f32_free(&qraw); lcat_f32_free(&q);
    lcat_f32_free(&y); lcat_f32_free(&yn);
    free(q_pos); free(k_pos);
    return ok;
}

/* ------------------------------------------------------------------------ */
/* M10: device-resident audio block                                          */
/* ------------------------------------------------------------------------ */
/* Grow-only device scratch, shared across layers and sampling steps.  Every
 * consumer runs on the default stream and fully overwrites what it reads, so
 * one set per process is safe -- the same reasoning as the attention core's
 * g_attn_sc.  At 480p a frame is hw=1560 tokens, so each 4096-wide buffer is
 * 25.6 MB and the set stays under 250 MB. */
typedef struct {
    float *xn, *q, *kv, *k, *v, *att, *proj, *y, *yn;
    float *mod, *es, *par;
    void *xcast;   /* bf16 staging for the GEMM left operand */
    float *xs;     /* M11h: per-row activation scales for the W8A8 path */
    size_t xn_cap, q_cap, kv_cap, k_cap, v_cap, att_cap, proj_cap, y_cap;
    size_t yn_cap, mod_cap, es_cap, par_cap, xcast_cap, xs_cap;
    /* Per-layer GPU cache of the 8 small audio params (48 x 148 KB = 7.1 MB). */
    const lcat_st_header *par_h;
    float *par_layers[48];
} audio_dev_scratch;
static audio_dev_scratch g_ads = {0};

static int ads_reserve(void **ptr, size_t *cap, size_t need, const char *tag,
                       char *error, size_t error_size) {
    if (*ptr && *cap >= need) return 1;
    if (*ptr) lcat_cuda_dev_free((float *)*ptr);
    *ptr = NULL;
    *cap = 0;
    *ptr = lcat_cuda_dev_alloc_bytes(need);
    if (!*ptr) {
        failf(error, error_size, "audio_block_dev: %s allocation failed", tag);
        return 0;
    }
    *cap = need;
    return 1;
}

/* The small per-layer tensors, packed into one upload.  Offsets in floats:
 * q_norm | k_norm | norm_x gain | norm_x bias | q bias | kv bias | proj bias |
 * modulation bias.  The two 128-wide RMSNorm gains come first so the rest can
 * be addressed from LCAT_DIT_DIM alone. */
#define ADS_PAR_FLOATS (256 + 9 * LCAT_DIT_DIM)

void lcat_dit_audio_release_scratch(void) {
    audio_dev_scratch *s = &g_ads;
    lcat_cuda_dev_free(s->xn); s->xn = NULL; s->xn_cap = 0;
    lcat_cuda_dev_free(s->q); s->q = NULL; s->q_cap = 0;
    lcat_cuda_dev_free(s->kv); s->kv = NULL; s->kv_cap = 0;
    lcat_cuda_dev_free(s->k); s->k = NULL; s->k_cap = 0;
    lcat_cuda_dev_free(s->v); s->v = NULL; s->v_cap = 0;
    lcat_cuda_dev_free(s->att); s->att = NULL; s->att_cap = 0;
    lcat_cuda_dev_free(s->proj); s->proj = NULL; s->proj_cap = 0;
    lcat_cuda_dev_free(s->y); s->y = NULL; s->y_cap = 0;
    lcat_cuda_dev_free(s->yn); s->yn = NULL; s->yn_cap = 0;
    lcat_cuda_dev_free(s->mod); s->mod = NULL; s->mod_cap = 0;
    lcat_cuda_dev_free(s->es); s->es = NULL; s->es_cap = 0;
    lcat_cuda_dev_free(s->par); s->par = NULL; s->par_cap = 0;
    lcat_cuda_dev_free(s->xs); s->xs = NULL; s->xs_cap = 0;
    lcat_cuda_dev_free((float *)s->xcast); s->xcast = NULL; s->xcast_cap = 0;
}

void lcat_dit_audio_release_cache(void) {
    audio_dev_scratch *s = &g_ads;
    lcat_dit_audio_release_scratch();
    for (int i = 0; i < 48; ++i) lcat_cuda_dev_free(s->par_layers[i]);
    memset(s, 0, sizeof(*s));
}

/* M11h: one "x times a ConvRot matrix" for the audio block.
 *
 * The four audio matrices are the same ConvRot payload as the big chains, so
 * they take the same fork: bf16 [in,out] through cuBLAS, or the raw int8
 * [out,in] through the mma kernel.  `xcast` doubles as the int8 staging buffer
 * because int8 needs half the bytes of bf16, and the int32 accumulator aliases
 * the f32 destination (`scale_i32` is elementwise). */
static int ads_linear(const float *x, int64_t rows, int64_t k,
                      const void *w_bf16, const void *w_i8, const float *w_s,
                      int64_t n, const float *bias, float *out,
                      char *error, size_t error_size) {
    audio_dev_scratch *s = &g_ads;
    if (!w_i8 || !w_s) {
        return lcat_cuda_dev_linear_wbf16(x, rows, k, w_bf16, n, bias, out,
                                          s->xcast);
    }
    if (!ads_reserve((void **)&s->xs, &s->xs_cap, (size_t)rows * sizeof(float),
                     "int8 scales", error, error_size))
        return 0;
    /* P1-2: skip the int32 accumulator and the second HBM pass when the
     * fused epilogue is requested. */
    {
        static int fused = -1;
        if (fused < 0) {
            const char *e = getenv("LCAT_I8_FUSED");
            fused = !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
        }
        if (fused)
            return lcat_cuda_dev_linear_i8_mma_fused(x, rows, k, w_i8, w_s,
                                                     n, bias, s->xcast,
                                                     s->xs, out);
    }
    return lcat_cuda_dev_linear_i8_mma(x, rows, k, w_i8, w_s, n, bias,
                                       s->xcast, s->xs, out, out);
}

/* Batched chunk of frames for audio cross-attention: k/v from the fused kv
 * projection, batched 1-D RoPE, single-launch batched FlashAttention-2, then
 * proj + modulated_norm(proj(attn), scale, shift). */
static int audio_chunk_dev(const float *d_q, const float *d_af, int nframes,
                           int hw, int tokens, const lcat_dit_audio_dev_w *w,
                           const float *pkn, const float *pkvb,
                           const float *ppb, const float *d_kpos,
                           const float *a_scale, const float *a_shift,
                           float *d_out, char *error, size_t error_size) {
    audio_dev_scratch *s = &g_ads;
    const int64_t D = LCAT_DIT_DIM, H = LCAT_DIT_HEADS, HD = LCAT_DIT_HEAD_DIM;
    const int64_t q_rows = (int64_t)nframes * (int64_t)hw;
    const int64_t k_rows = (int64_t)nframes * (int64_t)tokens;
    if (!ads_linear(d_af, k_rows, AUDIO_DIM, w->kv_w, w->kv_w8, w->kv_s,
                    2 * D, pkvb, s->kv, error, error_size)) {
        failf(error, error_size, "audio_block_dev: kv: %s", lcat_cuda_last_error());
        return 0;
    }
    if (!lcat_cuda_dev_split_kv(s->kv, s->k, s->v, k_rows, D)) {
        failf(error, error_size, "audio_block_dev: split kv: %s",
              lcat_cuda_last_error());
        return 0;
    }
    if (!lcat_cuda_dev_rmsnorm(s->k, pkn, k_rows * H, HD, s->k)) {
        failf(error, error_size, "audio_block_dev: k norm: %s",
              lcat_cuda_last_error());
        return 0;
    }
    if (d_kpos && !lcat_cuda_dev_rope_1d_batched(s->k, d_kpos, nframes, tokens,
                                                 (int)H, (int)HD)) {
        failf(error, error_size, "audio_block_dev: k rope: %s",
              lcat_cuda_last_error());
        return 0;
    }
    if (!lcat_cuda_attention_tc_batched_dev(d_q, s->k, s->v, nframes, hw,
                                            tokens, H, HD, 0, s->att)) {
        failf(error, error_size, "audio_block_dev: attention: %s",
              lcat_cuda_last_error());
        return 0;
    }
    if (!ads_linear(s->att, q_rows, D, w->proj_w, w->proj_w8, w->proj_s, D,
                    ppb, s->proj, error, error_size)) {
        failf(error, error_size, "audio_block_dev: proj: %s",
              lcat_cuda_last_error());
        return 0;
    }
    /* modulated_norm(a, norm1, scale, shift): LayerNorm without affine. */
    if (!lcat_cuda_dev_layernorm_affine(s->proj, NULL, NULL, a_scale, a_shift,
                                        q_rows, D, d_out)) {
        failf(error, error_size, "audio_block_dev: modulation: %s",
              lcat_cuda_last_error());
        return 0;
    }
    return 1;
}

int lcat_dit_audio_block_dev(const lcat_st_header *h, int layer,
                             const lcat_dit_audio_dev_w *w,
                             float *d_x, int noise_len, int frames, int hw,
                             const float *d_audio, const float *d_audio_null,
                             int tokens, float strength,
                             const float *d_e512,
                             const float *d_qpos, const float *d_kpos,
                             char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    /* M11h: either layout satisfies the block -- the W8A8 path leaves the bf16
     * pointers NULL on purpose, so the guard has to accept that pair. */
    if (!h || !d_x || !w ||
        !(w->q_w || w->q_w8) || !(w->kv_w || w->kv_w8) ||
        !(w->proj_w || w->proj_w8) || !(w->mod_w || w->mod_w8) ||
        !d_audio || !d_e512 || frames <= 0 || hw <= 0 || tokens <= 0 ||
        noise_len != frames * hw) {
        failf(error, error_size, "audio_block_dev: bad arguments");
        return 0;
    }
    const int64_t D = LCAT_DIT_DIM, H = LCAT_DIT_HEADS, HD = LCAT_DIT_HEAD_DIM;
    /* Batch frames into chunks of up to ~8192 query tokens: 5x-24x fewer
     * launches and single-launch batched FlashAttention-2 while capping
     * audio scratch well under 512 MB on 24 GB cards. */
    int chunk_frames = 8192 / hw;
    if (chunk_frames < 1) chunk_frames = 1;
    if (chunk_frames > frames) chunk_frames = frames;
    const size_t chunk_q_rows = (size_t)chunk_frames * (size_t)hw;
    const size_t chunk_k_rows = (size_t)chunk_frames * (size_t)tokens;
    const size_t row_bytes = chunk_q_rows * (size_t)D * sizeof(float);
    const size_t xcast_q = chunk_q_rows * (size_t)D * sizeof(uint16_t);
    const size_t xcast_k = chunk_k_rows * (size_t)AUDIO_DIM * sizeof(uint16_t);
    const size_t xcast_bytes = xcast_q > xcast_k ? xcast_q : xcast_k;
    const size_t kv_bytes = chunk_k_rows * (size_t)2 * D * sizeof(float);
    const size_t k_bytes = chunk_k_rows * (size_t)D * sizeof(float);
    audio_dev_scratch *s = &g_ads;

    /* Reuse scratch buffers: s->xn/s->att alias safely only when disjoint;
     * here keep q, y, yn(optional), att, proj(=xn), kv, k, v compact. */
    if (!ads_reserve((void **)&s->xn, &s->xn_cap, row_bytes, "xn",
                     error, error_size) ||
        !ads_reserve((void **)&s->q, &s->q_cap, row_bytes, "q",
                     error, error_size) ||
        !ads_reserve((void **)&s->kv, &s->kv_cap, kv_bytes, "kv",
                     error, error_size) ||
        !ads_reserve((void **)&s->k, &s->k_cap, k_bytes, "k",
                     error, error_size) ||
        !ads_reserve((void **)&s->v, &s->v_cap, k_bytes, "v",
                     error, error_size) ||
        !ads_reserve((void **)&s->att, &s->att_cap, row_bytes, "att",
                     error, error_size) ||
        !ads_reserve((void **)&s->proj, &s->proj_cap, row_bytes, "proj",
                     error, error_size) ||
        !ads_reserve((void **)&s->y, &s->y_cap, row_bytes, "y",
                     error, error_size) ||
        (d_audio_null && !ads_reserve((void **)&s->yn, &s->yn_cap, row_bytes, "yn",
                                      error, error_size)) ||
        !ads_reserve((void **)&s->xcast, &s->xcast_cap, xcast_bytes, "gemm lhs",
                     error, error_size) ||
        !ads_reserve((void **)&s->es, &s->es_cap,
                     (size_t)LCAT_DIT_ADALN * sizeof(float), "e512",
                     error, error_size) ||
        !ads_reserve((void **)&s->mod, &s->mod_cap,
                     (size_t)3 * D * sizeof(float), "modulation",
                     error, error_size) ||
        !ads_reserve((void **)&s->par, &s->par_cap,
                     (size_t)ADS_PAR_FLOATS * sizeof(float), "params",
                     error, error_size))
        return 0;

    /* The eight small per-layer tensors.  Pack into a single host buffer and
     * perform ONE H2D upload instead of 8 small synchronous transfers. */
    lcat_f32_tensor pqn = {0}, pkn = {0}, pnxg = {0}, pnxb = {0};
    lcat_f32_tensor pqb = {0}, pkvb = {0}, ppb = {0}, pmb = {0};
    char prefix[64], name[256];
    int ok = 0;
    snprintf(prefix, sizeof(prefix), "blocks.%d.", layer);
#define APAR(suffix, var) do {                                              \
        snprintf(name, sizeof(name), "%s%s", prefix, (suffix));             \
        if (!load_f32(h, name, &(var), error, error_size, 0)) goto done;    \
    } while (0)
    APAR("audio_cross_attn.q_norm.weight", pqn);
    APAR("audio_cross_attn.k_norm.weight", pkn);
    APAR("norm_x.weight", pnxg);
    APAR("norm_x.bias", pnxb);
    APAR("audio_cross_attn.q_linear.bias", pqb);
    APAR("audio_cross_attn.kv_linear.bias", pkvb);
    APAR("audio_cross_attn.proj.bias", ppb);
    APAR("audio_modulation.1.bias", pmb);
#undef APAR

    {
        float host_par[ADS_PAR_FLOATS];
        float *hp = host_par;
        memcpy(hp, pqn.data, 128 * sizeof(float)); hp += 128;
        memcpy(hp, pkn.data, 128 * sizeof(float)); hp += 128;
        memcpy(hp, pnxg.data, (size_t)D * sizeof(float)); hp += D;
        memcpy(hp, pnxb.data, (size_t)D * sizeof(float)); hp += D;
        memcpy(hp, pqb.data, (size_t)D * sizeof(float)); hp += D;
        memcpy(hp, pkvb.data, (size_t)2 * D * sizeof(float)); hp += 2 * D;
        memcpy(hp, ppb.data, (size_t)D * sizeof(float)); hp += D;
        memcpy(hp, pmb.data, (size_t)3 * D * sizeof(float));
        if (!lcat_cuda_dev_upload(s->par, host_par, (size_t)ADS_PAR_FLOATS)) {
            failf(error, error_size, "audio_block_dev: param upload: %s",
                  lcat_cuda_last_error());
            goto done;
        }
        float *d_pqn = s->par, *d_pkn = s->par + 128;
        float *d_pnxg = s->par + 256;
        float *d_pnxb = d_pnxg + D;
        float *d_pqb = d_pnxb + D;
        float *d_pkvb = d_pqb + D;
        float *d_ppb = d_pkvb + 2 * D;
        float *d_pmb = d_ppb + D;

        /* audio_modulation(e_noise): SiLU -> Linear(512 -> 3*dim). */
        if (!lcat_cuda_dev_silu(d_e512, LCAT_DIT_ADALN, s->es) ||
            !ads_linear(s->es, 1, LCAT_DIT_ADALN, w->mod_w, w->mod_w8,
                        w->mod_s, 3 * D, d_pmb, s->mod, error, error_size)) {
            failf(error, error_size, "audio_block_dev: modulation: %s",
                  lcat_cuda_last_error());
            goto done;
        }
        const float *a_shift = s->mod;
        const float *a_scale = s->mod + D;
        const float *a_gate = s->mod + 2 * D;

        for (int f0 = 0; f0 < frames; f0 += chunk_frames) {
            int nf = frames - f0 < chunk_frames ? frames - f0 : chunk_frames;
            int64_t q_rows = (int64_t)nf * (int64_t)hw;
            float *xf = d_x + (size_t)f0 * hw * D;
            const float *af = d_audio + (size_t)f0 * tokens * AUDIO_DIM;
            if (!lcat_cuda_dev_layernorm(xf, d_pnxg, d_pnxb, q_rows, D, s->xn) ||
                !ads_linear(s->xn, q_rows, D, w->q_w, w->q_w8, w->q_s, D,
                            d_pqb, s->q, error, error_size) ||
                !lcat_cuda_dev_rmsnorm(s->q, d_pqn, q_rows * H, HD, s->q)) {
                failf(error, error_size, "audio_block_dev: frames %d..%d q: %s",
                      f0, f0 + nf, lcat_cuda_last_error());
                goto done;
            }
            if (d_qpos &&
                !lcat_cuda_dev_rope_1d(s->q, d_qpos + (size_t)f0 * hw, q_rows,
                                       (int)H, (int)HD)) {
                failf(error, error_size, "audio_block_dev: frames %d..%d q rope: %s",
                      f0, f0 + nf, lcat_cuda_last_error());
                goto done;
            }
            if (!audio_chunk_dev(s->q, af, nf, hw, tokens, w, d_pkn, d_pkvb,
                                 d_ppb, d_kpos, a_scale, a_shift, s->y,
                                 error, error_size))
                goto done;
            if (d_audio_null) {
                const float *anf = d_audio_null + (size_t)f0 * tokens * AUDIO_DIM;
                if (!audio_chunk_dev(s->q, anf, nf, hw, tokens, w, d_pkn, d_pkvb,
                                     d_ppb, d_kpos, a_scale, a_shift, s->yn,
                                     error, error_size))
                    goto done;
                /* ComfyUI: y[1].lerp_(y[0], audio_strength) */
                if (!lcat_cuda_dev_lerp(s->yn, s->y, strength, q_rows * D)) {
                    failf(error, error_size, "audio_block_dev: frames %d..%d lerp: %s",
                          f0, f0 + nf, lcat_cuda_last_error());
                    goto done;
                }
                if (!lcat_cuda_dev_gated_residual(xf, s->yn, a_gate,
                                                  q_rows * D, D)) {
                    failf(error, error_size, "audio_block_dev: frames %d..%d gate: %s",
                          f0, f0 + nf, lcat_cuda_last_error());
                    goto done;
                }
            } else if (!lcat_cuda_dev_gated_residual(xf, s->y, a_gate,
                                                     q_rows * D, D)) {
                failf(error, error_size, "audio_block_dev: frames %d..%d gate: %s",
                      f0, f0 + nf, lcat_cuda_last_error());
                goto done;
            }
        }
        ok = 1;
    }
done:
    lcat_f32_free(&pqn); lcat_f32_free(&pkn);
    lcat_f32_free(&pnxg); lcat_f32_free(&pnxb);
    lcat_f32_free(&pqb); lcat_f32_free(&pkvb);
    lcat_f32_free(&ppb); lcat_f32_free(&pmb);
    return ok;
}

/* C-1: BF16-in / BF16-out linear helper for audio block. */
static int ads_linear_bf16(const void *x_bf16, int64_t rows, int64_t k,
                           const void *w_bf16, const void *w_i8,
                           const float *w_s, int64_t n, const float *bias,
                           void *out_bf16, char *error, size_t error_size) {
    audio_dev_scratch *s = &g_ads;
    if (!w_i8 || !w_s) {
        return lcat_cuda_dev_gemm_bf16_out(x_bf16, rows, k, w_bf16, n, bias,
                                           out_bf16);
    }
    if (!ads_reserve((void **)&s->xs, &s->xs_cap, (size_t)rows * sizeof(float),
                     "int8 scales", error, error_size))
        return 0;
    if (!lcat_cuda_dev_rotquant_bf16(x_bf16, rows, k, s->xcast, s->xs))
        return 0;
    static int fused = -1;
    if (fused < 0) {
        const char *e = getenv("LCAT_I8_FUSED");
        fused = !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
    }
    if (fused)
        return lcat_cuda_dev_gemm_i8_mma_fused_bf16(
            s->xcast, rows, k, w_i8, n, s->xs, w_s, bias, out_bf16);
    /* Unfused path: temporary i32 accumulator sized to rows*n*4 bytes. */
    void *acc = lcat_cuda_dev_alloc_bytes((size_t)rows * (size_t)n * sizeof(int32_t));
    if (!acc) return 0;
    int ok = lcat_cuda_dev_gemm_i8_mma(s->xcast, rows, k, w_i8, n, acc) &&
             lcat_cuda_dev_scale_i32_bf16(acc, s->xs, w_s, bias, rows, n, out_bf16);
    lcat_cuda_dev_free((float *)acc);
    return ok;
}

static int audio_chunk_bf16_dev(const void *d_q_bf16, const float *d_af,
                                int nframes, int hw, int tokens,
                                const lcat_dit_audio_dev_w *w,
                                const float *pkn, const float *pkvb,
                                const float *ppb, const float *d_kpos,
                                const float *a_scale, const float *a_shift,
                                void *d_out_bf16, char *error,
                                size_t error_size) {
    audio_dev_scratch *s = &g_ads;
    const int64_t D = LCAT_DIT_DIM, H = LCAT_DIT_HEADS, HD = LCAT_DIT_HEAD_DIM;
    const int64_t q_rows = (int64_t)nframes * (int64_t)hw;
    const int64_t k_rows = (int64_t)nframes * (int64_t)tokens;
    /* Cast tiny [k_rows, 768] F32 audio tokens -> BF16 (or rotquant directly). */
    if (w->kv_w8 && w->kv_s) {
        if (!ads_reserve((void **)&s->xs, &s->xs_cap,
                         (size_t)k_rows * sizeof(float), "audio kv xs",
                         error, error_size) ||
            !lcat_cuda_dev_rotquant(d_af, k_rows, AUDIO_DIM, s->xcast, s->xs)) {
            failf(error, error_size, "audio_block_bf16: kv rotquant: %s",
                  lcat_cuda_last_error());
            return 0;
        }
        static int fused = -1;
        if (fused < 0) {
            const char *e = getenv("LCAT_I8_FUSED");
            fused = !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
        }
        int kv_ok = 0;
        if (fused) {
            kv_ok = lcat_cuda_dev_gemm_i8_mma_fused_bf16(
                s->xcast, k_rows, AUDIO_DIM, w->kv_w8, 2 * D, s->xs, w->kv_s,
                pkvb, s->kv);
        } else {
            void *acc = lcat_cuda_dev_alloc_bytes((size_t)k_rows * (size_t)(2 * D) * sizeof(int32_t));
            kv_ok = acc &&
                    lcat_cuda_dev_gemm_i8_mma(s->xcast, k_rows, AUDIO_DIM,
                                              w->kv_w8, 2 * D, acc) &&
                    lcat_cuda_dev_scale_i32_bf16(acc, s->xs, w->kv_s, pkvb,
                                                 k_rows, 2 * D, s->kv);
            lcat_cuda_dev_free((float *)acc);
        }
        if (!kv_ok) {
            failf(error, error_size, "audio_block_bf16: kv i8: %s",
                  lcat_cuda_last_error());
            return 0;
        }
    } else {
        if (!lcat_cuda_dev_cast_bf16(s->xcast, d_af,
                                     (size_t)k_rows * (size_t)AUDIO_DIM) ||
            !lcat_cuda_dev_gemm_bf16_out(s->xcast, k_rows, AUDIO_DIM,
                                         w->kv_w, 2 * D, pkvb, s->kv)) {
            failf(error, error_size, "audio_block_bf16: kv: %s",
                  lcat_cuda_last_error());
            return 0;
        }
    }
    if (!lcat_cuda_dev_split_kv_bf16(s->kv, s->k, s->v, k_rows, D) ||
        !lcat_cuda_dev_rmsnorm_bf16(s->k, pkn, k_rows * H, HD, s->k)) {
        failf(error, error_size, "audio_block_bf16: k split/norm: %s",
              lcat_cuda_last_error());
        return 0;
    }
    if (d_kpos && !lcat_cuda_dev_rope_1d_batched_bf16(s->k, d_kpos, nframes,
                                                      tokens, (int)H, (int)HD)) {
        failf(error, error_size, "audio_block_bf16: k rope: %s",
              lcat_cuda_last_error());
        return 0;
    }
    if (!lcat_cuda_attention_tc_batched_bf16_dev(d_q_bf16, s->k, s->v, nframes,
                                                 hw, tokens, H, HD, 0, s->att)) {
        failf(error, error_size, "audio_block_bf16: attention: %s",
              lcat_cuda_last_error());
        return 0;
    }
    if (!ads_linear_bf16(s->att, q_rows, D, w->proj_w, w->proj_w8, w->proj_s,
                         D, ppb, s->proj, error, error_size)) {
        failf(error, error_size, "audio_block_bf16: proj: %s",
              lcat_cuda_last_error());
        return 0;
    }
    if (!lcat_cuda_dev_layernorm_affine_bf16(s->proj, NULL, NULL, a_scale,
                                             a_shift, q_rows, D, d_out_bf16)) {
        failf(error, error_size, "audio_block_bf16: modulation: %s",
              lcat_cuda_last_error());
        return 0;
    }
    return 1;
}

int lcat_dit_audio_block_bf16_dev(const lcat_st_header *h, int layer,
                                  const lcat_dit_audio_dev_w *w,
                                  void *d_x_bf16, int noise_len, int frames,
                                  int hw, const float *d_audio,
                                  const float *d_audio_null, int tokens,
                                  float strength, const float *d_e512,
                                  const float *d_qpos, const float *d_kpos,
                                  char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!h || !d_x_bf16 || !w ||
        !(w->q_w || w->q_w8) || !(w->kv_w || w->kv_w8) ||
        !(w->proj_w || w->proj_w8) || !(w->mod_w || w->mod_w8) ||
        !d_audio || !d_e512 || frames <= 0 || hw <= 0 || tokens <= 0 ||
        noise_len != frames * hw) {
        failf(error, error_size, "audio_block_bf16: bad arguments");
        return 0;
    }
    const int64_t D = LCAT_DIT_DIM, H = LCAT_DIT_HEADS, HD = LCAT_DIT_HEAD_DIM;
    int chunk_frames = 12288 / hw;
    if (chunk_frames < 1) chunk_frames = 1;
    if (chunk_frames > frames) chunk_frames = frames;
    const size_t chunk_q_rows = (size_t)chunk_frames * (size_t)hw;
    const size_t chunk_k_rows = (size_t)chunk_frames * (size_t)tokens;
    const size_t row_bytes = chunk_q_rows * (size_t)D * sizeof(uint16_t);
    const size_t xcast_q = chunk_q_rows * (size_t)D; /* i8 bytes */
    const size_t xcast_k = chunk_k_rows * (size_t)AUDIO_DIM * sizeof(uint16_t);
    const size_t xcast_bytes = xcast_q > xcast_k ? xcast_q : xcast_k;
    const size_t kv_bytes = chunk_k_rows * (size_t)2 * D * sizeof(uint16_t);
    const size_t k_bytes = chunk_k_rows * (size_t)D * sizeof(uint16_t);
    static int q_fused = -1;
    if (q_fused < 0) {
        const char *e = getenv("LCAT_I8_FUSED");
        q_fused = !(e && (!strcmp(e, "0") || !strcmp(e, "off")));
    }
    const int use_fused_q = (w->q_w8 && w->q_s && q_fused) ? 1 : 0;
    const int need_y = (d_audio_null != NULL);
    audio_dev_scratch *s = &g_ads;

    if ((!use_fused_q && !ads_reserve((void **)&s->xn, &s->xn_cap, row_bytes, "xn",
                                      error, error_size)) ||
        !ads_reserve((void **)&s->q, &s->q_cap, row_bytes, "q",
                     error, error_size) ||
        !ads_reserve((void **)&s->kv, &s->kv_cap, kv_bytes, "kv",
                     error, error_size) ||
        !ads_reserve((void **)&s->k, &s->k_cap, k_bytes, "k",
                     error, error_size) ||
        !ads_reserve((void **)&s->v, &s->v_cap, k_bytes, "v",
                     error, error_size) ||
        !ads_reserve((void **)&s->att, &s->att_cap, row_bytes, "att",
                     error, error_size) ||
        !ads_reserve((void **)&s->proj, &s->proj_cap, row_bytes, "proj",
                     error, error_size) ||
        (need_y && !ads_reserve((void **)&s->y, &s->y_cap, row_bytes, "y",
                                error, error_size)) ||
        (d_audio_null && !ads_reserve((void **)&s->yn, &s->yn_cap, row_bytes, "yn",
                                      error, error_size)) ||
        !ads_reserve((void **)&s->xcast, &s->xcast_cap, xcast_bytes, "gemm lhs",
                     error, error_size) ||
        !ads_reserve((void **)&s->xs, &s->xs_cap,
                     (size_t)chunk_q_rows * sizeof(float), "int8 scales",
                     error, error_size) ||
        !ads_reserve((void **)&s->es, &s->es_cap,
                     (size_t)LCAT_DIT_ADALN * sizeof(float), "e512",
                     error, error_size) ||
        !ads_reserve((void **)&s->mod, &s->mod_cap,
                     (size_t)3 * D * sizeof(float), "modulation",
                     error, error_size) ||
        !ads_reserve((void **)&s->par, &s->par_cap,
                     (size_t)ADS_PAR_FLOATS * sizeof(float), "params",
                     error, error_size))
        return 0;

    if (s->par_h != h) {
        for (int i = 0; i < 48; ++i) {
            lcat_cuda_dev_free(s->par_layers[i]);
            s->par_layers[i] = NULL;
        }
        s->par_h = h;
    }

    lcat_f32_tensor pqn = {0}, pkn = {0}, pnxg = {0}, pnxb = {0};
    lcat_f32_tensor pqb = {0}, pkvb = {0}, ppb = {0}, pmb = {0};
    char prefix[64], name[256];
    int ok = 0;
    float *par_dev = (layer >= 0 && layer < 48) ? s->par_layers[layer] : NULL;
    if (!par_dev) {
        snprintf(prefix, sizeof(prefix), "blocks.%d.", layer);
#define APAR(suffix, var) do {                                              \
            snprintf(name, sizeof(name), "%s%s", prefix, (suffix));         \
            if (!load_f32(h, name, &(var), error, error_size, 0)) goto done;\
        } while (0)
        APAR("audio_cross_attn.q_norm.weight", pqn);
        APAR("audio_cross_attn.k_norm.weight", pkn);
        APAR("norm_x.weight", pnxg);
        APAR("norm_x.bias", pnxb);
        APAR("audio_cross_attn.q_linear.bias", pqb);
        APAR("audio_cross_attn.kv_linear.bias", pkvb);
        APAR("audio_cross_attn.proj.bias", ppb);
        APAR("audio_modulation.1.bias", pmb);
#undef APAR
        float host_par[ADS_PAR_FLOATS];
        float *hp = host_par;
        memcpy(hp, pqn.data, 128 * sizeof(float)); hp += 128;
        memcpy(hp, pkn.data, 128 * sizeof(float)); hp += 128;
        memcpy(hp, pnxg.data, (size_t)D * sizeof(float)); hp += D;
        memcpy(hp, pnxb.data, (size_t)D * sizeof(float)); hp += D;
        memcpy(hp, pqb.data, (size_t)D * sizeof(float)); hp += D;
        memcpy(hp, pkvb.data, (size_t)2 * D * sizeof(float)); hp += 2 * D;
        memcpy(hp, ppb.data, (size_t)D * sizeof(float)); hp += D;
        memcpy(hp, pmb.data, (size_t)3 * D * sizeof(float));
        float *cached = (layer >= 0 && layer < 48)
            ? lcat_cuda_dev_alloc((size_t)ADS_PAR_FLOATS) : NULL;
        par_dev = cached ? cached : s->par;
        if (!lcat_cuda_dev_upload(par_dev, host_par, (size_t)ADS_PAR_FLOATS)) {
            if (cached) lcat_cuda_dev_free(cached);
            failf(error, error_size, "audio_block_bf16: param upload: %s",
                  lcat_cuda_last_error());
            goto done;
        }
        if (cached) s->par_layers[layer] = cached;
    }

    {
        float *d_pqn = par_dev, *d_pkn = par_dev + 128;
        float *d_pnxg = par_dev + 256;
        float *d_pnxb = d_pnxg + D;
        float *d_pqb = d_pnxb + D;
        float *d_pkvb = d_pqb + D;
        float *d_ppb = d_pkvb + 2 * D;
        float *d_pmb = d_ppb + D;

        if (!lcat_cuda_dev_silu(d_e512, LCAT_DIT_ADALN, s->es) ||
            !ads_linear(s->es, 1, LCAT_DIT_ADALN, w->mod_w, w->mod_w8,
                        w->mod_s, 3 * D, d_pmb, s->mod, error, error_size)) {
            failf(error, error_size, "audio_block_bf16: modulation: %s",
                  lcat_cuda_last_error());
            goto done;
        }
        const float *a_shift = s->mod;
        const float *a_scale = s->mod + D;
        const float *a_gate = s->mod + 2 * D;
        void *y_dst = need_y ? (void *)s->y : (void *)s->att;

        for (int f0 = 0; f0 < frames; f0 += chunk_frames) {
            int nf = frames - f0 < chunk_frames ? frames - f0 : chunk_frames;
            int64_t q_rows = (int64_t)nf * (int64_t)hw;
            uint16_t *xf = (uint16_t *)d_x_bf16 + (size_t)f0 * (size_t)hw * (size_t)D;
            const float *af = d_audio + (size_t)f0 * (size_t)tokens * AUDIO_DIM;
            int q_ok = 0;
            if (use_fused_q) {
                /* Single-pass fused LayerNorm + Hadamard + INT8 quant -> fused I8MMA BF16 */
                q_ok = lcat_cuda_dev_layernorm_affine_rotquant_bf16(
                           xf, d_pnxg, d_pnxb, NULL, NULL, q_rows, D,
                           s->xcast, s->xs, NULL) &&
                       lcat_cuda_dev_gemm_i8_mma_fused_bf16(
                           s->xcast, q_rows, D, w->q_w8, D, s->xs, w->q_s,
                           d_pqb, s->q);
            } else {
                q_ok = lcat_cuda_dev_layernorm_bf16(xf, d_pnxg, d_pnxb, q_rows, D, s->xn) &&
                       ads_linear_bf16(s->xn, q_rows, D, w->q_w, w->q_w8, w->q_s, D,
                                       d_pqb, s->q, error, error_size);
            }
            if (!q_ok ||
                !lcat_cuda_dev_rmsnorm_bf16(s->q, d_pqn, q_rows * H, HD, s->q)) {
                failf(error, error_size, "audio_block_bf16: frames %d..%d q: %s",
                      f0, f0 + nf, lcat_cuda_last_error());
                goto done;
            }
            if (d_qpos &&
                !lcat_cuda_dev_rope_1d_batched_bf16(s->q, d_qpos + (size_t)f0 * hw,
                                                    1, q_rows, (int)H, (int)HD)) {
                failf(error, error_size, "audio_block_bf16: frames %d..%d q rope: %s",
                      f0, f0 + nf, lcat_cuda_last_error());
                goto done;
            }
            if (!audio_chunk_bf16_dev(s->q, af, nf, hw, tokens, w, d_pkn, d_pkvb,
                                      d_ppb, d_kpos, a_scale, a_shift, y_dst,
                                      error, error_size))
                goto done;
            if (d_audio_null) {
                const float *anf = d_audio_null + (size_t)f0 * (size_t)tokens * AUDIO_DIM;
                if (!audio_chunk_bf16_dev(s->q, anf, nf, hw, tokens, w, d_pkn,
                                          d_pkvb, d_ppb, d_kpos, a_scale,
                                          a_shift, s->yn, error, error_size))
                    goto done;
                if (!lcat_cuda_dev_lerp_bf16(s->yn, y_dst, strength, q_rows * D) ||
                    !lcat_cuda_dev_gated_residual_bf16(xf, s->yn, a_gate,
                                                       q_rows * D, D)) {
                    failf(error, error_size, "audio_block_bf16: frames %d..%d gate: %s",
                          f0, f0 + nf, lcat_cuda_last_error());
                    goto done;
                }
            } else if (!lcat_cuda_dev_gated_residual_bf16(xf, y_dst, a_gate,
                                                          q_rows * D, D)) {
                failf(error, error_size, "audio_block_bf16: frames %d..%d gate: %s",
                      f0, f0 + nf, lcat_cuda_last_error());
                goto done;
            }
        }
        ok = 1;
    }
done:
    lcat_f32_free(&pqn); lcat_f32_free(&pkn);
    lcat_f32_free(&pnxg); lcat_f32_free(&pnxb);
    lcat_f32_free(&pqb); lcat_f32_free(&pkvb);
    lcat_f32_free(&ppb); lcat_f32_free(&pmb);
    return ok;
}
