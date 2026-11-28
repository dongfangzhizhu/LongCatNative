/* L1: Sol-Attn block-sparse attention vs ComfyUI's reference implementations. */
#include "lcat_sol_attn.h"
#include "lcat_cuda.h"
#include "lcat_dit.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TOKENS 384
#define MAX_HEADS 4
#define MAX_ELEMS (MAX_TOKENS * MAX_HEADS * LCAT_SOL_HEAD_DIM)

typedef struct {
    char name[32];
    int tokens, heads;
    float q[MAX_ELEMS], k[MAX_ELEMS], v[MAX_ELEMS];
    float eager[MAX_ELEMS], cuda0[MAX_ELEMS], cudaaug[MAX_ELEMS];
} ref_case;

typedef struct {
    const char *name;
    float max_abs, rms, cos;
} cmp_result;

static int read_f32(const char *dir, const char *case_name,
                    const char *tag, float *dst, size_t n) {
    char path[600];
    snprintf(path, sizeof(path), "%s/%s_%s.bin", dir, case_name, tag);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("MISSING %s\n", path); return 0; }
    size_t got = fread(dst, sizeof(float), n, f);
    fclose(f);
    if (got != n) { printf("SHORT %s (%zu/%zu)\n", path, got, n); return 0; }
    return 1;
}

static cmp_result compare(const char *name, const float *got, const float *want,
                          size_t n) {
    cmp_result r;
    double dot = 0.0, ng = 0.0, nw = 0.0, se = 0.0;
    r.name = name;
    r.max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)got[i] - want[i];
        double a = fabs(d);
        if (a > r.max_abs) r.max_abs = (float)a;
        se += d * d;
        dot += (double)got[i] * want[i];
        ng += (double)got[i] * got[i];
        nw += (double)want[i] * want[i];
    }
    r.rms = (float)sqrt(se / (double)n);
    r.cos = (float)(dot / (sqrt(ng) * sqrt(nw) + 1e-30));
    printf("  %-22s n=%zu max=%.6e rms=%.6e cos=%.9f\n",
           r.name, n, r.max_abs, r.rms, r.cos);
    return r;
}

static int check(const cmp_result *r, double max_tol, double cos_min) {
    int ok = r->max_abs <= max_tol && r->cos >= cos_min;
    printf("    %s (max<=%g, cos>=%g)\n", ok ? "OK" : "FAIL", max_tol, cos_min);
    return ok;
}

/* Optional end-to-end check: run one real DiT layer with sparse attention
 * enabled.  dense_blocks on that layer must reproduce dense output exactly;
 * with routing enabled the prediction must stay finite and differ. */
static int dit_integration_check(void) {
    const char *model = getenv("LCAT_L1_MODEL");
    if (!model || !*model)
        model = "C:/AI_Models/LongCat/diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors";
    if (!lcat_cuda_runtime_available()) {
        printf("  DiT integration: skipped (no CUDA runtime)\n");
        return 1;
    }
    FILE *mf = fopen(model, "rb");
    if (!mf) {
        printf("  DiT integration: skipped (no model at %s)\n", model);
        return 1;
    }
    fclose(mf);
    enum { F = 4, LAT = 16, CTX = 8 };
    static float xd[16 * F * LAT * LAT], cd[CTX * LCAT_DIT_DIM];
    unsigned state = 12345u;
    for (size_t i = 0; i < sizeof(xd) / sizeof(xd[0]); ++i) {
        state = state * 1664525u + 1013904223u;
        xd[i] = (float)((state >> 8) % 2000) / 10000.0f - 0.1f;
    }
    for (size_t i = 0; i < sizeof(cd) / sizeof(cd[0]); ++i) {
        state = state * 1664525u + 1013904223u;
        cd[i] = (float)((state >> 8) % 2000) / 10000.0f - 0.1f;
    }
    lcat_f32_tensor x = {0}, ctx = {0}, dense = {0}, sparse = {0}, gated = {0};
    x.ndim = 4; x.shape[0] = 16; x.shape[1] = F; x.shape[2] = LAT; x.shape[3] = LAT; x.data = xd;
    ctx.ndim = 2; ctx.shape[0] = CTX; ctx.shape[1] = LCAT_DIT_DIM; ctx.data = cd;
    lcat_dit_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.num_layers = 1;
    char error[512];
    int ok = 1;
    if (!lcat_dit_forward(model, &x, 0.9f, &ctx, NULL, NULL, &opts,
                          &dense, error, sizeof(error))) {
        printf("  DiT dense failed: %s\n", error);
        return 0;
    }
    lcat_sol_attn_options sol;
    lcat_sol_attn_defaults(&sol);
    sol.tau = 3.0f;                 /* force most blocks into the pooled tail */
    sol.min_tokens = 0;             /* small test latent (256 tokens) */
    /* token_aug is the number of tokens routed exactly; the default 256 equals
     * this latent's whole token count, which would route every block and make
     * the sparse path bit-identical to dense.  One block (64 tokens) leaves the
     * other three pooled, which is what the routing check below needs. */
    sol.token_aug = 64;
    sol.dense_blocks = 1ULL << 0;   /* layer 0 forced dense -> exact match */
    opts.sol_attn = &sol;
    if (!lcat_dit_forward(model, &x, 0.9f, &ctx, NULL, NULL, &opts,
                          &gated, error, sizeof(error))) {
        printf("  DiT sol gated failed: %s\n", error); return 0;
    }
    cmp_result r = compare("dit gated vs dense", gated.data, dense.data,
                           (size_t)dense.shape[0] * dense.shape[1] * dense.shape[2] * dense.shape[3]);
    ok &= check(&r, 0.0, 1.0);

    sol.dense_blocks = 0;
    if (!lcat_dit_forward(model, &x, 0.9f, &ctx, NULL, NULL, &opts,
                          &sparse, error, sizeof(error))) {
        printf("  DiT sol routed failed: %s\n", error); return 0;
    }
    size_t n = (size_t)sparse.shape[0] * sparse.shape[1] * sparse.shape[2] * sparse.shape[3];
    double finite = 1.0, max_diff = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(sparse.data[i])) finite = 0.0;
        double d = fabs((double)sparse.data[i] - dense.data[i]);
        if (d > max_diff) max_diff = d;
    }
    printf("  dit sparse finite=%.0f max_diff_vs_dense=%.6e\n", finite, max_diff);
    ok &= (finite == 1.0 && max_diff > 0.0);
    printf("    %s (finite output, routing changes noise pred)\n", ok ? "OK" : "FAIL");
    lcat_f32_free(&dense); lcat_f32_free(&gated); lcat_f32_free(&sparse);
    return ok;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dir = getenv("LCAT_L1_REF");
    if (!dir || !*dir) dir = "D:/AI/convert/digitalhuman/work/l1";
    char path[600];
    snprintf(path, sizeof(path), "%s/meta.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) { printf("MISSING %s\n", path); return 1; }
    char line[256];
    int version = 0;
    float tau = 0.0f, sigma_start = -1.0f, sigma_end = -1.0f;
    int token_aug = 0, sink0 = 0, sink1 = 0;
    static ref_case cases[4];   /* ~3 MB per case: keep off the stack */
    int ncases = 0;
    while (fgets(line, sizeof(line), f)) {
        char key[32];
        int a, b, c;
        float v;
        if (sscanf(line, " L1_SOL %d", &version) == 1) continue;
        if (sscanf(line, " %31s", key) != 1) continue;
        if (!strcmp(key, "case")) {
            if (ncases < 4 && sscanf(line, " %31s %31s %d %d %d", key,
                                     cases[ncases].name, &a, &b, &c) == 5) {
                cases[ncases].tokens = a;
                cases[ncases].heads = b;
                ++ncases;
            }
        } else if (!strcmp(key, "tau") || !strcmp(key, "sigma_start") ||
                   !strcmp(key, "sigma_end")) {
            if (sscanf(line, " %31s %f", key, &v) == 2) {
                if (!strcmp(key, "tau")) tau = v;
                else if (!strcmp(key, "sigma_start")) sigma_start = v;
                else sigma_end = v;
            }
        } else {
            if (sscanf(line, " %31s %d", key, &a) == 2) {
                if (!strcmp(key, "token_aug")) token_aug = a;
                else if (!strcmp(key, "sink0")) sink0 = a;
                else if (!strcmp(key, "sink1")) sink1 = a;
            }
        }
    }
    fclose(f);
    if (version != 1 || ncases < 1 || tau <= 0.0f || token_aug != 256) {
        printf("BAD META %s\n", path);
        return 1;
    }
    printf("L1 reference: tau=%.3f token_aug=%d sink=[%d,%d) sigma=[%.9f,%.9f] cases=%d\n",
           tau, token_aug, sink0, sink1, sigma_start, sigma_end, ncases);

    int pass = 1;
    /* Gating mirrors LongCatSolAttention.forward_noise. */
    {
        lcat_sol_attn_options o;
        lcat_sol_attn_defaults(&o);
        o.sigma_start = sigma_start;
        o.sigma_end = sigma_end;
        o.min_tokens = 12288;
        o.dense_blocks = (1ULL << 0) | (1ULL << 1) | (1ULL << 46) | (1ULL << 47);
        struct { int layer; float sigma; int tokens; int want; } gates[] = {
            {0,  0.9f, 20000, 0},   /* dense_blocks */
            {1,  0.9f, 20000, 0},
            {46, 0.9f, 20000, 0},
            {47, 0.9f, 20000, 0},
            {2,  1.0f, 20000, 0},   /* sigma > start_percent threshold */
            {2,  sigma_start, 12288, 1},
            {2,  0.5f, 12287, 0},   /* min_tokens */
            {45, 0.0f, 12288, 1},
        };
        for (size_t i = 0; i < sizeof(gates) / sizeof(gates[0]); ++i) {
            int got = lcat_sol_attn_should_use(&o, gates[i].layer,
                                               gates[i].sigma, gates[i].tokens);
            int ok = got == gates[i].want;
            printf("  gate L%-2d sigma=%.6f tokens=%-6d got=%d want=%d %s\n",
                   gates[i].layer, gates[i].sigma, gates[i].tokens,
                   got, gates[i].want, ok ? "OK" : "FAIL");
            pass &= ok;
        }
        o.enabled = 0;
        pass &= (lcat_sol_attn_should_use(&o, 2, 0.5f, 20000) == 0);
    }

    for (int ci = 0; ci < ncases; ++ci) {
        ref_case *c = &cases[ci];
        size_t n = (size_t)c->tokens * c->heads * LCAT_SOL_HEAD_DIM;
        if (c->tokens > MAX_TOKENS || c->heads > MAX_HEADS) {
            printf("case too large\n");
            return 1;
        }
        printf("case %s: T=%d H=%d\n", c->name, c->tokens, c->heads);
        int ok = 1;
        ok &= read_f32(dir, c->name, "q", c->q, n);
        ok &= read_f32(dir, c->name, "k", c->k, n);
        ok &= read_f32(dir, c->name, "v", c->v, n);
        ok &= read_f32(dir, c->name, "eager", c->eager, n);
        ok &= read_f32(dir, c->name, "cuda0", c->cuda0, n);
        ok &= read_f32(dir, c->name, "cuda_aug", c->cudaaug, n);
        if (!ok) return 1;

        lcat_f32_tensor q = {0}, k = {0}, v = {0};
        q.ndim = k.ndim = v.ndim = 3;
        q.shape[0] = k.shape[0] = v.shape[0] = c->tokens;
        q.shape[1] = k.shape[1] = v.shape[1] = c->heads;
        q.shape[2] = k.shape[2] = v.shape[2] = LCAT_SOL_HEAD_DIM;
        q.data = c->q; k.data = c->k; v.data = c->v;

        lcat_sol_attn_options o;
        lcat_sol_attn_defaults(&o);
        o.tau = tau;
        o.sink_block0 = sink0;
        o.sink_block1 = sink1;
        char error[512];
        lcat_f32_tensor cpu = {0}, gpu = {0}, cpu_aug = {0}, gpu_aug = {0};

        if (!lcat_sol_attn_cpu_f32(&q, &k, &v, &o, &cpu, error, sizeof(error))) {
            printf("  CPU sol failed: %s\n", error); return 1;
        }
        cmp_result r = compare("cpu vs eager", cpu.data, c->eager, n);
        pass &= check(&r, 2e-3, 0.99999);
        r = compare("cpu vs cuda INT8", cpu.data, c->cuda0, n);
        pass &= check(&r, 2e-2, 0.999);

        if (lcat_cuda_runtime_available()) {
            if (!lcat_sol_attn_cuda_f32(&q, &k, &v, &o, &gpu, error, sizeof(error))) {
                printf("  CUDA sol failed: %s\n", error); return 1;
            }
            r = compare("cuda vs eager", gpu.data, c->eager, n);
            pass &= check(&r, 2e-3, 0.99999);
            r = compare("cpu vs cuda F32", cpu.data, gpu.data, n);
            pass &= check(&r, 2e-3, 0.99999);
        } else {
            printf("  CUDA unavailable; GPU paths skipped\n");
        }

        /* token_aug=256: compiled kernel uses per-row histogram-bin token
         * routing; the native F32 path routes whole 64-token blocks.  Require
         * close agreement, not bitwise equality. */
        o.token_aug = token_aug;
        if (!lcat_sol_attn_cpu_f32(&q, &k, &v, &o, &cpu_aug, error, sizeof(error))) {
            printf("  CPU sol aug failed: %s\n", error); return 1;
        }
        r = compare("cpu aug vs cuda aug", cpu_aug.data, c->cudaaug, n);
        pass &= check(&r, 3e-2, 0.999);
        if (lcat_cuda_runtime_available()) {
            if (!lcat_sol_attn_cuda_f32(&q, &k, &v, &o, &gpu_aug, error, sizeof(error))) {
                printf("  CUDA sol aug failed: %s\n", error); return 1;
            }
            r = compare("cuda aug vs cuda aug ref", gpu_aug.data, c->cudaaug, n);
            pass &= check(&r, 3e-2, 0.999);
            r = compare("cpu vs cuda F32 aug", cpu_aug.data, gpu_aug.data, n);
            pass &= check(&r, 2e-3, 0.99999);
        }
        lcat_f32_free(&cpu); lcat_f32_free(&gpu);
        lcat_f32_free(&cpu_aug); lcat_f32_free(&gpu_aug);
    }

    printf("DiT integration (real weights):\n");
    pass &= dit_integration_check();
    printf("%s\n", pass ? "[OK] sol_attn suite passed" : "[FAIL] sol_attn suite failed");
    return pass ? 0 : 1;
}
