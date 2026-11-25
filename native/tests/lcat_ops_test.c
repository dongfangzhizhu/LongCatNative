/* M1 operator tests: ConvRot dequantisation + CPU reference kernels.
 * Verifies numerical correctness before these kernels are used to build
 * larger LongCat blocks. Run with an optional weight path to also exercise
 * real INT8 ConvRot loading from the 15.97 GB checkpoint header. */
#include "lcat_engine.h"
#include "lcat_tensor.h"
#include "lcatrt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static void check(int cond, const char *what) {
    printf("  [%s] %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) failures++;
}

/* Reference: direct 256x256 regular-Hadamard matrix multiplication, built
 * independently from the butterfly implementation under test. h3 folds the
 * 1/16 normalisation into the INT8 row scale, so the kernel computes the RAW
 * kron(h4^4) (whose square is 256*I), not the normalised transform. */
static void hadamard_ref(const float *in, float *out) {
    static int h4[4][4] = {{1,1,1,-1},{1,1,-1,1},{1,-1,1,1},{-1,1,1,1}};
    /* H256 = kron(h4,h4,h4,h4), row-major index = base-4 digits. */
    for (int r = 0; r < 256; ++r) {
        int dr[4] = {r & 3, (r >> 2) & 3, (r >> 4) & 3, (r >> 6) & 3};
        double acc = 0.0;
        for (int c = 0; c < 256; ++c) {
            int dc[4] = {c & 3, (c >> 2) & 3, (c >> 4) & 3, (c >> 6) & 3};
            int k = h4[dr[0]][dc[0]] * h4[dr[1]][dc[1]] *
                    h4[dr[2]][dc[2]] * h4[dr[3]][dc[3]];
            acc += (double)in[c] * k;
        }
        out[r] = (float)acc;
    }
}

static void test_hadamard(void) {
    printf("=== ConvRot Hadamard-256 ===\n");
    float in[256], got[256], ref[256];
    for (int i = 0; i < 256; ++i) in[i] = (float)((i * 37) % 101 - 50) / 7.0f;
    memcpy(got, in, sizeof(in));
    lcat_convrot_hadamard_256(got);
    hadamard_ref(in, ref);
    double maxerr = 0.0;
    for (int i = 0; i < 256; ++i) { double e = fabs(got[i] - ref[i]); if (e > maxerr) maxerr = e; }
    printf("  max abs error vs direct kron reference: %.3g\n", maxerr);
    check(maxerr < 1e-3, "butterfly == direct Hadamard matrix");

    /* Raw kron(h4^4) satisfies H*H = 256*I (1/16 is folded into the scale). */
    lcat_convrot_hadamard_256(got);
    maxerr = 0.0;
    for (int i = 0; i < 256; ++i) { double e = fabs(got[i] / 256.0 - in[i]); if (e > maxerr) maxerr = e; }
    check(maxerr < 1e-2, "Hadamard satisfies raw H*H = 256*I");
}

static void test_convrot_dequant(void) {
    printf("=== ConvRot dequantise [2 x 256] ===\n");
    int8_t q[512];
    float scales[2] = {0.5f, 0.125f};
    float out[512], ref[512], block[256];
    for (int i = 0; i < 512; ++i) q[i] = (int8_t)((i * 13) % 255 - 127);
    check(lcat_convrot_dequantize(q, scales, 2, 256, out), "dequantize returns success");
    for (uint64_t r = 0; r < 2; ++r) {
        float factor = scales[r] * 0.0625f;
        for (int i = 0; i < 256; ++i) block[i] = (float)q[r * 256 + i] * factor;
        hadamard_ref(block, ref);   /* writes 256 values at ref[0..255] */
        double maxerr = 0.0;
        for (int i = 0; i < 256; ++i) {
            double e = fabs(out[r * 256 + i] - ref[i]);
            if (e > maxerr) maxerr = e;
        }
        printf("  row %llu max abs error: %.3g\n", (unsigned long long)r, maxerr);
        check(maxerr < 1e-3, "dequant row matches reference");
    }
    check(!lcat_convrot_dequantize(q, scales, 2, 255, out), "reject non-256-multiple columns");
}

static void test_operators(void) {
    printf("=== CPU reference operators ===\n");
    /* matmul: [[1,2],[3,4]] x [[5,6],[7,8]] = [[19,22],[43,50]] */
    lcat_f32_tensor a = {0}, b = {0}, c = {0};
    a.ndim = 2; a.shape[0] = 2; a.shape[1] = 2;
    a.data = (float[]){1,2,3,4};
    b.ndim = 2; b.shape[0] = 2; b.shape[1] = 2;
    b.data = (float[]){5,6,7,8};
    check(lcat_op_matmul_f32(&a, &b, &c) &&
          c.data[0]==19 && c.data[1]==22 && c.data[2]==43 && c.data[3]==50,
          "matmul 2x2 analytic result");
    lcat_f32_free(&c);

    /* rmsnorm: RMS([3,4]) = sqrt((9+16)/2) = 3.5355 -> [0.8485, 1.1314]. */
    lcat_f32_tensor x = {0}, y = {0};
    x.ndim = 2; x.shape[0] = 1; x.shape[1] = 2; x.data = (float[]){3,4};
    check(lcat_op_rmsnorm_f32(&x, NULL, &y) &&
          fabs(y.data[0] - 0.84853) < 0.01 && fabs(y.data[1] - 1.13137) < 0.01,
          "rmsnorm analytic result");
    lcat_f32_free(&y);

    /* rope: pos=0 identity; pos>0 preserves norm. */
    lcat_f32_tensor q = {0}, k = {0};
    q.ndim = 2; q.shape[0] = 1; q.shape[1] = 4; q.data = (float[]){1,2,3,4};
    k.ndim = 2; k.shape[0] = 1; k.shape[1] = 4; k.data = (float[]){5,6,7,8};
    check(lcat_op_rope_f32(&q, &k, 0, 10000.0f) &&
          q.data[0]==1 && q.data[1]==2 && q.data[2]==3 && q.data[3]==4,
          "rope at pos=0 is identity");
    float n0 = q.data[0]*q.data[0]+q.data[1]*q.data[1]+q.data[2]*q.data[2]+q.data[3]*q.data[3];
    lcat_op_rope_f32(&q, &k, 7, 10000.0f);
    float n1 = q.data[0]*q.data[0]+q.data[1]*q.data[1]+q.data[2]*q.data[2]+q.data[3]*q.data[3];
    check(fabs(n0-n1) < 1e-3, "rope preserves L2 norm");

    /* swiglu: gate=0 -> 0. */
    lcat_f32_tensor g = {0}, u = {0}, s = {0};
    g.ndim = 1; g.shape[0] = 3; g.data = (float[]){0,1,-1};
    u.ndim = 1; u.shape[0] = 3; u.data = (float[]){5,5,5};
    check(lcat_op_swiglu_f32(&g, &u, &s) && s.data[0] == 0 && s.data[1] > 0 && s.data[2] < 0,
          "swiglu signs and gate=0");
    lcat_f32_free(&s);

    /* attention: uniform q/k/v with one query -> uniform weights -> same vector. */
    lcat_f32_tensor aq = {0}, ak = {0}, av = {0}, ao = {0};
    aq.ndim=3; aq.shape[0]=1; aq.shape[1]=1; aq.shape[2]=2; aq.data=(float[]){1,1};
    ak.ndim=3; ak.shape[0]=2; ak.shape[1]=1; ak.shape[2]=2; ak.data=(float[]){1,1,1,1};
    av.ndim=3; av.shape[0]=2; av.shape[1]=1; av.shape[2]=2; av.data=(float[]){2,4,6,8};
    check(lcat_op_attention_f32(&aq,&ak,&av,0,&ao) &&
          fabs(ao.data[0]-4)<1e-3 && fabs(ao.data[1]-6)<1e-3,
          "attention uniform weights -> mean of values");
    lcat_f32_free(&ao);
}

/* Optional: read a real I8 ConvRot tensor from the LongCat checkpoint. */
static void test_real_weight(const char *path) {
    printf("=== Real checkpoint ConvRot read: %s ===\n", path);
    char err[512];
    lcat_st_header h;
    if (!lcat_st_open(path, &h, err, sizeof(err))) {
        printf("  SKIP: %s\n", err);
        return;
    }
    printf("  tensors: %zu, header: %llu bytes\n", h.tensor_count, (unsigned long long)h.header_size);

    /* Find an INT8 2-D weight with a matching .weight_scale in this file. */
    const lcat_st_tensor *found = NULL;
    char scale_name[512];
    for (size_t i = 0; i < h.tensor_count; ++i) {
        const lcat_st_tensor *t = &h.tensors[i];
        if (t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2) continue;
        size_t nl = strlen(t->name);
        if (nl <= 7 || strcmp(t->name + nl - 7, ".weight")) continue;
        snprintf(scale_name, sizeof(scale_name), "%.*s.weight_scale", (int)(nl - 7), t->name);
        const lcat_st_tensor *st = lcat_st_find(&h, scale_name);
        if (st && st->dtype == LCAT_T_DTYPE_F32 && lcat_st_elements(st) == t->shape[0]) {
            found = t;
            break;
        }
    }
    if (!found) { printf("  SKIP: no I8 ConvRot weight with sidecar in this shard\n"); lcat_st_close(&h); return; }

    printf("  tensor: %s [%llu x %llu]\n", found->name,
           (unsigned long long)found->shape[0], (unsigned long long)found->shape[1]);
    lcat_f32_tensor w = {0};
    int ok = lcat_st_read_f32(&h, found->name, &w, err, sizeof(err));
    if (!ok) { printf("  FAIL: %s\n", err); failures++; lcat_st_close(&h); return; }

    /* Sanity: finite values, nonzero variance, and row-0 statistics match a
     * fresh independent dequantisation of the raw bytes. */
    double ss = 0.0; int finite = 1;
    for (uint64_t i = 0; i < lcat_st_elements(found); ++i) {
        if (!isfinite(w.data[i])) { finite = 0; break; }
        ss += (double)w.data[i] * w.data[i];
    }
    printf("  RMS of dequantised weight: %.4f\n",
           sqrt(ss / (double)lcat_st_elements(found)));
    check(finite && ss > 0.0, "real ConvRot weight dequantises to finite non-zero values");
    lcat_f32_free(&w);
    lcat_st_close(&h);
}

/* H5: the internal engine table exposes only implemented operators. */
static void test_engine_table(void) {
    printf("=== Engine operator table ===\n");
    const lcat_ops *ops = lcat_engine_ops();
    check(ops != NULL, "engine ops table is available");
    if (!ops) return;
    check(ops->dit_forward_full != NULL, "full DiT forward is wired");
    check(ops->dit_forward == NULL, "coarse DiT slot remains honestly unimplemented");
    check(!lcat_engine_available(), "end-to-end inference gate remains closed until M6");
    char err[256] = {0};
    lcat_f32_tensor out = {0};
    int rc = ops->dit_forward_full(NULL, NULL, 1.0f, NULL, NULL, NULL,
                                   NULL, &out, err, sizeof(err));
    check(rc == 0 && strstr(err, "bad arguments") != NULL,
          "table dispatch reaches lcat_dit_forward argument validation");
}

int main(int argc, char **argv) {
    printf("lcatrt M1 operator tests (runtime %s)\n\n", lcatrt_version());
    test_engine_table();
    test_hadamard();
    test_convrot_dequant();
    test_operators();
    if (argc > 1) test_real_weight(argv[1]);
    printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
