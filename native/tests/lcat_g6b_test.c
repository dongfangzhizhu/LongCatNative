/* G6b regression: F16 -> F32 conversion must handle subnormals correctly.
 *
 * lcat_st_read_f32() previously decoded F16 subnormals with a biased exponent
 * 14 too large (127 - shift instead of 113 - shift), inflating each by 2^14.
 * UMT5 layer_norm weights contain 0x0197 (= 2.425909e-05) at fixed columns;
 * the 16384x error seeded every block and compounded through the residual
 * stream, giving the G6b global cosine ~0.156.
 *
 * The test is self-contained: it uses the real UMT5 checkpoint and checks
 * every F16 layer_norm.weight against an independent software IEEE-754
 * half-to-float decoder. No Python is needed.
 *
 * Usage: lcat_g6b_test [umt5_safetensors_path]
 */
#include "lcat_tensor.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Independent reference: decode an IEEE-754 binary16 bit pattern to float. */
static float ref_half_to_float(uint16_t h) {
    int sign = (h & 0x8000u) ? -1 : 1;
    int exp = (h >> 10) & 0x1fu;
    int mant = h & 0x03ffu;
    if (exp == 0) return (float)sign * ldexpf((float)mant, -24);
    if (exp == 31) return mant ? NAN : (float)sign * INFINITY;
    return (float)sign * ldexpf((float)(1024 + mant), exp - 15 - 10);
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1]
        : "C:/AI_Models/LongCat/text_encoders/umt5_xxl_int8_convrot.safetensors";
    char error[1024];
    lcat_st_header h;
    int checked = 0, subnormals = 0, bad = 0;
    float worst_abs = 0.0f;

    printf("G6b F16 conversion regression test\n  model: %s\n", model);
    if (!lcat_st_open(model, &h, error, sizeof(error))) {
        printf("FAIL: lcat_st_open: %s\n", error);
        return 1;
    }

    /* Check all F16 tensors that feed the encoder: 24 x 2 layer norms, the
     * final norm, and the relative-attention bias table. */
    for (int layer = 0; layer <= 24; ++layer) {
        for (int sub = 0; sub < 2; ++sub) {
            if (layer == 24 && sub == 1) break;
            char name[160];
            if (layer == 24)
                snprintf(name, sizeof(name), "encoder.final_layer_norm.weight");
            else
                snprintf(name, sizeof(name), "encoder.block.%d.layer.%d.layer_norm.weight",
                         layer, sub);
            lcat_f32_tensor t = {0};
            if (!lcat_st_read_f32(&h, name, &t, error, sizeof(error))) {
                printf("FAIL: read %s: %s\n", name, error);
                lcat_st_close(&h);
                return 1;
            }
            /* Fetch the raw F16 bits independently from the same file range. */
            const lcat_st_tensor *st = lcat_st_find(&h, name);
            uint8_t *raw = NULL;
            size_t raw_n = 0;
            if (!st || st->dtype != LCAT_T_DTYPE_F16 ||
                !lcat_st_read_bytes(&h, name, &raw, &raw_n, error, sizeof(error))) {
                printf("FAIL: raw read %s: %s\n", name, error);
                lcat_f32_free(&t); lcat_st_close(&h);
                return 1;
            }
            size_t n = (size_t)t.shape[0];
            for (size_t i = 0; i < n; ++i) {
                uint16_t bits = (uint16_t)raw[2 * i] | (uint16_t)(raw[2 * i + 1] << 8);
                if (((bits >> 10) & 0x1fu) == 0 && (bits & 0x03ffu) != 0) subnormals++;
                float ref = ref_half_to_float(bits);
                float got = t.data[i];
                float abs_err = fabsf(got - ref);
                if (abs_err > worst_abs) worst_abs = abs_err;
                /* Exact for these values; allow a tiny slack for F32 rounding. */
                if (abs_err > 1e-7f * fmaxf(1.0f, fabsf(ref))) {
                    if (bad < 5)
                        printf("  MISMATCH %s[%zu]: bits=0x%04x got=%.9g ref=%.9g\n",
                               name, i, bits, got, ref);
                    bad++;
                }
                checked++;
            }
            free(raw);
            lcat_f32_free(&t);
        }
    }
    /* Relative-attention bias table is 2-D F16 [32, 64]. */
    {
        const char *name = "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight";
        lcat_f32_tensor t = {0};
        if (!lcat_st_read_f32(&h, name, &t, error, sizeof(error))) {
            printf("FAIL: read %s: %s\n", name, error);
            lcat_st_close(&h); return 1;
        }
        const lcat_st_tensor *st = lcat_st_find(&h, name);
        uint8_t *raw = NULL; size_t raw_n = 0;
        if (!st || st->dtype != LCAT_T_DTYPE_F16 ||
            !lcat_st_read_bytes(&h, name, &raw, &raw_n, error, sizeof(error))) {
            printf("FAIL: raw read %s: %s\n", name, error);
            lcat_f32_free(&t); lcat_st_close(&h); return 1;
        }
        size_t n = (size_t)raw_n / 2;
        for (size_t i = 0; i < n; ++i) {
            uint16_t bits = (uint16_t)raw[2 * i] | (uint16_t)(raw[2 * i + 1] << 8);
            if (((bits >> 10) & 0x1fu) == 0 && (bits & 0x03ffu) != 0) subnormals++;
            float ref = ref_half_to_float(bits);
            float abs_err = fabsf(t.data[i] - ref);
            if (abs_err > worst_abs) worst_abs = abs_err;
            if (abs_err > 1e-7f * fmaxf(1.0f, fabsf(ref))) {
                if (bad < 5) printf("  MISMATCH relbias[%zu]: got=%.9g ref=%.9g\n", i, t.data[i], ref);
                bad++;
            }
            checked++;
        }
        free(raw); lcat_f32_free(&t);
    }
    lcat_st_close(&h);

    printf("checked=%d subnormals=%d bad=%d worst_abs_err=%.3e\n",
           checked, subnormals, bad, worst_abs);
    int ok = checked > 0 && subnormals > 0 && bad == 0;
    printf("\n%s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
