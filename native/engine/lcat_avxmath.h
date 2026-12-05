/* AVX2 log and sincos, ported from the Cephes-derived avx_mathfun.h that
 * PyTorch compiles into its CPU kernels
 * (torch/include/ATen/native/cpu/avx_mathfun.h).
 *
 *   Copyright (C) 2012 Giovanni Garberoglio
 *   Based on "sse_mathfun.h" by Julien Pommier
 *   zlib licence, see THIRD_PARTY_NOTICES.md
 *
 * The original source has been modified: the v8sf/v8si typedefs and the
 * _ps256_* constant tables are replaced by direct __m256 values, and the
 * functions are renamed with an lcat_ prefix.
 *
 * These are the *approximations* torch actually uses when it fills a float32
 * tensor with torch.randn: reproducing them bit for bit is the only way the
 * native noise stream matches ComfyUI's.  Do not swap them for libm.
 */
#ifndef LCAT_AVXMATH_H
#define LCAT_AVXMATH_H

#include <immintrin.h>

/* log(x) for 8 floats.  Returns NaN for x <= 0, matching the Cephes port. */
static inline __m256 lcat_log256_ps(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 min_norm_pos = _mm256_castsi256_ps(_mm256_set1_epi32(0x00800000));
    const __m256 inv_mant_mask = _mm256_castsi256_ps(_mm256_set1_epi32(~0x7f800000));
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 sqrthf = _mm256_set1_ps(0.707106781186547524f);
    const __m256 log_q1 = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 log_q2 = _mm256_set1_ps(0.693359375f);

    __m256i imm0;
    __m256 invalid_mask = _mm256_cmp_ps(x, zero, _CMP_LE_OS);

    x = _mm256_max_ps(x, min_norm_pos);           /* cut off denormalised stuff */
    imm0 = _mm256_srli_epi32(_mm256_castps_si256(x), 23);

    /* keep only the fractional part */
    x = _mm256_and_ps(x, inv_mant_mask);
    x = _mm256_or_ps(x, half);

    imm0 = _mm256_sub_epi32(imm0, _mm256_set1_epi32(0x7f));
    __m256 e = _mm256_cvtepi32_ps(imm0);
    e = _mm256_add_ps(e, one);

    /* if (x < SQRTHF) { e -= 1; x = x + x - 1.0; } else { x = x - 1.0; } */
    __m256 mask = _mm256_cmp_ps(x, sqrthf, _CMP_LT_OS);
    __m256 tmp = _mm256_and_ps(x, mask);
    x = _mm256_sub_ps(x, one);
    e = _mm256_sub_ps(e, _mm256_and_ps(one, mask));
    x = _mm256_add_ps(x, tmp);

    __m256 z = _mm256_mul_ps(x, x);

    __m256 y = _mm256_set1_ps(7.0376836292E-2f);
    y = _mm256_mul_ps(y, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(-1.1514610310E-1f));
    y = _mm256_mul_ps(y, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.1676998740E-1f));
    y = _mm256_mul_ps(y, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(-1.2420140846E-1f));
    y = _mm256_mul_ps(y, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.4249322787E-1f));
    y = _mm256_mul_ps(y, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(-1.6668057665E-1f));
    y = _mm256_mul_ps(y, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(2.0000714765E-1f));
    y = _mm256_mul_ps(y, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(-2.4999993993E-1f));
    y = _mm256_mul_ps(y, x);
    y = _mm256_add_ps(y, _mm256_set1_ps(3.3333331174E-1f));
    y = _mm256_mul_ps(y, x);

    y = _mm256_mul_ps(y, z);

    tmp = _mm256_mul_ps(e, log_q1);
    y = _mm256_add_ps(y, tmp);

    tmp = _mm256_mul_ps(z, half);
    y = _mm256_sub_ps(y, tmp);

    tmp = _mm256_mul_ps(e, log_q2);
    x = _mm256_add_ps(x, y);
    x = _mm256_add_ps(x, tmp);
    x = _mm256_or_ps(x, invalid_mask);            /* negative arg becomes NaN */
    return x;
}

/* sin and cos of 8 floats in one pass. */
static inline void lcat_sincos256_ps(__m256 x, __m256 *s, __m256 *c) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000));
    const __m256 inv_sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(~0x80000000));
    const __m256 fopi = _mm256_set1_ps(1.27323954473516f);       /* 4/pi */
    const __m256 dp1 = _mm256_set1_ps(-0.78515625f);
    const __m256 dp2 = _mm256_set1_ps(-2.4187564849853515625e-4f);
    const __m256 dp3 = _mm256_set1_ps(-3.77489497744594108e-8f);
    const __m256 coscof_p0 = _mm256_set1_ps(2.443315711809948E-005f);
    const __m256 coscof_p1 = _mm256_set1_ps(-1.388731625493765E-003f);
    const __m256 coscof_p2 = _mm256_set1_ps(4.166664568298827E-002f);
    const __m256 sincof_p0 = _mm256_set1_ps(-1.9515295891E-4f);
    const __m256 sincof_p1 = _mm256_set1_ps(8.3321608736E-3f);
    const __m256 sincof_p2 = _mm256_set1_ps(-1.6666654611E-1f);

    __m256 sign_bit_sin = x;
    x = _mm256_and_ps(x, inv_sign_mask);
    sign_bit_sin = _mm256_and_ps(sign_bit_sin, sign_mask);

    /* scale by 4/pi */
    __m256 y = _mm256_mul_ps(x, fopi);

    __m256i imm2 = _mm256_cvttps_epi32(y);
    /* j = (j + 1) & ~1 */
    imm2 = _mm256_add_epi32(imm2, _mm256_set1_epi32(1));
    imm2 = _mm256_and_si256(imm2, _mm256_set1_epi32(~1));

    y = _mm256_cvtepi32_ps(imm2);
    __m256i imm4 = imm2;

    /* swap sign flag for the sine */
    __m256i imm0 = _mm256_and_si256(imm2, _mm256_set1_epi32(4));
    imm0 = _mm256_slli_epi32(imm0, 29);

    /* polynomial selection mask for the sine */
    imm2 = _mm256_and_si256(imm2, _mm256_set1_epi32(2));
    imm2 = _mm256_cmpeq_epi32(imm2, _mm256_setzero_si256());

    __m256 swap_sign_bit_sin = _mm256_castsi256_ps(imm0);
    __m256 poly_mask = _mm256_castsi256_ps(imm2);

    /* extended precision modular arithmetic:
     * x = ((x - y*DP1) - y*DP2) - y*DP3 */
    __m256 xmm1 = _mm256_mul_ps(y, dp1);
    __m256 xmm2 = _mm256_mul_ps(y, dp2);
    __m256 xmm3 = _mm256_mul_ps(y, dp3);
    x = _mm256_add_ps(x, xmm1);
    x = _mm256_add_ps(x, xmm2);
    x = _mm256_add_ps(x, xmm3);

    imm4 = _mm256_sub_epi32(imm4, _mm256_set1_epi32(2));
    imm4 = _mm256_andnot_si256(imm4, _mm256_set1_epi32(4));
    imm4 = _mm256_slli_epi32(imm4, 29);
    __m256 sign_bit_cos = _mm256_castsi256_ps(imm4);

    sign_bit_sin = _mm256_xor_ps(sign_bit_sin, swap_sign_bit_sin);

    /* first polynomial, 0 <= x <= pi/4 */
    __m256 z = _mm256_mul_ps(x, x);
    y = coscof_p0;
    y = _mm256_mul_ps(y, z);
    y = _mm256_add_ps(y, coscof_p1);
    y = _mm256_mul_ps(y, z);
    y = _mm256_add_ps(y, coscof_p2);
    y = _mm256_mul_ps(y, z);
    y = _mm256_mul_ps(y, z);
    __m256 tmp = _mm256_mul_ps(z, half);
    y = _mm256_sub_ps(y, tmp);
    y = _mm256_add_ps(y, one);

    /* second polynomial, pi/4 <= x <= 0 */
    __m256 y2 = sincof_p0;
    y2 = _mm256_mul_ps(y2, z);
    y2 = _mm256_add_ps(y2, sincof_p1);
    y2 = _mm256_mul_ps(y2, z);
    y2 = _mm256_add_ps(y2, sincof_p2);
    y2 = _mm256_mul_ps(y2, z);
    y2 = _mm256_mul_ps(y2, x);
    y2 = _mm256_add_ps(y2, x);

    /* select the correct result from the two polynomials */
    xmm3 = poly_mask;
    __m256 ysin2 = _mm256_and_ps(xmm3, y2);
    __m256 ysin1 = _mm256_andnot_ps(xmm3, y);
    y2 = _mm256_sub_ps(y2, ysin2);
    y = _mm256_sub_ps(y, ysin1);

    xmm1 = _mm256_add_ps(ysin1, ysin2);
    xmm2 = _mm256_add_ps(y, y2);

    *s = _mm256_xor_ps(xmm1, sign_bit_sin);
    *c = _mm256_xor_ps(xmm2, sign_bit_cos);
}

#endif /* LCAT_AVXMATH_H */
