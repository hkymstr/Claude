/**
 * ccsds_preprocess.c  –  CCSDS 121.0-B sample preprocessing implementation
 *
 * Provides forward (encode) and inverse (decode) preprocessing of sample
 * blocks.  On AArch64 targets with NEON, the hot residual-mapping loops
 * are vectorised to process 4 int32 lanes in parallel per instruction,
 * matching the HPSC Cortex-A53 NEON pipeline width.
 */

#include "ccsds_preprocess.h"
#include <stdint.h>
#include <stddef.h>
#include <string.h>

/* Detect AArch64 NEON availability */
#if defined(__aarch64__) && defined(__ARM_NEON)
#  include <arm_neon.h>
#  define HAVE_NEON 1
#else
#  define HAVE_NEON 0
#endif

/* -----------------------------------------------------------------------
 * Forward preprocessing
 * ----------------------------------------------------------------------- */

void ccsds_preprocess_block(const int32_t *samples,
                             uint32_t      *residuals,
                             int            n,
                             int32_t       *predictor,
                             int            is_ref_start,
                             int            bits_per_sample)
{
    int i = 0;
    int32_t pred = *predictor;

    if (is_ref_start && n > 0) {
        /* First sample is a reference: emit the bits_per_sample-bit unsigned
         * representation.  Mask to bits_per_sample bits so that negative signed
         * values (sign-extended to int32) are stored as their proper bit pattern,
         * preventing enormous residual values that would overflow the Rice encoder.
         * NOTE: must use bits_per_sample here, NOT n (number of samples). */
        uint32_t nmask = (bits_per_sample < 32) ? ((1u << bits_per_sample) - 1u)
                                                 : 0xFFFFFFFFu;
        residuals[0] = (uint32_t)samples[0] & nmask;
        pred = samples[0];
        i = 1;
    }

#if HAVE_NEON
    /* NEON vectorised path: process 4 samples per iteration.
     *
     * For each sample x:
     *   d    = x - pred_prev
     *   mask = d >> 31   (arithmetic shift: all-1s if negative, 0 if non-negative)
     *   θ    = (d << 1) ^ mask
     *
     * With NEON:
     *   - vshlq_n_s32 shifts left by 1 (multiply by 2)
     *   - vshrq_n_s32(d, 31) gives the sign mask
     *   - veorq_s32 XORs them together
     *
     * Note: we cannot easily vectorise when the predictor crosses lane
     * boundaries (pred = samples[i-1]), so we handle the first sample
     * outside the vector loop to seed the predictor, then process 4-wide.
     */

    /* Process remaining samples one at a time until 4-aligned */
    while (i < n && (i & 3) != 0) {
        int32_t d = samples[i] - pred;
        residuals[i] = ccsds_map_residual(d);
        pred = samples[i];
        i++;
    }

    /* 4-wide NEON loop */
    /* We still need the previous sample (pred) as scalar because each
     * sample depends on the immediately preceding one.  We unroll by 4
     * using the last sample of the previous group as the predictor. */
    for (; i + 4 <= n; i += 4) {
        /* Load 4 consecutive samples */
        int32x4_t xs = vld1q_s32(samples + i);

        /* Build predictor vector: [pred, x[i], x[i+1], x[i+2]] */
        int32x4_t preds = vextq_s32(vdupq_n_s32(pred), xs, 3);
        /* vextq_s32(a, b, 3) = [a[3], b[0], b[1], b[2]] = [pred, x0, x1, x2] */

        /* Compute differences: d = xs - preds */
        int32x4_t d = vsubq_s32(xs, preds);

        /* Map: θ = (d << 1) ^ (d >> 31) */
        int32x4_t d2    = vshlq_n_s32(d, 1);      /* d * 2 */
        int32x4_t signs = vshrq_n_s32(d, 31);     /* sign mask */
        int32x4_t theta = veorq_s32(d2, signs);   /* XOR */

        vst1q_u32(residuals + i, vreinterpretq_u32_s32(theta));

        /* Update scalar predictor */
        pred = vgetq_lane_s32(xs, 3);
    }
#endif /* HAVE_NEON */

    /* Scalar tail (or full scalar path on non-NEON) */
    for (; i < n; i++) {
        int32_t d = samples[i] - pred;
        residuals[i] = ccsds_map_residual(d);
        pred = samples[i];
    }

    *predictor = pred;
}

/* -----------------------------------------------------------------------
 * Inverse preprocessing
 * ----------------------------------------------------------------------- */

void ccsds_postprocess_block(const uint32_t *residuals,
                              int32_t        *samples,
                              int             n,
                              int32_t        *predictor,
                              int             is_ref_start,
                              int             bits_per_sample)
{
    int i = 0;
    int32_t pred = *predictor;

    if (is_ref_start && n > 0) {
        /* First residual is a raw unsigned reference sample.
         * Sign-extend if bits_per_sample < 32. */
        uint32_t raw = residuals[0];
        if (bits_per_sample < 32) {
            uint32_t sign_bit = 1U << (bits_per_sample - 1);
            raw &= (sign_bit - 1) | sign_bit;  /* mask to n bits */
            /* Sign extend */
            if (raw & sign_bit)
                raw |= ~(sign_bit - 1);
        }
        samples[0] = (int32_t)raw;
        pred = samples[0];
        i = 1;
    }

#if HAVE_NEON
    /* Scalar until 4-aligned */
    while (i < n && (i & 3) != 0) {
        int32_t d = ccsds_unmap_residual(residuals[i]);
        samples[i] = pred + d;
        pred = samples[i];
        i++;
    }

    /* 4-wide NEON loop.
     * Recovering x_i = x_{i-1} + d_i is an inclusive scan (prefix sum on d).
     * We compute:
     *   d[0..3] = unmap(θ[0..3])
     *   x[0] = pred + d[0]
     *   x[1] = x[0] + d[1] = pred + d[0] + d[1]
     *   x[2] = pred + d[0] + d[1] + d[2]
     *   x[3] = pred + d[0] + d[1] + d[2] + d[3]
     *
     * Prefix sum via:
     *   s1 = d + shift_right_insert_zero(d, 1)      [d0, d0+d1, d1+d2, d2+d3]
     *   s2 = s1 + shift_right_insert_zero(s1, 2)
     *   Then add pred shifted in.
     */
    for (; i + 4 <= n; i += 4) {
        uint32x4_t theta = vld1q_u32(residuals + i);

        /* Unmap: half = θ>>1; mask = -(θ&1); d = half ^ mask */
        uint32x4_t half  = vshrq_n_u32(theta, 1);
        uint32x4_t odd   = vandq_u32(theta, vdupq_n_u32(1));
        uint32x4_t mask  = vnegq_s32(vreinterpretq_s32_u32(odd));
        /* Wait - vneg on u32 is not valid; use vreinterpret */
        int32x4_t  imask = vnegq_s32(vreinterpretq_s32_u32(odd));
        int32x4_t  d = veorq_s32(vreinterpretq_s32_u32(half),
                                  imask);

        /* Prefix sum of d to get cumulative residuals */
        /* Step 1: add pairs */
        int32x4_t z4  = vdupq_n_s32(0);
        int32x4_t d1  = vaddq_s32(d, vextq_s32(z4, d, 3));
                        /* [d0, d0+d1, d1+d2, d2+d3] */
        /* Step 2: add across 2 */
        int32x4_t d2v = vaddq_s32(d1, vextq_s32(z4, d1, 2));
                        /* [d0, d0+d1, d0+d1+d2, d0+d1+d2+d3] */

        /* Add predictor */
        int32x4_t pv = vaddq_s32(d2v, vdupq_n_s32(pred));

        vst1q_s32(samples + i, pv);

        /* Update scalar predictor to last computed value */
        pred = vgetq_lane_s32(pv, 3);

        (void)mask; /* suppress unused warning */
        (void)half;
        (void)odd;
    }
#endif /* HAVE_NEON */

    /* Scalar tail */
    for (; i < n; i++) {
        int32_t d = ccsds_unmap_residual(residuals[i]);
        samples[i] = pred + d;
        pred = samples[i];
    }

    *predictor = pred;
}

/* -----------------------------------------------------------------------
 * Sample load helpers
 * ----------------------------------------------------------------------- */

void ccsds_load_samples_u8(const uint8_t *src, int32_t *dst, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] = (int32_t)(uint32_t)src[i];
}

void ccsds_load_samples_s8(const int8_t *src, int32_t *dst, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] = (int32_t)src[i];
}

void ccsds_load_samples_u16(const uint16_t *src, int32_t *dst, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] = (int32_t)(uint32_t)src[i];
}

void ccsds_load_samples_s16(const int16_t *src, int32_t *dst, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] = (int32_t)src[i];
}

void ccsds_load_samples_u32(const uint32_t *src, int32_t *dst, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] = (int32_t)src[i];
}

void ccsds_load_samples_s32(const int32_t *src, int32_t *dst, size_t n)
{
    memcpy(dst, src, n * sizeof(int32_t));
}

/* -----------------------------------------------------------------------
 * Sample store helpers
 * ----------------------------------------------------------------------- */

void ccsds_store_samples_u8(const int32_t *src, uint8_t *dst, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] = (uint8_t)(src[i] & 0xFF);
}

void ccsds_store_samples_s8(const int32_t *src, int8_t *dst, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] = (int8_t)(src[i] & 0xFF);
}

void ccsds_store_samples_u16(const int32_t *src, uint16_t *dst, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] = (uint16_t)(src[i] & 0xFFFF);
}

void ccsds_store_samples_s16(const int32_t *src, int16_t *dst, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] = (int16_t)(src[i] & 0xFFFF);
}

void ccsds_store_samples_u32(const int32_t *src, uint32_t *dst, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] = (uint32_t)src[i];
}

void ccsds_store_samples_s32(const int32_t *src, int32_t *dst, size_t n)
{
    memcpy(dst, src, n * sizeof(int32_t));
}
