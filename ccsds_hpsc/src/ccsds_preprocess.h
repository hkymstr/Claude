/**
 * ccsds_preprocess.h  –  CCSDS 121.0-B sample preprocessing
 *
 * Section 4 of the standard defines the "pre-processing" step that
 * converts raw integer samples into non-negative "mapped residuals"
 * suitable for Rice coding:
 *
 *   1. Compute prediction residual d_i = x_i - x_{i-1}
 *      (x_{ref} is the raw reference sample at interval boundaries)
 *
 *   2. Map signed residuals to non-negative integers:
 *        θ_i = 2 * d_i          if d_i >= 0
 *        θ_i = -2 * d_i - 1    if d_i <  0
 *
 *   Equivalently:
 *        θ_i = 2*d_i   if d_i >= 0   (even)
 *        θ_i = -2*d_i - 1            (odd)
 *
 *   The inverse mapping (for the decoder) is:
 *        d_i = θ_i / 2           if θ_i is even
 *        d_i = -(θ_i + 1) / 2   if θ_i is odd
 *
 * For the first sample in a reference interval, the raw sample value
 * is transmitted as n unsigned bits; no residual is computed.
 *
 * This module provides scalar and (on aarch64) NEON-vectorised
 * versions of the preprocessing loops.
 */

#ifndef CCSDS_PREPROCESS_H
#define CCSDS_PREPROCESS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -----------------------------------------------------------------------
 * Scalar inline helpers
 * ----------------------------------------------------------------------- */

/**
 * Map a signed difference to a non-negative residual.
 *   d >= 0  →  2*d
 *   d <  0  →  -2*d - 1
 */
static inline uint32_t ccsds_map_residual(int32_t d)
{
    /* Branchless version: if d >= 0 → 2d, else -2d-1 = ~(2d)
     * Cast to uint32_t before shifting to avoid UB on negative values. */
    uint32_t ud   = (uint32_t)d << 1;
    uint32_t mask = (uint32_t)(d >> 31);  /* all-ones if negative, 0 otherwise */
    return ud ^ mask;                      /* XOR with mask: flips bits when negative */
}

/**
 * Unmap a non-negative residual back to a signed difference.
 *   θ even  →  θ/2
 *   θ odd   →  -(θ+1)/2
 */
static inline int32_t ccsds_unmap_residual(uint32_t theta)
{
    /* if even: theta/2; if odd: ~(theta/2) (same as -(theta+1)/2 in two's complement) */
    uint32_t half = theta >> 1;
    uint32_t mask = -(theta & 1u);  /* 0xFFFFFFFF if odd, 0 if even */
    return (int32_t)(half ^ mask);
}

/* -----------------------------------------------------------------------
 * Batch preprocessing  (scalar, portable)
 * ----------------------------------------------------------------------- */

/**
 * Forward preprocessing: convert a block of J samples to J residuals.
 *
 * @param samples         Input samples (int32_t, already sign-extended to 32 bits).
 * @param residuals       Output non-negative residuals (uint32_t).
 * @param n               Number of samples to process.
 * @param predictor       Pointer to the running predictor (previous sample value).
 *                        Updated in place: *predictor = samples[n-1] after the call.
 * @param is_ref_start    If non-zero, the FIRST sample in this batch is a reference
 *                        sample and should be output raw (residual = raw unsigned value).
 * @param bits_per_sample Sample bit depth; used to mask the reference sample to its
 *                        proper n-bit unsigned representation.
 */
void ccsds_preprocess_block(const int32_t *samples,
                             uint32_t      *residuals,
                             int            n,
                             int32_t       *predictor,
                             int            is_ref_start,
                             int            bits_per_sample);

/**
 * Inverse preprocessing: convert residuals back to samples.
 *
 * @param residuals    Input residuals (uint32_t).
 * @param samples      Output samples (int32_t).
 * @param n            Number of samples.
 * @param predictor    Running predictor; updated in place.
 * @param is_ref_start If non-zero, the first residual is a raw reference sample.
 * @param bits_per_sample  n bits; used to sign-extend the raw reference sample.
 */
void ccsds_postprocess_block(const uint32_t *residuals,
                              int32_t        *samples,
                              int             n,
                              int32_t        *predictor,
                              int             is_ref_start,
                              int             bits_per_sample);

/* -----------------------------------------------------------------------
 * Sample type conversion helpers
 * ----------------------------------------------------------------------- */

/** Read `n` samples of the given byte width from `src` into `dst` (int32_t array). */
void ccsds_load_samples_u8  (const uint8_t  *src, int32_t *dst, size_t n);
void ccsds_load_samples_s8  (const int8_t   *src, int32_t *dst, size_t n);
void ccsds_load_samples_u16 (const uint16_t *src, int32_t *dst, size_t n);
void ccsds_load_samples_s16 (const int16_t  *src, int32_t *dst, size_t n);
void ccsds_load_samples_u32 (const uint32_t *src, int32_t *dst, size_t n);
void ccsds_load_samples_s32 (const int32_t  *src, int32_t *dst, size_t n);

/** Write `n` int32_t samples back to the given output type array. */
void ccsds_store_samples_u8  (const int32_t *src, uint8_t  *dst, size_t n);
void ccsds_store_samples_s8  (const int32_t *src, int8_t   *dst, size_t n);
void ccsds_store_samples_u16 (const int32_t *src, uint16_t *dst, size_t n);
void ccsds_store_samples_s16 (const int32_t *src, int16_t  *dst, size_t n);
void ccsds_store_samples_u32 (const int32_t *src, uint32_t *dst, size_t n);
void ccsds_store_samples_s32 (const int32_t *src, int32_t  *dst, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* CCSDS_PREPROCESS_H */
