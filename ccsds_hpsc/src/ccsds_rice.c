/**
 * ccsds_rice.c  –  CCSDS 121.0-B adaptive Rice encoder/decoder
 *
 * Coding option wire format (used in this implementation):
 *
 *   For each block of J residuals the encoder writes:
 *
 *   1. A 5-bit "option code" (CODE):
 *        CODE = 0        → zero-block  (all residuals are 0)
 *        CODE = 1        → second-extension option
 *        CODE = 2..30    → split-sample with k_s = CODE - 1  (k_s = 1..29)
 *        CODE = 31       → split-sample with k_s = 0 (fundamental sequence)
 *
 *      This is written as 5 bits MSB-first into the bitstream immediately
 *      before the sample data for each block.
 *
 *   2. Reference sample (raw n bits) if is_ref == 1.
 *
 *   3. Sample data bits:
 *        Zero-block:      nothing (no sample bits)
 *        Second-ext:      J/2 second-extension codes
 *        Split k_s:       J Rice codes (quotient 0s, 1, k_s-bit remainder)
 *
 * The 5-bit option header keeps the stream self-describing and allows the
 * decoder to resync at each block boundary, which is important for the
 * parallel per-segment decompression used on the HPSC.
 */

#include "ccsds_rice.h"
#include "ccsds_bitstream.h"
#include <stdint.h>
#include <string.h>

/* Maximum unary run we will read before declaring corruption */
#define MAX_UNARY_BITS  65536U

/* Option codes */
#define OPT_ZERO_BLOCK   0u
#define OPT_SECOND_EXT   1u
#define OPT_SPLIT_BASE   2u   /* k_s = code - OPT_SPLIT_BASE,  code >= 2 */
#define OPT_FS           31u  /* k_s = 0, fundamental sequence */

/* -----------------------------------------------------------------------
 * Initialisation
 * ----------------------------------------------------------------------- */

void rice_state_init(rice_state_t *st,
                     int           k_init,
                     int           block_size,
                     int           bits_per_sample,
                     int           use_2nd_ext,
                     int           restrict_codes)
{
    st->bits_per_sample = bits_per_sample;
    st->block_size      = block_size;
    st->use_2nd_ext     = use_2nd_ext;
    st->restrict_codes  = restrict_codes;

    /* Initialise accumulator so that k_s = k_init at the first block.
     *
     * We need: floor(log2(D / J)) - 6 = k_init
     *   → log2(D / J) = k_init + 6
     *   → D = J * 2^(k_init + 6)
     */
    st->accum = (uint64_t)block_size << (k_init + 6);
    st->k_s   = k_init;
}

/* -----------------------------------------------------------------------
 * Second-extension helpers
 * ----------------------------------------------------------------------- */

/*
 * Second-extension coding (CCSDS 121.0-B Section 5.2.4):
 *
 * Maps a PAIR (θ_a, θ_b) to a single non-negative integer z via:
 *
 *   z = ((θ_a + θ_b) * (θ_a + θ_b + 1)) / 2 + θ_b
 *
 * Then z is coded as a fundamental sequence: z zero-bits followed by "1".
 *
 * Condition for using second extension: z must be small (the block
 * has a very low mean), specifically when block_sum <= J/2.
 */

static inline uint64_t second_ext_map(uint32_t a, uint32_t b)
{
    uint64_t s = (uint64_t)a + b;
    return s * (s + 1) / 2 + b;
}

static void second_ext_unmap(uint64_t z, uint32_t *a, uint32_t *b)
{
    /* Invert:  z = s*(s+1)/2 + b,  where s = a + b.
     * Find s = floor((-1 + sqrt(1 + 8z)) / 2) */
    uint64_t s = 0;
    /* Newton's method for integer sqrt */
    if (z > 0) {
        uint64_t est = (uint64_t)((-1.0 + __builtin_sqrt((double)(1 + 8 * z))) / 2.0);
        /* Clamp */
        while (est * (est + 1) / 2 > z) est--;
        while ((est + 1) * (est + 2) / 2 <= z) est++;
        s = est;
    }
    *b = (uint32_t)(z - s * (s + 1) / 2);
    *a = (uint32_t)(s - *b);
}

/* -----------------------------------------------------------------------
 * Encode
 * ----------------------------------------------------------------------- */

void rice_encode_block(rice_state_t   *st,
                        const uint32_t *residuals,
                        bsw_t          *bsw,
                        int             is_ref)
{
    const int J  = st->block_size;
    const int n  = st->bits_per_sample;
    int       k  = st->k_s;

    /* --- Write raw reference sample if requested --- */
    if (is_ref) {
        bsw_write(bsw, residuals[0], n);
    }

    /* --- Compute block statistics --- */
    uint64_t block_sum = 0;
    int      all_zero  = 1;
    for (int i = 0; i < J; i++) {
        block_sum += residuals[i];
        if (residuals[i]) all_zero = 0;
    }

    /* --- Select and write coding option --- */

    if (all_zero && !st->restrict_codes) {
        /* Zero-block: option code 0 (5 bits), no sample data */
        bsw_write(bsw, OPT_ZERO_BLOCK, 5);

    } else if (st->use_2nd_ext && !st->restrict_codes &&
               (J % 2 == 0) && (block_sum <= (uint64_t)(J / 2))) {
        /* Second-extension: option code 1, then J/2 FS codes */
        bsw_write(bsw, OPT_SECOND_EXT, 5);
        for (int i = 0; i < J; i += 2) {
            uint64_t z = second_ext_map(residuals[i], residuals[i + 1]);
            /* Write unary: z zeros then a 1 */
            if (z > 0) bsw_write_repeat(bsw, 0, (uint32_t)z);
            bsw_write1(bsw, 1);
        }

    } else {
        /* Split-sample (or fundamental sequence when k=0) */
        uint32_t code;
        if (k == 0) {
            code = OPT_FS;
        } else {
            code = OPT_SPLIT_BASE + (uint32_t)(k - 1);
            /* k_s = code - OPT_SPLIT_BASE + 1  →  code = k + OPT_SPLIT_BASE - 1 */
            /* Rewrite: code = k + 1, k_s = code - 1 = k ✓ */
            /* Simpler: code = k + 1 */
            code = (uint32_t)(k + 1);
        }
        bsw_write(bsw, code, 5);

        /* Write J Rice codes */
        uint32_t rem_mask = (k > 0) ? ((1U << k) - 1U) : 0U;
        for (int i = 0; i < J; i++) {
            uint32_t q = residuals[i] >> k;
            uint32_t r = residuals[i] & rem_mask;
            /* Unary prefix: q zeros then 1 */
            if (q > 0) bsw_write_repeat(bsw, 0, q);
            bsw_write1(bsw, 1);
            /* Remainder (k bits) */
            if (k > 0) bsw_write(bsw, r, k);
        }
    }

    /* --- Update accumulator and k_s --- */
    rice_update_accum(st, block_sum);
    int max_k = n - 2;
    if (max_k < 0) max_k = 0;
    st->k_s = rice_compute_ks(st->accum, J, max_k);
}

/* -----------------------------------------------------------------------
 * Decode
 * ----------------------------------------------------------------------- */

int rice_decode_block(rice_state_t *st,
                       uint32_t     *residuals,
                       bsr_t        *bsr,
                       int           is_ref)
{
    const int J = st->block_size;
    const int n = st->bits_per_sample;
    int       k = st->k_s;

    /* --- Read raw reference sample if requested --- */
    if (is_ref) {
        if (bsr->eof) return -1;
        residuals[0] = bsr_read(bsr, n);
    }

    /* --- Read 5-bit option code --- */
    if (bsr->bits < 5) bsr_refill(bsr);
    if (bsr->eof) return -1;
    uint32_t code = bsr_read(bsr, 5);

    uint64_t block_sum = 0;

    if (code == OPT_ZERO_BLOCK) {
        /* Zero block: all residuals are 0 */
        for (int i = 0; i < J; i++) residuals[i] = 0;

    } else if (code == OPT_SECOND_EXT) {
        /* Second-extension: read J/2 unary values and unmap pairs */
        for (int i = 0; i < J; i += 2) {
            uint64_t z = bsr_read_unary(bsr, 0, MAX_UNARY_BITS);
            if (bsr->eof) return -1;
            uint32_t a, b;
            second_ext_unmap(z, &a, &b);
            residuals[i]     = a;
            residuals[i + 1] = b;
            block_sum += a + b;
        }

    } else {
        /* Split-sample: recover k_s from code */
        int k_dec;
        if (code == OPT_FS) {
            k_dec = 0;
        } else {
            k_dec = (int)code - 1;  /* k_s = code - 1 */
        }
        /* Silently clamp to valid range */
        if (k_dec < 0) k_dec = 0;
        if (k_dec > n - 2) k_dec = n - 2;
        if (k_dec < 0) k_dec = 0;

        uint32_t rem_mask = (k_dec > 0) ? ((1U << k_dec) - 1U) : 0U;
        for (int i = 0; i < J; i++) {
            /* Read unary quotient: count zeros before the terminating 1 */
            uint32_t q = bsr_read_unary(bsr, 0, MAX_UNARY_BITS);
            if (bsr->eof && i < J - 1) return -1;
            /* Read k_dec-bit remainder */
            uint32_t r = (k_dec > 0) ? bsr_read(bsr, k_dec) : 0u;
            residuals[i] = (q << k_dec) | (r & rem_mask);
            block_sum += residuals[i];
        }
        (void)k; /* k_s from state not used for decode option — code carries it */
    }

    /* --- Update accumulator and k_s --- */
    rice_update_accum(st, block_sum);
    int max_k = n - 2;
    if (max_k < 0) max_k = 0;
    st->k_s = rice_compute_ks(st->accum, J, max_k);

    return 0;
}
