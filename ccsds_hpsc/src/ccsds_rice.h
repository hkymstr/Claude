/**
 * ccsds_rice.h  –  CCSDS 121.0-B adaptive Rice encoder/decoder (internal)
 *
 * Implements Section 5 of CCSDS 121.0-B-2:
 *
 *   "Adaptive Entropy Coder"
 *
 * Coding model:
 *   - Input is a sequence of non-negative mapped residuals θ[0], θ[1], ...
 *   - Samples are grouped into blocks of J values.
 *   - An IIR accumulator D tracks the running sum of θ values.
 *   - For each block, the split-sample parameter k_s is derived from D.
 *   - Coding options checked in order:
 *       1. Zero-block: if all θ in block == 0 → special compact code
 *       2. Second-extension (optional): if block_sum is very small
 *       3. Split-sample (k_s bits remainder + unary quotient prefix)
 *
 * Accumulator and k_s update rule (derived from CCSDS 121.0-B section 5.4):
 *
 *   D_0      = k_init * J * 64   (initial accumulator)
 *   D_{b+1}  = D_b - (D_b >> 6) + block_sum_b
 *   k_s      = max(0, floor(log2(D / J)) - 6)
 *              clamped to [0, bits_per_sample - 2]
 *
 * The -6 correction accounts for the 64× IIR scaling so that k_s tracks
 * the log2 of the per-sample mean.
 *
 * Rice code format (CCSDS MSB-first convention):
 *   For value θ and parameter k_s:
 *     quotient  q = θ >> k_s
 *     remainder r = θ & ((1 << k_s) - 1)
 *     bitstream = [0 × q] [1] [r as k_s bits, MSB first]
 */

#ifndef CCSDS_RICE_H
#define CCSDS_RICE_H

#include <stdint.h>
#include "ccsds_bitstream.h"

#ifdef __cplusplus
extern "C" {
#endif

/* -----------------------------------------------------------------------
 * Adaptive state
 * ----------------------------------------------------------------------- */

/**
 * Per-segment encoder/decoder state.
 * One instance lives per thread on the HPSC A53 cluster.
 */
typedef struct {
    uint64_t accum;          /**< Running IIR accumulator D */
    int      k_s;            /**< Current split-sample parameter */
    int      bits_per_sample;/**< n: sample bit depth */
    int      block_size;     /**< J: samples per coding block */
    int      use_2nd_ext;    /**< Enable second-extension coding */
    int      restrict_codes; /**< Restrict to FS + split only */
} rice_state_t;

/* -----------------------------------------------------------------------
 * Initialisation
 * ----------------------------------------------------------------------- */

/**
 * Initialise Rice state for a new segment.
 *
 * @param st             State to initialise.
 * @param k_init         Initial k estimate [0, bits_per_sample-1].
 * @param block_size     J.
 * @param bits_per_sample n.
 * @param use_2nd_ext    Enable second-extension option.
 * @param restrict_codes Restrict to FS + split only.
 */
void rice_state_init(rice_state_t *st,
                     int           k_init,
                     int           block_size,
                     int           bits_per_sample,
                     int           use_2nd_ext,
                     int           restrict_codes);

/* -----------------------------------------------------------------------
 * Block encoding
 * ----------------------------------------------------------------------- */

/**
 * Encode one block of J mapped residuals using adaptive Rice coding.
 *
 * The block begins with a "block header" that identifies the coding
 * option selected, followed by the coded sample values.
 *
 * Block header encoding (3-bit prefix):
 *   "000 0…0 1"  Zero-block code: the block header is a single fundamental-
 *                sequence code for the value 0, which is just the bit "1".
 *                Preceded by k_s zero bits as the FS prefix for k_s=0.
 *                Actually: for zero blocks, we write 0 × k_s then a 1 bit.
 *   Split-sample: write k_s to identify the option, then per-sample Rice codes.
 *   Second-ext:   header "00" then second-extension coded pairs.
 *
 * Simplified header scheme used here (CCSDS 121.0-B section 5.2):
 *   Zero block:        write "1" (fundamental-sequence 0)  ← when k_s=0
 *                      OR write k_s zeros + "1" + all-zero remainder per sample
 *   Second extension:  write "0 0" header
 *   Split k_s ≥ 1:    write k_s as a 5-bit header, then Rice codes
 *
 * For simplicity and correctness we use the following wire format:
 *
 *   OPTION BYTE (1 byte per block):
 *     bits [7:5] = coding option:  000=zero-block, 001=second-ext,
 *                                  010..111 = k_s value (split-sample)
 *     bits [4:0] = reserved (0)
 *
 *   Then the sample data bits immediately follow (no byte-alignment).
 *
 * @param st        Rice state (updated in place).
 * @param residuals J residuals for this block.
 * @param bsw       Bit-stream writer.
 * @param is_ref    If non-zero, residuals[0] is a raw n-bit reference
 *                  sample and is written as-is before the block.
 */
void rice_encode_block(rice_state_t *st,
                        const uint32_t *residuals,
                        bsw_t          *bsw,
                        int             is_ref);

/**
 * Decode one block of J residuals from the bit stream.
 *
 * @param st        Rice state (updated in place).
 * @param residuals Output J residuals.
 * @param bsr       Bit-stream reader.
 * @param is_ref    If non-zero, first residual is a raw n-bit reference.
 * @return          0 on success, -1 on stream error / corruption.
 */
int rice_decode_block(rice_state_t *st,
                       uint32_t     *residuals,
                       bsr_t        *bsr,
                       int           is_ref);

/* -----------------------------------------------------------------------
 * Inline helpers exposed for testing
 * ----------------------------------------------------------------------- */

/**
 * Compute k_s from the current accumulator.
 *
 * k_s = max(0, floor(log2(D / J)) - 6)
 *     = max(0, floor(log2(D)) - floor(log2(J)) - 6)
 */
static inline int rice_compute_ks(uint64_t accum, int J, int max_k)
{
    if (accum == 0) return 0;

    /* Integer log2: position of the highest set bit */
    int log2_D = 63 - __builtin_clzll(accum);
    int log2_J = 31 - __builtin_clz((unsigned int)J);

    int k = log2_D - log2_J - 6;
    if (k < 0) k = 0;
    if (k > max_k) k = max_k;
    return k;
}

/**
 * Update accumulator after a block with given block_sum.
 *
 *   D_new = D - (D >> 6) + block_sum
 *         = D * (63/64) + block_sum       (IIR low-pass)
 */
static inline void rice_update_accum(rice_state_t *st, uint64_t block_sum)
{
    st->accum = st->accum - (st->accum >> 6) + block_sum;
}

#ifdef __cplusplus
}
#endif

#endif /* CCSDS_RICE_H */
