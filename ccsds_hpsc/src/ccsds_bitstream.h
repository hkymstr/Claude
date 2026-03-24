/**
 * ccsds_bitstream.h  –  Internal bit-level I/O for CCSDS 121.0-B
 *
 * The CCSDS standard packs variable-length codes MSB-first into a byte
 * stream.  This module provides:
 *   - A write-side bit buffer (bsw_t) for the encoder
 *   - A read-side bit buffer  (bsr_t) for the decoder
 *
 * All routines are declared static inline for zero-call-overhead in
 * tight encoding/decoding loops.
 */

#ifndef CCSDS_BITSTREAM_H
#define CCSDS_BITSTREAM_H

#include <stdint.h>
#include <stddef.h>
#include <sys/types.h>
#include <assert.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -----------------------------------------------------------------------
 * Write-side bit buffer
 * ----------------------------------------------------------------------- */

/**
 * Bit-stream writer.
 *
 * Bits are accumulated in a 64-bit register (MSB first) and flushed
 * to the output byte array in complete 8-byte (64-bit) words whenever
 * 64 bits have accumulated.  A final partial flush writes remaining
 * bits left-aligned in the last byte(s).
 */
typedef struct {
    uint8_t  *buf;       /**< Output buffer base */
    size_t    cap;       /**< Output buffer capacity (bytes) */
    size_t    pos;       /**< Current write position (bytes) */
    uint64_t  accum;     /**< Bit accumulator (MSB = next bit to write) */
    int       bits;      /**< Number of valid bits in accum (0-63) */
    int       overflow;  /**< Set to 1 if buffer was exhausted */
} bsw_t;

/** Initialise a bit-stream writer over an existing byte buffer. */
static inline void bsw_init(bsw_t *w, void *buf, size_t cap)
{
    w->buf      = (uint8_t *)buf;
    w->cap      = cap;
    w->pos      = 0;
    w->accum    = 0;
    w->bits     = 0;
    w->overflow = 0;
}

/**
 * Flush as many complete bytes as possible from the accumulator.
 * Called automatically by bsw_write; also call before reading w->pos.
 */
static inline void bsw_flush_bytes(bsw_t *w)
{
    while (w->bits >= 8) {
        if (w->pos >= w->cap) {
            w->overflow = 1;
            return;
        }
        w->bits -= 8;
        w->buf[w->pos++] = (uint8_t)(w->accum >> w->bits);
        /* Clear the byte we just wrote */
        w->accum &= (w->bits == 64) ? UINT64_MAX : ((1ULL << w->bits) - 1ULL);
    }
}

/**
 * Write n bits (1-32) from value v, MSB first.
 * Only the lowest n bits of v are used.
 */
static inline void bsw_write(bsw_t *w, uint32_t v, int n)
{
    assert(n >= 1 && n <= 32);
    /* Mask to n bits */
    uint64_t bits = (uint64_t)v & ((n < 32) ? ((1ULL << n) - 1ULL) : 0xFFFFFFFFULL);
    w->accum = (w->accum << n) | bits;
    w->bits += n;
    bsw_flush_bytes(w);
}

/**
 * Write a single bit.
 */
static inline void bsw_write1(bsw_t *w, int bit)
{
    w->accum = (w->accum << 1) | (bit & 1);
    w->bits++;
    if (w->bits == 8) bsw_flush_bytes(w);
}

/**
 * Write `count` copies of bit value `bit` (0 or 1).
 * Used for the unary quotient prefix in Rice coding.
 */
static inline void bsw_write_repeat(bsw_t *w, int bit, uint32_t count)
{
    /* Fast path: fill 32-bit words at a time */
    while (count >= 32) {
        bsw_write(w, bit ? 0xFFFFFFFFU : 0U, 32);
        count -= 32;
    }
    if (count > 0) {
        uint32_t mask = bit ? ((count < 32) ? ((1U << count) - 1U) : 0xFFFFFFFFU) : 0U;
        bsw_write(w, mask, (int)count);
    }
}

/**
 * Flush remaining bits (partial byte) to the output, padding with
 * trailing 0-bits to a byte boundary.
 * Returns total bytes written, or -1 on overflow.
 */
static inline ssize_t bsw_close(bsw_t *w)
{
    if (w->overflow) return -1;
    if (w->bits > 0) {
        /* Reduce to a partial byte: flush complete bytes first */
        bsw_flush_bytes(w);
        /* Pad remaining bits (< 8) to a full byte */
        if (w->bits > 0 && w->bits < 8) {
            int pad = 8 - w->bits;
            w->accum <<= pad;    /* pad is always positive here */
            w->bits = 8;
            bsw_flush_bytes(w);
        }
    }
    if (w->overflow) return -1;
    return (ssize_t)w->pos;
}

/** Total bytes committed so far (only accurate after bsw_flush_bytes). */
static inline size_t bsw_bytes_written(const bsw_t *w)
{
    return w->pos + (size_t)((w->bits + 7) / 8);
}

/* -----------------------------------------------------------------------
 * Read-side bit buffer
 * ----------------------------------------------------------------------- */

/**
 * Bit-stream reader.
 *
 * Loads bytes from the input buffer into a 64-bit accumulator and
 * returns bits MSB-first.
 */
typedef struct {
    const uint8_t *buf;   /**< Input buffer base */
    size_t         size;  /**< Input buffer size (bytes) */
    size_t         pos;   /**< Current read position (bytes) */
    uint64_t       accum; /**< Bit accumulator */
    int            bits;  /**< Valid bits in accum */
    int            eof;   /**< Set to 1 when buffer exhausted */
} bsr_t;

/** Initialise a bit-stream reader. */
static inline void bsr_init(bsr_t *r, const void *buf, size_t size)
{
    r->buf   = (const uint8_t *)buf;
    r->size  = size;
    r->pos   = 0;
    r->accum = 0;
    r->bits  = 0;
    r->eof   = 0;
}

/** Refill the accumulator from the byte stream. */
static inline void bsr_refill(bsr_t *r)
{
    while (r->bits <= 56 && r->pos < r->size) {
        r->accum = (r->accum << 8) | r->buf[r->pos++];
        r->bits += 8;
    }
    if (r->bits == 0) r->eof = 1;
}

/**
 * Peek at the top n bits (1-32) without consuming them.
 */
static inline uint32_t bsr_peek(bsr_t *r, int n)
{
    if (r->bits < n) bsr_refill(r);
    return (uint32_t)(r->accum >> (r->bits - n)) & ((n < 32) ? ((1U << n) - 1U) : 0xFFFFFFFFU);
}

/**
 * Read n bits (1-32) and advance the stream.
 */
static inline uint32_t bsr_read(bsr_t *r, int n)
{
    uint32_t v = bsr_peek(r, n);
    r->bits -= n;
    r->accum &= (r->bits < 64) ? ((1ULL << r->bits) - 1ULL) : UINT64_MAX;
    return v;
}

/**
 * Read a single bit.
 */
static inline int bsr_read1(bsr_t *r)
{
    return (int)bsr_read(r, 1);
}

/**
 * Count consecutive leading bits equal to `bit` and consume them.
 * Also consume the terminating opposite bit.
 * Returns the count (the quotient in a unary-coded Rice value).
 * Caps at max_bits to guard against corrupted streams.
 */
static inline uint32_t bsr_read_unary(bsr_t *r, int bit, uint32_t max_bits)
{
    uint32_t count = 0;
    while (count < max_bits) {
        if (r->bits < 1) bsr_refill(r);
        if (r->eof) break;
        int b = (int)(r->accum >> (r->bits - 1)) & 1;
        r->bits--;
        r->accum &= (r->bits < 64) ? ((1ULL << r->bits) - 1ULL) : UINT64_MAX;
        if (b != bit) break;  /* terminator found */
        count++;
    }
    return count;
}

#ifdef __cplusplus
}
#endif

#endif /* CCSDS_BITSTREAM_H */
