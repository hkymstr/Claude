/**
 * ccsds_compress.h
 *
 * CCSDS 121.0-B-2 Lossless Data Compression
 * Optimized for NASA HPSC processor (ARM Cortex-A53 8-core cluster)
 *
 * Standard reference: CCSDS 121.0-B-2 "Lossless Data Compression"
 * Blue Book, November 2012.
 *
 * Features:
 *   - Full CCSDS 121.0-B adaptive Rice (split-sample) encoding
 *   - Zero-block optimization
 *   - Second-extension (D-2) optional coding
 *   - Multi-threaded compression across up to 8 HPSC A53 cores
 *   - NEON SIMD-accelerated preprocessing (aarch64)
 *   - 8-bit, 16-bit, and 32-bit signed/unsigned sample support
 */

#ifndef CCSDS_COMPRESS_H
#define CCSDS_COMPRESS_H

#include <stdint.h>
#include <stddef.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -----------------------------------------------------------------------
 * HPSC hardware constants
 * ----------------------------------------------------------------------- */

/** Number of Cortex-A53 cores in the HPSC high-performance cluster */
#define HPSC_A53_CORE_COUNT      8
/** L1 cache line size (bytes) on Cortex-A53 */
#define HPSC_CACHE_LINE_BYTES    64
/** Preferred SIMD vector width (NEON 128-bit) */
#define HPSC_NEON_VECTOR_BYTES   16

/* -----------------------------------------------------------------------
 * CCSDS 121.0-B standard constants
 * ----------------------------------------------------------------------- */

/** Supported block sizes J (samples per adaptive coding block) */
#define CCSDS_BLOCK_SIZE_8    8
#define CCSDS_BLOCK_SIZE_16   16
#define CCSDS_BLOCK_SIZE_32   32
#define CCSDS_BLOCK_SIZE_64   64

/** Default block size */
#define CCSDS_DEFAULT_BLOCK_SIZE    16

/**
 * Reference interval r (blocks between raw reference samples).
 * A value of 1 means every block starts with a raw sample.
 * Maximum value per standard: 4096.
 */
#define CCSDS_DEFAULT_REF_INTERVAL  4096
#define CCSDS_MAX_REF_INTERVAL      4096

/** Supported sample bit depths */
#define CCSDS_MIN_BITS_PER_SAMPLE   1
#define CCSDS_MAX_BITS_PER_SAMPLE   32
#define CCSDS_DEFAULT_BITS_PER_SAMPLE 16

/** Initial adaptive k estimate (0-based; must be < bits_per_sample) */
#define CCSDS_DEFAULT_K_INIT        3

/** Maximum adaptive k (split-sample parameter upper bound) */
#define CCSDS_MAX_K_BOUND           (CCSDS_MAX_BITS_PER_SAMPLE - 2)

/* -----------------------------------------------------------------------
 * Error codes
 * ----------------------------------------------------------------------- */

#define CCSDS_OK                 0
#define CCSDS_ERR_PARAM         -1   /**< Invalid parameter */
#define CCSDS_ERR_NOMEM         -2   /**< Memory allocation failed */
#define CCSDS_ERR_BUF_OVERFLOW  -3   /**< Output buffer too small */
#define CCSDS_ERR_CORRUPT       -4   /**< Corrupted compressed data */
#define CCSDS_ERR_UNSUPPORTED   -5   /**< Unsupported feature/option */

/* -----------------------------------------------------------------------
 * Types
 * ----------------------------------------------------------------------- */

/** Sample data type selector */
typedef enum {
    CCSDS_SAMPLE_UINT8  = 0,  /**< 8-bit unsigned */
    CCSDS_SAMPLE_INT8   = 1,  /**< 8-bit signed   */
    CCSDS_SAMPLE_UINT16 = 2,  /**< 16-bit unsigned (big-endian in stream) */
    CCSDS_SAMPLE_INT16  = 3,  /**< 16-bit signed   */
    CCSDS_SAMPLE_UINT32 = 4,  /**< 32-bit unsigned */
    CCSDS_SAMPLE_INT32  = 5,  /**< 32-bit signed   */
} ccsds_sample_type_t;

/**
 * Compression / decompression parameters.
 * Caller fills this struct, then passes it to ccsds_create().
 */
typedef struct {
    /** Block size J: one of 8, 16, 32, 64  (default: 16) */
    int block_size;

    /**
     * Reference interval r (blocks between raw reference samples).
     * Range [1, 4096].  Smaller values improve random-access and
     * error resilience at the cost of slight compression loss.
     */
    int ref_interval;

    /** Bits per sample n [1, 32] (default: 16) */
    int bits_per_sample;

    /** Input sample type (determines byte width and sign extension) */
    ccsds_sample_type_t sample_type;

    /**
     * Number of HPSC A53 cores to use [1, 8].
     * 0 → auto-detect (use all available cores, up to HPSC_A53_CORE_COUNT).
     */
    int num_threads;

    /**
     * Initial adaptive coding parameter k_init [0, bits_per_sample-1].
     * Governs starting point of the adaptive predictor.
     * Default: CCSDS_DEFAULT_K_INIT (3).
     */
    int k_init;

    /**
     * Enable second-extension (D-2) coding.
     * When 1, pairs of mapped values may be coded more efficiently
     * for near-zero data streams (typical in image residuals).
     */
    int use_second_extension;

    /**
     * Restrict coding options (flag).
     * When 1, only fundamental-sequence and split-sample codes are
     * used (no zero-block or second-extension); simplifies decoder.
     */
    int restrict_codes;
} ccsds_params_t;

/**
 * Opaque compression context.
 * Holds preallocated thread pools, scratch buffers, and parameters.
 */
typedef struct ccsds_ctx ccsds_ctx_t;

/* -----------------------------------------------------------------------
 * API
 * ----------------------------------------------------------------------- */

/**
 * Fill *params with recommended defaults for HPSC operation.
 * Always call this before customising parameters to ensure all fields
 * have valid values.
 */
void ccsds_default_params(ccsds_params_t *params);

/**
 * Create a compression context.
 *
 * @param params  Compression parameters (copied internally).
 * @return        Heap-allocated context, or NULL on error.
 */
ccsds_ctx_t *ccsds_create(const ccsds_params_t *params);

/**
 * Destroy a context and release all resources.
 */
void ccsds_destroy(ccsds_ctx_t *ctx);

/**
 * Compress raw samples.
 *
 * The input is interpreted as a flat array of samples whose type and
 * bit depth are specified in the context parameters.
 *
 * The output format is a self-describing binary stream:
 *   - 16-byte file header (magic, version, params, sample count)
 *   - Per-segment headers (for parallel decompression)
 *   - CCSDS 121.0-B coded bitstream per segment
 *
 * @param ctx           Compression context.
 * @param samples       Pointer to raw sample array.
 * @param num_samples   Number of samples (not bytes).
 * @param out_buf       Destination buffer.
 * @param out_buf_size  Size of destination buffer in bytes.
 *                      A safe upper bound is: num_samples * bytes_per_sample * 2 + 256.
 * @return              Bytes written on success, negative CCSDS_ERR_* on failure.
 */
ssize_t ccsds_compress(ccsds_ctx_t  *ctx,
                       const void   *samples,
                       size_t        num_samples,
                       void         *out_buf,
                       size_t        out_buf_size);

/**
 * Decompress a stream produced by ccsds_compress().
 *
 * Decompression is also parallelised: each segment is decoded by a
 * separate thread, matching the compression thread count stored in
 * the stream header.
 *
 * @param ctx          Context (parameters must match compression params).
 * @param in_buf       Compressed data.
 * @param in_size      Compressed data size in bytes.
 * @param samples      Destination sample buffer.
 * @param max_samples  Capacity of destination buffer in samples.
 * @return             Samples written on success, negative CCSDS_ERR_* on failure.
 */
ssize_t ccsds_decompress(ccsds_ctx_t *ctx,
                         const void  *in_buf,
                         size_t       in_size,
                         void        *samples,
                         size_t       max_samples);

/**
 * Return a human-readable description of a CCSDS_ERR_* code.
 */
const char *ccsds_error_string(int err);

/**
 * Return the maximum compressed size for num_samples input samples
 * given context params.  Use this to size your output buffer.
 */
size_t ccsds_max_compressed_size(const ccsds_params_t *params,
                                 size_t                num_samples);

#ifdef __cplusplus
}
#endif

#endif /* CCSDS_COMPRESS_H */
