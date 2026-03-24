/**
 * ccsds_compress.c  –  Main CCSDS 121.0-B API + parallel orchestration
 *
 * Architecture overview:
 *
 *   ccsds_compress()
 *     ├── divide input into num_threads segments
 *     │       (each segment ≥ 1 reference interval, aligned to J-sample boundary)
 *     ├── spawn num_threads-1 worker pthreads
 *     │       (main thread handles segment 0)
 *     ├── each thread calls segment_compress()
 *     │       ├── load samples → int32_t
 *     │       ├── loop over reference intervals
 *     │       │     ├── loop over blocks of J samples
 *     │       │     │     ├── ccsds_preprocess_block()
 *     │       │     │     └── rice_encode_block()
 *     │       │     └── (reference sample written inside rice_encode_block)
 *     │       └── return compressed bytes via thread_arg
 *     ├── join threads
 *     └── serialise file header + segment table + segment payloads
 *
 *   ccsds_decompress() mirrors the above symmetrically.
 *
 * File (wire) format:
 *
 *   Offset  Size  Field
 *   ------  ----  -----
 *        0     4  magic        = 0x43435344  "CCSD"
 *        4     4  version      = 1
 *        8     4  num_samples  (uint32_t, little-endian)
 *       12     4  params_word  (packed: see encode_params_word())
 *       16     4  num_segments (uint32_t)
 *       20  8*S   segment_sample_start[S]  (uint64_t each)
 *       20+8S  4*S  segment_byte_size[S]   (uint32_t each)
 *      HDR   ...  segment payloads concatenated
 *
 * where S = num_segments, HDR = 20 + 8*S + 4*S bytes.
 *
 * All multi-byte integers are little-endian.
 */

#include "../include/ccsds_compress.h"
#include "ccsds_bitstream.h"
#include "ccsds_preprocess.h"
#include "ccsds_rice.h"

#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>

/* -----------------------------------------------------------------------
 * Internal constants
 * ----------------------------------------------------------------------- */

#define MAGIC_WORD       UINT32_C(0x43435344)   /* "CCSD" */
#define FORMAT_VERSION   UINT32_C(1)

/* Maximum coded block: worst case all samples require max bits.
 * 5 (option header) + J * (bits_per_sample + 32 + 1) bits per block.
 * We round up to a generous per-block budget. */
#define MAX_CODED_BITS_PER_SAMPLE(n)  ((n) + 34u)

/* -----------------------------------------------------------------------
 * Context
 * ----------------------------------------------------------------------- */

struct ccsds_ctx {
    ccsds_params_t params;
    int            num_threads;   /* actual thread count (1..8) */
};

/* -----------------------------------------------------------------------
 * Little-endian helpers
 * ----------------------------------------------------------------------- */

static inline void write_u32_le(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v);
    p[1] = (uint8_t)(v >>  8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static inline uint32_t read_u32_le(const uint8_t *p)
{
    return (uint32_t)p[0]
         | ((uint32_t)p[1] <<  8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline void write_u64_le(uint8_t *p, uint64_t v)
{
    write_u32_le(p,     (uint32_t)(v));
    write_u32_le(p + 4, (uint32_t)(v >> 32));
}

static inline uint64_t read_u64_le(const uint8_t *p)
{
    return (uint64_t)read_u32_le(p)
         | ((uint64_t)read_u32_le(p + 4) << 32);
}

/* -----------------------------------------------------------------------
 * params_word packing
 *
 * Bits [4:0]   = bits_per_sample - 1   (0..31)
 * Bits [7:5]   = log2(block_size / 8)  (0..3 → J=8,16,32,64)
 * Bits [19:8]  = ref_interval - 1      (0..4095)
 * Bits [23:20] = sample_type           (0..5)
 * Bits [24]    = use_second_extension
 * Bits [25]    = restrict_codes
 * Bits [29:26] = k_init                (0..15)
 * Bits [31:30] = reserved
 * ----------------------------------------------------------------------- */

static uint32_t encode_params_word(const ccsds_params_t *p)
{
    int log2_J = 0;
    int J = p->block_size;
    while (J > 8) { J >>= 1; log2_J++; }

    uint32_t w = 0;
    w |= (uint32_t)(p->bits_per_sample - 1) & 0x1Fu;
    w |= (uint32_t)(log2_J & 0x3u) << 5;
    w |= (uint32_t)((p->ref_interval - 1) & 0xFFFu) << 8;
    w |= (uint32_t)(p->sample_type & 0xFu) << 20;
    w |= (uint32_t)(p->use_second_extension ? 1u : 0u) << 24;
    w |= (uint32_t)(p->restrict_codes       ? 1u : 0u) << 25;
    w |= (uint32_t)(p->k_init & 0xFu) << 26;
    return w;
}

static void decode_params_word(uint32_t w, ccsds_params_t *p)
{
    p->bits_per_sample      = (int)((w & 0x1Fu) + 1);
    p->block_size           = 8 << (int)((w >> 5) & 0x3u);
    p->ref_interval         = (int)(((w >> 8) & 0xFFFu) + 1);
    p->sample_type          = (ccsds_sample_type_t)((w >> 20) & 0xFu);
    p->use_second_extension = (int)((w >> 24) & 1u);
    p->restrict_codes       = (int)((w >> 25) & 1u);
    p->k_init               = (int)((w >> 26) & 0xFu);
}

/* -----------------------------------------------------------------------
 * Sample byte width
 * ----------------------------------------------------------------------- */

static int sample_byte_width(ccsds_sample_type_t type)
{
    switch (type) {
    case CCSDS_SAMPLE_UINT8:
    case CCSDS_SAMPLE_INT8:   return 1;
    case CCSDS_SAMPLE_UINT16:
    case CCSDS_SAMPLE_INT16:  return 2;
    case CCSDS_SAMPLE_UINT32:
    case CCSDS_SAMPLE_INT32:  return 4;
    default:                  return 2;
    }
}

/* -----------------------------------------------------------------------
 * Per-segment work unit (passed to each worker thread)
 * ----------------------------------------------------------------------- */

typedef struct {
    /* Input */
    const ccsds_params_t *params;
    const void           *sample_base;   /* pointer to start of all samples */
    size_t                seg_start;     /* first sample index for this seg */
    size_t                seg_count;     /* number of samples in this seg */
    int                   is_encode;     /* 1=compress, 0=decompress */

    /* Pre-allocated scratch buffers (sized for one reference interval) */
    int32_t  *i32_buf;   /* int32_t sample scratch */
    uint32_t *res_buf;   /* residual scratch */

    /* Output (compress): written to out_buf */
    void  *out_buf;
    size_t out_buf_size;

    /* Output (decompress): written to sample_base + seg_start */
    /* (decompressed samples go back into the caller's sample array)  */
    const void *in_buf;
    size_t      in_size;

    /* Results */
    ssize_t result_bytes;   /* bytes written (compress) or samples (decompress) */
    int     error;
} seg_work_t;

/* -----------------------------------------------------------------------
 * Core per-segment compression
 * ----------------------------------------------------------------------- */

static ssize_t segment_compress(const ccsds_params_t *params,
                                 const void           *sample_base,
                                 size_t                seg_start,
                                 size_t                seg_count,
                                 int32_t              *i32_buf,
                                 uint32_t             *res_buf,
                                 void                 *out_buf,
                                 size_t                out_buf_size)
{
    const int J   = params->block_size;
    const int r   = params->ref_interval;   /* blocks between reference samples */
    const int n   = params->bits_per_sample;
    const int bw  = sample_byte_width(params->sample_type);

    bsw_t bsw;
    bsw_init(&bsw, out_buf, out_buf_size);

    rice_state_t rice;
    rice_state_init(&rice,
                    params->k_init,
                    J,
                    n,
                    params->use_second_extension,
                    params->restrict_codes);

    int32_t predictor = 0;
    size_t  block_idx = 0;   /* block index within current reference interval */
    size_t  si = 0;          /* sample offset within segment */

    while (si < seg_count) {
        /* Number of samples in this block (may be < J at segment end) */
        size_t avail = seg_count - si;
        int    bsz   = (avail >= (size_t)J) ? J : (int)avail;

        /* Is this the start of a new reference interval? */
        int is_ref = (block_idx % (size_t)r == 0);

        /* Load samples into int32 scratch */
        const void *src_ptr = (const uint8_t *)sample_base
                              + (seg_start + si) * (size_t)bw;

        switch (params->sample_type) {
        case CCSDS_SAMPLE_UINT8:
            ccsds_load_samples_u8((const uint8_t *)src_ptr,  i32_buf, (size_t)bsz); break;
        case CCSDS_SAMPLE_INT8:
            ccsds_load_samples_s8((const int8_t  *)src_ptr,  i32_buf, (size_t)bsz); break;
        case CCSDS_SAMPLE_UINT16:
            ccsds_load_samples_u16((const uint16_t*)src_ptr, i32_buf, (size_t)bsz); break;
        case CCSDS_SAMPLE_INT16:
            ccsds_load_samples_s16((const int16_t *)src_ptr, i32_buf, (size_t)bsz); break;
        case CCSDS_SAMPLE_UINT32:
            ccsds_load_samples_u32((const uint32_t*)src_ptr, i32_buf, (size_t)bsz); break;
        case CCSDS_SAMPLE_INT32:
        default:
            ccsds_load_samples_s32((const int32_t *)src_ptr, i32_buf, (size_t)bsz); break;
        }

        /* Pre-process: compute mapped residuals */
        ccsds_preprocess_block(i32_buf, res_buf, bsz, &predictor, is_ref, n);

        /* Pad to full J if block is short (last block in segment) */
        for (int p = bsz; p < J; p++) res_buf[p] = 0;

        /* Rice encode block */
        rice_encode_block(&rice, res_buf, &bsw, is_ref);

        si        += (size_t)bsz;
        block_idx++;
    }

    ssize_t result = bsw_close(&bsw);
    return result;
}

/* -----------------------------------------------------------------------
 * Core per-segment decompression
 * ----------------------------------------------------------------------- */

static ssize_t segment_decompress(const ccsds_params_t *params,
                                   void                 *sample_base,
                                   size_t                seg_start,
                                   size_t                seg_count,
                                   int32_t              *i32_buf,
                                   uint32_t             *res_buf,
                                   const void           *in_buf,
                                   size_t                in_size)
{
    const int J   = params->block_size;
    const int r   = params->ref_interval;
    const int n   = params->bits_per_sample;
    const int bw  = sample_byte_width(params->sample_type);

    bsr_t bsr;
    bsr_init(&bsr, in_buf, in_size);

    rice_state_t rice;
    rice_state_init(&rice,
                    params->k_init,
                    J,
                    n,
                    params->use_second_extension,
                    params->restrict_codes);

    int32_t predictor = 0;
    size_t  block_idx = 0;
    size_t  si        = 0;

    while (si < seg_count) {
        size_t avail = seg_count - si;
        int    bsz   = (avail >= (size_t)J) ? J : (int)avail;
        int    is_ref = (block_idx % (size_t)r == 0);

        /* Pad res_buf to full J first (in case block is short) */
        memset(res_buf, 0, (size_t)J * sizeof(uint32_t));

        /* Rice decode block */
        if (rice_decode_block(&rice, res_buf, &bsr, is_ref) != 0)
            return CCSDS_ERR_CORRUPT;

        /* Inverse pre-processing */
        ccsds_postprocess_block(res_buf, i32_buf, bsz,
                                 &predictor, is_ref, n);

        /* Store samples */
        void *dst_ptr = (uint8_t *)sample_base
                        + (seg_start + si) * (size_t)bw;
        switch (params->sample_type) {
        case CCSDS_SAMPLE_UINT8:
            ccsds_store_samples_u8 (i32_buf, (uint8_t  *)dst_ptr, (size_t)bsz); break;
        case CCSDS_SAMPLE_INT8:
            ccsds_store_samples_s8 (i32_buf, (int8_t   *)dst_ptr, (size_t)bsz); break;
        case CCSDS_SAMPLE_UINT16:
            ccsds_store_samples_u16(i32_buf, (uint16_t *)dst_ptr, (size_t)bsz); break;
        case CCSDS_SAMPLE_INT16:
            ccsds_store_samples_s16(i32_buf, (int16_t  *)dst_ptr, (size_t)bsz); break;
        case CCSDS_SAMPLE_UINT32:
            ccsds_store_samples_u32(i32_buf, (uint32_t *)dst_ptr, (size_t)bsz); break;
        case CCSDS_SAMPLE_INT32:
        default:
            ccsds_store_samples_s32(i32_buf, (int32_t  *)dst_ptr, (size_t)bsz); break;
        }

        si        += (size_t)bsz;
        block_idx++;
    }

    return (ssize_t)si;
}

/* -----------------------------------------------------------------------
 * Thread entry points
 * ----------------------------------------------------------------------- */

static void *worker_compress(void *arg)
{
    seg_work_t *w = (seg_work_t *)arg;

    w->result_bytes = segment_compress(w->params,
                                        w->sample_base,
                                        w->seg_start,
                                        w->seg_count,
                                        w->i32_buf,
                                        w->res_buf,
                                        w->out_buf,
                                        w->out_buf_size);
    w->error = (w->result_bytes < 0) ? CCSDS_ERR_BUF_OVERFLOW : CCSDS_OK;
    return NULL;
}

static void *worker_decompress(void *arg)
{
    seg_work_t *w = (seg_work_t *)arg;

    /* For decompress, sample_base is the OUTPUT buffer (mutable) */
    w->result_bytes = segment_decompress(w->params,
                                          (void *)w->sample_base,
                                          w->seg_start,
                                          w->seg_count,
                                          w->i32_buf,
                                          w->res_buf,
                                          w->in_buf,
                                          w->in_size);
    w->error = (w->result_bytes < 0) ? (int)w->result_bytes : CCSDS_OK;
    return NULL;
}

/* -----------------------------------------------------------------------
 * Public API implementation
 * ----------------------------------------------------------------------- */

void ccsds_default_params(ccsds_params_t *p)
{
    memset(p, 0, sizeof(*p));
    p->block_size           = CCSDS_DEFAULT_BLOCK_SIZE;
    p->ref_interval         = CCSDS_DEFAULT_REF_INTERVAL;
    p->bits_per_sample      = CCSDS_DEFAULT_BITS_PER_SAMPLE;
    p->sample_type          = CCSDS_SAMPLE_INT16;
    p->num_threads          = 0;   /* auto */
    p->k_init               = CCSDS_DEFAULT_K_INIT;
    p->use_second_extension = 0;
    p->restrict_codes       = 0;
}

ccsds_ctx_t *ccsds_create(const ccsds_params_t *params)
{
    /* Validate parameters */
    if (!params) return NULL;
    if (params->block_size != 8  && params->block_size != 16 &&
        params->block_size != 32 && params->block_size != 64) return NULL;
    if (params->bits_per_sample < 1 ||
        params->bits_per_sample > CCSDS_MAX_BITS_PER_SAMPLE) return NULL;
    if (params->ref_interval < 1 ||
        params->ref_interval > CCSDS_MAX_REF_INTERVAL) return NULL;
    if (params->k_init < 0 ||
        params->k_init >= params->bits_per_sample) return NULL;

    ccsds_ctx_t *ctx = (ccsds_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    ctx->params = *params;

    /* Resolve thread count */
    int nt = params->num_threads;
    if (nt <= 0) nt = HPSC_A53_CORE_COUNT;
    if (nt > HPSC_A53_CORE_COUNT) nt = HPSC_A53_CORE_COUNT;
    ctx->num_threads = nt;
    ctx->params.num_threads = nt;

    return ctx;
}

void ccsds_destroy(ccsds_ctx_t *ctx)
{
    if (ctx) free(ctx);
}

size_t ccsds_max_compressed_size(const ccsds_params_t *params, size_t num_samples)
{
    int n      = params->bits_per_sample;
    int k      = params->k_init;
    int J      = params->block_size;
    int nt     = (params->num_threads > 0) ? params->num_threads : HPSC_A53_CORE_COUNT;

    /*
     * Theoretical worst case: k_s stays at k_init for all blocks (no adaptation).
     *
     * Max Rice code bits per sample:
     *   quotient_max = (2^n - 1) >> k_init    (up to 2^(n-k_init) - 1)
     *   total = quotient_max + 1 + k_init
     *
     * This gives the correct upper bound regardless of data statistics.
     * For smooth / correlated data the actual output will be far smaller.
     */
    size_t max_q = (n > k) ? (size_t)((1u << (n - k)) - 1u) : 1u;
    size_t max_bits_per_sample = max_q + 1u + (size_t)k;

    /* Total sample data bits */
    size_t data_bits = max_bits_per_sample * num_samples;

    /* Block headers: 5 bits each */
    size_t num_blocks = (num_samples + (size_t)J - 1) / (size_t)J;
    size_t block_hdr_bits = num_blocks * 5u;

    /* Reference samples: n raw bits per reference interval */
    size_t ref_per_seg = (num_blocks / (size_t)(params->ref_interval) + 1u);
    size_t ref_bits    = (size_t)nt * ref_per_seg * (size_t)n;

    /* File header + segment table */
    size_t file_overhead = 256u + (size_t)nt * 16u;

    return file_overhead + (data_bits + block_hdr_bits + ref_bits + 7u) / 8u;
}

/* -----------------------------------------------------------------------
 * Segment boundary calculation
 *
 * Segment boundaries must align to reference interval boundaries
 * (i.e., multiples of r * J samples) so that each segment starts
 * with a reference sample and can be independently decoded.
 * ----------------------------------------------------------------------- */

static size_t align_to_ref_interval(size_t sample_idx,
                                     int    J,
                                     int    r)
{
    size_t ri_size = (size_t)J * (size_t)r;
    return (sample_idx / ri_size) * ri_size;
}

/* -----------------------------------------------------------------------
 * ccsds_compress
 * ----------------------------------------------------------------------- */

ssize_t ccsds_compress(ccsds_ctx_t  *ctx,
                        const void   *samples,
                        size_t        num_samples,
                        void         *out_buf,
                        size_t        out_buf_size)
{
    if (!ctx || !samples || !out_buf) return CCSDS_ERR_PARAM;
    if (num_samples == 0) return 0;

    const ccsds_params_t *params = &ctx->params;
    const int J  = params->block_size;
    const int r  = params->ref_interval;
    const int nt = ctx->num_threads;

    /* Determine segment boundaries */
    size_t seg_starts[HPSC_A53_CORE_COUNT + 1];
    int    num_seg = 0;

    size_t ri_size = (size_t)J * (size_t)r;  /* samples per reference interval */
    size_t ideal   = (num_samples + (size_t)nt - 1) / (size_t)nt;

    seg_starts[0] = 0;
    num_seg = 1;
    for (int t = 1; t < nt; t++) {
        size_t boundary = align_to_ref_interval((size_t)t * ideal, J, r);
        if (boundary == 0) boundary = ri_size;
        if (boundary >= num_samples) break;
        /* Avoid duplicate boundaries */
        if (boundary != seg_starts[num_seg - 1]) {
            seg_starts[num_seg++] = boundary;
        }
    }
    seg_starts[num_seg] = num_samples;  /* sentinel */

    /* Allocate per-segment output scratch buffers */
    (void)(ccsds_max_compressed_size(params, num_samples) + 256u); /* reserved for future use */
    uint8_t **seg_bufs = (uint8_t **)calloc((size_t)num_seg, sizeof(uint8_t *));
    if (!seg_bufs) return CCSDS_ERR_NOMEM;

    for (int s = 0; s < num_seg; s++) {
        size_t seg_samples = seg_starts[s + 1] - seg_starts[s];
        size_t seg_max = ccsds_max_compressed_size(params, seg_samples) + 64u;
        seg_bufs[s] = (uint8_t *)malloc(seg_max);
        if (!seg_bufs[s]) {
            for (int k = 0; k < s; k++) free(seg_bufs[k]);
            free(seg_bufs);
            return CCSDS_ERR_NOMEM;
        }
    }

    /* Allocate per-thread work descriptors and scratch */
    seg_work_t *work = (seg_work_t *)calloc((size_t)num_seg, sizeof(seg_work_t));
    pthread_t  *tids = (pthread_t  *)calloc((size_t)num_seg, sizeof(pthread_t));
    if (!work || !tids) {
        free(work); free(tids);
        for (int s = 0; s < num_seg; s++) free(seg_bufs[s]);
        free(seg_bufs);
        return CCSDS_ERR_NOMEM;
    }

    for (int s = 0; s < num_seg; s++) {
        size_t seg_count = seg_starts[s + 1] - seg_starts[s];
        work[s].params       = params;
        work[s].sample_base  = samples;
        work[s].seg_start    = seg_starts[s];
        work[s].seg_count    = seg_count;
        work[s].is_encode    = 1;
        work[s].out_buf      = seg_bufs[s];
        work[s].out_buf_size = ccsds_max_compressed_size(params, seg_count) + 64u;
        work[s].i32_buf      = (int32_t  *)malloc((size_t)(J + 4) * sizeof(int32_t));
        work[s].res_buf      = (uint32_t *)malloc((size_t)(J + 4) * sizeof(uint32_t));
        if (!work[s].i32_buf || !work[s].res_buf) {
            /* Cleanup */
            for (int k = 0; k <= s; k++) {
                free(work[k].i32_buf);
                free(work[k].res_buf);
            }
            free(work); free(tids);
            for (int k = 0; k < num_seg; k++) free(seg_bufs[k]);
            free(seg_bufs);
            return CCSDS_ERR_NOMEM;
        }
    }

    /* Launch worker threads for segments 1..num_seg-1 */
    for (int s = 1; s < num_seg; s++) {
        if (pthread_create(&tids[s], NULL, worker_compress, &work[s]) != 0) {
            work[s].error = CCSDS_ERR_PARAM;
            tids[s] = 0;
        }
    }

    /* Main thread handles segment 0 */
    worker_compress(&work[0]);

    /* Join workers */
    for (int s = 1; s < num_seg; s++) {
        if (tids[s]) pthread_join(tids[s], NULL);
    }

    /* Check for errors */
    int err = CCSDS_OK;
    for (int s = 0; s < num_seg; s++) {
        if (work[s].error) { err = work[s].error; break; }
    }

    ssize_t total = CCSDS_ERR_BUF_OVERFLOW;
    if (err == CCSDS_OK) {
        /* Compute total size: header + segment table + payloads */
        size_t header_size = 20u
                           + (size_t)num_seg * 8u   /* seg_sample_starts */
                           + (size_t)num_seg * 4u;  /* seg_byte_sizes */

        size_t payload_total = 0;
        for (int s = 0; s < num_seg; s++)
            payload_total += (size_t)work[s].result_bytes;

        size_t total_size = header_size + payload_total;
        if (total_size <= out_buf_size) {
            uint8_t *op = (uint8_t *)out_buf;

            /* Write file header */
            write_u32_le(op +  0, MAGIC_WORD);
            write_u32_le(op +  4, FORMAT_VERSION);
            write_u32_le(op +  8, (uint32_t)num_samples);
            write_u32_le(op + 12, encode_params_word(params));
            write_u32_le(op + 16, (uint32_t)num_seg);

            /* Write segment sample-start table */
            for (int s = 0; s < num_seg; s++)
                write_u64_le(op + 20 + (size_t)s * 8u, (uint64_t)seg_starts[s]);

            /* Write segment byte-size table */
            size_t sz_off = 20u + (size_t)num_seg * 8u;
            for (int s = 0; s < num_seg; s++)
                write_u32_le(op + sz_off + (size_t)s * 4u,
                             (uint32_t)work[s].result_bytes);

            /* Copy segment payloads */
            size_t data_off = header_size;
            for (int s = 0; s < num_seg; s++) {
                memcpy(op + data_off, seg_bufs[s], (size_t)work[s].result_bytes);
                data_off += (size_t)work[s].result_bytes;
            }

            total = (ssize_t)total_size;
        }
    }

    /* Cleanup */
    for (int s = 0; s < num_seg; s++) {
        free(work[s].i32_buf);
        free(work[s].res_buf);
        free(seg_bufs[s]);
    }
    free(work);
    free(tids);
    free(seg_bufs);

    return (err != CCSDS_OK) ? (ssize_t)err : total;
}

/* -----------------------------------------------------------------------
 * ccsds_decompress
 * ----------------------------------------------------------------------- */

ssize_t ccsds_decompress(ccsds_ctx_t *ctx,
                          const void  *in_buf,
                          size_t       in_size,
                          void        *samples,
                          size_t       max_samples)
{
    if (!ctx || !in_buf || !samples) return CCSDS_ERR_PARAM;
    if (in_size < 20) return CCSDS_ERR_CORRUPT;

    const uint8_t *ip = (const uint8_t *)in_buf;

    /* Parse file header */
    uint32_t magic      = read_u32_le(ip + 0);
    uint32_t version    = read_u32_le(ip + 4);
    uint32_t num_samp   = read_u32_le(ip + 8);
    uint32_t params_w   = read_u32_le(ip + 12);
    uint32_t num_seg    = read_u32_le(ip + 16);

    if (magic != MAGIC_WORD)   return CCSDS_ERR_CORRUPT;
    if (version != FORMAT_VERSION) return CCSDS_ERR_UNSUPPORTED;
    if (num_seg == 0 || num_seg > HPSC_A53_CORE_COUNT) return CCSDS_ERR_CORRUPT;
    if ((size_t)num_samp > max_samples) return CCSDS_ERR_BUF_OVERFLOW;

    ccsds_params_t params;
    decode_params_word(params_w, &params);

    /* Read segment tables */
    size_t seg_off = 20u;
    if (seg_off + num_seg * 8u + num_seg * 4u > in_size)
        return CCSDS_ERR_CORRUPT;

    uint64_t seg_starts[HPSC_A53_CORE_COUNT + 1];
    uint32_t seg_sizes [HPSC_A53_CORE_COUNT];

    for (uint32_t s = 0; s < num_seg; s++)
        seg_starts[s] = read_u64_le(ip + seg_off + s * 8u);
    seg_starts[num_seg] = num_samp;

    size_t sz_off = seg_off + num_seg * 8u;
    for (uint32_t s = 0; s < num_seg; s++)
        seg_sizes[s] = read_u32_le(ip + sz_off + s * 4u);

    size_t header_size = 20u + num_seg * 8u + num_seg * 4u;

    /* Verify total sizes */
    size_t total_payload = 0;
    for (uint32_t s = 0; s < num_seg; s++) total_payload += seg_sizes[s];
    if (header_size + total_payload > in_size) return CCSDS_ERR_CORRUPT;

    const int J = params.block_size;

    /* Build work units */
    seg_work_t *work = (seg_work_t *)calloc(num_seg, sizeof(seg_work_t));
    pthread_t  *tids = (pthread_t  *)calloc(num_seg, sizeof(pthread_t));
    if (!work || !tids) { free(work); free(tids); return CCSDS_ERR_NOMEM; }

    size_t payload_off = header_size;
    for (uint32_t s = 0; s < num_seg; s++) {
        size_t seg_count = (size_t)(seg_starts[s + 1] - seg_starts[s]);
        work[s].params      = &params;
        work[s].sample_base = samples;    /* output goes here */
        work[s].seg_start   = (size_t)seg_starts[s];
        work[s].seg_count   = seg_count;
        work[s].is_encode   = 0;
        work[s].in_buf      = ip + payload_off;
        work[s].in_size     = seg_sizes[s];
        work[s].i32_buf     = (int32_t  *)malloc((size_t)(J + 4) * sizeof(int32_t));
        work[s].res_buf     = (uint32_t *)malloc((size_t)(J + 4) * sizeof(uint32_t));
        payload_off        += seg_sizes[s];

        if (!work[s].i32_buf || !work[s].res_buf) {
            for (uint32_t k = 0; k <= s; k++) {
                free(work[k].i32_buf);
                free(work[k].res_buf);
            }
            free(work); free(tids);
            return CCSDS_ERR_NOMEM;
        }
    }

    /* Launch workers for segments 1..num_seg-1 */
    for (uint32_t s = 1; s < num_seg; s++) {
        if (pthread_create(&tids[s], NULL, worker_decompress, &work[s]) != 0) {
            work[s].error = CCSDS_ERR_PARAM;
            tids[s] = 0;
        }
    }

    /* Main thread handles segment 0 */
    worker_decompress(&work[0]);

    /* Join */
    for (uint32_t s = 1; s < num_seg; s++) {
        if (tids[s]) pthread_join(tids[s], NULL);
    }

    /* Check errors */
    int    err    = CCSDS_OK;
    size_t total  = 0;
    for (uint32_t s = 0; s < num_seg; s++) {
        if (work[s].error) { err = work[s].error; break; }
        total += (size_t)work[s].result_bytes;
    }

    /* Cleanup */
    for (uint32_t s = 0; s < num_seg; s++) {
        free(work[s].i32_buf);
        free(work[s].res_buf);
    }
    free(work);
    free(tids);

    return (err != CCSDS_OK) ? (ssize_t)err : (ssize_t)total;
}

/* -----------------------------------------------------------------------
 * Utility
 * ----------------------------------------------------------------------- */

const char *ccsds_error_string(int err)
{
    switch (err) {
    case CCSDS_OK:              return "success";
    case CCSDS_ERR_PARAM:       return "invalid parameter";
    case CCSDS_ERR_NOMEM:       return "memory allocation failed";
    case CCSDS_ERR_BUF_OVERFLOW:return "output buffer too small";
    case CCSDS_ERR_CORRUPT:     return "corrupted compressed data";
    case CCSDS_ERR_UNSUPPORTED: return "unsupported feature";
    default:                    return "unknown error";
    }
}
