/**
 * test_ccsds.c  –  Unit tests for CCSDS 121.0-B implementation
 *
 * Tests cover:
 *   - ccsds_map_residual / ccsds_unmap_residual symmetry
 *   - bsw / bsr round-trip for various bit widths
 *   - Rice encode/decode round-trip for all coding options
 *   - Full compress/decompress round-trip for multiple data types
 *   - Parallel compression with 1..8 threads producing identical results
 *   - Edge cases: 1 sample, exactly J samples, not-multiple-of-J
 */

#include "../include/ccsds_compress.h"
#include "../src/ccsds_bitstream.h"
#include "../src/ccsds_preprocess.h"
#include "../src/ccsds_rice.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

/* -----------------------------------------------------------------------
 * Test infrastructure
 * ----------------------------------------------------------------------- */

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...) do {                                       \
    if (!(cond)) {                                                        \
        fprintf(stderr, "FAIL [%s:%d] " msg "\n",                        \
                __FILE__, __LINE__, ##__VA_ARGS__);                       \
        g_fail++;                                                         \
    } else {                                                              \
        g_pass++;                                                         \
    }                                                                     \
} while (0)

/* -----------------------------------------------------------------------
 * Test 1: residual mapping
 * ----------------------------------------------------------------------- */

static void test_residual_mapping(void)
{
    printf("  test_residual_mapping...\n");
    /* Forward */
    CHECK(ccsds_map_residual( 0) == 0,  "map(0)");
    CHECK(ccsds_map_residual( 1) == 2,  "map(1)");
    CHECK(ccsds_map_residual( 2) == 4,  "map(2)");
    CHECK(ccsds_map_residual(-1) == 1,  "map(-1)");
    CHECK(ccsds_map_residual(-2) == 3,  "map(-2)");
    CHECK(ccsds_map_residual(-3) == 5,  "map(-3)");
    CHECK(ccsds_map_residual(100) == 200, "map(100)");
    CHECK(ccsds_map_residual(-100) == 199, "map(-100)");

    /* Inverse */
    CHECK(ccsds_unmap_residual(0) ==  0, "unmap(0)");
    CHECK(ccsds_unmap_residual(1) == -1, "unmap(1)");
    CHECK(ccsds_unmap_residual(2) ==  1, "unmap(2)");
    CHECK(ccsds_unmap_residual(3) == -2, "unmap(3)");
    CHECK(ccsds_unmap_residual(4) ==  2, "unmap(4)");
    CHECK(ccsds_unmap_residual(200) == 100, "unmap(200)");
    CHECK(ccsds_unmap_residual(199) == -100, "unmap(199)");

    /* Round-trip for many values */
    for (int32_t d = -1000; d <= 1000; d++) {
        uint32_t theta = ccsds_map_residual(d);
        int32_t  back  = ccsds_unmap_residual(theta);
        if (back != d) {
            fprintf(stderr, "FAIL residual roundtrip d=%d → %u → %d\n", d, theta, back);
            g_fail++;
        } else {
            g_pass++;
        }
    }
}

/* -----------------------------------------------------------------------
 * Test 2: bitstream writer / reader
 * ----------------------------------------------------------------------- */

static void test_bitstream(void)
{
    printf("  test_bitstream...\n");

    uint8_t buf[256];

    /* Write various bit widths and read them back */
    bsw_t w;
    bsw_init(&w, buf, sizeof(buf));
    bsw_write(&w, 0x16,       5);   /* 0b10110 = 0x16 */
    bsw_write(&w, 0xFF,       8);
    bsw_write(&w, 0x12345,   17);
    bsw_write(&w, 0,          1);
    bsw_write(&w, 0x3FFFFFFF,30);
    ssize_t nb = bsw_close(&w);
    CHECK(nb > 0, "bsw_close returned %zd", nb);

    bsr_t r;
    bsr_init(&r, buf, (size_t)nb);
    CHECK(bsr_read(&r, 5)  == 0x16,       "read 5-bit");
    CHECK(bsr_read(&r, 8)  == 0xFF,       "read 8-bit");
    CHECK(bsr_read(&r, 17) == 0x12345,    "read 17-bit");
    CHECK(bsr_read(&r, 1)  == 0,          "read 1-bit");
    CHECK(bsr_read(&r, 30) == 0x3FFFFFFF, "read 30-bit");

    /* Unary coding */
    bsw_init(&w, buf, sizeof(buf));
    for (uint32_t q = 0; q < 20; q++) {
        bsw_write_repeat(&w, 0, q);   /* q zeros */
        bsw_write1(&w, 1);            /* terminator */
    }
    bsw_close(&w);

    bsr_init(&r, buf, sizeof(buf));
    for (uint32_t q = 0; q < 20; q++) {
        uint32_t got = bsr_read_unary(&r, 0, 1000);
        CHECK(got == q, "unary(%u) got %u", q, got);
    }
}

/* -----------------------------------------------------------------------
 * Test 3: rice_compute_ks
 * ----------------------------------------------------------------------- */

static void test_rice_ks(void)
{
    printf("  test_rice_ks...\n");
    /* k_init = 0: accum = J * 2^6 = 16 * 64 = 1024 */
    /* log2(1024/16) = log2(64) = 6; k = 6 - 6 = 0 */
    int J = 16;
    int k = rice_compute_ks((uint64_t)J << 6, J, 14);
    CHECK(k == 0, "k_init=0 → k=%d (expected 0)", k);

    /* k_init = 3: accum = 16 * 2^9 = 8192 */
    /* log2(8192/16) = log2(512) = 9; k = 9-6 = 3 */
    k = rice_compute_ks((uint64_t)J << 9, J, 14);
    CHECK(k == 3, "k_init=3 → k=%d (expected 3)", k);

    /* k_init = 7: accum = 16 * 2^13 */
    k = rice_compute_ks((uint64_t)J << 13, J, 14);
    CHECK(k == 7, "k_init=7 → k=%d (expected 7)", k);
}

/* -----------------------------------------------------------------------
 * Test 4: Rice block encode/decode round-trip
 * ----------------------------------------------------------------------- */

static void test_rice_roundtrip_block(const char *label,
                                       uint32_t   *input,
                                       int         J,
                                       int         n,
                                       int         use2)
{
    /*
     * Worst-case buffer size for one block of J n-bit residuals:
     *   5 (option header) + J * (2^n / 2^k + 1 + k) bits
     * For 16-bit data with k=3: J*(8192 + 1 + 3) ≈ 131120 bits ≈ 17KB per J=16.
     * Use 256KB to cover all cases.
     */
    const size_t BUFSZ = 256 * 1024;
    uint8_t  *buf = (uint8_t *)malloc(BUFSZ);
    uint32_t  out[64];
    memset(out, 0, sizeof(out));

    if (!buf) {
        fprintf(stderr, "SKIP %s: alloc failed\n", label);
        return;
    }

    rice_state_t enc, dec;
    rice_state_init(&enc, 3, J, n, use2, 0);
    rice_state_init(&dec, 3, J, n, use2, 0);

    bsw_t w;
    bsw_init(&w, buf, BUFSZ);
    rice_encode_block(&enc, input, &w, 0);
    ssize_t nb = bsw_close(&w);

    if (nb < 0) {
        fprintf(stderr, "FAIL %s: encode buffer overflow\n", label);
        g_fail++;
        free(buf);
        return;
    }

    bsr_t r;
    bsr_init(&r, buf, (size_t)nb);
    int ret = rice_decode_block(&dec, out, &r, 0);
    CHECK(ret == 0, "%s: decode returned %d", label, ret);

    for (int i = 0; i < J; i++) {
        if (out[i] != input[i]) {
            fprintf(stderr, "FAIL %s: out[%d]=%u expected %u\n",
                    label, i, out[i], input[i]);
            g_fail++;
            free(buf);
            return;
        }
    }
    g_pass++;
    free(buf);
}

static void test_rice_codec(void)
{
    printf("  test_rice_codec...\n");

    /* All zeros → zero-block */
    uint32_t zeros[64] = {0};
    test_rice_roundtrip_block("zero-block-16",  zeros, 16, 16, 0);
    test_rice_roundtrip_block("zero-block-64",  zeros, 64, 16, 0);
    test_rice_roundtrip_block("zero-block-2ext",zeros, 16, 16, 1);

    /* Small values → should use second-extension when enabled */
    uint32_t small[16];
    for (int i = 0; i < 16; i++) small[i] = (uint32_t)(i % 2);
    test_rice_roundtrip_block("small-2ext", small, 16, 16, 1);
    test_rice_roundtrip_block("small-no2ext", small, 16, 16, 0);

    /* Large random values */
    uint32_t big[16];
    uint32_t state = 0xCAFEBABEu;
    for (int i = 0; i < 16; i++) {
        state ^= state << 13; state ^= state >> 17; state ^= state << 5;
        big[i] = state & 0xFFFF;
    }
    test_rice_roundtrip_block("random-16bit", big, 16, 16, 0);

    /* Ramp */
    uint32_t ramp[32];
    for (int i = 0; i < 32; i++) ramp[i] = (uint32_t)i * 3;
    test_rice_roundtrip_block("ramp-32", ramp, 32, 16, 0);
}

/* -----------------------------------------------------------------------
 * Test 5: full compress/decompress round-trip
 * ----------------------------------------------------------------------- */

static void test_full_roundtrip(const char *label,
                                 const int16_t *orig,
                                 size_t count,
                                 ccsds_params_t *params)
{
    size_t   cbuf_sz = ccsds_max_compressed_size(params, count);
    uint8_t *cbuf    = (uint8_t *)malloc(cbuf_sz);
    int16_t *decoded = (int16_t *)malloc(count * sizeof(int16_t));

    if (!cbuf || !decoded) {
        fprintf(stderr, "SKIP %s: alloc fail\n", label);
        free(cbuf); free(decoded);
        return;
    }

    ccsds_ctx_t *ctx = ccsds_create(params);
    CHECK(ctx != NULL, "%s: ccsds_create failed", label);
    if (!ctx) { free(cbuf); free(decoded); return; }

    ssize_t nb = ccsds_compress(ctx, orig, count, cbuf, cbuf_sz);
    CHECK(nb > 0, "%s: compress → %zd (%s)", label, nb,
          nb < 0 ? ccsds_error_string((int)nb) : "ok");
    if (nb <= 0) { ccsds_destroy(ctx); free(cbuf); free(decoded); return; }

    ssize_t ns = ccsds_decompress(ctx, cbuf, (size_t)nb, decoded, count);
    CHECK(ns == (ssize_t)count, "%s: decompress → %zd (expected %zu)", label, ns, count);
    if (ns != (ssize_t)count) { ccsds_destroy(ctx); free(cbuf); free(decoded); return; }

    int ok = 1;
    for (size_t i = 0; i < count; i++) {
        if (decoded[i] != orig[i]) {
            fprintf(stderr, "FAIL %s: sample[%zu] %d != %d\n",
                    label, i, decoded[i], orig[i]);
            ok = 0; g_fail++;
            break;
        }
    }
    if (ok) g_pass++;

    ccsds_destroy(ctx);
    free(cbuf);
    free(decoded);
}

static void test_compress_roundtrip(void)
{
    printf("  test_compress_roundtrip...\n");

    ccsds_params_t params;
    ccsds_default_params(&params);
    params.ref_interval = 16;  /* small to exercise reference samples */

    /* Generate test data */
    size_t   N    = 8192;
    int16_t *data = (int16_t *)malloc(N * sizeof(int16_t));
    if (!data) return;

    /* Ramp */
    for (size_t i = 0; i < N; i++) data[i] = (int16_t)(i & 0x7FFF);
    params.num_threads = 1;
    test_full_roundtrip("ramp-1T",  data, N, &params);
    params.num_threads = 4;
    test_full_roundtrip("ramp-4T",  data, N, &params);
    params.num_threads = 8;
    test_full_roundtrip("ramp-8T",  data, N, &params);

    /* Sine */
    for (size_t i = 0; i < N; i++)
        data[i] = (int16_t)(16000.0 * sin(2.0 * M_PI * (double)i / 256.0));
    params.num_threads = 8;
    test_full_roundtrip("sine-8T",  data, N, &params);

    /* Random */
    uint32_t st = 0xABCD1234u;
    for (size_t i = 0; i < N; i++) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        data[i] = (int16_t)(st & 0xFFFF);
    }
    params.num_threads = 8;
    test_full_roundtrip("random-8T", data, N, &params);

    /* Zeros */
    memset(data, 0, N * sizeof(int16_t));
    params.use_second_extension = 1;
    test_full_roundtrip("zeros-2ext", data, N, &params);
    params.use_second_extension = 0;

    /* Edge cases */
    test_full_roundtrip("count=1",  data, 1,  &params);
    test_full_roundtrip("count=J",  data, 16, &params);
    test_full_roundtrip("count=J+1",data, 17, &params);
    test_full_roundtrip("count=J-1",data, 15, &params);

    /* Different block sizes */
    for (size_t i = 0; i < N; i++) data[i] = (int16_t)(i & 0x7FFF);
    params.num_threads = 4;
    {
        int block_sizes[] = {8, 16, 32, 64};
        for (int bi = 0; bi < 4; bi++) {
            params.block_size = block_sizes[bi];
            char label[64];
            snprintf(label, sizeof(label), "ramp-J=%d", block_sizes[bi]);
            test_full_roundtrip(label, data, N, &params);
        }
    }

    free(data);
}

/* -----------------------------------------------------------------------
 * Test 6: parallel vs single-thread consistency
 * ----------------------------------------------------------------------- */

static void test_parallel_consistency(void)
{
    printf("  test_parallel_consistency...\n");

    size_t   N    = 16384;
    int16_t *data = (int16_t *)malloc(N * sizeof(int16_t));
    if (!data) return;

    /* Fill with sine wave */
    for (size_t i = 0; i < N; i++)
        data[i] = (int16_t)(10000.0 * sin(2.0 * M_PI * (double)i / 512.0));

    ccsds_params_t params;
    ccsds_default_params(&params);
    params.ref_interval = 64;

    /* Compress with 1 thread → reference */
    params.num_threads = 1;
    size_t   cbuf1_sz = ccsds_max_compressed_size(&params, N);
    uint8_t *cbuf1    = (uint8_t *)malloc(cbuf1_sz);
    int16_t *dec1     = (int16_t *)malloc(N * sizeof(int16_t));

    ccsds_ctx_t *ctx1 = ccsds_create(&params);
    ssize_t nb1 = ccsds_compress(ctx1, data, N, cbuf1, cbuf1_sz);
    ccsds_decompress(ctx1, cbuf1, (size_t)nb1, dec1, N);
    ccsds_destroy(ctx1);

    /* Compress with 2..8 threads, decompress and compare decoded output */
    for (int nt = 2; nt <= HPSC_A53_CORE_COUNT; nt++) {
        params.num_threads = nt;
        size_t   cbuf_sz = ccsds_max_compressed_size(&params, N);
        uint8_t *cbuf    = (uint8_t *)malloc(cbuf_sz);
        int16_t *dec     = (int16_t *)malloc(N * sizeof(int16_t));

        ccsds_ctx_t *ctx = ccsds_create(&params);
        ssize_t nb = ccsds_compress(ctx, data, N, cbuf, cbuf_sz);
        ccsds_decompress(ctx, cbuf, (size_t)nb, dec, N);
        ccsds_destroy(ctx);

        /* Compare decoded output (not raw bits, which may differ due to
         * segment boundaries, but decompressed samples must be identical) */
        int ok = 1;
        for (size_t i = 0; i < N; i++) {
            if (dec[i] != dec1[i]) {
                fprintf(stderr,
                        "FAIL parallel(%dT) sample[%zu]: %d != %d\n",
                        nt, i, dec[i], dec1[i]);
                ok = 0; g_fail++;
                break;
            }
        }
        if (ok) {
            printf("    %dT OK (compressed %zd bytes)\n", nt, nb);
            g_pass++;
        }

        free(cbuf); free(dec);
    }

    free(data); free(cbuf1); free(dec1);
}

/* -----------------------------------------------------------------------
 * Test 7: ccsds_max_compressed_size is conservative
 * ----------------------------------------------------------------------- */

static void test_max_size(void)
{
    printf("  test_max_size...\n");

    ccsds_params_t params;
    ccsds_default_params(&params);

    /* Generate worst-case data (random) */
    size_t   N    = 4096;
    int16_t *data = (int16_t *)malloc(N * sizeof(int16_t));
    uint32_t st   = 0xDEADu;
    for (size_t i = 0; i < N; i++) {
        st ^= st << 13; st ^= st >> 17; st ^= st << 5;
        data[i] = (int16_t)(st);
    }

    size_t   max_sz = ccsds_max_compressed_size(&params, N);
    uint8_t *cbuf   = (uint8_t *)malloc(max_sz);
    ccsds_ctx_t *ctx = ccsds_create(&params);

    ssize_t actual = ccsds_compress(ctx, data, N, cbuf, max_sz);
    CHECK(actual > 0 && (size_t)actual <= max_sz,
          "max_size conservative: actual=%zd max=%zu", actual, max_sz);

    ccsds_destroy(ctx); free(data); free(cbuf);
}

/* -----------------------------------------------------------------------
 * main
 * ----------------------------------------------------------------------- */

int main(void)
{
    printf("=== CCSDS 121.0-B Unit Tests ===\n\n");

    test_residual_mapping();
    test_bitstream();
    test_rice_ks();
    test_rice_codec();
    test_compress_roundtrip();
    test_parallel_consistency();
    test_max_size();

    printf("\n--- Results: %d passed, %d failed ---\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
