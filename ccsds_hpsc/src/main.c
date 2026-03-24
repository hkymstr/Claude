/**
 * main.c  –  CCSDS 121.0-B compression CLI / benchmark for NASA HPSC
 *
 * Usage:
 *   ccsds_hpsc compress   [options] <input> <output>
 *   ccsds_hpsc decompress [options] <input> <output>
 *   ccsds_hpsc benchmark  [options] <input>
 *   ccsds_hpsc selftest
 *
 * Options:
 *   -j J          Block size (8, 16, 32, 64; default 16)
 *   -r R          Reference interval in blocks (1-4096; default 4096)
 *   -n N          Bits per sample (1-32; default 16)
 *   -t TYPE       Sample type: u8|s8|u16|s16|u32|s32 (default s16)
 *   -p THREADS    Number of HPSC A53 cores (1-8; default 8)
 *   -k K          Initial k estimate (0..n-1; default 3)
 *   -2            Enable second-extension coding
 *   -R            Restrict to fundamental + split codes only
 */

#include "../include/ccsds_compress.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <errno.h>

/* -----------------------------------------------------------------------
 * Helpers
 * ----------------------------------------------------------------------- */

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *read_file(const char *path, size_t *out_size)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); fprintf(stderr, "%s: empty file\n", path); return NULL; }
    void *buf = malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f); free(buf);
        fprintf(stderr, "%s: read error\n", path); return NULL;
    }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

static int write_file(const char *path, const void *buf, size_t sz)
{
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return -1; }
    if (fwrite(buf, 1, sz, f) != sz) {
        fclose(f); perror(path); return -1;
    }
    fclose(f);
    return 0;
}

static ccsds_sample_type_t parse_type(const char *s)
{
    if (!strcmp(s, "u8" )) return CCSDS_SAMPLE_UINT8;
    if (!strcmp(s, "s8" )) return CCSDS_SAMPLE_INT8;
    if (!strcmp(s, "u16")) return CCSDS_SAMPLE_UINT16;
    if (!strcmp(s, "s16")) return CCSDS_SAMPLE_INT16;
    if (!strcmp(s, "u32")) return CCSDS_SAMPLE_UINT32;
    if (!strcmp(s, "s32")) return CCSDS_SAMPLE_INT32;
    fprintf(stderr, "Unknown sample type '%s'\n", s);
    return CCSDS_SAMPLE_INT16;
}

static int type_bytes(ccsds_sample_type_t t)
{
    switch (t) {
    case CCSDS_SAMPLE_UINT8:  case CCSDS_SAMPLE_INT8:  return 1;
    case CCSDS_SAMPLE_UINT16: case CCSDS_SAMPLE_INT16: return 2;
    default: return 4;
    }
}

/* -----------------------------------------------------------------------
 * Self-test
 *
 * Generates synthetic test vectors, compresses them, decompresses, and
 * verifies byte-for-byte round-trip accuracy.  Tests multiple data
 * statistics to exercise all coding paths.
 * ----------------------------------------------------------------------- */

typedef struct {
    const char *name;
    int16_t    *data;
    size_t      count;
} test_vec_t;

static void fill_ramp(int16_t *buf, size_t n)
{
    for (size_t i = 0; i < n; i++) buf[i] = (int16_t)(i & 0x7FFF);
}

static void fill_sine(int16_t *buf, size_t n)
{
    for (size_t i = 0; i < n; i++)
        buf[i] = (int16_t)(16384.0 * sin(2.0 * M_PI * (double)i / 512.0));
}

static void fill_random(int16_t *buf, size_t n)
{
    uint32_t state = 0xDEADBEEFu;
    for (size_t i = 0; i < n; i++) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        buf[i] = (int16_t)(state & 0xFFFF);
    }
}

static void fill_smooth(int16_t *buf, size_t n)
{
    /* Smooth slowly varying signal – highly compressible */
    for (size_t i = 0; i < n; i++) {
        buf[i] = (int16_t)(100 * sin(2.0 * M_PI * (double)i / 2048.0)
                         +  20 * sin(2.0 * M_PI * (double)i / 256.0));
    }
}

static void fill_zeros(int16_t *buf, size_t n)
{
    memset(buf, 0, n * sizeof(int16_t));
}

static int run_selftest(void)
{
    printf("=== CCSDS 121.0-B Self-Test ===\n");
    int all_pass = 1;

    ccsds_params_t params;
    ccsds_default_params(&params);
    params.num_threads    = 4;   /* use 4 threads for testing */
    params.ref_interval   = 16;  /* small interval for thorough testing */

    static const struct {
        const char *name;
        void (*fill)(int16_t *, size_t);
        size_t count;
        int    use_2ext;
    } tests[] = {
        { "ramp(16384)",       fill_ramp,   16384, 0 },
        { "sine(16384)",       fill_sine,   16384, 0 },
        { "random(16384)",     fill_random, 16384, 0 },
        { "smooth(16384)",     fill_smooth, 16384, 0 },
        { "zeros(16384)",      fill_zeros,  16384, 1 },
        { "ramp(1)",           fill_ramp,       1, 0 },
        { "ramp(17)",          fill_ramp,      17, 0 },
        { "ramp(J=64,8192)",   fill_ramp,    8192, 0 },
        { NULL, NULL, 0, 0 }
    };

    for (int ti = 0; tests[ti].name; ti++) {
        size_t   count   = tests[ti].count;
        int16_t *orig    = (int16_t *)malloc(count * sizeof(int16_t));
        int16_t *decoded = (int16_t *)malloc(count * sizeof(int16_t));
        size_t   cbuf_sz = ccsds_max_compressed_size(&params, count);
        uint8_t *cbuf    = (uint8_t *)malloc(cbuf_sz);

        if (!orig || !decoded || !cbuf) {
            fprintf(stderr, "  SKIP %s: allocation failed\n", tests[ti].name);
            free(orig); free(decoded); free(cbuf);
            continue;
        }

        tests[ti].fill(orig, count);

        /* Use second-extension if requested */
        params.use_second_extension = tests[ti].use_2ext;
        /* Vary block size for some tests */
        if (ti == 7) params.block_size = 64;
        else         params.block_size = CCSDS_DEFAULT_BLOCK_SIZE;

        ccsds_ctx_t *ctx = ccsds_create(&params);
        if (!ctx) {
            fprintf(stderr, "  FAIL %s: ccsds_create\n", tests[ti].name);
            all_pass = 0;
            free(orig); free(decoded); free(cbuf);
            continue;
        }

        ssize_t comp_bytes = ccsds_compress(ctx, orig, count, cbuf, cbuf_sz);
        if (comp_bytes < 0) {
            fprintf(stderr, "  FAIL %s: compress error %s\n",
                    tests[ti].name, ccsds_error_string((int)comp_bytes));
            all_pass = 0;
            ccsds_destroy(ctx);
            free(orig); free(decoded); free(cbuf);
            continue;
        }

        ssize_t dec_samp = ccsds_decompress(ctx, cbuf, (size_t)comp_bytes,
                                             decoded, count);
        if (dec_samp < 0) {
            fprintf(stderr, "  FAIL %s: decompress error %s\n",
                    tests[ti].name, ccsds_error_string((int)dec_samp));
            all_pass = 0;
            ccsds_destroy(ctx);
            free(orig); free(decoded); free(cbuf);
            continue;
        }

        /* Verify lossless round-trip */
        int mismatch = 0;
        for (size_t i = 0; i < count; i++) {
            if (orig[i] != decoded[i]) {
                fprintf(stderr,
                        "  FAIL %s: sample[%zu] orig=%d decoded=%d\n",
                        tests[ti].name, i, orig[i], decoded[i]);
                mismatch = 1;
                all_pass = 0;
                break;
            }
        }

        double ratio = (double)(count * sizeof(int16_t)) / (double)comp_bytes;
        printf("  %s%-30s  %5zu samples  %6zd bytes  ratio=%.3f  %s\n",
               mismatch ? "FAIL " : "PASS ",
               tests[ti].name,
               count, comp_bytes, ratio,
               mismatch ? "MISMATCH" : "OK");

        ccsds_destroy(ctx);
        free(orig); free(decoded); free(cbuf);
    }

    printf("\nSelf-test: %s\n\n", all_pass ? "ALL PASSED" : "SOME FAILED");
    return all_pass ? 0 : 1;
}

/* -----------------------------------------------------------------------
 * Benchmark
 * ----------------------------------------------------------------------- */

static int run_benchmark(const ccsds_params_t *params,
                          const void *data, size_t raw_bytes,
                          size_t num_samples)
{
    size_t   cbuf_sz = ccsds_max_compressed_size(params, num_samples);
    uint8_t *cbuf    = (uint8_t *)malloc(cbuf_sz);
    int16_t *decoded = (int16_t *)malloc(num_samples * sizeof(int16_t));
    if (!cbuf || !decoded) { free(cbuf); free(decoded); return -1; }

    ccsds_ctx_t *ctx = ccsds_create(params);
    if (!ctx) { free(cbuf); free(decoded); return -1; }

    /* Warm-up run */
    ccsds_compress(ctx, data, num_samples, cbuf, cbuf_sz);

    /* Timed compression */
    const int RUNS = 5;
    double t_comp = 1e9;
    for (int i = 0; i < RUNS; i++) {
        double t0 = now_sec();
        ssize_t nb = ccsds_compress(ctx, data, num_samples, cbuf, cbuf_sz);
        double t1 = now_sec();
        if (nb > 0 && (t1 - t0) < t_comp) t_comp = t1 - t0;
    }

    ssize_t comp_bytes = ccsds_compress(ctx, data, num_samples, cbuf, cbuf_sz);

    /* Timed decompression */
    double t_decomp = 1e9;
    for (int i = 0; i < RUNS; i++) {
        double t0 = now_sec();
        ccsds_decompress(ctx, cbuf, (size_t)comp_bytes, decoded, num_samples);
        double t1 = now_sec();
        if ((t1 - t0) < t_decomp) t_decomp = t1 - t0;
    }

    double mb   = (double)raw_bytes / (1024.0 * 1024.0);
    double ratio = (double)raw_bytes / (double)comp_bytes;

    printf("Benchmark results (%zu samples, %d threads, J=%d, r=%d):\n",
           num_samples, params->num_threads,
           params->block_size, params->ref_interval);
    printf("  Compressed size  : %zd bytes (%.1f%% of input)\n",
           comp_bytes, 100.0 * (double)comp_bytes / (double)raw_bytes);
    printf("  Compression ratio: %.3f : 1\n", ratio);
    printf("  Compress speed   : %.1f MB/s  (%.3f ms)\n",
           mb / t_comp, t_comp * 1000.0);
    printf("  Decompress speed : %.1f MB/s  (%.3f ms)\n",
           mb / t_decomp, t_decomp * 1000.0);

    /* Thread scaling report */
    printf("\nThread-scaling (compress):\n");
    for (int nt = 1; nt <= HPSC_A53_CORE_COUNT; nt++) {
        ccsds_params_t tp = *params;
        tp.num_threads = nt;
        ccsds_ctx_t *tc = ccsds_create(&tp);
        if (!tc) continue;

        double best = 1e9;
        for (int r = 0; r < RUNS; r++) {
            double t0 = now_sec();
            ccsds_compress(tc, data, num_samples, cbuf, cbuf_sz);
            double t1 = now_sec();
            if ((t1 - t0) < best) best = t1 - t0;
        }
        printf("  %d thread%s: %.1f MB/s  (speedup vs 1T: %.2fx)\n",
               nt, nt == 1 ? " " : "s",
               mb / best,
               (nt == 1) ? 1.0 : (mb / best) / (mb / t_comp) * (double)params->num_threads);
        ccsds_destroy(tc);
    }

    ccsds_destroy(ctx);
    free(cbuf);
    free(decoded);
    return 0;
}

/* -----------------------------------------------------------------------
 * Main
 * ----------------------------------------------------------------------- */

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s <command> [options] ...\n"
        "\n"
        "Commands:\n"
        "  compress   <input> <output>   Compress raw sample file\n"
        "  decompress <input> <output>   Decompress CCSDS file\n"
        "  benchmark  <input>            Measure throughput\n"
        "  selftest                      Run built-in correctness tests\n"
        "\n"
        "Options:\n"
        "  -j J      Block size: 8,16,32,64  (default 16)\n"
        "  -r R      Reference interval (1-4096, default 4096)\n"
        "  -n N      Bits per sample (1-32, default 16)\n"
        "  -t TYPE   Sample type: u8 s8 u16 s16 u32 s32 (default s16)\n"
        "  -p CORES  HPSC A53 cores to use (1-8, default 8)\n"
        "  -k K      Initial k estimate (default 3)\n"
        "  -2        Enable second-extension coding\n"
        "  -R        Restrict to fundamental+split codes\n",
        prog);
}

int main(int argc, char *argv[])
{
    if (argc < 2) { usage(argv[0]); return 1; }

    ccsds_params_t params;
    ccsds_default_params(&params);

    /* Parse global options */
    int argi = 1;
    while (argi < argc && argv[argi][0] == '-') {
        const char *opt = argv[argi++];
        if      (!strcmp(opt, "-j") && argi < argc)
            params.block_size = atoi(argv[argi++]);
        else if (!strcmp(opt, "-r") && argi < argc)
            params.ref_interval = atoi(argv[argi++]);
        else if (!strcmp(opt, "-n") && argi < argc)
            params.bits_per_sample = atoi(argv[argi++]);
        else if (!strcmp(opt, "-t") && argi < argc)
            params.sample_type = parse_type(argv[argi++]);
        else if (!strcmp(opt, "-p") && argi < argc)
            params.num_threads = atoi(argv[argi++]);
        else if (!strcmp(opt, "-k") && argi < argc)
            params.k_init = atoi(argv[argi++]);
        else if (!strcmp(opt, "-2"))
            params.use_second_extension = 1;
        else if (!strcmp(opt, "-R"))
            params.restrict_codes = 1;
        else {
            fprintf(stderr, "Unknown option: %s\n", opt);
            usage(argv[0]);
            return 1;
        }
    }

    if (argi >= argc) { usage(argv[0]); return 1; }
    const char *cmd = argv[argi++];

    if (!strcmp(cmd, "selftest")) {
        return run_selftest();
    }

    if (!strcmp(cmd, "compress")) {
        if (argi + 1 >= argc) { usage(argv[0]); return 1; }
        const char *in_path  = argv[argi++];
        const char *out_path = argv[argi];

        size_t raw_size;
        void  *raw_data = read_file(in_path, &raw_size);
        if (!raw_data) return 1;

        int    bw         = type_bytes(params.sample_type);
        size_t num_samp   = raw_size / (size_t)bw;
        size_t comp_sz    = ccsds_max_compressed_size(&params, num_samp);
        void  *comp_buf   = malloc(comp_sz);
        if (!comp_buf) { free(raw_data); return 1; }

        ccsds_ctx_t *ctx = ccsds_create(&params);
        if (!ctx) { free(raw_data); free(comp_buf); return 1; }

        double t0  = now_sec();
        ssize_t nb = ccsds_compress(ctx, raw_data, num_samp, comp_buf, comp_sz);
        double t1  = now_sec();

        if (nb < 0) {
            fprintf(stderr, "Compression failed: %s\n", ccsds_error_string((int)nb));
            ccsds_destroy(ctx); free(raw_data); free(comp_buf);
            return 1;
        }

        if (write_file(out_path, comp_buf, (size_t)nb) != 0) {
            ccsds_destroy(ctx); free(raw_data); free(comp_buf);
            return 1;
        }

        double mb = (double)raw_size / (1024.0 * 1024.0);
        printf("Compressed: %zu → %zd bytes  ratio=%.3f  %.1f MB/s\n",
               raw_size, nb, (double)raw_size / (double)nb, mb / (t1 - t0));

        ccsds_destroy(ctx); free(raw_data); free(comp_buf);
        return 0;
    }

    if (!strcmp(cmd, "decompress")) {
        if (argi + 1 >= argc) { usage(argv[0]); return 1; }
        const char *in_path  = argv[argi++];
        const char *out_path = argv[argi];

        size_t comp_size;
        void  *comp_data = read_file(in_path, &comp_size);
        if (!comp_data) return 1;

        /* Max output: decode from header */
        size_t max_out = comp_size * 8;  /* generous upper bound */
        void  *out_buf = malloc(max_out);
        if (!out_buf) { free(comp_data); return 1; }

        ccsds_ctx_t *ctx = ccsds_create(&params);
        if (!ctx) { free(comp_data); free(out_buf); return 1; }

        double  t0    = now_sec();
        ssize_t nsamp = ccsds_decompress(ctx, comp_data, comp_size,
                                          out_buf, max_out / 2);
        double  t1    = now_sec();

        if (nsamp < 0) {
            fprintf(stderr, "Decompression failed: %s\n", ccsds_error_string((int)nsamp));
            ccsds_destroy(ctx); free(comp_data); free(out_buf);
            return 1;
        }

        int    bw  = type_bytes(params.sample_type);
        size_t out_bytes = (size_t)nsamp * (size_t)bw;
        if (write_file(out_path, out_buf, out_bytes) != 0) {
            ccsds_destroy(ctx); free(comp_data); free(out_buf);
            return 1;
        }

        double mb = (double)out_bytes / (1024.0 * 1024.0);
        printf("Decompressed: %zu → %zu bytes (%zd samples)  %.1f MB/s\n",
               comp_size, out_bytes, nsamp, mb / (t1 - t0));

        ccsds_destroy(ctx); free(comp_data); free(out_buf);
        return 0;
    }

    if (!strcmp(cmd, "benchmark")) {
        if (argi >= argc) { usage(argv[0]); return 1; }
        const char *in_path = argv[argi];

        size_t raw_size;
        void  *raw_data = read_file(in_path, &raw_size);
        if (!raw_data) return 1;

        int    bw       = type_bytes(params.sample_type);
        size_t num_samp = raw_size / (size_t)bw;

        int ret = run_benchmark(&params, raw_data, raw_size, num_samp);
        free(raw_data);
        return ret;
    }

    fprintf(stderr, "Unknown command: %s\n", cmd);
    usage(argv[0]);
    return 1;
}
