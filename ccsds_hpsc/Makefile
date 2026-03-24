# ============================================================================
# Makefile  –  CCSDS 121.0-B Lossless Compression for NASA HPSC
# ============================================================================
#
# Targets:
#   make              → build ccsds_hpsc binary (host architecture)
#   make hpsc         → cross-compile for HPSC AArch64 (requires CROSS_CC)
#   make test         → build & run unit tests
#   make clean        → remove build artefacts
#
# HPSC cross-compilation:
#   Set CROSS_CC to your AArch64 cross-compiler, e.g.:
#     make hpsc CROSS_CC=aarch64-linux-gnu-gcc
#
# NEON acceleration is enabled automatically when compiling for AArch64.
# ============================================================================

# --- Toolchain ------------------------------------------------------------
CC        ?= gcc
CROSS_CC  ?= aarch64-linux-gnu-gcc

# --- Directories -----------------------------------------------------------
SRCDIR    := src
INCDIR    := include
TESTDIR   := tests
BUILDDIR  := build
HPSC_DIR  := build_hpsc

# --- Sources ---------------------------------------------------------------
SRCS      := $(SRCDIR)/ccsds_compress.c   \
             $(SRCDIR)/ccsds_preprocess.c  \
             $(SRCDIR)/ccsds_rice.c

MAIN_SRC  := $(SRCDIR)/main.c
TEST_SRC  := $(TESTDIR)/test_ccsds.c

# --- Compiler flags --------------------------------------------------------

# Base flags shared between host and cross builds
BASE_CFLAGS := \
    -std=c11          \
    -Wall             \
    -Wextra           \
    -Wpedantic        \
    -Wshadow          \
    -Wstrict-prototypes \
    -fno-strict-aliasing \
    -D_POSIX_C_SOURCE=200809L \
    -D_DEFAULT_SOURCE \
    -I$(INCDIR)       \
    -I$(SRCDIR)

# Host (development/test) build: full debug + sanitizers
HOST_CFLAGS := $(BASE_CFLAGS) \
    -O2                        \
    -g                         \
    -DDEBUG

# Link flags (pthread is required for multi-core operation)
LDFLAGS     := -lpthread -lm

# --- HPSC / AArch64 optimisation flags ------------------------------------
#
# Cortex-A53 specific tuning:
#   -mcpu=cortex-a53          enable A53-specific scheduling and ISA selection
#   -march=armv8-a+crc        ARMv8-A baseline + CRC extension (HPSC supports)
#   -mfpu=neon-fp-armv8       NEON + VFPv4  (already implied by aarch64)
#   -ftree-vectorize          auto-vectorise loops with NEON
#   -funroll-loops            unroll inner coding loops
#   -fomit-frame-pointer      more registers available in leaf functions
#   -falign-functions=64      align functions to cache-line boundary
#   -falign-loops=16          align hot loops to 16 bytes
#   -fdata-sections           allow linker dead-stripping
#   -ffunction-sections
#
# For the HPSC radiation-tolerant build add:
#   -mno-unaligned-access     safer on some memory controllers
#   -ffreestanding            no host OS runtime assumptions
# -------------------------------------------------------------------------

HPSC_CFLAGS := $(BASE_CFLAGS)          \
    -O3                                 \
    -mcpu=cortex-a53                    \
    -march=armv8-a+crc                  \
    -ftree-vectorize                    \
    -funroll-loops                      \
    -fomit-frame-pointer                \
    -falign-functions=64                \
    -falign-loops=16                    \
    -fdata-sections                     \
    -ffunction-sections                 \
    -DHPSC_TARGET                       \
    -DNDEBUG

HPSC_LDFLAGS := $(LDFLAGS) -Wl,--gc-sections

# ============================================================================
# Host build
# ============================================================================

OBJS := $(patsubst $(SRCDIR)/%.c, $(BUILDDIR)/%.o, $(SRCS))

$(BUILDDIR)/%.o: $(SRCDIR)/%.c | $(BUILDDIR)
	$(CC) $(HOST_CFLAGS) -c $< -o $@

$(BUILDDIR)/main.o: $(MAIN_SRC) | $(BUILDDIR)
	$(CC) $(HOST_CFLAGS) -c $< -o $@

$(BUILDDIR)/ccsds_hpsc: $(OBJS) $(BUILDDIR)/main.o
	$(CC) $^ -o $@ $(LDFLAGS)

ccsds_hpsc: $(BUILDDIR)/ccsds_hpsc

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

# ============================================================================
# Test build (host)
# ============================================================================

$(BUILDDIR)/test_main.o: $(TESTDIR)/test_ccsds.c | $(BUILDDIR)
	$(CC) $(HOST_CFLAGS) -c $< -o $@

$(BUILDDIR)/test_ccsds: $(OBJS) $(BUILDDIR)/test_main.o
	$(CC) $^ -o $@ $(LDFLAGS)

test: $(BUILDDIR)/test_ccsds
	@echo "--- Running unit tests ---"
	$(BUILDDIR)/test_ccsds

# ============================================================================
# HPSC AArch64 cross-compile build
# ============================================================================

HPSC_OBJS := $(patsubst $(SRCDIR)/%.c, $(HPSC_DIR)/%.o, $(SRCS))

$(HPSC_DIR)/%.o: $(SRCDIR)/%.c | $(HPSC_DIR)
	$(CROSS_CC) $(HPSC_CFLAGS) -c $< -o $@

$(HPSC_DIR)/main.o: $(MAIN_SRC) | $(HPSC_DIR)
	$(CROSS_CC) $(HPSC_CFLAGS) -c $< -o $@

$(HPSC_DIR)/ccsds_hpsc: $(HPSC_OBJS) $(HPSC_DIR)/main.o
	$(CROSS_CC) $^ -o $@ $(HPSC_LDFLAGS)
	@echo ""
	@echo "=== HPSC AArch64 binary: $@ ==="
	@$(CROSS_CC) -dumpmachine || true

hpsc: $(HPSC_DIR)/ccsds_hpsc

$(HPSC_DIR):
	mkdir -p $(HPSC_DIR)

# ============================================================================
# Convenience targets
# ============================================================================

.PHONY: all hpsc test clean selftest help

all: ccsds_hpsc

selftest: ccsds_hpsc
	$(BUILDDIR)/ccsds_hpsc selftest

clean:
	rm -rf $(BUILDDIR) $(HPSC_DIR)

help:
	@echo "Targets:"
	@echo "  make              Build host binary ($(BUILDDIR)/ccsds_hpsc)"
	@echo "  make test         Build and run unit tests"
	@echo "  make selftest     Run built-in self-test"
	@echo "  make hpsc         Cross-compile for HPSC AArch64 (set CROSS_CC)"
	@echo "  make clean        Remove build outputs"
	@echo ""
	@echo "Cross-compile example:"
	@echo "  make hpsc CROSS_CC=aarch64-linux-gnu-gcc"

# Re-run tests whenever sources change
$(BUILDDIR)/test_ccsds: $(OBJS)
