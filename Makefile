CC      ?= gcc
STD     := -std=c11 -D_POSIX_C_SOURCE=200809L
WARN    := -Wall -Wextra -Wpedantic -Wshadow
LDFLAGS := -lm

MODE ?= debug

ifeq ($(MODE),debug)
    # Clang ships compiler-rt (ASan/UBSan) out of the box
    CC      := clang
    CFLAGS  := $(STD) $(WARN) -g -O0 -fsanitize=address,undefined -fno-omit-frame-pointer
    LDFLAGS += -fsanitize=address,undefined
else ifeq ($(MODE),release)
    CFLAGS := $(STD) $(WARN) -O3 -march=native -DNDEBUG
else ifeq ($(MODE),omp)
    CFLAGS := $(STD) $(WARN) -O3 -march=native -fopenmp -DUSE_OMP -DUSE_AVX2 -DNDEBUG
    LDFLAGS += -fopenmp
else
    $(error Unknown MODE '$(MODE)'. Use debug, release, or omp)
endif

BUILD_DIR := build/$(MODE)

.PHONY: all debug release omp test test-ops download-15m download-110m clean

all: test-ops

debug:
	$(MAKE) MODE=debug test

release:
	$(MAKE) MODE=release test

omp:
	$(MAKE) MODE=omp test

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# Math core (ops.c)
$(BUILD_DIR)/ops.o: ops.c ops.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/test_ops: tests/test_ops.c $(BUILD_DIR)/ops.o tests/test_framework.h ops.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -I. tests/test_ops.c $(BUILD_DIR)/ops.o -o $@ $(LDFLAGS)

test-ops: $(BUILD_DIR)/test_ops
	@./$(BUILD_DIR)/test_ops

test: test-ops

# Model downloads
download-15m:
	@bash scripts/download_models.sh 15m

download-110m:
	@bash scripts/download_models.sh 110m

clean:
	rm -rf build llm
