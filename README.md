# llm-stack

A from-scratch C11 LLM inference engine and quantization stack built to study and benchmark original (FP32) vs. quantized (`Q8_0`, `Q4_0`) models on CPU.

## Goals

- Implement a complete Llama-style Transformer inference engine in pure C11 with zero external ML dependencies.
- Build an offline quantizer and quantized GEMV kernels (`Q8_0` and `Q4_0`, bit-compatible with GGML blocks).
- Compare FP32, `Q8_0`, and `Q4_0` across quality (Perplexity, KL divergence, logit cosine similarity) and system metrics (RAM, throughput in `tokens/s`, effective memory bandwidth).
- Optimize hot paths with OpenMP and AVX2/FMA intrinsics, then add zero-copy GGUF support for modern small LLMs.

## Roadmap

- [x] **`v0.1.0` — Math Core (`ops.c`)**: `rmsnorm`, numerically stable `softmax`, `matmul_f32`, `rope_apply` (`NORM` & `NEOX`), `swiglu`, build system, and sanitizer-backed unit tests.
- [ ] **`v0.2.0` — FP32 Inference Engine**: `mmap` loader (`model.c`), MHA/GQA + KV Cache (`transformer.c`), BPE tokenizer (`tokenizer.c`), sampling (`sampler.c`), and `run` CLI.
- [ ] **`v0.3.0` — Quantization (`Q8_0` & `Q4_0`)**: FP16 block scales, 4-bit split-half packing, `.qbin` format, and W8A32/W8A8/W4A32/W4A8 matmul kernels (`quant.c`).
- [ ] **`v0.4.0` — Comparison Harness**: `compare` CLI measuring Perplexity, KL divergence, cosine similarity, memory footprint, and bandwidth.
- [ ] **`v0.5.0` — CPU Optimization**: OpenMP multithreading + AVX2/FMA SIMD kernels with scalar parity tests and roofline benchmarks.
- [ ] **`v1.0.0` — GGUF Support**: Zero-copy GGUF parser running modern small LLMs in F16/F32, `Q8_0`, and `Q4_0`.

## Build & Test

```bash
# Debug build with AddressSanitizer + UndefinedBehaviorSanitizer (clang)
make test

# Optimized native release build (gcc)
make test MODE=release

# Download baseline TinyStories 15M weights + tokenizer into models/
make download-15m
```
