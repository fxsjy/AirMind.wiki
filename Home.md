# AirMind Wiki

**AirMind** is a zero-dependency Zig + Apple Metal local AI agent and OpenAI / Anthropic (`/v1/messages`) inference engine built specifically for **Qwen4-35B-A3B** (35B total / 3B active MoE) on Apple Silicon Macs (16 GiB to 128 GiB).

## Performance on Apple Silicon

[**v0.4.1: startup, prefill and hybrid drafting**](Metal-Performance-041) explains what changed, what did not improve, and how to reproduce the numbers. On an M4 Pro with 48 GiB and GSQ-RCO-IQ3_XXS, three-run wall medians reached **948 tok/s for a 2K prompt**, **133 tok/s generating Python**, and **159 tok/s copying Zig**. The 128K run checked execution, not retrieval quality.

[Installation and usage](https://github.com/fxsjy/AirMind#quick-start) · [Release downloads](https://github.com/fxsjy/AirMind/releases)

## Archive

[Early Metal through v0.3.2](Performance-Optimization-Journey) documents the original IQ4 and IQ2 kernels, experiments and hardware estimates. Those results use different weights and workloads.

## Historical measurements (`v0.3.2`, Apple M4 Pro 48 GiB)

| Workload | Model | Throughput | Hardware Roofline Utilization |
| --- | --- | ---: | ---: |
| Prefill (`M=1024` chunk, isolated MSL 4.0 MPP) | `UD-IQ4_XS` (256K ctx) | **875–880 tok/s GPU** (`1164 ms`) | ~83% of `7.66 TFLOPS` real ceiling |
| Prefill (`M=1024` chunk, isolated MSL 4.0 MPP) | `UD-IQ2_XXS` (256K ctx) | **887–902 tok/s GPU** (`1135 ms`) | ~84% of `7.66 TFLOPS` real ceiling |
| 54.5K Real Codebase (Claude Code Workload) | `UD-IQ4_XS` (MMA + Split-K QSA) | **712 wall (719 GPU) prefill · 55.5–59.3 decode** | ~O(1) sparse attention across 256K |
| Speculative Decode (Short Code / YAML, DFlash2) | `UD-IQ4_XS` | **114.5 wall / 120.5 GPU tok/s** | ~91% |
| Built-in Agent REPL (`think=low`, 1K+ tok) | `UD-IQ4_XS` | **98.3 tok/s wall** | ~90% |
| Pure Single-Token Decode (`--no-spec`) | `UD-IQ4_XS` | **63.7 GPU tok/s** (`15.7 ms`) | ~90% |
| 16 GiB Model (`UD-IQ2_XXS`, DFlash2) | `UD-IQ2_XXS` | **110–116.5 wall / 124.1 GPU tok/s** | ~92% |
