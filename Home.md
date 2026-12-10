# AirMind Wiki

**AirMind** is a zero-dependency Zig + Apple Metal local AI agent and OpenAI / Anthropic (`/v1/messages`) inference engine built specifically for **Qwen4-35B-A3B** (35B total / 3B active MoE) on Apple Silicon Macs (16 GiB to 128 GiB).

## Documentation Index

- **[Performance Optimization Journey (Early Metal → v0.3.2)](Performance-Optimization-Journey)** — How we pushed zero-dependency Zig + Metal inference from **46.8 tok/s** to **114.5 wall / 120.5 GPU tok/s** on Apple M4 Pro 48 GiB (`UD-IQ4_XS`), **110–116.5 wall / 124.1 GPU tok/s** on `UD-IQ2_XXS`, and **880–902 tok/s** `M=1024` Prefill (~83% of M4 Pro's measured `7.66 TFLOPS` MMA silicon ceiling) with **256K default context** and 100% lossless output.

## Current Headline Numbers (`v0.3.2`, Apple M4 Pro 48 GiB)

| Workload | Model | Throughput | Hardware Roofline Utilization |
| --- | --- | ---: | ---: |
| Prefill (`M=1024` chunk, isolated MSL 4.0 MPP) | `UD-IQ4_XS` (256K ctx) | **875–880 tok/s GPU** (`1164 ms`) | ~83% of `7.66 TFLOPS` real ceiling |
| Prefill (`M=1024` chunk, isolated MSL 4.0 MPP) | `UD-IQ2_XXS` (256K ctx) | **887–902 tok/s GPU** (`1135 ms`) | ~84% of `7.66 TFLOPS` real ceiling |
| 54.5K Real Codebase (Claude Code Workload) | `UD-IQ4_XS` (MMA + Split-K QSA) | **712 wall (719 GPU) prefill · 55.5–59.3 decode** | ~O(1) sparse attention across 256K |
| Speculative Decode (Short Code / YAML, DFlash2) | `UD-IQ4_XS` | **114.5 wall / 120.5 GPU tok/s** | ~91% |
| Built-in Agent REPL (`think=low`, 1K+ tok) | `UD-IQ4_XS` | **98.3 tok/s wall** | ~90% |
| Pure Single-Token Decode (`--no-spec`) | `UD-IQ4_XS` | **63.7 GPU tok/s** (`15.7 ms`) | ~90% |
| 16 GiB Model (`UD-IQ2_XXS`, DFlash2) | `UD-IQ2_XXS` | **110–116.5 wall / 124.1 GPU tok/s** | ~92% |
