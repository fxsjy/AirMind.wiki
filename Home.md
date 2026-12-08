# AirMind Wiki

**AirMind** is a zero-dependency Zig + Apple Metal local AI agent and OpenAI / Anthropic (`/v1/messages`) inference engine built specifically for **Qwen4-35B-A3B** (35B total / 3B active MoE) on Apple Silicon Macs (16 GiB to 128 GiB).

## Documentation Index

- **[Performance Optimization Journey (v0.1.0 → ba5312c)](Performance-Optimization-Journey)** — How we pushed zero-dependency Zig + Metal inference from **46.8 tok/s** to **112.9 wall / 116.0 GPU tok/s** on Apple M4 Pro 48 GiB (`UD-IQ4_XS`) and **94–106 wall / 108.8 GPU tok/s** on 16 GiB `UD-IQ2_XXS`, reaching **88%–91% of practical M4 Pro hardware roofline** with 100% lossless output.

## Current Headline Numbers (`ba5312c`, Apple M4 Pro 48 GiB)

| Workload | Model | Throughput | Hardware Roofline Utilization |
| --- | --- | ---: | ---: |
| Prefill (`M=1024` chunk) | `UD-IQ4_XS` (128K ctx) | **786.9 tok/s GPU** (`1301 ms`) | ~90% |
| Speculative Decode (Short Code / YAML, DFlash2) | `UD-IQ4_XS` | **112.9 wall / 116.0 GPU tok/s** | ~88% |
| Built-in Agent REPL (`ctx ~4.3K`, `think=low`) | `UD-IQ4_XS` | **94.6 tok/s wall** | ~90% |
| 2K-Context Speculative Decode (DFlash2) | `UD-IQ4_XS` | **85.5 wall / 87.8 GPU tok/s** | ~88% |
| Pure Single-Token Decode (`--no-spec`) | `UD-IQ4_XS` | **61.1 GPU tok/s** (`16.36 ms`) | ~90% |
| 16 GiB Model (`ctx=24K`, DFlash2) | `UD-IQ2_XXS` | **94.2–105.6 wall / 108.8 GPU tok/s** | ~91% |
