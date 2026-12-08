# AirMind Performance Optimization Journey (Early Metal → `ba5312c`)

Over a focused sprint of low-level Apple Metal kernel engineering, speculative decoding research, and interleaved A/B silicon profiling on **Apple M4 Pro (48 GiB, 20-core GPU, 273 GB/s nominal / ~220 GB/s practical Metal STREAM bandwidth)**, AirMind's **Qwen4-35B-A3B** decode throughput climbed from **46.8 tok/s** to **112.9 wall / 116.0 GPU tok/s** (**2.41× speedup**) on 4-bit `UD-IQ4_XS` and **94–106 wall / 108.8 GPU tok/s** on 16 GiB `UD-IQ2_XXS` — all with **zero external dependencies**, **100% lossless numerical accuracy** (`--temp 0` bit-exact verified), and **zero extra resident RAM**.

![AirMind Decode Throughput Progression](images/decode_progression.png)

---

## 1. End-to-End Optimized Metal Pipeline

AirMind runs the entire hybrid **Qwen4-35B-A3B** architecture (30 Gated Delta Net linear-attention layers + 10 QSA sparse-attention layers + 256-expert top-8 MoE + Hyper-Connections + PLE) natively in `src/qwen4.metal` and `src/dflash2.zig`:

```mermaid
flowchart LR
    A["L1 + L2 Disk Prefix Cache<br/>(Instant System+Tools Restore)"] --> B["Chunked Prefill (M=1024)<br/>FP16 64x64 SGM + QSA Indexer<br/>786.9 tok/s GPU"]
    B --> C["Native Metal DFlash2 Drafter<br/>5-layer SWA + Conv + 90K Shortlist<br/>~3.0-4.0 ms / block (B=3..4)"]
    C --> D["Vectorized M<=4 Verify<br/>Zero-xn_hc HC Mix + Pre-weighted half4 MoE<br/>25.3 ms / cycle"]
    D --> E{"Exact Lossless<br/>Accept / Rollback"}
    E -- "Accepted (avg 3.2-3.5 tok)" --> C
    E -- "Mismatch (0.02 ms)" --> F["Exact GDN / KV / PLE Rollback"]
    F --> C
```

---

## 2. Version-by-Version Optimization Timeline

| Milestone / Version | Key Commits | Core Engineering Changes | Measured Impact (M4 Pro 48 GiB) |
| --- | --- | --- | --- |
| **Prefill Foundation** | `5962cfe`, `bb84864`, `803c647` | Unlocked `M=1024` prefill chunks, `BM=64×BN=64` FP16 `simdgroup_matrix` GEMM, packed FP16 MoE `BM=64/32/16` with zero-bank-conflict 8×8 swizzle, atomic expert bucketing, and tiled GDN/QSA | Prefill jumped **~640 → 790 tok/s** (`M=1024`) |
| **Long-Context Scaling** | `9befc87`, `aa7be4c`, `f7f485f` | `Q8_0` quantized KV cache, native GPU **QSA Lightning Indexer** (`top_k=2048`), 2-tier L1/L2 disk prefix cache, and 24K / 32K / 128K adaptive context windows | 46.5K NIAH prefill **646–652 tok/s**; instant warm-turn prompt restore |
| **Single-Token Decode** | `cd72dda` | Coalesced `Q6_K`/`Q5_K`/`Q8_0`/`IQ4_XS`/`Q4_K` 2-row/SG MatVec kernels, parallel top-8 router, and PLE prefetch | `M=1` Decode **46.8 → 58.5 tok/s** (`IQ4_XS`), **62.6 tok/s** (`IQ2_XXS`) |
| **Lossless `blk.40` MTP (`v0.1.0`)** | `38bb79b`, `c1083c6` | `half4 X_T` `M<=4` verify, deduplicated `IQ4_XS` MoE, zero-alloc stack candidate sampler under `repeat_penalty`, fixed 256 KiB PLE rollback bug, and `IQ2_XXS`/`IQ2_XS` `M=1` fast paths | `UD-IQ4_XS` Decode **58.5 → 74–76 tok/s** (CPU overhead cut to `0.08s` per 128 tok) |
| **90K Shortlist & F16 Router (`v0.1.1` / `v0.1.2`)** | `4826cc6`, `b8f0b8d`, `34b2f4d` | Repacked 40 MoE routers `F32 → F16` at load (**-42 MiB**, +34% router speed), confidence-gated adaptive `k=1..3` MTP, and lossless ~90K frequency shortlist LM Head (2.2× faster draft, ~1.08 ms/draft) | Chinese QA & 1K-prompt decode **+16%**, `IQ4` **66–78 wall / 82 GPU**, `IQ2` **82 wall / 90 GPU**, 16G M4 Air **40–50 tok/s** |
| **Native Metal DFlash2 (`v0.1.3`)** | `2881e02`, `7e8cb78` | Zero-dependency native Metal **DFlash2** block-diffusion drafter (`models/Qwen4-35B-A3B-DFlash2-Q8_0.gguf`, 411 MiB), 5-layer tap capture at `[20,24,28,32,36]`, 2-stage parallel Top-16 (`3.07 → 0.12 ms`, 25.6× faster), causal `B=3..4` truncation, and auto-skipping `blk.40` MTP (**-566 MiB net RAM on 48G**) | Short YAML broke **103.2 wall / 107.8 GPU tok/s** (+30% over MTP); Python code **95.5 tok/s**; zero story regression via EMA narrowing |
| **Long-Context Split-K (`v0.1.4`)** | `dd5a5bc` | Replaced barrier-heavy DFlash2 SWA with zero-barrier 1-warp `exp2` + **8-split FlashDecoding** (`draft` 1.05s → 0.41s at 2K ctx); switched `forwardBatch` QSA from 2-TG prefill flash to **16-split FlashDecoding** | 2K-context decode **+27.6%** (`58.3 → 74.4 tok/s`); Agent REPL (`ctx ~4K`) **+36.8%** (`63.4 → 86.7 tok/s`) |
| **Silicon-Level Kernel Polish (`ba5312c`)** | `ba5312c` | Zero-branch pre-weighted `half4 moe_act_u` pipeline (**MoE Down -21.8%**), zero-`xn_hc` fused `M<=4` HC Mix (**-13.3%**, -20 MiB/cycle), branchless 3-`uint` `Q4_K`/`Q5_K` scale unpack (**GDN Proj -8.5% to -12.8%**), `k_f16_matmul_m4` shared `buf_x_trans`, and **40/40-layer coalesced `IQ2_XXS`/`XS`/`S`/`IQ3_XXS`** kernels | **Short YAML 112.9 wall / 116.0 GPU tok/s** (+9.1%); **2K YAML 85.5 / 87.8** (+11.2%); **Agent REPL 94.6 tok/s**; **16G `UD-IQ2_XXS` +5% to +14%** across all modes |

---

## 3. Deep Dive: Inside the `ba5312c` Kernel Polish

Rather than guessing, we instrumented `forwardBatch(M=4)` with a per-component GPU breakdown profiler and ran **same-second interleaved A/B comparisons** against `v0.1.4` (`4439b6c`) to eliminate thermal and background-task drift.

![M=4 DFlash2 Verify Kernel Breakdown](images/m4_verify_breakdown.png)

### Four High-Impact Kernel Breakthroughs

1. **Zero-Branch Pre-Weighted `half4` MoE Pipeline (`MoE Down+HC`: `5.27 → 4.12 ms`, `-21.8%`)**
   - Previously, `k_moe_gate_up_dedup_m4` wrote `[M][8][512]` FP32 activations, forcing `k_moe_down_combine_dedup_m4` to execute 4 divergent `if (s0..s3 != 0xFF)` branches, random slot gathers, and repeated `top_w` multiplications inside the innermost `Q4_K` loop.
   - Now `k_moe_gate_up_dedup_m4` pre-multiplies by `top_w` (0 for inactive tokens) and writes a compact L2-resident `half4 moe_act_u[u][512]` (128 KiB total). `k_moe_down_combine_dedup_m4` turns into a pure branchless `half4` vectorized `Q4_K` dot product.
2. **Zero-`xn_hc` Fused `M<=4` HC Mix (`HC Mix (80×)`: `3.60 → 3.12 ms`, `-13.3%`)**
   - Previously, `k_hc_norm_trans_m4` wrote both FP32 `xn_hc` (128 KiB) and `half4 buf_x_trans` (64 KiB), and `k_hc_up_m4` performed 4 strided FP32 loads from `xn_hc` plus 16 global reads of `lo` per superblock.
   - Now `k_hc_norm_trans_m4` writes **only** `buf_x_trans` (eliminating 20 MiB of intermediate traffic across 80 layers), `k_hc_down_m4` runs 1-row/SG (130 TGs = full 20-core occupancy), and `k_hc_up_m4` caches `lo` in 2 KiB `threadgroup half4 lo_sh[256]` for a single vectorized `half4` FMA across all 4 tokens.
3. **Branchless 3-`uint` `Q4_K` / `Q5_K` Scale Unpacking (`GDN Proj`: `M=4` `5.63 → 5.15 ms`, `M=1` `4.68 → 4.08 ms`)**
   - Replaced 16 branchy byte-level `get_scale_min_k4()` calls per superblock with a single branchless 3-`uint` bitmask unpack (`unpack_k4_scales`) across `k_matmul_kquant_m4`, `k_moe_down_combine_dedup_m4`, `dot_q4_k_2row`, and `dot_q5_k_2row` (~1.55 GB of weights per `M=4` verify).
4. **Shared `buf_x_trans` Across F16 Routers, Experts & Attention Projections**
   - Added `k_f16_matmul_m4` (1-row/SG = 128 TGs) so 40 F16 MoE routers, deduplicated MoE experts, and `Q8_0` shared experts reuse one single `buf_x_trans`; `QSA wq/wk/wv` and `GDN qkv_gate/beta_alpha` similarly share their transposed input buffer, eliminating ~90 redundant transpose dispatches per verify cycle.

---

## 4. 16 GiB MacBook Air (`UD-IQ2_XXS`) Optimization & Hardware Adaptation

Inspecting all 40 layers of `UD-IQ2_XXS` revealed a mixed quantization layout:
- `ffn_gate_exps` / `ffn_up_exps`: 24× `IQ2_XXS` (`type 16`) + 8× `IQ2_XS` (`type 17`) + 8× `IQ2_S` (`type 22`)
- `ffn_down_exps`: 24× `IQ2_XS` (`type 17`) + 8× `IQ2_S` (`type 22`) + 8× `IQ3_XXS` (`type 18`)

All four 2–3 bit grid quantizations share one compact vectorized `sub32_iq2_f4` helper that loads each 32-element activation slice (`float4[8]`) into registers once across multiple rows. Wiring this into both `M=2..4` (`k_moe_gate_up_batch`, `k_moe_down_combine_batch`) and `M=1` (`k_moe_gate_up_silu`, `k_moe_down_combine`) — along with coalesced `Q8_0` shared-expert fast paths and zero-`xn_hc` HC Mix — delivered **+5% to +14% gains across every single `UD-IQ2_XXS` workload with 0 extra RAM**:

![16 GiB UD-IQ2_XXS Interleaved A/B Comparison](images/iq2_16g_comparison.png)

### Adaptive Memory & Speculative Routing Across Mac Tiers

```mermaid
flowchart TD
    M["Detect Unified Memory & GPU working_set"] --> R16{"<= 18 GiB RAM?<br/>(16 GiB MacBook Air / VM)"}
    R16 -- Yes --> M16["Default: UD-IQ2_XXS (10.6 GiB resident, 24K ctx)<br/>DFlash2 skips blk.40 MTP (~0 MiB net RAM delta)<br/>Streaming fallback auto-disables REPL think"]
    R16 -- No --> R32{"24–32 GiB RAM?"}
    R32 -- Yes --> M32["Default: UD-IQ4_XS (32K ctx)<br/>DFlash2 skips blk.40 MTP (-566 MiB net RAM)"]
    R32 -- No --> M48["48+ GiB RAM (M4 Pro / Max / Ultra)<br/>Default: UD-IQ4_XS (128K ctx, 18.7 GiB mapped)<br/>DFlash2 replaces blk.40 MTP (-566 MiB net RAM)"]
```

---

## 5. Engineering Lessons: What We Tested and Intentionally Reverted

Every optimization had to win a **same-second interleaved A/B test** with lossless accuracy. Several textbook ideas lost on real Apple M4 silicon and were cleanly reverted:

| Experiment | Expected Gain | Measured Reality on Apple M4 Pro | Root Cause |
| --- | --- | --- | --- |
| **DFlash2 `M=8` (`w=7`) vs Causal `M=4` (`w=3`)** | Higher acceptance length (`AL=4.76`) | **`M=4` beat `M=8` by +25–35%** | In a 256-expert top-8 MoE, `M=8` activates ~44 unique experts/layer (`~55 ms` verify) vs ~22 at `M=4` (`25.3 ms`). Because Qwen4 DFlash2 is strictly causal, running `B_active = 1 + n_draft = 4` is 100% mathematically equivalent for positions `1..3` at half the verify cost. |
| **Double-buffered `18 KiB` `k_gemm_f16_sgm` / `k_gemm_q_sgm64`** | Halve barriers (`128 → 64`) | **Regressed `+8.3 ms` on QSA Proj** | Jumping from `9 KiB` (`3 TGs/core`) to `18 KiB` (`1 TG/core`) cut GPU occupancy 3×, outweighing barrier savings. |
| **On-the-fly `Q5_K`/`Q6_K` dequant inside `M=1024` GEMM** | Eliminate FP16 staging buffer traffic | **Regressed `+10.8 ms` on GDN Proj** | Across 16 M-tiles, repeating complex `Q5_K` bit-unpacking 16× cost more ALU than 1× `k_dequant_to_f16` + pure FP16 MMA (`Q8_0` fused dequant kept for 16G fallback where `buf_w_f16` is absent). |
| **1-pass Chunked WY (`C=32`) GDN Prefill** | Replace scalar recurrence with MMA | **Regressed `+155 ms` per 1K tok** | Launching `grid=(32, 4)` caused all 4 V-tiles to recompute `KK/T/W/QK` 4× redundantly while `28 KiB` shmem dropped occupancy. |
| **`M=4` Deduplicated `half4` MoE on `UD-IQ2_XXS`** | Mirror `+21.8%` `IQ4_XS` MoE win | **Regressed `-10%` on `IQ2_XXS`** | 4.5-bit `IQ4_XS` is bandwidth-bound (extra inactive `half4` lanes are free); 2.1-bit `IQ2_XXS` is LUT/ALU-bound, so `22 × 4 = 88` token-expert evaluations did 2.75× more work than `4 × 8 = 32` in the coalesced batch kernel. |
| **Batched `M=4` QSA Split-K (`k_qsa_attn_splitk_m4`)** | Read Q8 KV cache once for 4 tokens | **Regressed `-10%` at 2K/4K ctx** | Holding 4 × `float4` output accumulators (`64+` live FP32 registers) triggered register spilling in the inner KV loop. |

---

## 6. Practical Hardware Roofline Accounting (`ba5312c`)

On Apple M4 Pro (20 GPU cores, 273 GB/s nominal LPDDR5X / ~220 GB/s practical single-process Metal STREAM ceiling):

![Apple M4 Pro Practical Hardware Roofline Utilization](images/roofline_budget.png)

- **`M=4` DFlash2 Verify (`25.3 ms/cycle`)**: Reads **~3.75 GB** of weights per cycle (~2.00 GiB dense + ~1.49 GiB across ~22 unique MoE experts). Pure DRAM transfer at 220 GB/s takes `17.0 ms`; adding irreducible GDN recurrence (`1.07 ms`), QSA attention (`0.36 ms`), and 600+ dependent kernel launches yields a hard engineering floor of **`~20–21 ms`**. At `25.3 ms`, AirMind already captures **~82–88%** of the practical ceiling.
- **`M=1` Single-Token Decode (`16.36 ms` = `61.1 tok/s` GPU)**: Reads **~2.64 GB** (`161 GB/s` effective) vs a `~14.5–15.0 ms` floor (**~90% utilization**).
- **`M=1024` Prefill (`1301 ms` = `786.9 tok/s` GPU)**: Competes directly against lightweight MLX `oQ4e` (812–864 tok/s) while preserving higher-precision 5/6/8-bit mixed `UD-IQ4_XS` weights (**~90% utilization**).

---

## 7. Reproducing These Benchmarks

```zsh
# Build Release binary & run unit tests
zig build && zig build test

# 1. M=1 Decode + M=1024 Prefill GPU component profiler
P1024=$(python3 -c 'print("hello " * 1000)')
./zig-out/bin/airmind chat --iq4 --profile --no-spec -n 1 -p "$P1024"

# 2. DFlash2 Short OpenAPI YAML (112.9 wall / 116.0 GPU tok/s on M4 Pro 48 GiB)
./zig-out/bin/airmind chat --iq4 --seed 42 -n 256 \
  -p "Write a clean OpenAPI 3.0 YAML specification for a user authentication service with login, refresh, and profile endpoints."

# 3. 16 GiB Model (UD-IQ2_XXS, ctx=24K, 105.6 wall / 108.8 GPU tok/s on M4 Pro)
./zig-out/bin/airmind chat --iq2 -c 24576 --seed 42 -n 400 \
  -p "Write a complete self-contained Python implementation of a Red-Black Tree with insert, search, and in-order traversal."
```
