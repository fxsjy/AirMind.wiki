# AirMind v0.4.1: where inference time went

The comparison starts at `ee333c3`, not at the earliest Metal build. All three builds use the same GSQ weights. `09c5165` is the first optimization checkpoint; `af07a5e` is the engine in v0.4.1. The main improvement is **less work per request**, not a faster single-token decoder.

![Wall decode by workload](https://raw.githubusercontent.com/fxsjy/AirMind/v0.4.1/assets/metal-performance.svg)

## What changed

1. **Startup:** independent Metal queues prepare resident weights while the host initializes. Single-turn requests reserve KV space for the tokenized input and output budget. With a fixed 8192-token window, first-byte latency still fell from 601 to 453 ms. The default-window improvement is larger because it includes allocation savings.
2. **Prefill:** grouped experts read normalized half-precision activations by token index instead of making eight copies. GDN redistributes state columns across smaller threadgroups without changing the four-lane reduction. On eligible macOS 26+ devices, paired MPP kernels write half-precision low-rank activations and combine four HC streams before storing the output. Disabling multiply-add contraction at the stream sum preserved the original rounding in the GPU tests.
3. **Verification:** compatible IQ projections share expert weights between adjacent tokens. Q5_K and Q6_K kernels unpack four weights together. A wider validation batch was not automatically faster: in exploratory Python runs, moving from four to five positions raised verification time from about 23 to 39 ms per cycle. The default stays at most four.
4. **Drafts:** DFlash2 recomputes non-finite Q8 partial sums in FP32. For greedy generation, a 24-token suffix can propose a continuation from the last 4096 committed tokens. If the two latest complete matches conflict, the neural drafter runs instead. On a history hit, pending KV updates still run before target verification. This helps copying much more than novel code.

### Three-build comparison

Apple M4 Pro (48 GiB), Zig 0.17.1 ReleaseFast, GSQ-RCO-IQ3_XXS, DFlash2, greedy `chat --no-think`. Medians of three fresh processes per build after a warm-up, rotating build order. The [fixed suite](https://github.com/fxsjy/AirMind/blob/v0.4.1/scripts/bench_suite.py) recorded matching stdout hashes and token counts across all 90 timed runs in these ten cases. Rates are wall-clock tok/s unless labeled GPU. Results are workload-specific, not a model quality assessment.

| Case / metric | `ee333c3` | `09c5165` | `af07a5e` (v0.4.1 engine) |
| --- | ---: | ---: | ---: |
| `startup` first output byte, default context (ms) | 823.42 | 450.06 | 453.41 |
| `fixed` first output byte, 8192 context (ms) | 601.18 | 443.36 | 453.30 |
| `p2k` prefill, 2048 input tokens | 746.71 | 901.72 | 948.35 |
| `p2k` GPU prefill | 842.52 | 923.29 | 971.02 |
| `python` decode | 116.39 | 130.29 | 132.94 |
| `chinese` decode | 76.98 | 81.91 | 83.56 |
| `yaml` decode | 119.44 | 131.33 | 133.10 |
| `csv` decode | 58.51 | 139.78 | 141.83 |
| `primes` decode | 64.69 | 149.24 | 150.84 |
| `copy` decode, repeated Zig declarations | 100.53 | 138.84 | 159.37 |
| `plain` Python decode, `--no-spec` | 63.48 | 63.67 | 63.12 |

`startup` uses the CLI default (262144 allocated tokens in the original build, 256 for this request in both later builds). All other cases use `-c 8192`. Median peak RSS for `startup` fell from 3925 to 408 MiB, while `fixed` remained near 515 MiB and `p2k` grew from 871 to 1049 MiB with larger prefill chunks. RSS is not the total unified memory required by the model. These are warm-file-cache results, not cold disk startup or server throughput.

**Output compatibility.** In additional single-round checks, `mixed` (Python with Chinese comments) differed from `ee333c3` with speculative decoding, but `mixed-plain` matched. The synthetic 8192-token prompt differed from `ee333c3` both with and without speculation (`p8k`, `p8k-plain`). `09c5165` and this revision agreed on all four cases and the fixed-seed `sample` case. Differing outputs are excluded from the comparison above. Disabling speculation does not reverse changes to sparse attention or prefill chunking.

### Long-context checks and limitations

Single runs of the current build using the suite's repeated-text inputs, not cross-build speed comparisons. The machine started Cool before each case; for 32K and above macOS thermal state was sampled about every two seconds. Warm periods are included here, **not** in the Cool-only medians above. Auto mode remained enabled.

| Input tokens | Wall prefill (tok/s) | GPU prefill (tok/s) | First byte (s) | Output tokens | Decode (tok/s) | Observed state |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8192 | 902.06 | 910.24 | 9.32 | 128 | 71.66 | Cool at endpoints |
| 32768 | 840.38 | 901.83 | 39.85 | 89 | 92.13 | Cool |
| 65536 | 842.70 | 847.47 | 78.06 | 21 | 91.33 | Cool to Warm |
| 131072 | 822.63 | 826.66 | 159.78 | 128 | 69.91 | Cool to Warm |

The 8K run used the suite's endpoint checks only. The 64K output ended after 21 tokens, so its decode rate is not a steady-state estimate. These tests check execution, not retrieval accuracy. A separate single-round comparison of the locally available `Uncensored-AD-IQ4_XS` variant matched `09c5165` on `python`, `plain`, `copy` and `p2k`. This is not a retest of UD-IQ4_XS or the 16 GiB presets.

## Reproduce the comparison

From a v0.4.1 checkout with local model weights and an independently built baseline:

```sh
zig build -Doptimize=ReleaseFast
python3 scripts/bench_suite.py ./airmind-baseline ./zig-out/bin/airmind \
  --model ~/.airmind/models/GSQ-RCO-IQ3_XXS --rounds 3 --rest 1 \
  --cases startup fixed python chinese yaml csv primes copy plain p2k \
  --csv results.csv
```

Use a fresh CSV path. The suite checks thermal state and Low Power Mode at process boundaries. It rejects mismatched output or token counts rather than reporting a speedup. Do not enable `AIRMIND_CHECK_NUMERICS` or `--profile` for timing. Use them separately to inspect non-finite events and synchronized stage costs. [Full procedure](https://github.com/fxsjy/AirMind/blob/v0.4.1/README.md#reproduce-the-benchmarks).
