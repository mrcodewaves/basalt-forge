# Forge development and measurements

December 13, 2026 · [Build and serve](../../README.md) · [Measurement data](data/)

## What is available

| State | Work |
|---|---|
| Published on [develop](https://github.com/mrcodewaves/basalt-forge/tree/develop) | Ada build and serving support, A3B scale-copy fix, IQ4_XS gate/up fusion, GDN state updates and greedy sampling improvements |
| Published on develop | Lookup without draft weights, window-wide FP8 reads, shorter hyper-connection kernels, NVFP4 prompt expert packing, grouped block selection and INT8 attention fallback |
| Experimental | [Grouped Q8_1 expert activations](data/grouped.patch) with Forge scheduling. Tile uses 16-bit activations and remains the baseline. |
| Published on develop | [External PLE table selection and IQ4_NL, Q8_0 and BF16 comparisons](../../notes/benchmarks/ple-v13-4090/README.md) |
| Phase 2 | [Separate Unbound v1.3 pack without embedded PLE rows](../../notes/benchmarks/ple-v13-4090/external-pack.md) |

The published [lookup](https://github.com/mrcodewaves/basalt-forge/commit/76b716fce) and [CUDA changes](https://github.com/mrcodewaves/basalt-forge/commit/67496b285) contain the source used for the optimized tile build. The binary hashes identify the original local runs. A rebuild embeds a new revision stamp.

## RTX 4090 results

Ubuntu 24.04 under WSL2, RTX 4090 24 GiB at 450 W, CUDA 13.5, Release sm_89, one running request. The Unbound trials used INT8 KV, 32,768 resident cells, a 262,144-token ceiling, all 10,240 experts GPU-resident and the PLE table in RAM. The DFlash 2 window was eight rows.

### Kernel work on Unbound v1.2 Standard

| Basalt fixture | Before | After | Change |
|---|---:|---:|---:|
| Conversation | 252.5 | 269.3 | +6.7% |
| Structured output | 491.3 | 553.5 | +12.7% |
| Prose | 211.0 | 220.0 | +4.3% |
| 32K engine prefill | 10,314 | 11,859 | +15.0% |
| 32K client prefill | 8,876 | 9,921 | +11.8% |

Rates are tokens/s, averaged over two starts per build in A–B–B–A order. [Run records](data/kernel-runs.csv) include output counts and timing. The 32K fixture had 33,323 input tokens with zero reuse. Structured verification fell from 14.96 to 13.27 ms per window with the same accepted draft count. On the local numerical checks, 511 score rows and 896 greedy token IDs matched the baseline. This is a limited regression check. It does not establish full-model BF16 quality.

The port adapts [YonVanom’s kernels](https://github.com/YonVanom/basalt-ada/tree/37c63959d717934cc8b20049a22804a5730d1083) while retaining Forge’s accumulation order. The attention fallback helped scattered selections most. Grouping alone did little for the main verifier, which already handled whole windows on its fused path.

### Choosing the expert path on Unbound v1.3 Standard

| Paired evaluation | Tile | Grouped |
|---|---:|---:|
| HumanEval+ | 145/164 | 148/164 |
| MBPP+ | 288/378 | 296/378 |
| Reasoning | 192/200 | 194/200 |
| Tool use, strict | 406/500 | 400/500 |
| Unwanted tool calls, lower is better | 31/100 | 37/100 |
| Coding throughput | 383.4 tok/s | 489.6 tok/s |

Grouped passed 14 coding tasks that tile missed and lost three. It cut client time by 20.5% on 94 identical coding responses. When a tool was required the builds were nearly tied, 346/400 versus 345/400. When no tool applied, grouped made eight calls that tile avoided and avoided two that tile made. Both paths reproduced 64/64 sampled responses after restart. Use independent authorization before executing consequential calls.

[Paired results and intervals](data/quality.csv) cover both full [EvalPlus](https://github.com/evalplus/evalplus) suites, 100 [GSM8K](https://github.com/openai/grade-school-math) and 100 [BIG-Bench Hard](https://github.com/suzgunmirac/BIG-Bench-Hard) items, 500 [BFCL v4](https://gorilla.cs.berkeley.edu/leaderboard.html) cases and four retrieval checks near 30K. The strict no-tool score required a completed nonempty answer with no call. Each build received one attempt at temperature zero with thinking disabled. These are local results on selected tasks. The two builds were run sequentially. No live tools were executed.

## Engram table status

Both Standard packs embed an IQ4_NL n-gram table of about 10.73 GiB. With `--ple-io ram`, Forge holds the full table in host memory. With `--ple-io direct`, it reads rows from the pack on demand using a bounded cache. The setting changes residency, not precision.

Use `--ple-file PATH` to select one compatible external table at startup. The separate 21.29 GiB Unbound v1.3 pack requires this option. The original 32.02 GiB pack retains its embedded default. A Q8_0 or BF16 table changes only the embeddings. A more precise table does not restore information lost in quantized expert weights.

## Reading the numbers

[SC117 streaming results](https://github.com/mrcodewaves/basalt-forge/blob/develop/notes/benchmarks/sc117-4090/decode-rerun.md), native fixtures and coding-suite throughput use different prompts, response lengths and sampling. Compare rows within one experiment. For benchmark methodology and launch settings see [measurement notes](data/README.md).
