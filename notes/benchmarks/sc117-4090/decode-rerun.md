# Qwen4-35B-A3B decode on the RTX 4090

2026-12-11 · SC117 abliterated UD-IQ4_XS · one RTX 4090 at its 450 W limit · WSL2 · NVIDIA 621.47

The optimized build generated **13.3% more tokens per second on short requests** and **12.6% more on long requests** than the original executable in the same session. With vision off, Strata still generated faster. On a fresh 36.9K-token input, Basalt's faster prefill let it finish a 512-token answer 1.11 s sooner.

## Results

Medians from [108 timed requests in run order](decode-rerun.csv). Rates are engine-reported tokens per second. First token and total are client seconds. The two Basalt vision-off rows use 12 requests per workload across two passes. Other rows use six per workload.

| Engine and vision mode | Short decode | Short total | Long prefill | Long decode | Long first token | Long total |
|---|---:|---:|---:|---:|---:|---:|
| Basalt original, off | 189.80 | 2.812 | 9032.20 | 180.40 | 4.093 | 6.934 |
| Basalt optimized, off | 214.95 | 2.491 | 8978.75 | 203.05 | 4.117 | 6.643 |
| Strata, off | 221.80 | 2.513 | 7037.90 | 205.60 | 5.260 | 7.749 |
| Basalt optimized, GPU encoder | 221.70 | 2.418 | 9133.70 | 208.90 | 4.046 | 6.505 |
| Strata, GPU encoder | 218.55 | 2.587 | 6986.45 | 203.25 | 5.300 | 7.848 |
| Basalt optimized, dynamic | 214.10 | 2.502 | 9156.35 | 202.65 | 4.036 | 6.572 |
| Strata launcher, suffix lookup, off | 230.20 | 2.373 | 6970.00 | 206.75 | 5.319 | 7.790 |

**Prefill.** The ratio of the two pooled Basalt vision-off medians gives a 0.59% decrease. Matching each input within each pass gives a median change of −0.06%, mean −0.12%, range −1.06% to +0.32%. The slowest and fastest prompts vary more than that. These observations are consistent with approximately flat prefill. They do not establish exact equivalence. The benchmark held prompt processing settings fixed and the patch leaves the prefill implementation unchanged.

**Vision.** With both GPU encoders loaded, Basalt led by 1.4% short and 2.8% long. Both three-request blocks showed the same direction. A short Strata GPU run reached 223 tok/s and one long run dipped to 192.7. Basalt GPU used 22,338 MiB after the long requests versus 20,360 MiB for dynamic. The resident mode's roughly 3% gain over dynamic was unexpected. It persisted across both starts at similar clocks. GPU allocation or scheduling with the second CUDA process could contribute, but this comparison does not isolate the cause. The image check is separate from timed text requests.

**Repeatability.** The optimized build produced the same answer hashes on 12 of 12 repeated inputs and across both vision modes. Original-build repeats matched on 0 of 12. The original and optimized outputs therefore cannot be treated as bitwise-equivalent inference. Matching answers across reruns measures repeatability only. No KLD or answer quality test was performed.

## Why decode improved

Nsight Systems CUDA graph node traces used a warm-up and a 24-token completion on the first short prompt. Comparing the last 20 complete intervals between Q6_K output projections showed where the engines differed. Kernel times below are medians in microseconds. Concurrent streams overlap, profiling adds overhead, and the kernels' responsibilities differ. These numbers cannot be added up to predict wall time.

- Basalt replayed a GDN state update taking about 240 µs each token. The single-row path now writes state and convolution history in place using the existing commit bookkeeping. It also overlaps independent gate and Z projection work. The replay disappeared from the development trace.
- A greedy scan of the vocabulary took about 66 µs on Basalt. Strata's argmax kernel took about 4 µs. Issuing multiple loads together reduced Basalt's scan to about 15 µs in the development trace. The Q6_K output projection itself was close at 448 versus 445 µs.
- Strata combined the expert gate and up projections with their activation. Basalt now also fuses the small IQ4_XS computation, SwiGLU and Q8_1 packing, schedules activation quantization alongside routing and uses the existing eight-lane reduction for the A3B Q4_K down projection.
- The A3B hyper-connection kernel now reserves shared memory for one row when decoding one token. The new width test also exposed overlapping scale writes in the original kernel. It copied two 16-byte chunks into an eight-half row, which holds only one. The copy count now follows the scale stride. The original A3B kernel failed the new comparison. The corrected build passed it ten times in succession.

A larger router grid, a different projection kernel and prefetch experiments did not give a convincing net gain. They are excluded.

## Reproduction and evidence

Use the [model hashes, build settings, launch flags and prompt reconstruction](README.md) from the original run. Join `input_id` to that report's [prefixes](runs.csv) and verify the resulting message against `sha256`. The short inputs are 64–69 tokens and the long ones 36,881–36,887. Context capacity is 262,144. All measured requests used temperature zero, thinking off, no cached input, 512 completion tokens, a single slot and 32,768 GPU-resident INT8 KV cells. All 10,240 experts fit in GPU memory. The matched arms had zero draft tokens. The regular Strata launcher is a separate reference.

- A used the preserved executable with SHA-256 `6931bf3b086b94d06d8e9774f5a84e7b1c86d2142f3cb8c62709f82080c7413c`, built from `db425a98fda3d0f6c1330d776aa67a624646648a`. The subsequent baseline commit `8e1a5441e2ddea6e9d29ecdeff54fb436613f99d` added only benchmark notes.
- B used `99bb4cdb867ba7d67ae8245ca5d37c7b23bdde9c`, executable SHA-256 `9881d5fe3c20b2dad9a408c637cdb13c8e7932c1ca5c522d80ac73a59a232380`. Both Basalt builds used CUDA 13.5.79 and Release sm_89. No experimental flags were used in timed runs.
- Strata used q4_lite 0.1.77, terminal 0.1.78, packaged CUDA 13.0 and engine SHA-256 `3add5eaac248f1c29ed9f5f6b68484511015993ec2aa702b3992d31c0bab0ade`.

The following block medians show the full order. Each block used an excluded warm-up, three short requests and three long requests. Block 1 used inputs 0–5 and block 2 used 6–11. Basalt restarted for every block. Consecutive Strata blocks shared one server. For vision, each server first read the Basalt logo correctly. The vision-off A/B sequence brackets a matched Strata run. The second A/B pass reversed the order.

| Run | Engine | Short decode | Long decode | Long prefill |
|---|---|---:|---:|---:|
| orig1 | A | 189.8 | 180.9 | 8911.3 |
| new1 | B | 215.9 | 203.6 | 8901.0 |
| strD1 | Strata | 223.6 | 205.2 | 7018.4 |
| strD2 | Strata | 218.2 | 205.7 | 7057.4 |
| new2 | B | 214.7 | 202.8 | 9149.8 |
| orig2 | A | 190.1 | 180.4 | 9182.4 |
| newV1 | B GPU vision | 221.3 | 208.3 | 9102.1 |
| strV1 | Strata GPU vision | 219.1 | 203.2 | 6939.3 |
| strV2 | Strata GPU vision | 218.0 | 203.3 | 7022.3 |
| newV2 | B GPU vision | 222.1 | 209.1 | 9165.3 |
| newD1 | B dynamic | 214.3 | 202.7 | 9160.4 |
| newD2 | B dynamic | 213.7 | 202.1 | 9152.3 |
| revN1 | B | 214.5 | 202.8 | 8835.1 |
| revO1 | A | 189.8 | 180.4 | 8838.5 |
| revO2 | A | 189.4 | 180.2 | 9154.8 |
| revN2 | B | 215.1 | 203.0 | 9173.0 |
| std1 | Strata launcher | 228.9 | 206.5 | 7011.8 |
| std2 | Strata launcher | 231.5 | 209.2 | 6928.2 |

The previous session measured 195.25 and 185.05 tok/s on the same original executable. This session's 189.80 and 180.40 were lower, possibly from runtime conditions or the original overlapping writes. All gains above use this session's reruns.

## Regression checks

The optimized build passed 142 CPU and 169 GPU tests. The 11 GPU skips matched the previous suite by name. The added GPU test is `hc8_parity_a3b`. Separate checks compared the IQ4_XS/Q4_K expert output with the existing grouped reference, and the one-row GDN update with the separate state and convolution commits.

After the full suite, a control run with `--exp gdn_in_place=0` repeated inputs 0–5. All six answers matched the optimized build byte for byte. These six controls are separate from the timed comparison.
