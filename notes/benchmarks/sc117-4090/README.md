# SC117 Qwen4-35B-A3B on one RTX 4090

[Follow-up decode optimizations and benchmark rerun](decode-rerun.md)

2026-12-11 · WSL2 Ubuntu 24.04 · i9-14900K · GeForce RTX 4090 24 GiB, 450 W limit · NVIDIA 621.47

Basalt Forge finished a 512-token answer to a fresh 36.9K-token prompt about **0.93 s sooner** than Strata with lookup disabled. Its median first token arrived 1.20 s sooner. Strata generated text faster and finished the short request about **0.21 s sooner**. These timings apply to this workload. A longer answer or a cached conversation changes the balance.

## Measured results

Each cell is the median of six requests. Rates use the server's token counters. First token and total are client seconds, from sending the request to the first nonempty delta and the end of the stream. The two servers may partition their internal timings differently.

| Engine and vision mode | Short decode tok/s | Short first token | Short total | Long prefill tok/s | Long decode tok/s | Long first token | Long total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basalt off | 195.25 | 0.108 | 2.736 | 8969.85 | 185.05 | 4.122 | 6.892 |
| Basalt GPU 0 | 194.35 | 0.107 | 2.747 | 9153.75 | 184.95 | 4.038 | 6.810 |
| Basalt dynamic | 194.45 | 0.108 | 2.750 | 9218.60 | 184.50 | 4.009 | 6.790 |
| Strata off | 221.70 | 0.222 | 2.528 | 6951.85 | 204.70 | 5.325 | 7.825 |
| Strata GPU | 218.45 | 0.235 | 2.584 | 7033.35 | 203.20 | 5.263 | 7.781 |

Keeping vision available changed median decode by less than 0.5% on Basalt and at most 1.5% on Strata. Small differences can reflect run order, clocks and warm-up. Strata's first measured short request with a resident encoder ran at 173.2 tok/s, followed by 215.8–222.3. The first request of its lookup-enabled reference also started slowly. These six observations per cell cannot isolate the cause.

Before timing vision runs, each encoder read the word on [the logo](../../../assets/basalt-lockup-light.png) correctly. Text requests contained no images. All 10,240 experts remained GPU-resident. After the long requests, device usage was 22,340 MiB for Basalt GPU, 20,362 MiB for Basalt dynamic and 22,322 MiB for Strata GPU. Strata starts the encoder at the first picture and can unload it after 120 seconds idle. Basalt dynamic is useful for occasional pictures. Image encoding latency and answer quality were outside the timed comparison.

## Evidence and run order

[Per-request measurements](runs.csv) include the exact message hash, random prefix, token counts and timing fields. The CSV preserves execution order. Each numbered block contains three short requests followed by three long ones. Every block started with an excluded warm-up asking for the word ready, capped at eight tokens.

- Vision off ran B1, S1, S2, B2. B denotes Basalt, S denotes Strata.
- Resident GPU vision ran BV1, V1, V2, BV2. BV denotes Basalt, V denotes Strata. Each Basalt block used a fresh server. Strata used one process for the two consecutive blocks in each condition.
- BD1 and BD2 used Basalt dynamic in one process. Vision modes ran sequentially, so the comparison between modes is descriptive.
- SV1 and SV2 are an excluded pilot. They overlapped model conversion and verification with WSL memory pressure. Decode fell as low as 55.2 tok/s. Both blocks were repeated after the jobs finished.
- A1 and A2 are separate Strata references with suffix lookup, vision off, and no MTP sidecar. A1 explicitly disabled MTP and A2 used the normal 256K launcher. Both used the native plain window and reported suffix drafts. Medians were 227.65 and 206.35 tok/s for short and long generation. Short rates ranged from 171.2 to 237.2 tok/s. The startup and cache policies can vary between launches.

## Configuration

- Basalt Forge `db425a98fda3d0f6c1330d776aa67a624646648a`, Release, qwen4exp, sm_89, CUDA 13.5.79. Binary SHA-256 `6931bf3b086b94d06d8e9774f5a84e7b1c86d2142f3cb8c62709f82080c7413c`.
- Strata q4_lite engine 0.1.77, packaged CUDA 13.0, terminal 0.1.78. Engine SHA-256 `3add5eaac248f1c29ed9f5f6b68484511015993ec2aa702b3992d31c0bab0ade`.
- Both used SC117 Qwen4-35B-A3B abliterated UD-IQ4_XS, native experts, the PLE table in RAM, a single slot, INT8 KV, 262144 context capacity, 32768 resident KV cells, prefill ceiling 4096 and a requested 512 MiB VRAM reserve. Each engine managed its own memory and actual chunk sizes. Basalt logged 3840-token chunks on long reads. Neither engine loaded an MTP sidecar. Strata used its native GGUF configuration with `--spec 2 --suffix-draft 0 --lookup-max-t 0`. Basalt used `--spec 0`. Both reported zero drafts for every matched request.
- Basalt conversion used `python tools/convert/convert.py --gguf SHARD1 --compat-bf16 --out PACK --no-vision`. For the vision pack replace `--no-vision` with `--mmproj mmproj-BF16.gguf`. Check each with `--verify PACK` in place of `--out PACK`. Both verified 1022 main-model tensors with zero differences under the converter's rules. The final next-n draft block is omitted. Strata's dense.bin and Basalt's text pack dense section were byte-identical. The converter's default Flash-Next display name for the text pack was overridden with the SC117 API alias.
- Run `bin/basalt serve PACK --host 127.0.0.1 --port 8081 --max-running 1 --vision off --max-context 262144 --kv int8 --kv-resident 32768 --prefill 4096 --vram-reserve-mib 512 --expert-profile data/profiles/qwen4exp-40x256.prof --expert-cache auto --ple-io ram --resident-experts --spec 0 --alias qwen4-35b-a3b-custom-sc117-qwen4-abliterated-ud-iq4-xs`. For the vision pack use `--vision 0` or `--vision dynamic`. Strata's GPU run added its bare `--vision` flag and GPU strata-vision sidecar with the same projector.

| File | SHA-256 |
|---|---|
| GGUF shard 1 | `7cfc30e5159a67346061c2084cf4e65f068b2b0ad17c12f255903767acdf317f` |
| GGUF shard 2 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| Unsloth mmproj-BF16.gguf | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

## Request reconstruction

One user message per streaming OpenAI chat request, temperature zero, max_tokens 512, chat_template_kwargs.enable_thinking false, stream_options.include_usage true. All 60 matched requests returned 512 completion tokens, zero reasoning tokens and zero cached input tokens. Paired prompts had identical hashes and reported lengths. Token counts were 64–69 and 36,881–36,887. A 256K limit does not measure performance on a full 256K prompt.

Prepend the CSV prefix and one LF to each UTF-8 prompt. The short prompt has no trailing newline.

```text
Write a detailed tutorial with examples about implementing an LRU cache in Python.
```

The long prompt starts with the first line below. Append the second line for i from 1 through 920, with LF after every line. Substitute service from (indexer, scheduler, cache, worker, router) at zero-based index i mod 5 and action from (completed, queued, retried, deferred) at index i mod 4. Evaluate the remaining expressions as integers.

```text
Use these sample application logs as background. Then write a detailed Python tutorial for designing an LRU cache with examples and tests.
Event {i} from the {service} service: request {173*i+19} was {action} after {i%97} milliseconds. The source path was /srv/app/tasks/job_{i%31}.py.
```
