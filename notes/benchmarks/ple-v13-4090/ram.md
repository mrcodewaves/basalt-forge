# BF16 PLE in RAM on the RTX 4090

**Use direct mode for BF16 on this machine.** Preloading the table saved 0.93 seconds across 12 requests but added 47.50 seconds at startup and 37.44 GiB of peak engine RSS. The driver could not page-lock BF16. Both modes produced identical streaming answer hashes for all 12 inputs under the same settings. The previous intermediate table was Q8_0.

## Matched runs on the external-only Unbound v1.3 pack

Medians over six requests per length, with 512 generated tokens each. Startup is seconds to readiness. RAM is peak engine RSS. All four runs peaked at about 21.35 GiB device memory.

| Table and mode | Startup s | RAM GiB | Short decode tok/s | Long decode tok/s | Long prefill tok/s | Long first token s | Short total s | Long total s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ4_NL RAM | 41.69 | 14.71 | 336.4 | 289.2 | 11,535 | 3.221 | 1.531 | 5.203 |
| Q8_0 RAM | 53.41 | 24.24 | 344.9 | 291.3 | 11,511 | 3.230 | 1.491 | 5.186 |
| BF16 RAM | 77.76 | 42.12 | 334.6 | 284.0 | 11,530 | 3.223 | 1.546 | 5.213 |
| BF16 direct | 30.26 | 4.68 | 328.7 | 278.0 | 11,506 | 3.231 | 1.567 | 5.267 |

[Request timings and hashes](ram-requests.csv) · [Rates and acceptance](ram-speed.csv) · [Memory and reads](ram-memory.csv) · [Placement logs](ram-placement.txt)

Q8_0 had the lowest median total time among the RAM runs. The largest gap on long requests was only 27 ms. Different table precisions generate different text, so their draft acceptance and generation rates can differ even when every row is in memory. This experiment measures performance and output identity, with [quality evaluated separately](quality.md).

Within BF16, RAM won 11 of 12 paired elapsed times. It saved 893 ms over the first six requests and 39 ms over the next six, consistent with row caching on the repeated workload. The first long request also grows the KV allocation. BF16 direct recorded 192.6 MiB of reads during the timed interval. The three RAM runs recorded zero.

## Residency and headroom

The GPU driver reported out of memory when registering the 38.15 GiB BF16 table on both RAM starts. The loader continued with pageable host memory. On the first BF16 run, all 42 complete samples of the two large anonymous regions covering the table showed 40,000,896 KiB resident and zero swapped. Engine swap stayed at zero. WSL available memory reached a low of 3,492 MiB and Windows available memory reached 3,864 MiB. These are separate views of shared physical memory. Other workloads could force paging. Q8_0 and IQ4_NL were page-locked.

## Why the checkpoint setting matters

With prompt checkpoints disabled, all four configurations matched their own earlier Phase 1 hashes on the six short prompts and differed on all six long ones. BF16 RAM and BF16 direct still matched each other exactly. Restoring six prompt checkpoints on BF16 RAM recovered all 12 Phase 1 hashes, even at the smaller context ceiling. That points to differences in how prefill is split into parts. The exact numerical source of the divergence was not isolated.

The checkpoint-enabled run also exposed a cost. The engine allocated a 632 MiB checkpoint pool, and the automatic planner left 1.08 GiB for backup expert copies, down from 1.51 GiB. All experts still fit on the GPU, but prompt processing temporarily borrows slots. Only 555 of 817 eligible slots had a backup in RAM. The loader reported that the remaining copies would come from the file. Process reads rose to 11.89 GiB during the timed interval, consistent with those additional reads. Engine swap remained zero.

Peak engine RSS reached 43.49 GiB. Median long prefill dropped to 6,511 tok/s and time to first content rose to 5.695 s. Median long request time was 7.502 s, versus 5.213 s without checkpoints. The checkpoint setting changed both memory placement and generated text, so this is a separate diagnostic run. The automatic placement depends on available memory at startup.

## How to reproduce

December 13, 2026. RTX 4090 24 GiB, 450 W, CUDA 13.5, Release sm_89 under Ubuntu 24.04 WSL2. The 64 GiB Windows host exposed 50.98 GiB to the guest. No WSL or OS settings changed. The [Phase 2 pack and engine](external-pack.md#pack-layout-and-integrity) used the tile path, one slot, INT8 KV, DFlash 2 and all 10,240 experts GPU-resident. Only the PLE rows change precision. The rest of the pack is still NVFP4.

Use M and D from the [pack instructions](external-pack.md#start-the-separate-pack). Run once for each table and mode in order, restarting the server each time. The four primary runs were BF16 RAM, Q8_0 RAM, IQ4_NL RAM and BF16 direct. The final BF16 RAM check changed only `--prompt-cache` to 6. It is separate from the four-way comparison.

```bash
T=BF16
MODE=ram
bin/basalt serve "$M" --host 127.0.0.1 --port 18137 --alias ple1 --vision off \
  --max-context 40960 --max-running 1 --drafter dflash2 --spec 8 --kv int8 \
  --kv-resident 32768 --prefill 4096 --vram-reserve-mib 512 --resident-experts \
  --expert-cache auto --expert-profile data/profiles/qwen4exp-40x256.prof \
  --prompt-cache 0 --conversation-cache-mib 0 --ple-io "$MODE" \
  --ple-file "$D/Qwen4-35B-A3B-Unbound-engram-$T.gguf_file"
```

After an excluded “Say ready.” warm-up, use [streaming request IDs 0–11](../sc117-4090/README.md#request-reconstruction) in order. Temperature zero, thinking off, 512 output tokens and zero reused prompt tokens. The short prompts have 64–69 tokens and the long prompts 36,881–36,887. Prefixes differ, while most long input text repeats. Repeated rows can benefit from the direct reader’s cache. Report medians over six requests per length and pooled acceptance. Single sequential starts do not establish small speed differences or predict day-to-day variance.

The earlier [Phase 1 run](README.md) used a 262,144-token ceiling and prompt checkpoints. Here the 40,960 ceiling reduces the pinned KV allocation from 2.58 to 0.40 GiB and still fits every request. These results do not establish that BF16 RAM fits at 262K. Prompt checkpointing changes where the engine splits work even when no tokens are reused. With checkpoints disabled, the [session engine](../../../src/program/serve/session_engine.cpp) can defer short prompt work into generation windows. The [prompt timer](../../../src/program/serve/request_prefill.cpp) then records as little as 0.1 ms. Ignore the inflated short prefill rates in the raw data. Prefer client time to first content and total latency for short requests.

Startup ends at the server’s weights-loaded message. Linux VmHWM measures peak engine RSS including file mappings. Device-wide GPU usage, Linux available memory and engine swap were sampled about every 0.4 s. Windows available memory was sampled every 0.5 s. Read deltas use /proc process read_bytes between samples inside the timed requests, so they can miss boundary reads and do not measure physical drive activity directly. The BF16 allocation was also sampled through /proc/smaps approximately every two seconds during the first run. Raw local logs and scripts are in .forge/ple2ram.
