# Phase 1 validation and reproduction

December 13, 2026. One RTX 4090, 24 GiB, 450 W limit, WSL2 Ubuntu 24.04, 50.98 GiB guest RAM, driver 621.47, CUDA 13.5, Release sm_89. Local develop d583ec679a4aec98982c17e80a5fa0b3dd0bb6a0 with existing uncommitted tile optimizations and the override changes. The SHA-256 values below identify the actual binaries. The commit alone cannot reproduce this working tree. No grouped build, model repacking, full-model download or publishing.

## Artifact checks

| Input | Bytes | SHA-256 |
|---|---:|---|
| Original bin/basalt saved as .forge/ple1/old | — | 4d977b65f857530ab703d721cdc7d262023b621e5d1809c7926893216a522ca3 |
| Rebuilt bin/basalt | — | d3ff9fee379706d049efe7325b58b938d523e75fccf7a80ce687747ab546a76a |
| Unbound v1.3 NVFP4 pack | 34,384,265,959 | bbb7b9e60006ad5665f79d268019fb1d3bb7ec97ab38c3025a12c9ebab294c82 |
| IQ4_NL payload | 11,520,258,048 | cd720cc0146767267d846b745fe9f2b70387e768f77801dea57b92cdcf4c53da |
| IQ4_NL file | 11,520,258,144 | 7e16a003d22a8ae4ce18dd1b4fe654b87df42d2abb42434885c47b5db0b4e5e1 |
| Q8_0 file | 21,760,487,616 | 5264f7d48ed90012e76c38346b24baa1d7e104bec5ddf56f1f343c1d1b93b17c |
| BF16 file | 40,960,917,696 | 22a34c867826fc41e5e24d40a110de1d3771466139cc04bedcd85dbe96032eed |

The extraction read the BASALTMF v2 section directory and meta JSON. The gguf section begins at 18,278,776,832 and the tensor offset is 540,344,320. The 128 × 160,003,584 IQ4_NL rows at byte 18,819,121,152 went unchanged behind a 96-byte single-tensor GGUF v3 header. A separate read verified the payload hash. The other two files come from [the pinned engram directory](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/dfff6911c8723190bcb8429b2b0b36b42cb264df/engram). Neither split header establishes checkpoint identity. The file digests matter.

## Commands

```bash
source .forge/activate
cmake --build build-4090-135 --target basalt -j12
M=/mnt/d/Basalt-Forge/models/Unbound-v1.3/Qwen4-35B-A3B-Unbound-NVFP4.basalt
D=/mnt/d/Basalt-Forge/engram/Unbound-v1.3
python -m unittest serve.tests.test_config
python tests/program/qwen4_ple_file_test.py bin/basalt "$M"
ctest --test-dir build-4090-135 -R '^(gguf_reader_test|gguf_split_test|ple_reader_.*|loader_test|ple_bf16_parity|ple_gather_pool_test|ple_q5_1_parity|exl3_ngram_parity)$' --output-on-failure
flags=(--max-context 262144 --max-running 1 --drafter dflash2 --spec 8 --kv int8
       --kv-resident 32768 --prefill 4096 --vram-reserve-mib 512 --resident-experts
       --expert-cache auto --expert-profile data/profiles/qwen4exp-40x256.prof)
T=IQ4_NL
bin/basalt serve "$M" --host 127.0.0.1 --port 18137 --alias ple1 --vision off "${flags[@]}" \
  --ple-io direct --ple-file "$D/Qwen4-35B-A3B-Unbound-engram-$T.gguf_file"
```

Use Q8_0 or BF16 for T, omit --ple-file and its argument for embedded, or change direct to ram for preload. The 62 config tests, nine malformed or missing overrides and ten selected CTests passed. No full-suite claim.

## Identity gate

[Counts and hashes](identity.txt) compare the saved binary, rebuilt binary without an override and rebuilt binary with external IQ4_NL. Each used RAM and direct separately. All 10,240 experts were placed on the GPU. The six sessions used tools/forced_score_agreement.py's session and read_ids helpers with --serve --model "$M", the same engine flags, --ppl-out and the respective PLE options. Feed these requests in order at temperature zero.

1. GEN 1 score=128 score_top=32 with the first 640 flattened data/bench/prefill.ids tokens. The engine emitted positions 128–638 inclusive. Compare complete TSV bytes including targets, scores, normalizers and top candidates.
2. GEN 256 on each of conv.ids, struct.ids and prose.ids.
3. GEN 128 after 4,096 prefill.ids tokens. All stopped at 30.

Each IDs file records 511 forced IDs, 798 free-generation IDs and five END separators. The two independent digests matched across all six runs before either higher-precision download began. Direct load plans totaled 21,061,623,808 bytes. RAM plans totaled 32,581,881,856 bytes, exactly one IQ4_NL payload more. The external direct reader held the standalone descriptor with O_DIRECT. The embedded payload was never added as a second preload. The pack remains mapped for its other weights.

## Measurements

The run scripts, input fixtures and raw outputs are local to the benchmark machine. Files under .forge/ple1 include qa.py, verify.py, bench.py, extra.py, grade.py, score_extra.py, results.py, per-run JSONL, token IDs, TSVs, startup logs, engine.mem and GPU samples. Use the scripts only in a fresh results directory to preserve the original evidence. Relative benchmark paths assume the project root. The [streaming request recipe](../sc117-4090/README.md#request-reconstruction) uses IDs 0–11 in order, one discarded warm-up, temperature zero, thinking off and 512 generated tokens. Each group of six has different prefixes. The long bodies share many n-grams, so the row cache warms even with zero prompt reuse. A fresh server per configuration retains this within-run warmup. This is a workload comparison, without revision ABBA, full-distribution KLD or 256K accuracy claims.

Startup is wall time to the server's weights-loaded message. TTFT ends at first nonempty streamed content. Decode and prefill rates use engine timers. Acceptance pools accepted and proposed drafts. Engine RSS uses /proc VmHWM, including file-backed mappings. GPU memory samples use device-wide nvidia-smi roughly every 0.4 s. Reads use Linux process read_bytes, which can differ from physical SSD traffic across WSL. The speed-only delta uses samples inside the request interval and can miss boundary reads. Total reads include startup and any additional quality tasks, so compare only similar workloads. An O_DIRECT file descriptor on WSL does not establish Windows cache behavior.

The [40 local tasks](quality.md) use cases.json and checks.json under .forge/unbound-13. Code was graded inside network-isolated Bubblewrap with CPU, memory and process limits. All checks must pass, including required ValueError cases. Tool calls are scored as data only. Direct reasoning allows 140 tokens. The [supplement](supplement.csv) uses .forge/unbound-eval13/reason.json rows 0–199 and tools.json rows 400–499. Reasoning uses a 1,536-token cap and normalized final answers. Irrelevance requires a nonempty normal stop with zero tool calls. Single attempts, no actual tools executed. No benchmark prompts or generated programs are included in the exported CSVs.
