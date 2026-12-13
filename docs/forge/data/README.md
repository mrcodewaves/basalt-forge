# Measurement notes

The CSVs summarize local experiments with one RTX 4090, driver 621.47, CUDA 13.5.79 and the Qwen4-35B-A3B Unbound Standard NVFP4 packs from [nokeepai](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt). The model revision is separate from the engine revision.

## Native fixtures

[kernel-runs.csv](kernel-runs.csv) contains the timed values from four fresh launches, before, after, after, before. The builds included local edits over `88daa07c577e044db5d7e79d961e3dd6803bd48d`. The recorded binary hashes distinguish the builds. Each used [v1.2](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt/tree/v1.2), the same fixtures and profile, and the following arguments. Use a fresh log directory per run.

```bash
bin/basalt-bench --model "$PACK" --engine "$ENGINE" --fixtures "$PWD/data/bench" \
  -t conv,struct,prose -p 32768 --seed 42 -r 1 -o json --logs "$LOGDIR" -- \
  --max-context 262144 --max-running 1 --drafter dflash2 --spec 8 --kv int8 \
  --kv-resident 32768 --prefill 4096 --vram-reserve-mib 512 --ple-io ram \
  --resident-experts --expert-cache auto --expert-profile data/profiles/qwen4exp-40x256.prof
```

## Task evaluation

[quality.csv](quality.csv) compares the after build with a separate grouped build on [v1.3](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt/tree/v1.3). [SHA-256 hashes](builds.sha256) identify the executables and profile. The summary rows overlap their component rows. Each item counts once within its suite. Delta and paired bootstrap intervals use percentage points, grouped minus tile, with 30,000 paired resamples and seed 4090. Throughput divides total generated tokens by summed engine decode time. Client totals exclude startup.

The tests used one fresh server per path, tile then grouped. Both disabled prompt and conversation caches. Response caps were 1,536 tokens for coding and reasoning, 650 for tools and 90 for retrieval. EvalPlus HumanEval+ v0.1.10 and MBPP+ v0.2.0 used [the upstream sanitizer and evaluator](https://github.com/evalplus/evalplus/tree/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e) in an isolated sandbox. Extended passes require passing both base and extra tests.

Sampled sources used Python 3.12 with seed 4090 restarted per file. Reasoning used GSM8K test, 50 Boolean expressions and 50 five-object logical deductions, scored on the normalized final line. Tool use sampled 100 each from simple Python, multiple, parallel, parallel multiple and irrelevance. The [BFCL Python checker](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval) compared calls and arguments. The no-call rule is specific to this evaluation. These data are not an official leaderboard submission.

## Reproducing the grouped variant

The [experimental patch](grouped.patch) changes the NVFP4 expert selector while keeping Forge scheduling. The normal build uses tile. Use a separate clean checkout at `0b59068db` to keep both binaries available. From its repository root, run the following before the [standard build](../../../README.md).

```bash
git apply --check docs/forge/data/grouped.patch
git apply docs/forge/data/grouped.patch
```

Grouped changes activation rounding and can produce different answers. The published comparison uses Unbound v1.3 on one RTX 4090. It does not establish general numerical equivalence.
