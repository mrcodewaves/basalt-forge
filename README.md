# Basalt Forge

Local LLM inference for a single **NVIDIA GeForce RTX 40-series GPU** (Ada Lovelace, `sm_89`). Forge focuses on Qwen4-35B-A3B, with a C++/CUDA engine and a Python server that speaks the OpenAI and Anthropic APIs.

**Build from [`develop`](https://github.com/mrcodewaves/basalt-forge/tree/develop).** The default `main` branch retains the earlier upstream engine history. The commands below explicitly select the Ada source.

[Project status and benchmarks](docs/forge/README.md) · [Build guide](https://github.com/mrcodewaves/basalt-forge/blob/develop/docs/building.md) · [Configuration](https://github.com/mrcodewaves/basalt-forge/blob/develop/docs/configuration/index.md) · [Ada port notes](https://github.com/mrcodewaves/basalt-forge/blob/develop/notes/ADA_PORT_NOTES.md)

## What Forge changes

- **Decode on Ada.** The development branch fixes overlapping hyper-connection scale writes and reduces repeated work in recurrent state updates, quantized expert projections and greedy token selection.
- **Memory placement.** The engine can keep experts in VRAM, place overflow in system memory and fetch n-gram rows from an SSD. The KV cache has a separate GPU residency budget.
- **Speculative decoding.** Qwen4 packs that include DFlash 2 or MTP can verify several proposed tokens in one window. Packs without a drafter can use [suffix lookup](docs/models/qwen4-35b-a3b.md#drafting). Use `--spec 0` for a plain baseline.

On an RTX 4090, the [published SC117 comparison](https://github.com/mrcodewaves/basalt-forge/blob/develop/notes/benchmarks/sc117-4090/decode-rerun.md) measured **189.8 → 215.0 tokens/s** on short prompts and **180.4 → 203.1 tokens/s** after roughly 37K input tokens. Those measurements used greedy decoding, vision off and no drafting. The original build had a correctness defect, so the two builds did not produce identical answers.

**Local experiments** with Unbound v1.3 showed that grouped experts completed the coding suite faster and passed more tests, while making more unnecessary tool calls. See the [measurements and optional grouped patch](docs/forge/README.md). Tile remains the reference implementation.

## Build on Linux or WSL2

Use an Ada GPU, a compatible NVIDIA driver, CUDA Toolkit 13, a CUDA-compatible C++20 compiler, CMake 3.24+, Ninja and Python 3.12 with venv. The documented Forge measurements used Ubuntu 24.04 under WSL2. See the [platform guide](https://github.com/mrcodewaves/basalt-forge/blob/develop/docs/platforms.md) for Windows build considerations.

```bash
git clone --branch develop https://github.com/mrcodewaves/basalt-forge.git
cd basalt-forge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --target basalt basalt-bench -j 8
```

## Serve a Qwen4 pack

Supply a compatible `.basalt` file, such as the [official Qwen4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) or [Unbound v1.3 Standard](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt/tree/v1.3). Model weights are distributed separately and have their own licenses.

```bash
PACK=/absolute/path/to/Qwen4-35B-A3B-Unbound-NVFP4.basalt
bin/basalt serve "$PACK" --host 127.0.0.1 --port 8081 \
  --max-running 1 --max-context 262144 --kv int8 --kv-resident 32768 \
  --prefill 4096 --vram-reserve-mib 512 --ple-io ram --resident-experts \
  --expert-cache auto --expert-profile data/profiles/qwen4exp-40x256.prof \
  --drafter dflash2 --spec 8 --vision off
```

This profile targets a 24 GiB RTX 4090 with ample host RAM. Confirm expert placement in the startup log. On memory-constrained hosts, try `--ple-io direct` with the pack on an SSD. The configured context limit is a capacity, not a throughput measurement at that depth.

Open the [local console](http://127.0.0.1:8081/) or point an OpenAI-compatible client at `http://127.0.0.1:8081/v1`. Check the loaded model ID from another terminal with `curl -fsS http://127.0.0.1:8081/v1/models`. Keep tool execution behind separate authorization, especially for writes and external actions.

## Project lineage

Forge builds on [Basalt](https://github.com/jesdga95/basalt) and [Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40). The local optimization work also adapts [YonVanom’s Ada port](https://github.com/YonVanom/basalt-ada). See [About](docs/about.md), the [MIT license](LICENSE) and [third-party notices](THIRD_PARTY_LICENSES).
