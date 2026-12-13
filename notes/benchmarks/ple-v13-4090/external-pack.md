# Unbound v1.3 with external PLE rows

The separate NVFP4 pack is 22,864,610,043 bytes (21.29 GiB). The original is 34,384,265,959 bytes (32.02 GiB). Removing the embedded IQ4_NL rows saves 10.73 GiB per pack before accounting for the external files. Keeping both packs costs an additional 21.29 GiB. A standalone table can serve multiple compatible packs. Its precision still affects inference.

## Start the separate pack

From the project root in WSL with the Forge environment active, run the following. Set T to IQ4_NL, Q8_0 or BF16. The engine requires an explicit path on every start. Nothing was added to the default launch configuration.

```bash
M=/mnt/d/Basalt-Forge/models/Unbound-v1.3-External-PLE/Qwen4-35B-A3B-Unbound-NVFP4-External-PLE.basalt
D=/mnt/d/Basalt-Forge/engram/Unbound-v1.3
T=IQ4_NL
bin/basalt serve "$M" --host 127.0.0.1 --vision off \
  --ple-file "$D/Qwen4-35B-A3B-Unbound-engram-$T.gguf_file" --ple-io direct \
  --max-running 1 --max-context 262144 --kv int8 --kv-resident 32768 \
  --prefill 4096 --vram-reserve-mib 512 --resident-experts --expert-cache auto \
  --expert-profile data/profiles/qwen4exp-40x256.prof --drafter dflash2 --spec 8
```

## Pack layout and integrity

The pack uses BASALTMF v2. The `external_ple` object in meta records the removed tensor's shape [128, 160003584] and the source pack's SHA-256. The loader checks the row width against the model geometry, the hash head ranges against the declared rows and the external GGUF against that exact shape. A pack with no declaration cannot substitute a table for a missing tensor. A pack with both the declaration and the embedding tensor is rejected. The model retains its original tokenizer, hash constants, PLE layer weights, experts, vision sections, MTP and DFlash 2. The conversions field records the source conversion history.

For this exact [source pack and table set](method.md#artifact-checks), the original gguf section held only the Q8_0 token embedding followed by the IQ4_NL table. Using tools/model_file.py, the local build copied the first 540,344,320 bytes of gguf, removed per_layer_token_embd.weight from meta.tensors and kept all other sections in order. ModelWriter realigned the remaining sections and regenerated the directory and hashes. The build used a new exclusive staging file. All 20 output section hashes were verified before linking the result under its final name. The 18 unchanged sections match their source digests. The retained token embedding independently matches the original bytes. Section alignment explains why the saved file space is slightly smaller than the 11,520,258,048-byte payload.

| Artifact | SHA-256 |
|---|---|
| Source pack | bbb7b9e60006ad5665f79d268019fb1d3bb7ec97ab38c3025a12c9ebab294c82 |
| External-only pack | cb01f7cd176f87d698e5d7b3b054ec1ce6c5b5c69f672021e168ddfe06fab11c |
| Token embedding | c7c27ec10968cc41cc095f7ceab77ab18a6060a5d905b4f80220c01db6f51d55 |
| Saved Phase 1 engine | d3ff9fee379706d049efe7325b58b938d523e75fccf7a80ce687747ab546a76a |
| Phase 2 engine built from develop 1ef8e9623 plus loader changes | 4fe4730cef635c9b3cabe6ec7b2f02a5840a96845adde069d761dd46d6486ba7 |

## Inference identity

Compare each table with itself across packs. The three precisions differ from one another. The [recorded digests](external-pack-identity.csv) use the [Phase 1 fixtures and flags](method.md#identity-gate). The CSV uses old for the saved Phase 1 binary with the original pack, full for the rebuilt binary with the original pack and light for the rebuilt binary with the smaller pack. Embedded uses the original pack without an override. All other runs select the named standalone table.

Each session scored positions 128–638 of the same 640-token input and generated responses to conv, struct, prose and a 4,096-token prompt at temperature zero. The comparison checks every ID, per-request stop reason and all serialized target scores, normalizers and top-32 candidates. The ID digest includes the forced IDs and five request separators. These checks cover the listed inputs and score precision. They do not establish equality for every possible input or compare full logits.

Local evidence is under `.forge/ple2/`, including pack.py, pack.log, the original engine, run.py, verify.py and per-session logs, IDs and score TSVs. To check the pack layout and startup failures, use the following with the original pack path in ORIGINAL and the external-only pack path in M.

```bash
python tests/program/qwen4_ple_file_test.py bin/basalt "$ORIGINAL" "$M"
```

All 12 engine sessions matched the corresponding per-table control. IQ4_NL and Q8_0 each generated 798 IDs across four prompts, including an early stop at 30 tokens on the last prompt. BF16 generated 896, reaching the 128-token limit on the last prompt. The original pack also matched its IQ4_NL control with no override. The smaller pack matched in RAM mode with IQ4_NL and Q8_0. The 262K identity runs used BF16 in direct mode only. A [separate BF16 RAM comparison](ram.md) used a 40,960-token ceiling to leave more host memory available.

All [12 streaming chat response hashes](external-pack-chat.csv) matched [Phase 1](requests.csv), using the clean direct runs, indices 0–3 for each table. Each server start used the same warm-up and three short requests followed by a 36,884-token input. Each response reached 512 tokens. All 62 server config tests and 25 rejection cases passed, including inconsistent pack metadata, missing files and incompatible tables.

## Reproduce this pack

The following uses the existing pack writer with Python 3.11 or later. Run from the project root with ORIGINAL set to the source file and OUTPUT set to a new filename in an existing directory on a filesystem with hard-link support. This recipe checks the specific input and output digests above. It does not overwrite a destination or change the input file.

```bash
PYTHONPATH=tools python - "$ORIGINAL" "$OUTPUT" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path
from model_file import ModelFile, ModelWriter

src, dst = map(Path, sys.argv[1:])
tmp = dst.with_suffix(".basalt.part")
if dst.exists() or tmp.exists():
    raise FileExistsError("Choose a new output path")

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

source_hash = digest(src)
if source_hash != "bbb7b9e60006ad5665f79d268019fb1d3bb7ec97ab38c3025a12c9ebab294c82":
    raise ValueError("Unexpected source pack")
pack = ModelFile(str(src))
meta = json.loads(pack.read("meta"))
table = meta["tensors"].pop("per_layer_token_embd.weight")
if table["offset"] + table["bytes"] != pack.section("gguf")[1]:
    raise ValueError("The PLE tensor must be last")
meta["external_ple"] = {"shape": table["shape"], "source_pack_sha256": source_hash}
meta["name"] += " (external PLE)"
writer = ModelWriter(str(tmp), exclusive=True)
try:
    for name in pack.names():
        if name == "meta":
            writer.add_bytes(name, json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
        else:
            offset, size = pack.section(name)
            writer.add_file(name, str(src), offset, table["offset"] if name == "gguf" else size)
    writer.close()
finally:
    writer.f.close()

if digest(tmp) != "cb01f7cd176f87d698e5d7b3b054ec1ce6c5b5c69f672021e168ddfe06fab11c":
    raise ValueError("Unexpected output digest. Inspect the staging file")
os.link(tmp, dst)
tmp.unlink()
PY
```
