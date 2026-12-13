"""Reject malformed standalone overrides before loading a Qwen4-35B-A3B pack.

    python tests/program/qwen4_ple_file_test.py ENGINE MODEL.basalt [EXTERNAL_ONLY.basalt]
"""
import json
from pathlib import Path
from struct import pack
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from model_file import ModelFile, ModelWriter  # noqa: E402


def string(value):
    return pack("<Q", len(value)) + value


def table(width=128, rows=160003584, kind=20, offset=0, name=b"per_layer_token_embd.weight", meta=b""):
    header = pack("<4sIQQ", b"GGUF", 3, 1, int(bool(meta))) + meta + string(name)
    header += pack("<IQQIQ", 2, width, rows, kind, offset)
    return header + bytes(-len(header) % 32)


def check_external_pack(engine, model, external):
    original = ModelFile(model)
    reduced = ModelFile(external)
    before = json.loads(original.read("meta"))
    after = json.loads(reduced.read("meta"))
    removed = before["tensors"].pop("per_layer_token_embd.weight")
    assert after["external_ple"]["shape"] == removed["shape"]
    assert after["tensors"] == before["tensors"]
    assert after["gguf_kv"] == before["gguf_kv"]
    assert reduced.names() == original.names()
    assert reduced.section("gguf")[1] == original.section("gguf")[1] - removed["bytes"]
    for name in original.names():
        if name not in ("gguf", "meta"):
            assert original.sections[name][1:] == reduced.sections[name][1:], name
    result = subprocess.run([engine, "--serve", "--model", external], input="QUIT\n",
                            capture_output=True, text=True, timeout=30)
    assert result.returncode > 0 and "requires --ple-file" in result.stderr, result.stderr

    # Metadata-only fixtures exercise rejection before any weight buffers are allocated.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "metadata.basalt"
        for shape, reason in [(None, "external_ple declaration"), ([], "external_ple.shape"),
                              ([128, -1], "dimension"), ([160, 160003584], "width"),
                              ([128, 160003085], "hash ranges"),
                              ([128, 160003584], "both embedded and external")]:
            meta = {"gguf_kv": after["gguf_kv"], "tensors": {}}
            if shape is not None:
                meta["external_ple"] = {"shape": shape}
            writer = ModelWriter(str(path))
            if reason == "both embedded and external":
                meta["tensors"]["per_layer_token_embd.weight"] = {
                    "shape": [128, 1], "type_id": 20, "offset": 0, "bytes": 72}
                writer.add_bytes("gguf", bytes(72))
            writer.add_bytes("meta", json.dumps(meta).encode())
            writer.close()
            result = subprocess.run([engine, "--serve", "--model", str(path), "--eos-ids", "248044", "--ple-file", "unused"],
                                    input="QUIT\n", capture_output=True, text=True, timeout=30)
            assert result.returncode > 0 and reason in result.stderr, result.stderr


def check_overrides(engine, model):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad table.gguf_file"
        for data, reason in [(None, "--ple-file"), (b"bad!", "magic"), (table(name=b"other"), "standalone"),
                             (table(width=160), "width"), (table(rows=160003583), "count"),
                             (table(kind=1), "expected IQ4_NL"), (table(offset=2**64-1), "offset"),
                             (table(), "length"),
                             (table(meta=string(b"qwen4exp.ple.eos_token_id") + pack("<II", 4, 999)), "metadata")]:
            if data is not None:
                path.write_bytes(data)
                if reason == "metadata":  # sparse file with valid payload length
                    with path.open("ab") as f:
                        f.truncate(len(data) + 11520258048)
            result = subprocess.run([engine, "--serve", "--model", model, "--ple-file", str(path)],
                                    input="QUIT\n", capture_output=True, text=True, timeout=30)
            assert result.returncode > 0 and "--ple-file" in result.stderr and reason in result.stderr, result.stderr


def main(engine, model, external=None):
    check_overrides(engine, model)
    if external:
        check_external_pack(engine, model, external)
        check_overrides(engine, external)


if __name__ == "__main__":
    main(*sys.argv[1:])
