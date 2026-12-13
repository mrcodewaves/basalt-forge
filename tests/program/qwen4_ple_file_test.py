"""Reject malformed standalone overrides before loading a Qwen4-35B-A3B pack.

    python tests/program/qwen4_ple_file_test.py ENGINE MODEL.basalt
"""
from pathlib import Path
from struct import pack
import subprocess
import sys
import tempfile


def string(value):
    return pack("<Q", len(value)) + value


def table(width=128, rows=160003584, kind=20, offset=0, name=b"per_layer_token_embd.weight", meta=b""):
    header = pack("<4sIQQ", b"GGUF", 3, 1, int(bool(meta))) + meta + string(name)
    header += pack("<IQQIQ", 2, width, rows, kind, offset)
    return header + bytes(-len(header) % 32)


def main(engine, model):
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


if __name__ == "__main__":
    main(*sys.argv[1:])
