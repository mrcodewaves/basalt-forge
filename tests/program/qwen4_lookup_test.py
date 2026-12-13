"""GPU regression for a Qwen4 pack without draft weights.

    python tests/program/qwen4_lookup_test.py ENGINE MODEL.basalt [ENGINE ARGS...]
"""
from pathlib import Path
import sys
import tempfile

from batch_stop_test import Engine


def decode(engine, pattern):
    ids = ",".join(map(str, pattern * 32))
    engine.send(f"SGEN 0 65 temperature=0 {ids}")
    tokens = []
    while True:
        fields = engine.read().split()
        if fields[0] == "T":
            tokens.append(int(fields[1]))
        elif fields[0] == "DONE":
            assert len(tokens) == int(fields[1]) == 65, fields
            return tokens, int(fields[6]), int(fields[7])


def main(binary, pack, *extra):
    cmd = [binary, "--model", pack, "--serve", "--max-running", "1", "--max-context", "4096",
           "--prompt-cache", "0", "--prefill", "1024", *extra]
    with tempfile.TemporaryDirectory() as tmp:
        for spec in ("0", "2"):
            log = Path(tmp) / "engine.log"
            try:
                engine = Engine([*cmd, "--spec", spec, "--suffix-draft", "3"], log)
                try:
                    result = [decode(engine, p) for p in ([5], [9, 12, 6, 13])]
                finally:
                    engine.stop()
            except Exception:
                print(log.read_text()[-2000:], file=sys.stderr)
                raise
            if spec == "0":
                assert all(a == n == 0 for _, a, n in result)
                plain = [tokens for tokens, _, _ in result]
            else:
                assert all(0 < a <= n for _, a, n in result), result
                assert plain == [tokens for tokens, _, _ in result], result
                print("Greedy token IDs match with accepted lookup drafts", [(a, n) for _, a, n in result])


if __name__ == "__main__":
    main(*sys.argv[1:])
