"""Rerun the pipeline and compare every generated file byte for byte."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


def snapshot():
    return {p: sha256(p.read_bytes()).digest()
            for root in ("outputs", "data/processed")
            for p in Path(root).rglob("*") if p.is_file() and p.name != "test_output.txt"}


before = snapshot()
subprocess.run([sys.executable, "scripts/phase1.py"], check=True, stdout=subprocess.DEVNULL)
after = snapshot()
changed = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
assert not changed, changed
print("Identical SHA256:", len(after))
