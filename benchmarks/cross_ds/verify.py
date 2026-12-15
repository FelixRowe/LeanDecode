"""Independently check stored weights, activations, hashes and query agreement."""

import hashlib
import json
import os
import sys
from pathlib import Path

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np

os.chdir(Path(__file__).resolve().parent)
from codec import verify_decode

verify_decode("w", 4096, 1536, 128, "w.bin")
verify_decode("x", 128, 1536, 1, "x.qdq.bin")
if "--x" in sys.argv:
    sys.exit()
meta = json.loads(Path("meta.json").read_bytes())
for name, info in {**meta["tensors"], **meta["files"]}.items():
    assert Path(name).stat().st_size == info["bytes"]
    h = hashlib.sha256()
    with open(name, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == info["sha256"], name
    if info.get("dtype") == "BF16":
        a = np.memmap(name, "<u2", "r")
        for i in range(0, len(a), 524288):
            assert not np.any((a[i : i + 524288] & 0x7F80) == 0x7F80)
assert Path("dec.bin").read_bytes()[:1024] == Path("pre.bin").read_bytes()[-1024:]
print("All hashes, finite BF16 values, and matching queries verified.")
