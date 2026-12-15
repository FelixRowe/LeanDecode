"""Project a synthetic sequence through Nemotron layer 7 for one KV head."""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LENGTHS = (2048, 8192, 32768, 131072)


def expand(b):
    return (b.astype("uint32") << 16).view("float32")


def bf(x):
    x = np.asarray(x, dtype="float32").view("uint32")
    return ((x + 32767 + ((x >> 16) & 1)) >> 16).astype("<u2")


def load(name):
    info = json.loads((HERE / "source.json").read_bytes())["tensors"][name]
    raw = (HERE / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == info["sha256"]
    return expand(np.frombuffer(raw, dtype="<u2")).reshape(-1, 8192)


def main():
    q, k, v, norm = [load(n) for n in ("w.bin", "k.bin", "v.bin", "norm.bin")]
    kv = np.concatenate((k, v))
    rng = np.random.default_rng(1215550)
    prefill, decode = [], []
    tmp = HERE / "cache.tmp"
    with tmp.open("wb") as dst:
        for offset in range(0, LENGTHS[-1], 1024):
            raw = rng.standard_normal((1024, 8192), dtype=np.float32)
            h = expand(bf(raw))
            scale = np.float32(1) / np.sqrt(
                np.mean(h * h, axis=1, keepdims=True) + np.float32(1e-5)
            )
            h = expand(bf((h * scale) * norm))
            if offset == 0:
                bf(h[:128]).tofile(HERE / "x.bin")
            block = bf(h @ kv.T)
            assert np.isfinite(expand(block)).all()
            block.tofile(dst)
            if offset < 2048:
                prefill.append(bf(h @ q[:128].T))
            if offset + 1024 in LENGTHS:
                # Keep 16 of the 32 query heads associated with the first KV head.
                decode.append(bf(h[-1] @ q.T)[:2048])
                print(offset + 1024, flush=True)
    np.concatenate(prefill).tofile(HERE / "pre.bin")
    np.stack(decode).tofile(HERE / "dec.bin")
    tmp.replace(HERE / "cache.bin")


if __name__ == "__main__":
    main()
