"""Build inputs for a single BF16 Q projection slice and GQA attention group."""

import hashlib
import json
import os
import time
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
for k in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ[k] = "1"
import numpy as np

t = time.monotonic()
source = json.loads(Path("source.json").read_bytes())
cfg = source["config"]
assert source["revision"] == "ac9c66cc9b46af7306746a9250f23d47083d689e"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


for name, spec in source["tensors"].items():
    assert sha(name) == spec["sha256"]


def bf(x):
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    return ((u + 32767 + ((u >> 16) & 1)) >> 16).astype("<u2")


def fp(b):
    return (b.astype("<u4") << 16).view("<f4")


def rnd(x):
    return fp(bf(x))


def load(name):
    return fp(np.fromfile(name + ".bin", dtype="<u2"))


def norm(x, scale):
    inv = 1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(cfg["rms_norm_eps"]))
    return rnd(rnd(x * inv) * scale)


H = 4096
lens = [2048, 8192, 32768, 131072]
freq = 1 / (np.float32(cfg["rope_theta"]) ** (np.arange(0, 128, 2, dtype="f4") / 128))


def rope(y, pos):
    a = pos[:, None].astype("f4") * freq
    c, s = rnd(np.cos(a)), rnd(np.sin(a))
    u, v = y[:, :64], y[:, 64:]
    return np.concatenate([rnd(rnd(u * c) - rnd(v * s)), rnd(rnd(v * c) + rnd(u * s))], axis=-1)


gain = load("norm")
qgain = load("qn")
kgain = load("kn")
W = load("w").reshape(4096, H)
KV = np.concatenate((load("k"), load("v"))).reshape(256, H)
seed = 1215550
rng = np.random.default_rng(seed)
selected = []
block = 512
if __name__ == "__main__":
    with open("cache.partial", "wb") as f:
        for start in range(0, lens[-1], block):
            y = norm(rnd(rng.standard_normal((block, H), dtype="f4")), gain)
            if start == 0:
                bf(y[:128]).tofile("x.bin")
            kv = rnd(y @ KV.T)
            pos = np.arange(start, start + block)
            key = rope(norm(kv[:, :128], kgain), pos)
            value = kv[:, 128:]
            bf(np.stack((key, value), axis=1)).tofile(f)
            if start + block in lens:
                selected.append(y[-1].copy())
                print(start + block, round(time.monotonic() - t, 2), flush=True)
    Path("cache.partial").replace("cache.bin")
    q = rnd(np.stack(selected) @ W[:2048].T).reshape(-1, 128)
    queries = rope(norm(q, qgain), np.repeat(np.array(lens) - 1, 16)).reshape(4, 16, 128)
    bf(queries).tofile("dec.bin")
    meta = {
        "source": source,
        "format": "BF16 little-endian, row-major",
        "hidden": H,
        "seed": seed,
        "block": block,
        "generation": "PCG64 float32 normal hidden rounded to BF16, input RMSNorm, Q/K/V projections, per-head Q/K RMSNorm, split-half RoPE on Q,K. FP32 projection sums, BF16 boundaries.",
        "layer": 7,
        "context_limit": cfg["max_position_embeddings"],
        "rope_theta": cfg["rope_theta"],
        "eps": cfg["rms_norm_eps"],
        "query_heads": 64,
        "kv_heads": 4,
        "group": 0,
        "q_heads_range_inclusive": [0, 15],
        "kv_head": 0,
        "head_dim": 128,
        "prefixes": lens,
        "numpy": np.__version__,
        "files": {},
    }
    for file, shape in [
        ("w.bin", [4096, H]),
        ("x.bin", [128, H]),
        ("cache.bin", [131072, 2, 128]),
        ("dec.bin", [4, 16, 128]),
    ]:
        a = np.memmap(file, mode="r", dtype="<u2")
        assert a.size == np.prod(shape)
        lo, hi, zero = 256, -256, 0
        for b in np.array_split(a, 32):
            e = ((b >> 7) & 255).astype("i2") - 127
            mask = (b & 32767) != 0
            if mask.any():
                lo = min(lo, int(e[mask].min()))
                hi = max(hi, int(e[mask].max()))
            zero += int((~mask).sum())
        assert lo >= -60 and hi <= 60, (file, lo, hi)
        meta["files"][file] = {
            "shape": shape,
            "bytes": a.nbytes,
            "sha256": sha(file),
            "exp_min": lo,
            "exp_max": hi,
            "zeros": zero,
        }
        print(file, meta["files"][file], flush=True)
        del a
    meta["elapsed_s"] = time.monotonic() - t
    Path("meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("finished", meta["elapsed_s"], flush=True)
