"""Generate one sequence in bounded memory on single-threaded BLAS."""

import hashlib
import json
import os
import sys
import time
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
source = json.loads(Path("source.json").read_bytes())
cfg = source["config"]
seed = 1215550
lens = [2048, 8192, 32768, 131072]
H = 5120
D = 128
Q = 12
T = 512
assert (
    cfg["head_dim"] == D
    and cfg["hidden_size"] == H
    and cfg["num_attention_heads"] == Q * cfg["num_key_value_heads"]
)
assert (
    cfg["partial_rotary_factor"] == 0.5
    and cfg["use_qk_norm"]
    and cfg["attention_bias"]
    and cfg["rope_scaling"] is None
)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bits(v):
    a = v.view(np.uint32)
    return ((a + np.uint32(0x7FFF) + ((a >> 16) & 1)) >> 16).astype("<u2")


def fp(v):
    return (v.astype(np.uint32) << 16).view(np.float32)


def bf(v):
    assert v.dtype == np.float32
    return fp(bits(v))


def load(name, rows=None):
    path = name + ".bin"
    meta = source["tensors"][path]
    assert digest(path) == meta["sha256"]
    a = np.memmap(path, dtype="<u2", mode="r", shape=tuple(meta["shape"]))
    return fp(a[:rows])


def norm(x, w):
    inv = np.float32(1.0) / np.sqrt(
        np.mean(x * x, axis=-1, keepdims=True) + np.float32(cfg["rms_norm_eps"])
    )
    return bf(bf(x * inv) * w)


freq = np.float32(1) / np.power(
    np.float32(cfg["rope_theta"]), np.arange(0, 64, 2, dtype="f4") / 64
)


def rope(v, pos):
    phase = np.asarray(pos, dtype="f4")[:, None] * freq
    c = bf(np.cos(phase))[:, None, :]
    s = bf(np.sin(phase))[:, None, :]
    a, b = v[..., :32].copy(), v[..., 32:64].copy()
    v[..., :32] = bf(bf(a * c) - bf(b * s))
    v[..., 32:64] = bf(bf(b * c) + bf(a * s))
    return v


rng = np.random.default_rng(seed)
wi = load("input_norm")
wk = np.concatenate([load("k"), load("v")])
bk = np.concatenate([load("kb"), load("vb")])
kn, qn = load("kn"), load("qn")
wq, bq = load("w", Q * D), load("qb", Q * D)
if __name__ == "__main__":
    qs = []
    start = time.monotonic()
    with open("cache.tmp", "wb") as f:
        for i in range(0, lens[-1], T):
            x = norm(bf(rng.standard_normal((T, H), dtype=np.float32)), wi)
            if not i:
                bits(x[:128]).tofile("x.bin")
            kv = bf(x @ wk.T + bk).reshape(T, 2, D)
            kv[:, :1, :] = rope(norm(kv[:, :1, :], kn), np.arange(i, i + T))
            assert np.isfinite(kv).all()
            bits(kv).tofile(f)
            if i + T in lens:
                q = bf(x[-1:] @ wq.T + bq).reshape(1, Q, D)
                qs.append(rope(norm(q, qn), [i + T - 1])[0])
                print(i + T, round(time.monotonic() - start, 3), flush=True)
    qs = np.stack(qs)
    assert np.isfinite(qs).all()
    bits(qs).tofile("dec.bin")
    os.replace("cache.tmp", "cache.bin")
    shapes = {
        "w.bin": [4096, H],
        "x.bin": [128, H],
        "cache.bin": [lens[-1], 2, D],
        "dec.bin": [len(lens), Q, D],
    }
    out = {}
    for name, shape in shapes.items():
        n = Path(name).stat().st_size
        assert n == int(np.prod(shape)) * 2
        out[name] = {"shape": shape, "bytes": n, "sha256": digest(name)}
    source.update(
        dtype="little-endian BF16",
        seed=seed,
        synthetic_input=True,
        synthetic="NumPy default_rng PCG64 float32 standard_normal rounded to BF16",
        prefix_lengths=lens,
        Q_heads=list(range(Q)),
        KV_head=0,
        chunk_size=T,
        config=cfg,
        numpy=np.__version__,
        python=sys.version.split()[0],
        files=out,
    )
    Path("meta.json").write_text(json.dumps(source, indent=2))
    Path("inputs.sha256").write_text(
        "".join(f"{v['sha256']}  {k}\n" for k, v in out.items()), encoding="ascii"
    )
    print(out)
