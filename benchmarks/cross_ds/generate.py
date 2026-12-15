"""Generate one sequence in bounded memory on single-threaded BLAS."""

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
from codec import bf, bits, decode, digest, e4m3, fp

os.chdir(Path(__file__).resolve().parent)
source = json.loads(Path("source.json").read_bytes())
cfg = source["config"]
seed = 1215550
lens = [2048, 8192, 32768, 131072]
H = 7168
D = 512
Q = 8
T = 512
assert cfg["head_dim"] == D and cfg["hidden_size"] == H and cfg["q_lora_rank"] == 1536
assert (
    cfg["qk_rope_head_dim"] == 64
    and cfg["layer7_compression"] == 128
    and cfg["num_key_value_heads"] == 1
)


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
    return bf(x * inv * w)


def encode_table():
    # All inputs are BF16 values multiplied by powers of two.
    vals = fp(np.arange(65536, dtype=np.uint16))
    v = np.minimum(np.nan_to_num(abs(vals), nan=0.0), 448.0)
    cut = (e4m3[:126] + e4m3[1:127]) * 0.5
    code = np.searchsorted(cut, v, side="left")
    odd = (code & 1) != 0
    code += odd & (v == cut[np.minimum(code, 125)])
    return (code | (np.signbit(vals).astype("u1") << 7)).astype("u1")


encode = encode_table()
assert np.array_equal(
    encode[bits(e4m3[np.arange(256) % 128 != 127])],
    np.arange(256, dtype=np.uint8)[np.arange(256) % 128 != 127],
)


def qdq(x, block, save=None):
    a = x.reshape(-1, block)
    mx = np.maximum(np.max(abs(a), axis=-1, keepdims=True), np.float32(1e-4))
    e = np.ceil(np.log2(mx * np.float32(1.0 / 448))).astype("i4")
    scale = np.ldexp(np.float32(1.0), e)
    codes = encode[((a / scale).view("u4") >> 16).astype("u2")]
    if save:
        codes.tofile(save + ".fp8.bin")
        (e + 127).astype("u1").tofile(save + ".scale.bin")
    return (e4m3[codes] * scale).reshape(x.shape)


def save(a, path):
    assert np.isfinite(a).all()
    bits(a).tofile(path)


w = decode("w", source)
save(w, "w.bin")
ni, qn, qa = load("ni"), load("qn"), decode("qa", source)


def qr(h):
    return norm(bf(h @ qa.T), qn)


rng = np.random.default_rng(seed)
first = norm(bf(rng.standard_normal((128, H), dtype=np.float32)), ni)
x0 = qr(qdq(first, 128))
save(x0, "x.bin")
xq = qdq(x0, 128, "x")
save(xq, "x.qdq.bin")
print("w.bin", digest("w.bin"), "x.bin", digest("x.bin"), flush=True)
if "--x" in sys.argv:
    sys.exit()
import math

wk, kn = decode("kv", source), load("kvn")
rc = cfg["rope_scaling"]
base = cfg["compress_rope_theta"]


def corr(n):
    return (
        64.0
        * math.log(rc["original_max_position_embeddings"] / (n * 2.0 * math.pi))
        / (2.0 * math.log(base))
    )


lo = max(0, math.floor(corr(rc["beta_fast"])))
hi = min(63, math.ceil(corr(rc["beta_slow"])))
ramp = np.clip((np.arange(32, dtype="f4") - lo) / (hi - lo), 0, 1)
freq = np.float32(1.0) / np.power(np.float32(base), np.arange(0, 64, 2, dtype="f4") / 64)
smooth = 1 - ramp
freq = freq / rc["factor"] * (1 - smooth) + freq * smooth


def rope(a, pos):
    phase = pos.astype("f4")[:, None] * freq
    c = np.cos(phase)
    s = np.sin(phase)
    if a.ndim == 3:
        c = c[:, None, :]
        s = s[:, None, :]
    v = a[..., -64:]
    r, i = v[..., ::2].copy(), v[..., 1::2].copy()
    v[..., ::2] = bf(r * c - i * s)
    v[..., 1::2] = bf(r * s + i * c)


def qsample(a, pos):
    q = bf(qdq(qr(a), 128) @ w.T).reshape(-1, Q, D)
    var = bf(np.mean(bf(q * q), axis=-1, keepdims=True))
    q = bf(q * bf(np.float32(1.0) / np.sqrt(bf(var + np.float32(cfg["rms_norm_eps"])))))
    rope(q, pos)
    return q


rng = np.random.default_rng(seed)
prefill = []
queries = []
start = time.monotonic()
with open("cache.tmp", "wb") as out:
    for i in range(0, lens[-1], T):
        pos = np.arange(i, i + T)
        raw = bf(rng.standard_normal((T, H), dtype=np.float32))
        h = norm(raw, ni)
        if not i:
            assert np.array_equal(h[:128], first)
        a = qdq(h, 128)
        kv = norm(bf(a @ wk.T), kn)
        rope(kv, pos)
        kv[:, :448] = qdq(kv[:, :448], 64)
        save(kv, out)
        if i < 2048 or i + T in lens:
            count = T if i < 2048 else 1
            q = qsample(a[-count:], pos[-count:])
            if i < 2048:
                prefill.append(q[:, 0, :])
            if i + T in lens:
                queries.append(q[-1])
                print(i + T, round(time.monotonic() - start, 3), flush=True)
pre = np.concatenate(prefill)
dec = np.stack(queries)
assert np.array_equal(pre[-1], dec[0, 0])
save(pre, "pre.bin")
save(dec, "dec.bin")
os.replace("cache.tmp", "cache.bin")
shapes = {
    "w.bin": [4096, 1536],
    "x.bin": [128, 1536],
    "cache.bin": [lens[-1], 512],
    "dec.bin": [len(lens), Q, 512],
    "pre.bin": [2048, 512],
    "w.fp8.bin": [4096, 1536],
    "w.scale.bin": [32, 12],
    "x.fp8.bin": [128, 1536],
    "x.scale.bin": [128, 12],
    "x.qdq.bin": [128, 1536],
    "sink.bin": [8],
}
out = {}
for name, shape in shapes.items():
    n = Path(name).stat().st_size
    dtype = (
        "E4M3FN"
        if ".fp8." in name
        else "UE8M0"
        if ".scale." in name
        else "F32"
        if name == "sink.bin"
        else "BF16"
    )
    assert n == int(np.prod(shape)) * {"BF16": 2, "F32": 4}.get(dtype, 1)
    out[name] = {"shape": shape, "bytes": n, "sha256": digest(name), "dtype": dtype}
source.update(
    byte_order="little-endian",
    seed=seed,
    synthetic_input=True,
    synthetic="NumPy default_rng PCG64 float32 standard_normal rounded to BF16",
    prefix_lengths=lens,
    Q_heads=list(range(Q)),
    shared_KV=True,
    scale=512 ** (-0.5),
    compression_ratio=128,
    compressed_cache=False,
    dense_counterfactual=True,
    chunk_size=T,
    config=cfg,
    numpy=np.__version__,
    python=sys.version.split()[0],
    files=out,
)
Path("meta.json").write_text(json.dumps(source, indent=2))
Path("inputs.sha256").write_bytes(
    "".join(f"{v['sha256']}  {k}\n" for k, v in out.items()).encode("ascii")
)
print(out)
