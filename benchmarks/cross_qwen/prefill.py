"""Generate the 2048-token prefill, no long-cache recomputation."""

from prepare import (
    KV,
    H,
    Path,
    W,
    bf,
    block,
    gain,
    json,
    kgain,
    norm,
    np,
    qgain,
    rnd,
    rope,
    seed,
    sha,
)

rng = np.random.default_rng(seed)
pre = []
cache = np.memmap("cache.bin", dtype="<u2", mode="r", shape=(131072, 2, 128))
for start in range(0, 2048, block):
    y = norm(rnd(rng.standard_normal((block, H), dtype="f4")), gain)
    pos = np.arange(start, start + block)
    if start == 0:
        assert np.array_equal(bf(y[:128]), np.fromfile("x.bin", dtype="<u2").reshape(128, H))
    q = rope(norm(rnd(y @ W[:128].T), qgain), pos)
    kv = rnd(y @ KV.T)
    key = rope(norm(kv[:, :128], kgain), pos)
    assert np.array_equal(
        bf(np.stack([key, kv[:, 128:]], axis=1)), cache[start : start + block]
    )
    pre.append(bf(q))
a = np.concatenate(pre)
assert a.shape == (2048, 128)
assert np.array_equal(a[-1], np.fromfile("dec.bin", dtype="<u2", count=128))
a.tofile("pre.bin")
e = ((a >> 7) & 255).astype("i2") - 127
mask = (a & 32767) != 0
assert e[mask].min() >= -60 and e[mask].max() <= 60
meta = json.loads(Path("meta.json").read_bytes())
meta["files"]["pre.bin"] = {
    "shape": list(a.shape),
    "bytes": a.nbytes,
    "sha256": sha("pre.bin"),
    "exp_min": int(e[mask].min()),
    "exp_max": int(e[mask].max()),
    "zeros": int((~mask).sum()),
}
meta["prefill"] = (
    "2048 positions, Q head 0, last position equals dec[0,0], first 2048 KV pairs independently regenerated from same synthetic inputs and checked byte for byte."
)
Path("meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print("PASS", meta["files"]["pre.bin"])
