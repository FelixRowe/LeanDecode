"""Generate BF16 Q for positions 0..2047 in head 0 only."""

from generate import (
    D,
    H,
    Path,
    T,
    bf,
    bits,
    bq,
    digest,
    json,
    norm,
    np,
    qn,
    rng,
    rope,
    wi,
    wq,
)

rows = []
for i in range(0, 2048, T):
    x = norm(bf(rng.standard_normal((T, H), dtype=np.float32)), wi)
    if not i:
        assert bits(x[:128]).tobytes() == Path("x.bin").read_bytes()
    q = bf(x @ wq[:D].T + bq[:D]).reshape(T, 1, D)
    rows.append(rope(norm(q, qn), np.arange(i, i + T))[:, 0, :])
out = np.concatenate(rows)
assert out.shape == (2048, 128) and np.isfinite(out).all()
bits(out).tofile("pre.bin")
rec = {
    "shape": list(out.shape),
    "bytes": Path("pre.bin").stat().st_size,
    "sha256": digest("pre.bin"),
}
Path("pre.json").write_text(json.dumps(rec, indent=2))
print(rec)
if Path("meta.json").exists():
    m = json.loads(Path("meta.json").read_bytes())
    m["files"]["pre.bin"] = rec
    assert bits(out[-1]).tobytes() == Path("dec.bin").read_bytes()[:256]
    Path("meta.json").write_text(json.dumps(m, indent=2))
    Path("inputs.sha256").write_bytes(
        "".join(f"{v['sha256']}  {k}\n" for k, v in m["files"].items()).encode("ascii")
    )
