"""Synthetic check exercises dictionary and raw blocks in the same dispatch."""

from run import B, cpu, encode, make_run, np, start, verify


def check():
    g = start(True)
    D = 512
    L = 2048
    R = 8
    rng = np.random.default_rng(1215550)
    a = rng.integers(0x3000, 0x3F00, size=L * D, dtype="<u2")
    a[:B] = rng.integers(0x2200, 0x3F00, size=B, dtype="<u2")
    q = rng.integers(0x3E00, 0x4000, size=(R, D), dtype="<u2")
    b, n, r, k = encode(a)
    verify(a, b)
    assert r == 1 and n == 16 and k > 4096
    raw = g.alloc("raw", a)
    packed = g.alloc("coded", b)
    inp = g.alloc("q", q)
    out = g.alloc("out", R * D * 4)
    scores = g.alloc("scores", L * R * 4)
    tmp = g.alloc("partials", R * (L // 256) * D * 4)
    f = make_run(g, 1536, R, L, 4096, R * D, raw, packed, inp, out, scores, tmp)
    y = f(0)[0]
    yc = f(1)[0]
    assert y.tobytes() == yc.tobytes()
    for i in range(R):
        ix, ref = cpu(a, q[i : i + 1], 1536, 1, L)
        err = np.linalg.norm(y[ix + i * D] - ref) / np.linalg.norm(ref)
        assert err < 1e-4
    print(
        "PASS synthetic 512D shared K=V, 8 heads, one fallback block and 15 dictionary blocks; all heads checked"
    )
    g.clear()


if __name__ == "__main__":
    check()
