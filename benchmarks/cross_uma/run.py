import csv
import ctypes as C
import gc
import hashlib
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

if not __debug__:
    raise RuntimeError("Checks require Python without -O or PYTHONOPTIMIZE.")
os.chdir(Path(__file__).resolve().parent)
for n in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[n] = "1"
ker = C.windll.kernel32
assert ker.SetPriorityClass(C.c_void_p(-1), 64) and ker.SetProcessAffinityMask(
    C.c_void_p(-1), 4
)
import numpy as np
from ocl import GPU


def ws():
    p = (C.c_size_t * 10)()
    p[0] = C.sizeof(p)
    assert C.windll.psapi.GetProcessMemoryInfo(C.c_void_p(-1), C.byref(p), C.sizeof(p))
    return [p[2], p[1], p[9], p[8]]


def decode(b):
    return (b.astype("<u4") << 16).view("<f4")


def sha(b):
    return hashlib.sha256(b).hexdigest()


B = 65536


def encode(a):
    a = a.reshape(-1)
    nb = a.size // B
    assert a.size == nb * B
    wire = np.empty(a.nbytes + 4 * nb, dtype="u1")
    offs = wire[: 4 * nb].view("<u4")
    pos = 4 * nb
    raw = 0
    peak = 0
    rev = np.empty(B, dtype="<u2")
    for bi, b in enumerate(a.reshape(-1, B)):
        cnt = np.bincount(b, minlength=B)
        uniq = np.flatnonzero(cnt)
        u = len(uniq)
        peak = max(u, peak)
        if u > 4096:
            offs[bi] = pos + 2**31
            wire[pos : pos + 2 * B] = b.view("u1")
            pos += 2 * B
            raw += 1
        else:
            offs[bi] = pos
            book = wire[pos : pos + 8192].view("<u2")
            book.fill(0)
            rank = uniq[np.argsort(-cnt[uniq], kind="stable")]
            book[:u] = rank
            rev[rank] = np.arange(u, dtype="<u2")
            ids = rev[b]
            pos += 8192
            wire[pos : pos + B] = ids.astype("u1")
            pos += B
            wire[pos : pos + B // 2] = (
                (ids[::2] >> 8) | ((ids[1::2] >> 4) & 240)
            ).astype("u1")
            pos += B // 2
    return wire[:pos], nb, raw, peak


def verify(a, b):
    for bi, v in enumerate(a.reshape(-1, B)):
        p = int(b[: a.size // B * 4].view("<u4")[bi])
        if p >= 2**31:
            p -= 2**31
            assert np.array_equal(b[p : p + 2 * B].view("<u2"), v)
            continue
        table = b[p : p + 8192].view("<u2")
        p += 8192
        q = b[p : p + B].astype("<u2")
        hi = b[p + B : p + B + B // 2].astype("<u2")
        q[::2] |= (hi & 15) << 8
        q[1::2] |= (hi >> 4) << 8
        assert np.array_equal(table[q], v)


def cpu(a, q, H, R, L):
    if not L:
        ix = np.linspace(0, a.shape[0] - 1, 64, dtype=int)
        return ix, (decode(a[ix]).astype("f8") * decode(q)).sum(axis=1)
    ix = np.arange(128)
    D = q.shape[1]
    if D == 512:
        v = a.reshape(L, D)
        k = v.T
        ix = np.arange(D)
    else:
        k = a[: D * L].reshape(D, L)
        v = a[D * L :].reshape(L, 128)
    scores = np.zeros(L, "f8")
    for part in range(0, D, 8):
        kk = decode(k[part : part + 8])
        scores += (decode(q[0, part : part + 8]).astype("f8")[:, None] * kk).sum(axis=0)
    p = np.exp((scores - scores.max()) / np.sqrt(D))
    p /= p.sum()
    y = np.zeros(len(ix), "f8")
    for i in range(0, L, 1024):
        y += (decode(v[i : i + 1024]) * p[i : i + 1024, None]).sum(axis=0)
    return ix, y


def start(ds=False):
    a, b = Path("kernels.cl").read_text().split("// TEMPLATE")
    if ds:
        a += """
kernel void dmerge(global const float* tmp,global float* out,int L){
 int g=get_global_id(0),h=g/512,c=g%512;float s=0;int T=L/256;
 for(int i=0;i<T;i++)s+=tmp[(h*T+i)*512+c];
 out[g]=s;
}
"""
        b += Path("ds.cl").read_text()
    return GPU(a + b.replace("_X", "0") + b.replace("_X", "1"))


def make_run(device, H, R, L, p, ny, raw, packed, inp, out, scores, tmp):
    def run(mode):
        f = device.launch
        code = str(mode)
        weight = (raw, packed)[mode]
        t = time.perf_counter()
        if L and H == 1536:
            ev = [
                f("dqk" + code, L * 128 * (R // 4), weight, inp, scores, L),
                f("sm", R * 128, scores, L),
                f("dav" + code, (L // 256) * 512 * (R // 4), weight, scores, tmp, L),
                f("dmerge", R * 512, tmp, out, L),
            ]
        elif L:
            ev = [
                f("qk" + code, L * (R // 4), weight, inp, scores, L),
                f("sm", R * 128, scores, L),
                f("av" + code, (L // 256) * 128 * (R // 4), weight, scores, tmp, L),
                f("merge", R * 128, tmp, out, L),
            ]
        else:
            ev = [f("gem" + code, p * 128, weight, inp, out, H)]
        stages, span = device.elapsed(ev)
        host = (time.perf_counter() - t) * 1e3
        y = np.empty(ny, "f4")
        device.get(out, y)
        assert np.isfinite(y).all()
        return y, stages, span, host

    return run


def trial(device, model, L, pilot, wr, sw):
    root = Path("../cross_" + model)
    H = (root / "w.bin").stat().st_size // (4096 * 2)
    D = 512 if model == "ds" else 128
    R = (root / "dec.bin").stat().st_size // (4 * D * 2)
    assert (H, R) == {
        "qwen": (4096, 16),
        "nem": (8192, 16),
        "glm": (5120, 12),
        "ds": (1536, 8),
    }[model], (model, H, R)
    p = 4096 if not pilot else 512
    t = time.perf_counter()
    if not L:
        a = np.fromfile(root / "w.bin", "<u2", count=p * H).reshape(p, H)
        q = np.fromfile(root / "x.bin", "<u2", count=H)
        ny = p
    else:
        suffix = ".bin"
        if D == 512:
            a = np.fromfile(root / "cache.bin", "<u2", count=L * D)
        else:
            src = np.fromfile(
                root / ("cache" + suffix), "<u2", count=L * (D + 128)
            ).reshape(L, D + 128)
            a = np.concatenate([src[:, :D].T.ravel(), src[:, D:].ravel()])
            del src
        ii = [2048, 8192, 32768, 131072].index(L)
        q = np.fromfile(root / ("dec" + suffix), "<u2").reshape(4, R, D)[ii]
        ny = R * D
    read_ms = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    b, blocks, fallback, peak = encode(a)
    pack_ms = (time.perf_counter() - t) * 1000
    verify(a, b)
    ix, ref = cpu(a, q, H, R, L)
    # Both layouts live together only to allow true interleaved paired timing.
    base_ws = ws()
    raw = device.alloc("raw", a)
    packed = device.alloc("coded", b)
    inp = device.alloc("input", q)
    out = device.alloc("out", ny * 4)
    if L:
        scores = device.alloc("scores", L * R * 4)
        tmp = device.alloc("partials", R * (L // 256) * D * 4)
    allbytes = sum(device.sizes.values())
    common = allbytes - a.nbytes - b.nbytes
    run = make_run(
        device,
        H,
        R,
        L,
        p,
        ny,
        raw,
        packed,
        inp,
        out,
        scores if L else None,
        tmp if L else None,
    )
    refy = run(0)[0]
    err = np.linalg.norm(refy[ix] - ref) / np.linalg.norm(ref)
    assert err < 1e-4, (model, L, err)
    y = run(1)[0]
    assert y.tobytes() == refy.tobytes(), (model, L, np.abs(y - refy).max())
    rounds = 2 if pilot else 8
    tt = [[], []]
    data = []
    wall = []
    for r in range(rounds):
        for j in range(2):
            mode = (r + j) % 2
            y, stages, span, host = run(mode)
            assert y.tobytes() == refy.tobytes()
            tt[mode].append(span)
            wall.append(ws())
            wr.writerow(
                [model, H, R, L, r, j, mode, span, sum(stages), host]
                + (stages if L else stages + [0, 0, 0])
                + wall[-1]
                + [sha(y)]
            )
            data.append((mode, stages, host))
            time.sleep(0.015)
    f, c = tt
    ft, ct = st.median(f), st.median(c)
    stats = [
        st.median(d[1][i] for d in data if d[0] == mode)
        for mode in range(2)
        for i in range(len(stages))
    ]
    if not L:
        stats = [stats[0], 0, 0, 0, stats[1], 0, 0, 0]
    sw.writerow(
        [
            model,
            H,
            R,
            L,
            ny,
            rounds,
            blocks,
            fallback,
            peak,
            a.nbytes,
            b.nbytes,
            common,
            common + a.nbytes,
            common + b.nbytes,
            allbytes,
            read_ms,
            pack_ms,
            ft,
            ct,
            ft / ct,
            st.median(x / y for x, y in zip(f, c)),
            sum(x > y for x, y in zip(f, c)),
            base_ws[0],
            *np.max(wall, axis=0),
            float(err),
            float(np.abs(refy[ix] - ref).max()),
            len(ix),
            0,
            *stats,
        ]
    )
    print(
        model,
        H,
        R,
        L,
        "ms",
        round(ft, 4),
        round(ct, 4),
        "speedup",
        round(ft / ct, 3),
        "fallback",
        fallback,
        blocks,
        "err64",
        err,
        flush=True,
    )
    device.clear()


def main():
    t = time.monotonic()
    pilot = "--pilot" in sys.argv
    models = [x for x in sys.argv[1:] if not x.startswith("--")] or [
        "qwen",
        "glm",
        "nem",
    ]
    tag = "pilot_" if pilot else (models[0] + "_" if len(models) == 1 else "")
    d = start("ds" in models)
    print(d.facts, flush=True)
    Path(tag + "device.json").write_text(
        json.dumps(dict(**d.facts, python=sys.version, numpy=np.__version__), indent=2)
    )
    # Exercise lossless fallback on an adversarial block separately from measured inputs.
    a = np.r_[np.arange(B, dtype="<u2"), np.arange(B, dtype="<u2") % 4096]
    b, n, fb, peak = encode(a)
    verify(a, b)
    assert fb == 1 and n == 2 and peak == B
    with (
        open(tag + "timings.csv", "w", newline="") as tf,
        open(tag + "summary.csv", "w", newline="") as sf,
    ):
        wr = csv.writer(tf)
        sw = csv.writer(sf)
        wr.writerow(
            [
                "model",
                "H",
                "R",
                "L",
                "round",
                "order",
                "coded",
                "device_span_ms",
                "device_sum_ms",
                "host_ms",
                "gem_or_qk_ms",
                "softmax_ms",
                "av_ms",
                "reduce_ms",
                "ws_B",
                "peak_ws_B",
                "private_B",
                "peak_commit_B",
                "out_fp32_sha256",
            ]
        )
        sw.writerow(
            [
                "model",
                "H",
                "R",
                "L",
                "outputs",
                "rounds",
                "blocks",
                "fallback",
                "max_unique",
                "raw_B",
                "dictionary_B",
                "common_B",
                "CL_raw_B",
                "CL_dictionary_B",
                "CL_paired_B",
                "read_layout_ms",
                "encode_ms",
                "raw_median_ms",
                "dictionary_median_ms",
                "speedup",
                "paired_speedup_median",
                "coded_wins",
                "ws_before_CL_B",
                "paired_ws_B",
                "process_peak_ws_B",
                "paired_private_B",
                "process_peak_commit_B",
                "rel_L2_FP64",
                "max_abs_FP64",
                "n_FP64",
                "bit_mismatches",
                "raw_gem_or_qk_ms",
                "raw_sm_ms",
                "raw_av_ms",
                "raw_reduce_ms",
                "coded_gem_or_qk_ms",
                "coded_sm_ms",
                "coded_av_ms",
                "coded_reduce_ms",
            ]
        )
        for model in models:
            for l in [0, 2048] if pilot else [0, 8192, 32768, 131072]:
                trial(d, model, l, pilot, wr, sw)
                tf.flush()
                sf.flush()
                gc.collect()
    print("done", round(time.monotonic() - t, 3))


if __name__ == "__main__":
    main()
