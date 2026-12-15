"""One process per shape and format. Linux. Run from a clean working folder."""

import csv, hashlib, math, os, random, statistics as st, subprocess as sp, sys, time
from pathlib import Path

for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
import numpy as np

os.chdir(Path(__file__).resolve().parent / sys.argv[2])
for line in Path("inputs.sha256").read_text().splitlines():
    h, file = line.split()
    with open(file, "rb") as inp:
        sha = hashlib.sha256()
        for chunk in iter(lambda: inp.read(1024 * 1024), b""):
            sha.update(chunk)
        assert sha.hexdigest() == h
dev = str(int(sys.argv[1]))
tag = sys.argv[2] if len(sys.argv) > 2 else "freq"


def smi(fields, what="gpu"):
    txt = sp.check_output(
        [
            "nvidia-smi",
            "-i",
            dev,
            "--query-" + what + "=" + fields,
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    return [x.strip().split(", ") for x in txt.splitlines() if x.strip()]


def idle():
    for _ in range(15):
        uid, mb, util = smi("uuid,memory.used,utilization.gpu")[0]
        if int(mb) < 400 and int(util) < 10 and not smi("pid", "compute-apps"):
            return uid
        time.sleep(1)
    raise RuntimeError("GPU busy")


def save(s, rows):
    fn = Path(tag + "_" + s + ".csv")
    new = not fn.exists()
    with fn.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


methods = [
    "resident_raw",
    "resident_rank",
    "stream_raw",
    "stream_rank",
    "stream_first",
    "resident_raw_slab",
    "resident_fp8",
    "stream_fp8",
]


def run(case, k, reps):
    op, m, n, d = case
    r = dict(task=["mat", "gqa", "pre"][op], m=m, n=n, d=d, method=methods[k])
    ts = []
    mem = r.copy()
    p = sp.Popen(
        ["../dsbench", *map(str, case), str(k), str(reps)],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=idle(), CUDA_MODULE_LOADING="LAZY"),
        text=True,
        stdin=sp.PIPE,
        stdout=sp.PIPE,
    )
    try:
        for x in p.stdout:
            t = x.split()
            if t[0] == "MEM":
                _, phase, avail, hwm = t
                procs = smi("pid,used_memory", "compute-apps")
                assert len(procs) == 1 and int(procs[0][0]) == p.pid
                mem[phase + "_smi_mib"] = int(procs[0][1])
                mem[phase + "_free_bytes"] = int(avail)
                mem[phase + "_rss_hwm_kib"] = int(hwm)
                rss = [
                    y
                    for y in Path("/proc/%d/status" % p.pid).read_text().splitlines()
                    if y.startswith("VmRSS:")
                ]
                mem[phase + "_rss_kib"] = int(rss[0].split()[1])
                p.stdin.write("y")
                p.stdin.flush()
            elif t[0] == "TIME":
                ts.append(
                    dict(
                        **r,
                        rep=int(t[1]),
                        loops=int(t[2]),
                        device_ms=float(t[3]),
                        wall_ms=float(t[4]),
                    )
                )
            elif t[0] == "INFO":
                assert len(t) == 16, t
                for f, v in zip(
                    "raw_bytes stored_bytes input_buffer decoded_buffer scores probs query output workspace cuda_bytes escapes slabs".split(),
                    t[1:13],
                ):
                    mem[f] = int(v)
                for f, v in zip("count_ms sort_ms pack_ms".split(), t[13:]):
                    mem[f] = float(v)
            else:
                raise RuntimeError(x)
        assert p.wait() == 0 and len(ts) == reps
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()
    mem["smi_max_mib"] = max(mem[j + "_smi_mib"] for j in ("context", "ready", "done"))
    mem["h2d_bytes"] = (
        mem["stored_bytes"] * (2 if op and mem["slabs"] > 2 else 1) if k in (2, 3, 4, 7) else 0
    )
    out = np.fromfile("tmp.out", dtype="<f4")
    assert np.isfinite(out).all() and out.nbytes == mem["output"]
    mem["sha256"] = hashlib.sha256(out.tobytes()).hexdigest()
    return ts, mem, out


H = Path("w.bin").stat().st_size // 8192
heads = Path("dec.bin").stat().st_size // (4 * 512 * 2)
assert H % 128 == 0 and heads >= 1
cases = (
    [(0, 1, 1024, H)]
    + [(0, m, 4096, H) for m in (1, 16, 128)]
    + [(1, heads, L, 512) for L in (2048, 8192, 32768, 131072)]
    + [(2, L, L, 512) for L in (512, 2048)]
)
# The original experiment ran the matrix cases first, then resumed the
# full sweep. Both shuffles start from the same seed with different lists.
if sys.argv[3:] == ["--matrix-only"]:
    cases = [case for case in cases if case[0] == 0]
elif sys.argv[3:]:
    raise SystemExit("Usage: python3 run_ds.py GPU_INDEX ds [--matrix-only]")
rng = random.Random(454550)
rng.shuffle(cases)
done = set()
if Path(tag + "_mem.csv").exists():
    with Path(tag + "_mem.csv").open() as f:
        done = {
            (["mat", "gqa", "pre"].index(r["task"]), int(r["m"]), int(r["n"]), int(r["d"]))
            for r in csv.DictReader(f)
        }
for ci, c in enumerate(cases):
    op, m, n, d = c
    size = n * d * 2
    order = [0, 1, 2, 3] if op != 2 else [0, 1]
    if size > 4 * 1048576:
        order.append(5)
    if not op:
        order += [6, 7]
    rng.shuffle(order)
    if c in done:
        continue
    runs = {}
    for k in order:
        runs[k] = run(c, k, 11)
    assert all(
        runs[k][1]["sha256"] == runs[1][1]["sha256"] for k in order if k != 0 or size <= 4 * 1048576
    )
    for k in order:
        ts, row, y = runs[k]
        base = runs[0][2]
        row["rel_l2_vs_resident_raw"] = float(np.linalg.norm(y - base) / np.linalg.norm(base))
        assert row["rel_l2_vs_resident_raw"] < 0.001
        row["max_abs_diff"] = float(np.max(abs(y - base)))
        row["launch_order"] = order.index(k)
    print(
        ci + 1,
        len(cases),
        c,
        *[round(st.median(r["device_ms"] for r in runs[k][0]), 5) for k in sorted(order)],
        round(runs[1][1]["stored_bytes"] / runs[1][1]["raw_bytes"], 5),
        flush=True,
    )
    save("raw", sum([runs[k][0] for k in sorted(order)], []))
    save("mem", [runs[k][1] for k in sorted(order)])
