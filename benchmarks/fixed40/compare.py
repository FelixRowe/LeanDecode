"""Run binary-to-binary A/B trials. No external Python dependencies."""

import argparse, csv, hashlib, io, os, subprocess, tempfile, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("weights", type=Path)
p.add_argument("label")
p.add_argument("--rounds", type=int, default=12)
p.add_argument("--reps", type=int, default=2)
p.add_argument("--gates", action="store_true")
p.add_argument("--wide", action="store_true")
a = p.parse_args()
h = hashlib.sha256(a.weights.read_bytes()).hexdigest()
assert h in (
    "350e47e7ea03e0c0f6d31b233618b68e72f3099b110632966fca5b3539423495",
    "ae5635f152015da0c59fdc24691fe47b2718e8eda1389a98c1570965427f0e1d",
)
extra = h.startswith("ae5635")
Path("data").mkdir(exist_ok=True)
env = {k: v for k, v in os.environ.items() if not k.startswith(("REVIEW_", "STRATA_"))}
env.update(STRATA_NUMA_POOL="0")
for case in (
    ["normal", "no_vbmi", "ymm", "oracle", "badflag"] if a.gates else ["wide" if a.wide else "perf"]
):
    base = env.copy()
    if case == "no_vbmi":
        base.update(STRATA_NO_VBMI="1")
    if case == "ymm":
        base.update(STRATA_CPU_YMM="1")
    if case == "oracle":
        base.update(REVIEW_ORACLE="1")
    arms = [
        ("orig", 0, None),
        ("v1", 1, "1"),
        ("v2", 2, "1" if case != "badflag" else "yes"),
        ("off", 2, None),
    ]
    orders = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]
    log = Path("build") / (a.label + "_" + case)
    totals = 0
    with (
        log.with_suffix(".csv").open("w", newline="") as fout,
        tempfile.TemporaryDirectory(dir="build") as td,
        log.with_suffix(".log").open("w") as f,
    ):
        wr = csv.writer(fout)
        wr.writerow("arm order mode n cold block rep seed us output_count".split())
        for block in range(1 if a.gates else a.rounds):
            results = []
            for i, idx in enumerate(orders[block % 4]):
                arm, v, on = arms[idx]
                e = base.copy()
                if on is not None:
                    e["STRATA_Q2_FIXED40"] = on
                exe = Path("build") / (
                    ("final" if extra and v == 2 else "run")
                    + str(v)
                    + (".exe" if os.name == "nt" else "")
                )
                raw = Path(td) / "out.tmp"
                cmd = [
                    str(exe.resolve()),
                    str(a.weights),
                    str(raw),
                    str(block + (200 if extra else 0) + (100 if a.gates else 30 if a.wide else 0)),
                    str(1 if a.gates else a.reps),
                    str(int(a.gates or a.wide)),
                ]
                proc = subprocess.run(
                    cmd,
                    env=e,
                    stdout=subprocess.PIPE,
                    stderr=f,
                    universal_newlines=True,
                    timeout=60,
                )
                if proc.returncode:
                    raise RuntimeError((cmd, proc.returncode, proc.stdout[-500:]))
                rows = list(csv.reader(io.StringIO(proc.stdout)))
                assert all(len(r) == 8 for r in rows), rows[:6]
                data = raw.read_bytes()
                assert rows and len(data) == 4 * sum(int(r[-1]) for r in rows)
                if not i:
                    ref = data
                    keys = [r[:6] + r[-1:] for r in rows]
                elif data != ref:
                    pos = next(
                        k for k in range(0, len(data), 4) if ref[k : k + 4] != data[k : k + 4]
                    )
                    raise ValueError(
                        (
                            a.label,
                            case,
                            arm,
                            block,
                            pos,
                            ref[pos : pos + 4].hex(),
                            data[pos : pos + 4].hex(),
                        )
                    )
                assert [r[:6] + r[-1:] for r in rows] == keys
                results.append((arm, i, rows))
            for arm, i, rows in results:
                wr.writerows([arm, i] + r for r in rows)
            totals += len(ref) // 4
            print(case, block, len(ref) // 4, hashlib.sha256(ref).hexdigest(), file=f, flush=True)
            fout.flush()
            if os.name == "posix":
                time.sleep(0.20)
        print(case, "per arm, matched FP32 values vs original", totals, flush=True)
