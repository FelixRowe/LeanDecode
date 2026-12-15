"""Follow-up, consumes the original memory.csv for expected full output digests."""

import argparse
import csv
import ctypes
import hashlib
import os
import statistics
import subprocess as sp
from pathlib import Path

root = Path(__file__).resolve().parent
os.chdir(root)
p = argparse.ArgumentParser()
p.add_argument("models", nargs="+", choices=["nem", "qwen", "glm", "ds"])
p.add_argument("--build", action="store_true")
opt = p.parse_args()
win = ctypes.WinDLL("kernel32", use_last_error=True)
me = ctypes.c_void_p(-1)
if not (
    win.SetProcessAffinityMask(me, ctypes.c_size_t(16))
    and win.SetPriorityClass(me, sp.BELOW_NORMAL_PRIORITY_CLASS)
):
    raise ctypes.WinError(ctypes.get_last_error())
exe = root / "mant.exe"
if opt.build or not exe.exists():
    sp.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-march=native",
            "-mprefer-vector-width=512",
            "-ffp-contract=off",
            "-fno-strict-aliasing",
            "mant.cpp",
            "-o",
            str(exe),
            "-lpsapi",
        ],
        check=True,
        creationflags=sp.BELOW_NORMAL_PRIORITY_CLASS,
    )
db = {}
for name in ("timings", "memory", "summary"):
    path = Path("mant_" + name + ".csv")
    db[name] = (
        [
            r
            for r in csv.DictReader(path.read_text(encoding="utf-8").splitlines())
            if r["model"] not in opt.models
        ]
        if path.exists()
        else []
    )


def save():
    for name, rows in db.items():
        with open("mant_" + name + ".csv", "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


med = statistics.median
with open("memory.csv", newline="") as f:
    cases = [
        r
        for r in csv.DictReader(f)
        if r["method"] == "direct" and r["model"] in opt.models
    ]
if len(cases) != len(opt.models) * 6:
    raise ValueError("Need all six matching reference cases per model")
for row in cases:
    spec = {k: row[k] for k in ("model", "H", "heads", "mode", "M", "length")}
    mode = spec["mode"]
    L = spec["M"] if mode == "mat" else spec["length"]
    prefix = [str(exe), spec["model"], spec["H"], spec["heads"], mode, L]

    def invoke(action, prefix=prefix):
        return sp.check_output(
            prefix + [str(action)], creationflags=sp.BELOW_NORMAL_PRIORITY_CLASS
        )

    ys = []
    ws = []
    commit = []
    for k, method in enumerate(["direct", "mant"]):
        head, y = invoke(k + 1).split(b"\n", 1)
        if (
            len(y) != int(row["output_bytes"])
            or hashlib.sha256(y).hexdigest() != row["sha256"]
        ):
            raise ValueError(("reference output", spec))
        ys.append(y)
        fields = "base_ws_bytes base_private_bytes end_ws_bytes end_private_bytes peak_ws_bytes peak_commit_bytes"
        mem = dict(zip(fields.split(), map(int, head.split(b","))))
        ws.append(mem["peak_ws_bytes"] / 2**20)
        commit.append(mem["peak_commit_bytes"] / 2**20)
        db["memory"].append(
            dict(
                **spec,
                method=method,
                **mem,
                raw_bytes=row["stored_bytes"],
                table_bytes=32768 * k,
                sha256=hashlib.sha256(y).hexdigest(),
                reference_ok=1,
            )
        )
    if ys[0] != ys[1]:
        raise ValueError(spec)
    pairs = {}
    for line in invoke(3).decode().splitlines():
        r, j, k, ms, cy = line.split(",")
        r, j, k = map(int, (r, j, k))
        if ((r & 1) ^ j) != k:
            raise ValueError("order")
        pairs[r, k] = float(ms), int(cy)
        db["timings"].append(
            dict(
                **spec,
                round=r,
                position=j,
                method=["direct", "mant"][k],
                ms=ms,
                thread_cycles=cy,
                bitwise_ok=1,
            )
        )
    if len(pairs) != 12:
        raise ValueError("rounds")
    record = dict(
        **spec,
        direct_ms=med(pairs[i, 0][0] for i in range(6)),
        mant_ms=med(pairs[i, 1][0] for i in range(6)),
        paired_direct_over_mant=med(pairs[i, 0][0] / pairs[i, 1][0] for i in range(6)),
        paired_mant_over_direct=med(pairs[i, 1][0] / pairs[i, 0][0] for i in range(6)),
        paired_mant_over_direct_cycles=med(
            pairs[i, 1][1] / pairs[i, 0][1] for i in range(6)
        ),
        mant_wins=sum(pairs[i, 0][0] > pairs[i, 1][0] for i in range(6)),
        direct_ws_mib=ws[0],
        mant_ws_mib=ws[1],
        direct_commit_mib=commit[0],
        mant_commit_mib=commit[1],
        verified_fp32_count=len(ys[0]) // 4,
        relative_l2=0,
        max_abs=0,
    )
    db["summary"].append(record)
    print(
        spec["model"],
        mode,
        L,
        *[
            round(record[k], 3)
            for k in (
                "direct_ms",
                "mant_ms",
                "paired_mant_over_direct",
                "paired_mant_over_direct_cycles",
            )
        ],
        flush=True,
    )
    save()
