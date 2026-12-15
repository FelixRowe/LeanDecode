"""python seven.py --build to recompile, run and summarize. Default: summarize only."""

import csv
import ctypes
import os
import statistics
import subprocess as sp
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Checks require Python without -O or PYTHONOPTIMIZE.")
root = Path(__file__).resolve().parent
os.chdir(root)
if "--build" in sys.argv:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    me = ctypes.c_void_p(-1)
    if not (
        kernel.SetProcessAffinityMask(me, ctypes.c_size_t(16))
        and kernel.SetPriorityClass(me, sp.BELOW_NORMAL_PRIORITY_CLASS)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    sp.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-march=native",
            "-mprefer-vector-width=512",
            "-ffp-contract=off",
            "-fno-strict-aliasing",
            "seven.cpp",
            "-o",
            "seven.exe",
            "-lpsapi",
        ],
        check=True,
    )
    sp.run([str(root / "seven.exe")], check=True)
with open("seven_blocks.csv", newline="") as f:
    blocks = list(csv.DictReader(f))
with open("seven_timings.csv", newline="") as f:
    times = list(csv.DictReader(f))
assert (
    len(blocks) == 4 and len(times) == 48 and all(r["bitwise_ok"] == "1" for r in times)
)


def total(k):
    return sum(int(r[k]) for r in blocks)


size8 = total("fp8_bytes") + total("scale_bytes")
size7 = total("index7_total")
assert size7 == sum(
    total(k)
    for k in (
        "dict_bytes",
        "prefix_bytes",
        "index_bytes",
        "exception_bytes",
        "pad_bytes",
    )
)
med = statistics.median
summary = []
for m in ("1", "16"):
    rows = [r for r in times if r["M"] == m]
    a, b = (
        [float(r["ms"]) for r in rows if r["method"] == k] for k in ("fp8", "index7")
    )
    c, d = (
        [int(r["thread_cycles"]) for r in rows if r["method"] == k]
        for k in ("fp8", "index7")
    )
    assert len(a) == len(b) == 12 and all(
        int(r["round"]) == i // 2 for i, r in enumerate(rows)
    )
    item = {
        "M": m,
        "fp8_bytes": size8,
        "index7_bytes": size7,
        "stored_fraction": size7 / size8,
        "exceptions": total("exceptions"),
        "offline_ms": sum(float(r["pack_ms"]) for r in blocks),
        "fp8_ms": med(a),
        "index7_ms": med(b),
        "paired_fp8_over_index7": med(x / y for x, y in zip(a, b)),
        "paired_index7_over_fp8": med(y / x for x, y in zip(a, b)),
        "paired_index7_over_fp8_cycles": med(y / x for x, y in zip(c, d)),
        "index7_wins": sum(y < x for x, y in zip(a, b)),
        "pairs": 12,
        "bitwise_ok": 1,
    }
    print(item)
    summary.append(item)
with open("seven_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(summary[0]))
    w.writeheader()
    w.writerows(summary)
