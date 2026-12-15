"""Single-thread CPU runs. python run.py --build nem qwen glm"""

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
p.add_argument(
    "--mat-only",
    action="store_true",
    help="Only W/X projection. No claim about the model's attention mechanism.",
)
p.add_argument("--build", action="store_true")
opt = p.parse_args()
win = ctypes.WinDLL("kernel32", use_last_error=True)
me = ctypes.c_void_p(-1)
if not (
    win.SetProcessAffinityMask(me, ctypes.c_size_t(16))
    and win.SetPriorityClass(me, sp.BELOW_NORMAL_PRIORITY_CLASS)
):
    raise ctypes.WinError(ctypes.get_last_error())
exe = root / "cross.exe"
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
            "cross.cpp",
            "-o",
            str(exe),
            "-lpsapi",
        ],
        check=True,
        creationflags=sp.BELOW_NORMAL_PRIORITY_CLASS,
    )
db = {}
for name in ("blocks", "timings", "memory", "summary"):
    path = Path(name + ".csv")
    db[name] = (
        [
            r
            for r in csv.DictReader(path.read_text(encoding="utf-8").splitlines())
            if r["model"] not in opt.models or (opt.mat_only and r["mode"] != "mat")
        ]
        if path.exists()
        else []
    )


def save():
    for name, rows in db.items():
        with open(name + ".csv", "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def invoke(action):
    return sp.check_output(
        [str(exe), model, str(H), str(G), mode, str(L), str(action), str(sz)],
        creationflags=sp.BELOW_NORMAL_PRIORITY_CLASS,
    )


med = statistics.median
tmp = Path("packed.tmp")
for model in opt.models:
    folder = root.parent / ("cross_" + model)
    H = (folder / "w.bin").stat().st_size // 8192
    shared = model == "ds"
    kd = 512 if shared else 128
    vd = 512 if shared else 128
    stride = kd if shared else kd + vd
    G = 0 if opt.mat_only else (folder / "dec.bin").stat().st_size // (8 * kd)
    if (not opt.mat_only and (G != 8 if shared else G not in (12, 16))) or H not in (
        1536,
        4096,
        5120,
        8192,
    ):
        raise ValueError((model, G, H))
    needed = {"w": 8192 * H, "x": 256 * H}
    if not opt.mat_only:
        needed.update(cache=131072 * 2 * stride, dec=G * 8 * kd)
    for f, nbytes in needed.items():
        if (folder / (f + ".bin")).stat().st_size != nbytes:
            raise ValueError(f)
    for mode, L in [("mat", 1), ("mat", 16)] + (
        []
        if opt.mat_only
        else [("shared" if shared else "gqa", x) for x in (2048, 8192, 32768, 131072)]
    ):
        kv = mode != "mat"
        common = {
            "model": model,
            "H": H,
            "heads": G,
            "mode": mode,
            "M": 0 if kv else L,
            "length": L if kv else 0,
        }
        raw = 2 * stride * L if kv else 8192 * H
        if kv or L == 1:
            sz = 0
            encode_ms = 0
            count = 0
            exc = 0
            for line in invoke(0).decode().splitlines():
                bid, items, distinct, e0, e1, ms = line.split(",")
                count += 1
                exc += int(e0) + int(e1)
                encode_ms += float(ms)
                db["blocks"].append(
                    {
                        "model": model,
                        "mode": mode,
                        "length": L if kv else 0,
                        "block": bid,
                        "items": items,
                        "distinct": distinct,
                        "exceptions_first": e0,
                        "exceptions_second": e1,
                        "code_bytes": int(items) * 3 // 2,
                        "header_bytes": 8,
                        "dict_with_pad_bytes": 8192,
                        "exception_bytes": 2 * (int(e0) + int(e1)),
                        "encode_ms": ms,
                    }
                )
            sz = tmp.stat().st_size
            if sz != raw * 3 // 4 + count * 8200 + 2 * exc:
                raise ValueError("storage")
        ys = []
        ws = []
        commit = []
        output = G * vd if kv else 4096 * L
        for k, method in enumerate(["direct", "dict12"]):
            head, y = invoke(k + 1).split(b"\n", 1)
            if len(y) != 4 * output:
                raise ValueError("output")
            ys.append(y)
            fields = "base_ws_bytes base_private_bytes end_ws_bytes end_private_bytes peak_ws_bytes peak_commit_bytes"
            mem = dict(zip(fields.split(), map(int, head.split(b","))))
            ws.append(mem["peak_ws_bytes"] / 2**20)
            commit.append(mem["peak_commit_bytes"] / 2**20)
            db["memory"].append(
                dict(
                    **common,
                    method=method,
                    **mem,
                    stored_bytes=sz if k else raw,
                    input_bytes=G * 2 * kd if kv else L * H * 2,
                    prob_bytes=4 * L * G if kv else 0,
                    output_bytes=4 * output,
                    sha256=hashlib.sha256(y).hexdigest(),
                )
            )
        if ys[0] != ys[1]:
            raise ValueError(("outputs", common))
        pairs = {}
        for line in invoke(3).decode().splitlines():
            r, j, k, ms, cy = line.split(",")
            r, j, k = map(int, (r, j, k))
            if (r & 1) ^ j != k:
                raise ValueError("order")
            pairs[r, k] = float(ms), int(cy)
            db["timings"].append(
                dict(
                    **common,
                    round=r,
                    position=j,
                    method=["direct", "dict12"][k],
                    ms=ms,
                    thread_cycles=cy,
                    bitwise_ok=1,
                )
            )
        if len(pairs) != 12:
            raise ValueError("rounds")
        record = dict(
            **common,
            raw_bytes=raw,
            packed_bytes=sz,
            stored_fraction=sz / raw,
            blocks=count,
            exceptions=exc,
            exception_fraction=exc * 2 / raw,
            offline_encode_ms=encode_ms,
            direct_ms=med(pairs[i, 0][0] for i in range(6)),
            dict12_ms=med(pairs[i, 1][0] for i in range(6)),
            paired_direct_over_dict=med(
                pairs[i, 0][0] / pairs[i, 1][0] for i in range(6)
            ),
            paired_dict_over_direct=med(
                pairs[i, 1][0] / pairs[i, 0][0] for i in range(6)
            ),
            paired_direct_over_dict_cycles=med(
                pairs[i, 0][1] / pairs[i, 1][1] for i in range(6)
            ),
            dict_wins=sum(pairs[i, 0][0] > pairs[i, 1][0] for i in range(6)),
            direct_ws_mib=ws[0],
            dict_ws_mib=ws[1],
            direct_commit_mib=commit[0],
            dict_commit_mib=commit[1],
            verified_bf16_count=raw // 2,
            verified_fp32_count=output,
            relative_l2=0,
            max_abs=0,
        )
        db["summary"].append(record)
        print(
            model,
            mode,
            L,
            *[
                round(record[k], 4)
                for k in (
                    "stored_fraction",
                    "direct_ms",
                    "dict12_ms",
                    "paired_direct_over_dict",
                    "direct_ws_mib",
                    "dict_ws_mib",
                )
            ],
            flush=True,
        )
        save()
        if kv or L == 16:
            tmp.unlink()
