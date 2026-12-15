"""Check paired OpenCL timings and memory records using only Python's standard library."""

import argparse
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
MODELS = {"ds", "qwen", "nem", "glm"}
KEYS = {(m, length) for m in MODELS for length in ("0", "8192", "32768", "131072")}


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write(name, rows):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as file:
        output = csv.DictWriter(file, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def check_inputs():
    manifests = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    assert set(manifests) == MODELS
    for model, manifest in manifests.items():
        assert set(manifest) == {"w.bin", "x.bin", "cache.bin", "dec.bin"}
        for name, expected in manifest.items():
            digest = hashlib.sha256()
            with (ROOT.parent / ("cross_" + model) / name).open("rb") as file:
                for block in iter(lambda: file.read(524288), b""):
                    digest.update(block)
            assert digest.hexdigest() == expected, (
                model,
                name,
                "input SHA-256 mismatch",
            )


def select(rows, case):
    return [r for r in rows if (r["model"], r["L"]) == (case["model"], case["L"])]


def check_case(case, timings, memory):
    spans = {}
    hashes = {r["out_fp32_sha256"] for r in timings}
    assert len(hashes) == 1 and len(next(iter(hashes))) == 64
    assert int(case["bit_mismatches"]) == 0 and float(case["rel_L2_FP64"]) < 1e-4
    assert len(timings) == 16 and int(case["rounds"]) == 8
    for row in timings:
        i, mode = int(row["round"]), int(row["coded"])
        assert (i, mode) not in spans and 0 <= i < 8 and mode in (0, 1)
        assert int(row["order"]) == (i + mode) % 2
        spans[i, mode] = float(row["device_span_ms"])
        assert spans[i, mode] > 0
    raw, coded = [median(spans[i, j] for i in range(8)) for j in (0, 1)]
    assert isclose(raw, float(case["raw_median_ms"]))
    assert isclose(coded, float(case["dictionary_median_ms"]))
    assert isclose(raw / coded, float(case["speedup"]))
    ratios = [spans[i, 0] / spans[i, 1] for i in range(8)]
    assert isclose(median(ratios), float(case["paired_speedup_median"]))
    assert sum(v > 1 for v in ratios) == int(case["coded_wins"])
    blocks, fallback = int(case["blocks"]), int(case["fallback"])
    assert 0 <= fallback <= blocks
    assert int(case["raw_B"]) == 131072 * blocks
    assert (
        int(case["dictionary_B"])
        == 4 * blocks + 131072 * fallback + (blocks - fallback) * 106496
    )
    assert int(case["CL_raw_B"]) == int(case["raw_B"]) + int(case["common_B"])
    assert int(case["CL_dictionary_B"]) == int(case["dictionary_B"]) + int(
        case["common_B"]
    )
    assert sorted(r["coded"] for r in memory) == ["0", "1"]
    for row in memory:
        assert row["out_fp32_sha256"] in hashes
        assert (
            row["opencl_B"]
            == case["CL_dictionary_B" if int(row["coded"]) else "CL_raw_B"]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Rebuild the combined files before midmem.py",
    )
    parser.add_argument(
        "--inputs", action="store_true", help="Also verify downloaded input hashes"
    )
    args = parser.parse_args()
    if args.inputs:
        check_inputs()
    merged = {}
    for stem in ("summary", "timings", "memory"):
        merged[stem] = read(stem + ".csv") + read("ds_" + stem + ".csv")
        if not args.merge:
            assert read(f"all_{stem}.csv") == merged[stem], (
                f"Stale aggregate for {stem}"
            )
    assert len(merged["summary"]) == 16 and len(merged["timings"]) == 256
    assert {(r["model"], r["L"]) for r in merged["summary"]} == KEYS
    assert len(merged["memory"]) == 16
    memory = merged["memory"] + ([] if args.merge else read("all_middle_memory.csv"))
    assert len(memory) == (16 if args.merge else 32)
    for case in merged["summary"]:
        if args.merge and case["L"] in ("8192", "32768"):
            continue
        check_case(case, select(merged["timings"], case), select(memory, case))
    if args.merge:
        for stem, rows in merged.items():
            write(f"all_{stem}.csv", rows)
        print("Combined both runs. Next run midmem.py all_ and recheck with verify.py.")
    else:
        print("Checked 16 cases, 128 timing pairs and 32 isolated process records.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python without -O or PYTHONOPTIMIZE.")
    main()
