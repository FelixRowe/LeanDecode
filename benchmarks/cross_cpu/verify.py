"""Audit published CPU records without Windows, a compiler or model inputs."""

import csv
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
CASE = ("model", "H", "heads", "mode", "M", "length")


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def matching(rows, case, keys=CASE):
    return [r for r in rows if all(r[k] == case[k] for k in keys)]


def check_pairs(rows, case, methods, count, ratio, cycles, wins):
    values = {}
    for row in rows:
        i, m = int(row["round"]), row["method"]
        assert 0 <= i < count and (i, m) not in values
        assert int(row["position"]) == ((i % 2) ^ methods.index(m))
        assert row["bitwise_ok"] == "1"
        values[i, m] = float(row["ms"]), int(row["thread_cycles"])
        assert min(values[i, m]) > 0
    assert len(values) == count * 2
    a, b = methods
    for m in methods:
        measured = median(values[i, m][0] for i in range(count))
        assert isclose(measured, float(case[m + "_ms"])), (case, m)
    for field, idx, reverse in [
        (ratio, 0, False),
        (cycles, 1, cycles.startswith("paired_direct")),
    ]:
        x, y = (a, b) if reverse else (b, a)
        observed = median(values[i, x][idx] / values[i, y][idx] for i in range(count))
        assert isclose(observed, float(case[field])), field
    direct_ratio = median(values[i, a][0] / values[i, b][0] for i in range(count))
    assert isclose(direct_ratio, float(case[f"paired_{a}_over_{b.removesuffix('12')}"]))
    assert sum(values[i, b][0] < values[i, a][0] for i in range(count)) == int(
        case[wins]
    )


def check_bf16():
    references = {}
    blocks = read("blocks.csv")
    for prefix, candidate, key, cycles in (
        ("", "dict12", "dict", "paired_direct_over_dict_cycles"),
        ("mant_", "mant", "mant", "paired_mant_over_direct_cycles"),
    ):
        summaries = read(prefix + "summary.csv")
        timings = read(prefix + "timings.csv")
        memory = read(prefix + "memory.csv")
        assert len(summaries) == 24 and len(timings) == 288 and len(memory) == 48
        assert len({tuple(r[k] for k in CASE) for r in summaries}) == 24
        for case in summaries:
            case_id = tuple(case[k] for k in CASE)
            check_pairs(
                matching(timings, case),
                case,
                ("direct", candidate),
                6,
                f"paired_{key}_over_direct",
                cycles,
                key + "_wins",
            )
            mem = {r["method"]: r for r in matching(memory, case)}
            digest = mem["direct"]["sha256"]
            assert len(digest) == 64 and digest == mem[candidate]["sha256"]
            for method, label in (("direct", "direct"), (candidate, key)):
                assert isclose(
                    int(mem[method]["peak_ws_bytes"]) / 2**20,
                    float(case[label + "_ws_mib"]),
                )
            if prefix:
                assert (
                    digest == references[case_id]
                    and int(mem[candidate]["table_bytes"]) == 32768
                )
                continue
            references[case_id] = digest
            selected = matching(blocks, case, ("model", "mode", "length"))
            assert len(selected) == int(case["blocks"])
            total = sum(
                int(r[k])
                for r in selected
                for k in (
                    "code_bytes",
                    "header_bytes",
                    "dict_with_pad_bytes",
                    "exception_bytes",
                )
            )
            assert (
                total
                == int(case["packed_bytes"])
                == int(mem[candidate]["stored_bytes"])
            )
            assert sum(2 * int(r["items"]) for r in selected) == int(case["raw_bytes"])
        print(f"{candidate} vs direct BF16 checked in 24 cases, 144 pairs")


def check_fp8(prefix):
    blocks = read(prefix + "seven_blocks.csv")
    timings = read(prefix + "seven_timings.csv")
    summaries = read(prefix + "seven_summary.csv")
    assert len(blocks) == 4 and len(timings) == 48
    assert sorted(c["M"] for c in summaries) == ["1", "16"]
    for case in summaries:
        check_pairs(
            matching(timings, case, ("M",)),
            case,
            ("fp8", "index7"),
            12,
            "paired_index7_over_fp8",
            "paired_index7_over_fp8_cycles",
            "index7_wins",
        )
        assert sum(int(r["index7_total"]) for r in blocks) == int(case["index7_bytes"])
        assert sum(int(r["fp8_bytes"]) + int(r["scale_bytes"]) for r in blocks) == int(
            case["fp8_bytes"]
        )
    print(f"{prefix}index7 vs scaled FP8 checked in 2 cases, 24 pairs")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python without -O or PYTHONOPTIMIZE.")
    check_bf16()
    check_fp8("")
    check_fp8("seven_first/")
