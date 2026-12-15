"""Summarize only matched, balanced runs. Bootstrap entire four-arm process blocks."""

from collections import defaultdict
import random, statistics as st, sys, csv
from pathlib import Path


def load(p):
    out = defaultdict(dict)
    with p.open() as fi:
        for row in csv.DictReader(fi):
            k = (row["mode"] + row["n"], int(row["cold"]), int(row["seed"]))
            assert row["arm"] not in out[k]
            out[k][row["arm"]] = row
    return out


def stats(p, wr):
    data = load(p)
    bins = defaultdict(list)
    nout = 0
    for (mode, cold, seed), row in data.items():
        assert len(row) == 4 and len(set(v["output_count"] for v in row.values())) == 1
        assert int(row["orig"]["seed"]) == seed
        nout += int(row["orig"]["output_count"])
        bins[mode, cold].append(
            [int(row["orig"]["block"])] + [float(row[k]["us"]) for k in ["orig", "v1", "v2", "off"]]
        )
    print(p, nout, "per arm")
    for (mode, cold), rows in bins.items():
        cols = list(zip(*rows))
        med = [st.median(c) for c in cols[1:]]
        rnd = random.Random(372101)

        def paired(a, b):
            blocks = defaultdict(list)
            for line in rows:
                blocks[line[0]].append(line[a] / line[b])
            cluster = [st.median(z) for z in blocks.values()]
            boot = sorted(st.median(rnd.choices(cluster, k=len(cluster))) for i in range(5000))
            return [
                round(st.median(cluster), 4),
                round(boot[124], 4),
                round(boot[4874], 4),
                sum(z > 1 for z in cluster),
            ]

        x = paired(2, 3)
        y = paired(1, 3)
        z = paired(1, 4)
        print(mode, cold, " ".join(f"{q * 0.001:.3f}" for q in med), x, y, z)
        wr.writerow(
            [
                p.stem,
                mode,
                cold,
                len(rows),
                len(set(cols[0])),
                *[round(q, 4) for q in med],
                *[round(q, 4) for q in [med[0] / med[2], med[1] / med[2], med[0] / med[3]]],
                *x,
                *y,
                *z,
            ]
        )


if __name__ == "__main__":
    paths = [Path(s) for s in sys.argv[1:]] or [
        Path("data") / (s + "_perf.csv") for s in ("xeon", "xeon16", "ms", "ms16")
    ]
    Path("build").mkdir(exist_ok=True)
    with open("build/speed.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "run",
                "mode",
                "flushed",
                "trials",
                "blocks",
                "orig_us",
                "v1_us",
                "v2_us",
                "off_us",
                "orig/v2",
                "v1/v2",
                "orig/off",
            ]
            + [
                s + "_" + t
                for s in ["v1/v2", "orig/v2", "orig/off"]
                for t in ["block_median", "boot_lo", "boot_hi", "wins"]
            ]
        )
        for p in paths:
            stats(p, wr)
