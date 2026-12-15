"""Estimate whether repeated transfers repay one host packing pass."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results" / "deepseek_pairs.csv"
MS_PER_HOUR = 3_600_000


@dataclass(frozen=True)
class Timing:
    native_ms: float
    rank7_ms: float
    packing_ms: float


@dataclass(frozen=True)
class Estimate:
    break_even: int | None
    native_ms: float
    packed_ms: float
    baseline_total_ms: float
    projected_total_ms: float

    @property
    def saved_ms(self):
        return self.native_ms - self.packed_ms

    @property
    def speedup(self):
        return self.baseline_total_ms / self.projected_total_ms

    def saved_usd(self, hourly_usd):
        if not math.isfinite(hourly_usd) or hourly_usd <= 0:
            raise ValueError("hourly USD must be positive and finite")
        result = (self.saved_ms / MS_PER_HOUR) * hourly_usd
        if not math.isfinite(result):
            raise ValueError("projected cost is out of range")
        return result


def load_timing(layer, m):
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        rows = [
            r
            for r in csv.DictReader(source)
            if int(r["layer"]) == layer and int(r["M"]) == m
        ]
    if len(rows) != 1:
        raise ValueError(f"expected a single record for layer {layer}, M={m}")
    row = rows[0]
    return Timing(float(row["native_ms"]), float(row["rank7_ms"]), float(row["enc_ms"]))


def estimate(timing, uses, share):
    """Use device medians as serial stage durations, keeping other work constant."""
    if type(uses) is not int or uses < 1:
        raise ValueError("uses must be a positive integer")
    if not math.isfinite(share) or not 0 < share <= 1:
        raise ValueError("share must be in (0, 1]")
    times = (timing.native_ms, timing.rank7_ms, timing.packing_ms)
    if not all(math.isfinite(x) and x > 0 for x in times):
        raise ValueError("all timing measurements must be positive and finite")
    gain = timing.native_ms - timing.rank7_ms
    try:
        break_even = math.ceil(timing.packing_ms / gain) if gain > 0 else None
        baseline = uses * timing.native_ms
        packed = uses * timing.rank7_ms + timing.packing_ms
        total = baseline / share
        projected = (total - baseline) + packed
    except OverflowError as exc:
        raise ValueError("projection is out of range") from exc
    if not all(math.isfinite(x) for x in (total, projected, baseline, packed)):
        raise ValueError("projection is out of range")
    return Estimate(break_even, baseline, packed, total, projected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, required=True, choices=(1, 7, 31, 59))
    parser.add_argument(
        "--m",
        type=int,
        required=True,
        choices=(1, 16, 128),
        help="activation rows in the measured projection",
    )
    parser.add_argument(
        "--uses",
        type=int,
        required=True,
        help="number of transfers of this same weight slice",
    )
    parser.add_argument(
        "--share",
        type=float,
        required=True,
        help="fraction of original wall time spent in this stage, in (0, 1]",
    )
    parser.add_argument(
        "--hourly-usd",
        type=float,
        help="optional flat hourly price for the entire system, including packing",
    )
    args = parser.parse_args(argv)
    try:
        timing = load_timing(args.layer, args.m)
        plan = estimate(timing, args.uses, args.share)
        usd = plan.saved_usd(args.hourly_usd) if args.hourly_usd is not None else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(
        f"DeepSeek-V4-Pro query projection, layer {args.layer}, M={args.m}, {args.uses} uses"
    )
    print(
        "Serial estimate using RTX 3090 device medians. End-to-end performance is unmeasured."
    )
    print(
        f"One packing pass costs {timing.packing_ms:.6f} ms. Disk I/O and initial FP8 expansion are excluded."
    )
    if plan.break_even is None:
        print("Packing never breaks even.")
    else:
        print(f"Break-even at {plan.break_even} uses")
    print(
        f"FP8 -> packed incl. setup (ms)  {plan.native_ms:.6f} -> {plan.packed_ms:.6f}"
    )
    print(f"Net time saved (ms)             {plan.saved_ms:.6f}")
    print(f"Assumed baseline share          {args.share:.4%}")
    print(
        f"Projected workload (ms)         {plan.baseline_total_ms:.6f} -> {plan.projected_total_ms:.6f}"
    )
    print(f"Projected workload speedup      {plan.speedup:.6f}x")
    print(
        f"Projected time saved            {plan.saved_ms / plan.baseline_total_ms:.4%}"
    )
    if usd is not None:
        print(
            f"Illustrative savings at USD {args.hourly_usd:g}/hour for both runs     USD {usd:.9f}"
        )


if __name__ == "__main__":
    main()
