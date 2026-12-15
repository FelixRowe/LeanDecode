"""Rebuild the published comparisons from archived measurements, offline."""

import argparse
import csv
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
MIB = 1 << 20
MODELS = {
    "qwen": "Qwen3 235B",
    "glm": "GLM-4.5 355B",
    "nem": "Nemotron 550B",
    "ds": "DeepSeek-V4-Pro 1.6T",
}
LAYERS = (1, 7, 31, 59)
BATCHES = (1, 16, 128)
ARMS = {"native8", "rank7", "first7", "native8_only_H2D"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def positive(item):
    value = float(item)
    require(math.isfinite(value) and value > 0, f"Invalid timing: {item}")
    return value


def amortize(setup, baseline, candidate):
    """Minimum repeat count to cover a setup cost, or blank if time never decreases."""
    delta = baseline - candidate
    return math.ceil(setup / delta) if delta > 0 else ""


def paired(gpu):
    setup = {}
    for r in rows(gpu / "prepare_fast.csv"):
        key = int(r["layer"]), int(r["m"]), r["method"]
        require(key not in setup, f"Repeated preparation: {key}")
        setup[key] = r
    require(len(setup) == 36, "Expected three preparations for each of 12 shapes")
    trials = defaultdict(dict)
    positions = defaultdict(Counter)
    for r in rows(gpu / "pairs_fast.csv"):
        layer, m, rep, pos = (int(r[k]) for k in ("layer", "m", "rep", "position"))
        arm = r["method"]
        group = trials[layer, m, rep]
        require(arm in ARMS and arm not in group, f"Unexpected arm {arm} in {layer, m, rep}")
        require(pos in range(4) and pos not in [a[2] for a in group.values()], "Invalid order")
        group[arm] = positive(r["device_ms"]), positive(r["wall_ms"]), pos
        positions[layer, m, arm][pos] += 1
    require(len(trials) == 384 and all(set(t) == ARMS for t in trials.values()), "Incomplete pairs")
    require(
        all(p == Counter({i: 8 for i in range(4)}) for p in positions.values()), "Unbalanced order"
    )
    for layer in LAYERS:
        for m in BATCHES:
            sample = [trials[layer, m, rep] for rep in range(32)]

            def time(arm):
                return median(t[arm][0] for t in sample)

            def speed(arm="native8", clock=0):
                return [t[arm][clock] / t["rank7"][clock] for t in sample]

            base, ranked, first = [setup[layer, m, x] for x in ("native8", "rank7", "first7")]
            size, packed = int(base["storage_B"]), int(ranked["storage_B"])
            enc = math.fsum(float(ranked[x + "_ms"]) for x in ("count", "sort", "pack"))
            yield dict(
                layer=layer,
                M=m,
                native_B=size,
                rank7_B=packed,
                first7_B=int(first["storage_B"]),
                saved_percent=100 * (1 - packed / size),
                exceptions=int(ranked["exceptions"]),
                native_ms=time("native8"),
                rank7_ms=time("rank7"),
                first7_ms=time("first7"),
                native_copy_only_ms=time("native8_only_H2D"),
                paired_speedup=median(speed()),
                wall_paired_speedup=median(speed(clock=1)),
                wins=sum(v > 1 for v in speed()),
                wall_wins=sum(v > 1 for v in speed(clock=1)),
                vs_first=median(speed("first7")),
                vs_transfer=median(speed("native8_only_H2D")),
                enc_ms=enc,
                amort_calls=amortize(enc, time("native8"), time("rank7")),
                native_cuda_B=int(base["single_cuda_bytes"]),
                rank7_cuda_B=int(ranked["single_cuda_bytes"]),
            )


def key(r):
    return r["task"], int(r["m"]), int(r["n"]), int(r["d"]), r["method"]


def gpu_runs(gpu):
    out = defaultdict(dict)
    for model in MODELS:
        for suffix in ["", "_arith", "_fast"] if model == "ds" else ["", "_arith"]:
            tag = model + suffix
            count = 21 if suffix == "_fast" else 11
            timing = defaultdict(list)
            for r in rows(gpu / (tag + "_raw.csv")):
                timing[key(r)].append(r)
            for r in rows(gpu / (tag + "_mem.csv")):
                k = key(r)
                samples = timing.pop(k)
                require(
                    len(samples) == len({s["rep"] for s in samples}) == count,
                    f"Missing or repeated trial {tag} {k}",
                )
                r["latency"] = median(positive(s["device_ms"]) for s in samples)
                r["reps"] = count
                group = out[(model,) + k[:-1]]
                method = k[-1]
                if method in group:
                    require(
                        suffix == "_fast" and group[method]["sha256"] == r["sha256"],
                        "Baseline changed output",
                    )
                group[method] = r
            require(not timing, f"Unmatched memory measurements in {tag}")
    require(len(out) == 40, "Expected 40 CUDA shapes")
    for shape, group in sorted(out.items()):
        require(group["multiply_lut"]["sha256"] == group["fma"]["sha256"], f"LUT mismatch: {shape}")
        hashes = {
            v["sha256"]
            for method, v in group.items()
            if method not in ("fma", "multiply_lut", "resident_raw")
        }
        require(
            len(hashes) == 1 and len(next(iter(hashes))) == 64, f"Split output mismatch: {shape}"
        )
        yield shape, group


def comparison(
    shape,
    platform,
    label,
    repeats,
    times,
    storage,
    buffers=("", ""),
    vram=("", ""),
    ram=("", ""),
    ready=("", ""),
    wire=("", ""),
    setup="",
    paired_ratio="",
):
    model, task, m, n, k = shape
    record = dict(
        model=MODELS[model],
        platform=platform,
        comparison=label,
        task=task,
        m_or_heads=m,
        n_or_context=n,
        k_or_width=k,
        baseline_ms=times[0],
        candidate_ms=times[1],
        ratio_of_medians=times[0] / times[1],
        median_paired_ratio=paired_ratio,
    )
    for name, pair in zip(
        ("storage", "device_buffers", "sampled_vram", "peak_ram", "ready_ram", "h2d"),
        (storage, buffers, vram, ram, ready, wire),
    ):
        for prefix, v in zip(("baseline", "candidate"), pair):
            record[f"{prefix}_{name}_MiB"] = v
    record.update(offline_encode_ms=setup, repetitions=repeats)
    return {k: round(v, 8) if isinstance(v, float) else v for k, v in record.items()}


def matrix(gpu):
    arms = [
        ("product_lut", "fma", "multiply_lut"),
        ("resident_12", "resident_raw", "resident_rank"),
        ("stream_12", "stream_raw", "stream_rank"),
        ("resident_7", "resident_fp8", "resident_rank7"),
        ("stream_7", "stream_fp8", "stream_rank7"),
    ]
    for shape, group in gpu_runs(gpu):
        for name, control, candidate in arms:
            if candidate not in group:
                continue
            pair = group[control], group[candidate]

            def field(col, scale=1):
                return [float(r[col]) / scale for r in pair]

            rss = [
                max(int(r[s + "_rss_hwm_kib"]) for s in ("context", "ready", "done")) / 1024
                for r in pair
            ]
            enc = math.fsum(float(pair[1][s + "_ms"]) for s in ("count", "sort", "pack"))
            yield comparison(
                shape,
                "RTX 3090",
                name,
                pair[1]["reps"],
                field("latency"),
                field("stored_bytes", MIB),
                field("cuda_bytes", MIB),
                field("smi_max_mib"),
                rss,
                field("ready_rss_kib", 1024),
                field("h2d_bytes", MIB),
                enc,
            )
    cpu = BENCH / "cross_cpu"
    for lut in (False, True):
        for r in rows(cpu / ("mant_summary.csv" if lut else "summary.csv")):
            model = r["model"]
            attn = r["mode"] != "mat"
            n = int(r["length"]) if attn else 4096
            k = (512 if model == "ds" else 128) if attn else int(r["H"])
            m = int(r["heads" if attn else "M"])
            base = n * k * 2 * (2 if attn and model != "ds" else 1) / MIB
            yield comparison(
                (model, "gqa" if attn else "mat", m, n, k),
                "i7-1165G7",
                "product_lut" if lut else "dict_12",
                6,
                [float(r["direct_ms"]), float(r["mant_ms" if lut else "dict12_ms"])],
                [base, base if lut else int(r["packed_bytes"]) / MIB],
                ram=[float(r["direct_ws_mib"]), float(r["mant_ws_mib" if lut else "dict_ws_mib"])],
                paired_ratio=float(
                    r["paired_direct_over_mant" if lut else "paired_direct_over_dict"]
                ),
                setup=float(r["offline_encode_ms"]) if not lut else "",
            )
    uma = BENCH / "cross_uma"
    mem = {
        (r["model"], r["L"], r["coded"]): r
        for f in ("all_memory.csv", "all_middle_memory.csv")
        for r in rows(uma / f)
    }
    for r in rows(uma / "all_summary.csv"):
        model = r["model"]
        length = int(r["L"])
        x, y = [mem[model, r["L"], str(i)] for i in (0, 1)]
        require(
            x["out_fp32_sha256"] == y["out_fp32_sha256"] and not int(r["bit_mismatches"]),
            "OpenCL mismatch",
        )
        shape = (
            model,
            "gqa" if length else "mat",
            int(r["R"]) if length else 1,
            length or 4096,
            (512 if model == "ds" else 128) if length else int(r["H"]),
        )
        yield comparison(
            shape,
            "Iris Xe",
            "dict_12",
            8,
            [float(r["raw_median_ms"]), float(r["dictionary_median_ms"])],
            [int(r[s]) / MIB for s in ("raw_B", "dictionary_B")],
            [int(r[s]) / MIB for s in ("CL_raw_B", "CL_dictionary_B")],
            ram=[int(s["peak_ws_B"]) / MIB for s in (x, y)],
            ready=[int(s["ws_B"]) / MIB for s in (x, y)],
            paired_ratio=float(r["paired_speedup_median"]),
            setup=float(r["encode_ms"]),
        )
    for r in rows(cpu / "seven_summary.csv"):
        yield comparison(
            ("ds", "mat", int(r["M"]), 4096, 1536),
            "i7-1165G7",
            "dict_7",
            12,
            [float(r["fp8_ms"]), float(r["index7_ms"])],
            [int(r["fp8_bytes"]) / MIB, int(r["index7_bytes"]) / MIB],
            paired_ratio=float(r["paired_fp8_over_index7"]),
            setup=float(r["offline_ms"]),
        )


def experts():
    for case in ("synthetic", "v3", "v4base", "v4", "byte-w", "tail-w"):
        src = BENCH / "expert_transfer" / "raw" / ("result_" + case + ".json")
        records = [
            r for r in json.loads(src.read_bytes())["benchmarks"] if r["run_type"] == "iteration"
        ]
        for scenario in ("Skewed", "Uniform") if case == "synthetic" else ("Expert",):
            a, b = [
                [r for r in records if r["name"].startswith(f"{scenario}/{arm}/")]
                for arm in ("Copy", "PackOrCopy")
            ]
            reps = 1 if case.endswith("-w") else 9
            require(
                len(a) == len(b) == reps and all(r["time_unit"] == "us" for r in a + b),
                f"Invalid run {case}",
            )
            raw = int(a[0]["h2d_bytes"])
            wire = int(b[0]["h2d_bytes"])
            scratch = wire if wire < raw else 0
            require(all(r["device_bytes"] == raw == r["h2d_bytes"] for r in a), "Invalid control")
            require(
                all(
                    r["device_bytes"] == raw + scratch
                    and r["h2d_bytes"] == wire <= raw
                    and r["label"] == ("packed" if scratch else "raw fallback")
                    for r in b
                ),
                "Invalid transfer",
            )
            times = [median(positive(r["real_time"]) for r in arm) for arm in [a, b]]
            yield dict(
                case=case + "-" + scenario,
                raw_bytes=raw,
                wire_bytes=wire,
                cuda_buffer_raw=raw,
                cuda_buffer_candidate=raw + scratch,
                median_copy_us=round(times[0], 5),
                median_candidate_us=round(times[1], 5),
                copy_over_candidate=round(times[0] / times[1], 6),
                packing_ms=round(median(r["pack_ms"] for r in b), 4),
                repetitions=reps,
                iterations=a[0]["iterations"],
                handling=b[0]["label"],
            )


def render(records):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Check saved files without writing")
    p.add_argument("--gpu-dir", type=Path, default=BENCH / "cross_gpu")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    opt = p.parse_args()
    if (
        opt.gpu_dir.resolve() != (BENCH / "cross_gpu").resolve()
        and opt.out.resolve() == (ROOT / "results").resolve()
        and not opt.check
    ):
        p.error("Use --out local-results for a new GPU run")
    if not opt.check:
        opt.out.mkdir(parents=True, exist_ok=True)
    for name, records, n in (
        ("operators", list(matrix(opt.gpu_dir)), 184),
        ("deepseek_pairs", list(paired(opt.gpu_dir)), 12),
        ("expert_transfers", list(experts()), 7),
    ):
        require(len(records) == n, "Unexpected record count for " + name)
        path = opt.out / (name + ".csv")
        text = render(records)
        if opt.check:
            require(text == path.read_text(encoding="utf-8"), f"Out of date: {path}")
        else:
            path.write_bytes(text.encode())
        print(f"{name}: {n} comparisons")
        if name == "deepseek_pairs":
            for metric in ("paired_speedup", "wall_paired_speedup", "saved_percent", "vs_first"):
                values = [r[metric] for r in records]
                print(f"  {metric}: {min(values):.5f} to {max(values):.5f}")
            print(
                "  device wins:",
                sum(r["wins"] for r in records),
                "wall wins:",
                sum(r["wall_wins"] for r in records),
            )


if __name__ == "__main__":
    main()
