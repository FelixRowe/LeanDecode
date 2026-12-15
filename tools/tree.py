"""Render the research tree for GitHub, including clickable Markdown leaves."""

import argparse
from dataclasses import dataclass
from html import escape

from report import ROOT, rows, require

RESULTS = ROOT / "results"
OPERATORS = "results/operators.csv"
PAIRS = "results/deepseek_pairs.csv"
TRANSFER = "results/expert_transfers.csv"
FIXED = "benchmarks/fixed40/data/speed.csv"
GPU = "benchmarks/cross_gpu/"
CPU = "benchmarks/cross_cpu/"


@dataclass(frozen=True)
class Leaf:
    backend: str
    method: str
    ratio: tuple
    code: str
    data: str = OPERATORS

    @property
    def label(self):
        lo, hi = min(self.ratio), max(self.ratio)
        return f"{lo:.3f}–{hi:.3f}×" if lo != hi else f"{lo:.3f}×"

    @property
    def color(self):
        if min(self.ratio) > 1.001:
            return "#007362"
        if max(self.ratio) < 0.999:
            return "#a04422"
        return "#475569"


def catalog():
    op = rows(ROOT / OPERATORS)
    pairs = rows(ROOT / PAIRS)
    exp = rows(ROOT / TRANSFER)
    fixed = rows(ROOT / FIXED)

    def ratios(data, col, **where):
        selected = [
            float(r[col] or r["ratio_of_medians"])
            for r in data
            if all(r[k] == value for k, value in where.items())
        ]
        require(selected, f"Missing measurements for {where}")
        return tuple(selected)

    def sweep(kind, task, device="RTX 3090", **filters):
        return ratios(
            op, "median_paired_ratio", platform=device, comparison=kind, task=task, **filters
        )

    def strata(mode, *machines):
        return tuple(
            ratios(fixed, "orig/v2", run=machine, mode=mode, flushed="1")[0] for machine in machines
        )

    def expert(tag):
        return ratios(exp, "copy_over_candidate", case=tag + "-Expert")

    # Each idea has stages. Each stage has a notes page and backend-specific leaves.
    return [
        (
            "Rank frequent values",
            [
                (
                    "Query projection",
                    "docs/projection.md",
                    [
                        Leaf(
                            "CUDA / cuBLAS",
                            "Stream 7-bit vs FP8",
                            ratios(pairs, "paired_speedup"),
                            GPU + "paired_fast.cu",
                            PAIRS,
                        ),
                        Leaf(
                            "CUDA / cuBLAS",
                            "Rank vs first-seen",
                            ratios(pairs, "vs_first"),
                            GPU + "fast.inc",
                            PAIRS,
                        ),
                        Leaf(
                            "CUDA / cuBLAS",
                            "Resident 7-bit vs FP8",
                            sweep("resident_7", "mat"),
                            GPU + "fast.inc",
                        ),
                        Leaf(
                            "AVX-512",
                            "7-bit vs FP8",
                            sweep("dict_7", "mat", "i7-1165G7"),
                            CPU + "seven.cpp",
                        ),
                    ],
                ),
                (
                    "MoE expert transfer",
                    "benchmarks/expert_transfer/README.md",
                    [
                        Leaf(
                            "TensorRT-LLM PR",
                            "V4-Pro-Base FP8",
                            expert("v4base"),
                            "benchmarks/expert_transfer/moeWeightTransferBenchmark.cu",
                            TRANSFER,
                        ),
                        Leaf(
                            "TensorRT-LLM PR",
                            "V3 FP8",
                            expert("v3"),
                            "benchmarks/expert_transfer/moeWeightTransferBenchmark.cu",
                            TRANSFER,
                        ),
                        Leaf(
                            "TensorRT-LLM PR",
                            "V4-Pro FP4 fallback",
                            expert("v4"),
                            "benchmarks/expert_transfer/moeWeightTransferBenchmark.cu",
                            TRANSFER,
                        ),
                    ],
                ),
            ],
        ),
        (
            "Use 12-bit BF16 codes",
            [
                (
                    "Weight matmul",
                    "docs/projection.md",
                    [
                        Leaf(
                            "CUDA / cuBLAS",
                            "Stream weights",
                            sweep("stream_12", "mat"),
                            GPU + "cross.cu",
                        ),
                        Leaf(
                            "CUDA / cuBLAS",
                            "Resident weights",
                            sweep("resident_12", "mat"),
                            GPU + "cross.cu",
                        ),
                        Leaf(
                            "AVX-512",
                            "Single CPU thread",
                            sweep("dict_12", "mat", "i7-1165G7"),
                            CPU + "cross.cpp",
                        ),
                        Leaf(
                            "OpenCL",
                            "Iris Xe shared RAM",
                            sweep("dict_12", "mat", "Iris Xe"),
                            "benchmarks/cross_uma/kernels.cl",
                        ),
                    ],
                ),
                (
                    "Dense decode",
                    "docs/attention.md",
                    [
                        Leaf(
                            "CUDA / cuBLAS",
                            "Stream KV, 2K–128K",
                            sweep("stream_12", "gqa"),
                            GPU + "cross.cu",
                        ),
                        Leaf(
                            "CUDA / cuBLAS",
                            "Resident KV",
                            sweep("resident_12", "gqa"),
                            GPU + "cross.cu",
                        ),
                        Leaf(
                            "AVX-512",
                            "Single CPU thread",
                            sweep("dict_12", "gqa", "i7-1165G7"),
                            CPU + "cross.cpp",
                        ),
                        Leaf(
                            "OpenCL",
                            "Iris Xe shared RAM",
                            sweep("dict_12", "gqa", "Iris Xe"),
                            "benchmarks/cross_uma/kernels.cl",
                        ),
                    ],
                ),
                (
                    "Dense prefill",
                    "docs/attention.md",
                    [
                        Leaf(
                            "CUDA / cuBLAS",
                            "Resident, 512–2K",
                            sweep("resident_12", "pre"),
                            GPU + "ds.cu",
                        ),
                    ],
                ),
            ],
        ),
        (
            "Look up BF16 products",
            [
                (
                    "Weight matmul",
                    "docs/products.md",
                    [
                        Leaf(
                            "CUDA", "32 KiB vs FMA", sweep("product_lut", "mat"), GPU + "arith.cu"
                        ),
                        Leaf(
                            "AVX-512",
                            "32 KiB vs FMA",
                            sweep("product_lut", "mat", "i7-1165G7"),
                            CPU + "mant.cpp",
                        ),
                    ],
                ),
                (
                    "Dense decode",
                    "docs/products.md",
                    [
                        Leaf(
                            "CUDA", "32 KiB vs FMA", sweep("product_lut", "gqa"), GPU + "arith.cu"
                        ),
                        Leaf(
                            "AVX-512",
                            "32 KiB vs FMA",
                            sweep("product_lut", "gqa", "i7-1165G7"),
                            CPU + "mant.cpp",
                        ),
                    ],
                ),
                (
                    "Dense prefill",
                    "docs/products.md",
                    [
                        Leaf(
                            "CUDA", "32 KiB vs FMA", sweep("product_lut", "pre"), GPU + "arith.cu"
                        ),
                    ],
                ),
            ],
        ),
        (
            "Specialize row loops",
            [
                (
                    "Q2 CPU experts",
                    "benchmarks/fixed40/README.md",
                    [
                        Leaf(
                            "Strata / Xeon",
                            "Fixed40, S1",
                            strata("S1", "xeon_perf", "xeon16_perf"),
                            "benchmarks/fixed40/strata-q2-fixed40-v2.patch",
                            FIXED,
                        ),
                        Leaf(
                            "Strata / Xeon",
                            "Fixed40, mixed M0",
                            strata("M0", "xeon_perf", "xeon16_perf"),
                            "benchmarks/fixed40/runner.cpp",
                            FIXED,
                        ),
                        Leaf(
                            "Strata / i7",
                            "Fixed40, S1",
                            strata("S1", "ms_perf", "ms16_perf"),
                            "benchmarks/fixed40/strata-q2-fixed40-v2.patch",
                            FIXED,
                        ),
                        Leaf(
                            "Strata / i7",
                            "Layer 0, M1",
                            strata("M1", "ms_perf"),
                            "benchmarks/fixed40/runner.cpp",
                            FIXED,
                        ),
                    ],
                ),
            ],
        ),
    ]


def markdown(tree):
    lines = []
    for i, (idea, stages) in enumerate(tree, 1):
        lines.append(f"- **{i}. {idea}**")
        for stage, notes, leaves in stages:
            lines.append(f"  - [{stage}]({notes})")
            for leaf in leaves:
                lines.append(
                    f"    - [{leaf.backend} · {leaf.method}]({leaf.code}) → [**{leaf.label}**]({leaf.data})"
                )
    return "\n".join(lines)


def diagram(tree):
    elements = []

    def text(x, y, s, size=17, weight=500, color="#182b42", anchor="start"):
        elements.append(
            f'<text x="{x}" y="{y + 6}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def box(x, y, w, h, fill, r=8):
        elements.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')

    def branch(x, start, end, ys):
        elements.append(
            f'<path d="M{x} {start} H{x + 15} M{x + 15} {min([start] + ys)} V{max([start] + ys)}" stroke="#9babb9" fill="none" stroke-width="1.6"/>'
        )
        for y in ys:
            elements.append(
                f'<path d="M{x + 15} {y} H{end}" stroke="#9babb9" fill="none" stroke-width="1.6"/>'
            )

    y = 72
    for x, title in [
        (28, "IDEA"),
        (299, "LLM STAGE"),
        (551, "FRAMEWORK / BACKEND"),
        (783, "IMPLEMENTATION"),
        (1190, "SPEEDUP"),
    ]:
        text(x, 29, title, 15, 700, "#486078", "end" if x == 1190 else "start")
    for index, (idea, stages) in enumerate(tree):
        start = y
        centers = []
        for stage, _, leaves in stages:
            ys = []
            for leaf in leaves:
                ys.append(y)
                box(530, y - 18, 675, 36, "#f1f5f9" if index % 2 == 0 else "#f2f7f6")
                text(551, y, leaf.backend)
                text(783, y, leaf.method)
                text(1190, y, leaf.label, 18, 700, leaf.color, "end")
                y += 39
            mid = (ys[0] + ys[-1]) // 2
            centers.append(mid)
            box(282, mid - 19, 213, 38, "#deebf3")
            text(299, mid, stage, 17, 600)
            branch(495, mid, 530, ys)
            y += 10
        mid = (start + ys[-1]) // 2
        box(14, mid - 22, 233, 44, "#15354c")
        text(28, mid, idea, 17, 700, "#ffffff")
        branch(247, mid, 282, centers)
        y += 10
    text(
        22,
        y - 4,
        "Baseline time / candidate time     •     Above 1× is faster     •     Ranges span tested shapes or layers     •     Operator timings only",
        16,
        500,
        "#486078",
    )
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1220 {y + 24}" width="1220" height="{y + 24}" role="img">',
            "<title>LeanDecode research tree</title>",
            "<desc>Four ideas organized by inference stage, implementation and measured speedup. The linked text tree gives every value.</desc>",
            '<rect width="100%" height="100%" rx="14" fill="#ffffff"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
            *elements,
            "</g>",
            "</svg>",
            "",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tree = catalog()
    readme = ROOT / "README.md"
    begin = "<!-- tree:start -->"
    end = "<!-- tree:end -->"
    s = readme.read_text(encoding="utf-8")
    require(s.count(begin) == s.count(end) == 1, "Missing tree markers")
    updated = s.split(begin)[0] + begin + "\n" + markdown(tree) + "\n" + end + s.split(end)[1]
    for path, content in [(readme, updated), (RESULTS / "research-tree.svg", diagram(tree))]:
        if args.check:
            require(
                path.read_text(encoding="utf-8") == content,
                f"Regenerate {path.name} using tools/tree.py",
            )
        else:
            path.write_bytes(content.encode())
    print(sum(len(leaves) for _, stages in tree for _, _, leaves in stages), "research leaves")


if __name__ == "__main__":
    main()
