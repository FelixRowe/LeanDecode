"""Check published evidence without downloading weights or executing a GPU kernel."""

import re
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import median
from xml.etree import ElementTree

from tools import report

ROOT = report.ROOT
GPU = report.BENCH / "cross_gpu"


class EvidenceTests(unittest.TestCase):
    def test_paired_design(self):
        table = list(report.paired(GPU))
        self.assertEqual(len(table), 12)
        self.assertEqual(sum(r["wins"] for r in table), 384)
        self.assertEqual(sum(r["wall_wins"] for r in table), 383)
        layer7 = next(r for r in table if (r["layer"], r["M"]) == (7, 1))
        self.assertEqual(layer7["native_B"], 4096 * 1536 + 384)
        self.assertEqual(layer7["rank7_B"], 5505024 + 98304 + 1024 + 96117 * 2 + 6)
        self.assertEqual(layer7["amort_calls"], 337)
        self.assertEqual(report.amortize(4, 1, 1), "")
        self.assertEqual(report.amortize(4, 1, 2), "")

    def test_duplicate_trial_does_not_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ("pairs_fast.csv", "prepare_fast.csv"):
                (folder / name).write_bytes((GPU / name).read_bytes())
            trials = folder / "pairs_fast.csv"
            lines = trials.read_text().splitlines()
            lines[2] = lines[1]
            trials.write_text("\n".join(lines) + "\n")
            with self.assertRaisesRegex(ValueError, "Unexpected arm"):
                list(report.paired(folder))

    def test_nonfinite_times_rejected(self):
        for v in ("0", "-1", "nan", "inf"):
            with self.assertRaises(ValueError):
                report.positive(v)

    def test_unchanged_fp4_path(self):
        cases = {r["case"]: r for r in report.experts()}
        fp4 = cases["v4-Expert"]
        self.assertEqual(fp4["raw_bytes"], fp4["wire_bytes"])
        self.assertEqual(fp4["handling"], "raw fallback")
        for case in ("v3-Expert", "v4base-Expert"):
            self.assertEqual(cases[case]["handling"], "packed")
            self.assertGreater(cases[case]["cuda_buffer_candidate"], cases[case]["cuda_buffer_raw"])

    def test_fixed40_measurements(self):
        base = report.BENCH / "fixed40" / "data"
        cases = report.rows(base / "speed.csv")
        self.assertEqual(len(cases), 40)
        for run in {r["run"] for r in cases}:
            samples = defaultdict(list)
            for r in report.rows(base / (run + ".csv")):
                samples[r["mode"] + r["n"], r["cold"], r["arm"]].append(report.positive(r["us"]))
            for row in (r for r in cases if r["run"] == run):
                for arm in ("orig", "v1", "v2", "off"):
                    times = samples.pop((row["mode"], row["flushed"], arm))
                    self.assertEqual(len(times), int(row["trials"]))
                    self.assertAlmostEqual(median(times), float(row[arm + "_us"]), delta=0.000051)
                ratio = float(row["orig_us"]) / float(row["v2_us"])
                self.assertAlmostEqual(ratio, float(row["orig/v2"]), delta=0.000051)
            self.assertFalse(samples)

    def test_local_links(self):
        for folder in (ROOT, ROOT / "docs", ROOT / "results", ROOT / "benchmarks"):
            files = folder.rglob("*.md") if folder.name == "benchmarks" else folder.glob("*.md")
            for md in files:
                text = md.read_text(encoding="utf-8")
                for link in re.findall(r"\]\(([^)\s]+)\)", text):
                    if link.startswith(("https://", "#")):
                        continue
                    path = (md.parent / link.split("#")[0]).resolve()
                    self.assertIn(ROOT, path.parents, link)
                    self.assertTrue(path.exists(), f"{md.name}: {link}")

    def test_svg(self):
        diagram = ElementTree.parse(ROOT / "results" / "research-tree.svg")
        self.assertTrue(diagram.getroot().tag.endswith("svg"))
        self.assertIn("V4-Pro FP4 fallback", " ".join(diagram.getroot().itertext()))
