"""Check the serial projection against archived timing rows and boundary cases."""

import csv
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

from tools import cost


class CostTests(unittest.TestCase):
    def test_all_recorded_break_even_counts(self):
        with cost.DATA.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 12)
        for row in rows:
            timing = cost.load_timing(int(row["layer"]), int(row["M"]))
            count = int(row["amort_calls"])
            plan = cost.estimate(timing, count, 1)
            self.assertEqual(plan.break_even, count)
            self.assertGreaterEqual(plan.saved_ms, 0)
            self.assertLess(cost.estimate(timing, count - 1, 1).saved_ms, 0)

    def test_serial_projection(self):
        timing = cost.load_timing(7, 1)
        plan = cost.estimate(timing, 1000, 0.25)
        self.assertAlmostEqual(plan.native_ms, 539.696005)
        self.assertAlmostEqual(plan.packed_ms, 515.375080)
        self.assertAlmostEqual(plan.baseline_total_ms, 2158.784020)
        self.assertAlmostEqual(plan.projected_total_ms, 2134.463095)
        self.assertAlmostEqual(plan.speedup, 1.0113943994)
        self.assertAlmostEqual(plan.saved_usd(1.5), 0.00001013371875, places=14)

    def test_slower_transfer_and_exact_tie(self):
        slower = cost.estimate(cost.Timing(1, 2, 3), 1000, 0.5)
        self.assertIsNone(slower.break_even)
        self.assertLess(slower.saved_usd(1.5), 0)
        tie = cost.estimate(cost.Timing(2, 1, 3), 3, 1)
        self.assertEqual(tie.break_even, 3)
        self.assertEqual(tie.speedup, 1)

    def test_cli(self):
        args = ["--layer", "7", "--m", "1", "--uses", "1000", "--share", "0.25"]
        output = io.StringIO()
        with redirect_stdout(output):
            cost.main(args)
        self.assertIn("Break-even at 337 uses", output.getvalue())
        self.assertNotIn("USD", output.getvalue())
        for flag, value in (
            ("--layer", "0"),
            ("--m", "8"),
            ("--uses", "-1"),
            ("--uses", "3.5"),
            ("--share", "0"),
            ("--share", "1.01"),
            ("--share", "nan"),
            ("--share", "1e-320"),
            ("--hourly-usd", "inf"),
            ("--hourly-usd", "0"),
        ):
            with self.subTest(flag=flag, value=value), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    cost.main([*args, flag, value])
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
