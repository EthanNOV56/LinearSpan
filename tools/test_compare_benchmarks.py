"""Run with python3 -m unittest discover -s tools."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import compare_benchmarks as bench
else:
    import compare_benchmarks as bench


class BenchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [f"small\t1\t1\tcase{i}\ttrue\t2.5\t2\t5\t4" for i in range(16)]

    def write(self, rows, name="a"):
        path = self.root / name
        path.write_text("\n".join(["\t".join(bench.HEADER), *rows]), encoding="utf-8")
        return path

    def test_median_win_with_one_tie_still_fails(self):
        first = self.write(self.rows)
        self.rows[0] = self.rows[0].replace("2.5", "5")
        second = self.write(self.rows[::-1], "b")
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(bench.compare([first]), 0)
            self.assertEqual(bench.compare([first, second]), 1)
        self.assertIn("FAIL\t1\t1\tcase0\t1.5\t1.0\t2.0", output.getvalue())

    def test_invalid_or_incomplete(self):
        for bad in ["inf", "nan", "0", "1", "", "2\t1"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.read_run(self.write([self.rows[0].replace("2.5", bad), *self.rows[1:]]))
        for rows in [[], self.rows[:-1], self.rows + self.rows[:1]]:
            with self.assertRaises(ValueError):
                bench.read_run(self.write(rows))

    def test_mismatched_workloads(self):
        first = self.write(self.rows)
        self.rows[0] = self.rows[0].replace("case0", "other")
        with self.assertRaisesRegex(ValueError, "missing"):
            bench.compare([first, self.write(self.rows, "b")])

    def test_single_sided_rows_have_no_ratio(self):
        cells = {"paired": "true\t2\t1\t3\t2", "ls": "false\t2\t1\t\t", "faer": "false\t\t\t3\t2"}
        rows = [f"full\t{r}\t{t}\t{side}{i}\t{cells[side]}"
                for (r, t, side), n in bench.FULL.items() for i in range(n)]
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(bench.compare([self.write(rows)]), 0)
        self.assertEqual(output.getvalue().count("ONE-SIDED"), 15)
        self.assertEqual(output.getvalue().count("PASS"), 74)
        self.assertIn("ONE-SIDED\t4\t1\tls0\t\t\t\n", output.getvalue())
