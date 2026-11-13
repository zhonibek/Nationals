import csv
import json
import tempfile
import unittest
from pathlib import Path

from nglattice import report


def fake_run(folder: Path, variant: str, seed: int, energy, exact=0.5, diverged=False):
    folder.mkdir(parents=True)
    splits = {split: {"exact": {"T": exact, "2T": exact, "4T": exact},
                      "openCellAccuracy": {"T": 0.9, "2T": 0.9, "4T": 0.9},
                      "energyPerTick": energy} for split in ("in", "long")}
    record = {"variant": variant, "seed": seed, "status": "completed", "args": {"ticks": 2},
              "final": {"diverged": diverged, "splits": splits}}
    (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
    lines = [{"kind": "train", "step": 1, "loss": 0.7}, {"kind": "train", "step": 100, "loss": 0.3},
             {"kind": "eval", "step": 100}]
    (folder / "metrics.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")


class ReportTests(unittest.TestCase):
    def test_report_tables_figures_and_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "campaign"
            runs = []
            for index, (variant, energy, diverged) in enumerate([
                ("leaky-astro", [1.0] * 8, False), ("leaky-astro", [1.2] * 8, False),
                ("leaky-layernorm", [0.8] * 8, False), ("leaky-none", [10.0, 1e3, 1e7, None, None, None, None, None], True),
            ]):
                folder = root / f"run-{index:02d}"
                fake_run(folder, variant, 100 + index, energy, diverged=diverged)
                runs.append({"index": index, "variant": variant, "seed": 100 + index, "output": f"runs/x/run-{index:02d}"})
            runs.append({"index": 4, "variant": "leaky-layernorm", "seed": 104, "output": "runs/x/run-04"})  # never ran
            campaign = {"study": "neuroglial-lattice-pilot-h1-test", "variants": ["leaky-astro", "leaky-layernorm", "leaky-none"],
                        "seedsPerVariant": 2, "runs": runs}
            (root / "campaign.json").write_text(json.dumps(campaign), encoding="utf-8")

            out = report.write_report(root)

            rows = list(csv.DictReader((out / "exact.csv").open(encoding="utf-8")))
            self.assertEqual(len(rows), 4 * 2 * 3)
            energy = list(csv.DictReader((out / "energy.csv").open(encoding="utf-8")))
            none_in = [row for row in energy if row["variant"] == "leaky-none" and row["split"] == "in"]
            self.assertEqual(none_in[-1]["median"], "inf", "a missing energy value counts as divergence")
            text = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("4 of 5 runs reported", text)
            self.assertIn("incomplete", text, "layernorm has 1 of 2 runs")
            self.assertIn("| leaky-none | 1 | 1 |", text)
            svg = (out / "energy.svg").read_text(encoding="utf-8")
            self.assertIn("polyline", svg)
            self.assertIn("polyline", (out / "loss.svg").read_text(encoding="utf-8"))
            import xml.dom.minidom
            for name in ("energy.svg", "loss.svg"):  # each figure is one well-formed document
                root_element = xml.dom.minidom.parse(str(out / name)).documentElement
                self.assertEqual(root_element.tagName, "svg")
            panels = xml.dom.minidom.parse(str(out / "energy.svg")).documentElement.getElementsByTagName("svg")
            self.assertEqual(len(panels), 2, "one panel per evaluation split")

    def test_chart_without_finite_data_says_so(self):
        svg = report.svg_lines({"a": [(1, float("inf"))]}, title="t", x_label="x", y_label="y", log_y=True)
        self.assertIn("no finite data", svg)


if __name__ == "__main__":
    unittest.main()
