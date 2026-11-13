import json
import math
import tempfile
import unittest
from pathlib import Path

from nglattice import campaign, damping, report

try:
    import torch
except ImportError:
    torch = None


def record(variant, seed, extrapolation, energy_range, in_t=1.0, status="completed"):
    low = 0.2
    energy = [low] * 15 + [low, low * 10 ** energy_range] * 56 + [low]  # 128 ticks; the range sits in ticks 16-128
    cells = {"T": 0.99, "2T": 0.99, "4T": 0.99}
    splits = {"in": {"exact": {"T": in_t, "2T": 0.9, "4T": extrapolation}, "openCellAccuracy": cells,
                     "energyPerTick": energy},
              "long": {"exact": {"T": 0.7, "2T": extrapolation, "4T": extrapolation}, "openCellAccuracy": cells,
                       "energyPerTick": energy}}
    return {"variant": variant, "seed": seed, "status": status, "stepsCompleted": 10000,
            "final": {"diverged": False, "splits": splits}, "astro": None, "args": {"ticks": 32}}


def study(reference=0.85, slow=0.60, damped=0.85, slow_range=2.3, damped_range=0.1, seeds=10, **overrides):
    rows = []
    for index in range(seeds):
        jitter = 0.01 * (index % 5 - 2)
        rows.append(record(damping.REFERENCE, 3 * index, reference + jitter, 0.02))
        rows.append(record(damping.SLOW, 3 * index + 1, slow + jitter, slow_range + 5 * jitter))
        rows.append(record(damping.DAMPED, 3 * index + 2, damped + jitter, damped_range + jitter, **overrides))
    return rows


class MetricTests(unittest.TestCase):
    def test_energy_range_ignores_the_startup_and_counts_missing_values_as_divergence(self):
        self.assertAlmostEqual(damping.energy_range([100.0] * 15 + [1.0, 10.0, 1.0]), 1.0)
        self.assertAlmostEqual(damping.energy_range([1.0] * 20), 0.0)
        self.assertAlmostEqual(damping.energy_range([1.0] * 16 + [None]), 12.0)

    def test_run_metrics_average_the_three_extrapolation_cells(self):
        metrics = damping.run_metrics(record(damping.SLOW, 1, 0.6, 2.0))
        self.assertAlmostEqual(metrics["extrapolation"], 0.6)
        self.assertAlmostEqual(metrics["energyRange"], 2.0)


class DecisionTests(unittest.TestCase):
    def verdict(self, rows, seeds=10):
        return damping.decide(rows, seeds)["verdict"]

    def test_every_predeclared_verdict_is_reachable(self):
        self.assertEqual(self.verdict(study()), "mechanism-supported-gap-closed")
        self.assertEqual(self.verdict(study(damped=0.70)), "mechanism-supported-gap-remains")
        self.assertEqual(self.verdict(study(damped=0.60)), "mechanism-not-supported")
        self.assertEqual(self.verdict(study(damped_range=2.3)), "damping-ineffective")
        self.assertEqual(self.verdict(study(in_t=0.5)), "damped-arm-not-trained")

    def test_missing_or_stopped_runs_make_it_incomplete_but_still_show_checks(self):
        rows = study()
        rows[-1]["status"] = "time_limit"
        decision = damping.decide(rows, 10)
        self.assertEqual(decision["verdict"], "incomplete")
        self.assertTrue(decision["checks"]["P1_rangeReduced"])
        self.assertEqual(decision["arms"][damping.DAMPED]["unfinished"], 1)
        self.assertEqual(self.verdict(study(seeds=9), seeds=10), "incomplete")

    def test_small_differences_do_not_pass_the_two_standard_error_bar(self):
        decision = damping.decide(study(damped=0.605), 10)
        self.assertFalse(decision["checks"]["P2_extrapolationImproved"])


class SummaryFileTests(unittest.TestCase):
    def test_summary_files_and_generic_report_without_the_pilot_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "damping"
            plan = campaign.plan(output_root=root, seeds_per_variant=2, base_seed=9_300_000, steps=10000,
                                 max_seconds=7200, hourly_rate_usd=1.99, approved_max_cost_usd=14, parallel=10,
                                 variants=list(damping.ARMS), study=damping.STUDY, seed_major=True, consumed=[])
            self.assertEqual([run["variant"] for run in plan["runs"][:4]],
                             [damping.REFERENCE, damping.SLOW, damping.DAMPED, damping.REFERENCE])
            root.mkdir(parents=True)
            (root / "campaign.json").write_text(json.dumps(plan), encoding="utf-8")
            values = {damping.REFERENCE: (0.85, 0.02), damping.SLOW: (0.6, 2.3), damping.DAMPED: (0.84, 0.1)}
            for run in plan["runs"][:-1]:  # the last run never reported
                folder = root / Path(run["output"]).name
                folder.mkdir()
                extrapolation, energy = values[run["variant"]]
                row = record(run["variant"], run["seed"], extrapolation + 0.01 * (run["index"] % 2), energy)
                (folder / "run.json").write_text(json.dumps(row), encoding="utf-8")
                (folder / "metrics.jsonl").write_text(json.dumps({"kind": "train", "step": 1, "loss": 0.5}), encoding="utf-8")
            decision = damping.summarize(root)
            self.assertEqual(decision["verdict"], "incomplete")
            self.assertEqual(decision["absentRuns"], [5])
            self.assertIn("incomplete", (root / "damping.md").read_text(encoding="utf-8"))
            self.assertEqual(len((root / "damping-runs.csv").read_text(encoding="utf-8").splitlines()), 6)
            text = (report.write_report(root) / "report.md").read_text(encoding="utf-8")
            self.assertIn("see this study's own summary", text)
            self.assertNotIn("no-go", text)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class LoopTests(unittest.TestCase):
    """The astrocyte unit closed around a toy plant whose log energy integrates the log gain."""

    def swing(self, damped, plant_gain):
        from nglattice.model import Astrocytes
        torch.manual_seed(0)
        astro = Astrocytes(channels=4, territory=(2, 4, 4), astro_channels=2, tau_min=4.0, damping=damped)
        log_energy, values = 1.0, []
        with torch.no_grad():
            h = torch.full((1, 4, 2, 8, 8), math.exp(log_energy / 2))
            state = astro.init_state(h)
            for _ in range(128):
                h = torch.full((1, 4, 2, 8, 8), math.exp(log_energy / 2))
                gain, state = astro.regulate(h, state, (2, 8, 8))
                log_energy += 0.1 + plant_gain * math.log(float(gain.mean()))
                values.append(log_energy)
        return max(values[15:]) - min(values[15:])

    def test_the_slow_loop_rings_and_the_fast_term_damps_it(self):
        for plant_gain in (0.5, 1.0, 2.0, 3.0):
            slow, damped = self.swing(False, plant_gain), self.swing(True, plant_gain)
            self.assertGreater(slow, 0.1, f"gain {plant_gain}")
            self.assertLess(damped, 0.1 * slow, f"gain {plant_gain}")

    def test_the_fast_term_has_a_known_stability_limit(self):
        # With a one-tick delay the fast term is unstable once plant gain * kappa_fast exceeds 2 (0.5 * 3.9 here).
        self.assertGreater(self.swing(True, 3.9), 1.0)


class DescriptiveStudyTests(unittest.TestCase):
    def test_other_studies_get_the_table_without_the_damping_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "progressive"
            plan = campaign.plan(output_root=root, seeds_per_variant=1, base_seed=9_310_000, steps=10000,
                                 max_seconds=7200, hourly_rate_usd=1.99, approved_max_cost_usd=14, parallel=10,
                                 variants=list(damping.ARMS), study="neuroglial-lattice-progressive", seed_major=True,
                                 extra_args=["--progressive", "0.01"], consumed=[])
            root.mkdir(parents=True)
            (root / "campaign.json").write_text(json.dumps(plan), encoding="utf-8")
            for run in plan["runs"]:
                folder = root / Path(run["output"]).name
                folder.mkdir()
                (folder / "run.json").write_text(json.dumps(record(run["variant"], run["seed"], 0.9, 0.1)), encoding="utf-8")
            decision = damping.summarize(root)
            self.assertEqual(decision["verdict"], "descriptive")
            self.assertEqual(decision["checks"], {})
            text = (root / "damping.md").read_text(encoding="utf-8")
            self.assertIn("descriptive", text)
            self.assertNotIn("mechanism", text)
            (root / "run-02" / "run.json").unlink()
            self.assertEqual(damping.summarize(root)["verdict"], "descriptive-incomplete")


if __name__ == "__main__":
    unittest.main()
