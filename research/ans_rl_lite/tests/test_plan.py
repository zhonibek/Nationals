import json
import tempfile
import unittest
from pathlib import Path

from anslite import plan as planner
from anslite.base_policy import check_seed
from anslite.seeds import FINAL_RESERVED_SEEDS, NOMINAL_EVAL_SEED_BASE


def make(**overrides):
    settings = dict(output_root=Path("runs/base"), tasks=["Ant-v5", "HalfCheetah-v5"], seeds_per_task=5,
                    base_seed=7_100_000, steps=1_000_000, max_seconds=12_600, hourly_rate_usd=1.99,
                    approved_max_cost_usd=10, consumed=[])
    settings.update(overrides)
    return planner.plan(**settings)


class PlanTests(unittest.TestCase):
    def test_predeclares_every_task_and_seed_with_the_device_guard(self):
        result = make()
        self.assertEqual(len(result["runs"]), 10)
        self.assertEqual(len({run["seed"] for run in result["runs"]}), 10)
        self.assertEqual({run["task"] for run in result["runs"]}, {"Ant-v5", "HalfCheetah-v5"})
        self.assertTrue(all("--approved-amd-mi300x" in run["command"] for run in result["runs"]))
        self.assertEqual(result["waves"], 1)
        self.assertEqual(result["device"], "cuda")
        cpu = make(device="cpu")
        self.assertEqual(cpu["runs"][0]["command"][cpu["runs"][0]["command"].index("--device") + 1], "cpu")
        with self.assertRaisesRegex(ValueError, "device"):
            make(device="tpu")
        self.assertAlmostEqual(result["estimatedWorstCaseUsd"], round((12_600 + 900) / 3600 * 1.99, 2))

    def test_refuses_overlaps_costs_and_unknown_tasks(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            make(consumed=[(7_100_003, 7_100_003, "earlier")])
        with self.assertRaisesRegex(ValueError, "reserved"):
            make(base_seed=FINAL_RESERVED_SEEDS[0] - 2)
        with self.assertRaisesRegex(ValueError, "nominal evaluation"):
            make(base_seed=NOMINAL_EVAL_SEED_BASE - 3)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            make(approved_max_cost_usd=2)
        with self.assertRaisesRegex(ValueError, "tasks"):
            make(tasks=["Walker2d-v5"])
        with self.assertRaisesRegex(ValueError, "parallel"):
            make(parallel=30)

    def test_trainer_refuses_reserved_seeds(self):
        check_seed(7_100_000)
        for seed in (FINAL_RESERVED_SEEDS[0], NOMINAL_EVAL_SEED_BASE + 5):
            with self.assertRaises(ValueError):
                check_seed(seed)

    def test_summary_reads_runs_and_reports_absent_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = make(output_root=root, seeds_per_task=2)
            (root / "campaign.json").write_text(json.dumps(result), encoding="utf-8")
            for run, value in zip(result["runs"][:3], (1000.0, 2000.0, 500.0)):
                folder = root / Path(run["output"]).name
                folder.mkdir()
                record = {"env": run["task"], "status": "completed", "stepsCompleted": 1000,
                          "final": {"meanReturn": value}}
                (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
            summary = planner.summarize(root)
            self.assertEqual(summary["absentRuns"], [3])
            self.assertEqual(summary["tasks"]["Ant-v5"]["meanReturn"], 1500.0)
            self.assertEqual(summary["tasks"]["HalfCheetah-v5"]["runs"], 1)

    def test_shipped_ledger_is_readable(self):
        self.assertIsInstance(planner.consumed_ranges(), list)


if __name__ == "__main__":
    unittest.main()
