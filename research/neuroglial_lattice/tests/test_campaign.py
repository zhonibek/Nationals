import unittest
from pathlib import Path

from nglattice import campaign
from nglattice.variants import VARIANTS


def plan(**overrides):
    settings = dict(output_root=Path("runs/test"), seeds_per_variant=5, base_seed=9_100_000, steps=10000,
                    max_seconds=3600, hourly_rate_usd=1.99, approved_max_cost_usd=10, consumed=[])
    settings.update(overrides)
    return campaign.plan(**settings)


def record(variant, exact, status="completed", diverged=False):
    splits = {split: {"exact": {label: exact.get(f"{split}@{label}", 0.0) for label in campaign.HORIZON_LABELS}}
              for split in campaign.SPLITS}
    return {"variant": variant, "status": status, "final": {"diverged": diverged, "splits": splits}}


class PlanTests(unittest.TestCase):
    def test_plan_predeclares_every_variant_and_unique_seeds(self):
        result = plan()
        self.assertEqual(len(result["runs"]), 5 * len(VARIANTS))
        seeds = [run["seed"] for run in result["runs"]]
        self.assertEqual(len(set(seeds)), len(seeds))
        self.assertEqual(result["seedRange"], {"first": 9_100_000, "last": 9_100_000 + len(seeds) - 1})
        self.assertTrue(all("--approved-amd-mi300x" in run["command"] for run in result["runs"]))
        self.assertAlmostEqual(result["estimatedWorstCaseUsd"], round((3600 + 900) / 3600 * 1.99, 2))

    def test_plan_refuses_consumed_reserved_and_evaluation_seeds(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            plan(consumed=[(9_100_010, 9_100_010, "earlier pilot")])
        with self.assertRaisesRegex(ValueError, "reserved"):
            plan(base_seed=8_499_990)
        with self.assertRaisesRegex(ValueError, "evaluation"):
            plan(base_seed=8_100_000)

    def test_plan_refuses_costs_above_the_ceiling(self):
        with self.assertRaisesRegex(ValueError, "exceeds the approved ceiling"):
            plan(approved_max_cost_usd=1.0)
        with self.assertRaisesRegex(ValueError, "approved ceiling"):
            plan(approved_max_cost_usd=campaign.HARD_COST_CAP_USD + 1)

    def test_extra_training_arguments_and_study_are_recorded(self):
        result = plan(extra_args=["--maze-cells", "7", "--ticks", "64"], study="neuroglial-lattice-h1-7x7",
                      seeds_per_variant=10, base_seed=9_200_000, max_seconds=19800, approved_max_cost_usd=30)
        self.assertEqual(result["study"], "neuroglial-lattice-h1-7x7")
        self.assertEqual(len(result["runs"]), 60)
        self.assertEqual(result["runs"][0]["command"][-4:], ["--maze-cells", "7", "--ticks", "64"])
        with self.assertRaisesRegex(ValueError, "may not set"):
            plan(extra_args=["--seed", "1"])
        with self.assertRaisesRegex(ValueError, "max-seconds"):
            plan(max_seconds=13 * 3600, approved_max_cost_usd=30)

    def test_runs_beyond_the_parallel_limit_wait_and_count_in_the_cost(self):
        result = plan(seeds_per_variant=10, base_seed=9_200_000, max_seconds=19800, approved_max_cost_usd=25)
        self.assertEqual((result["parallel"], result["waves"]), (30, 2))
        self.assertEqual(result["perRunLimitSeconds"], 19800 + 900)
        self.assertEqual(result["wallClockLimitSeconds"], 2 * (19800 + 900))
        self.assertAlmostEqual(result["estimatedWorstCaseUsd"], round(2 * 20700 / 3600 * 1.99, 2))
        with self.assertRaisesRegex(ValueError, "parallel"):
            plan(parallel=60)

    def test_the_shipped_ledger_is_readable(self):
        self.assertIsInstance(campaign.consumed_ranges(), list)


class DecisionTests(unittest.TestCase):
    def runs(self, astro, norm, astro_kwargs=None, norm_kwargs=None):
        rows = [record("leaky-astro", value, **(astro_kwargs or {})) for value in astro]
        rows += [record("leaky-layernorm", value) for value in norm]
        return campaign.decide(campaign.aggregate(rows), {"leaky-astro": 5, "leaky-layernorm": 5})

    def test_go_when_astro_matches_in_range_and_wins_on_long_mazes(self):
        astro = [{"in@T": 0.90, "long@4T": 0.60 + i * 0.01} for i in range(5)]
        norm = [{"in@T": 0.91, "long@4T": 0.30 + i * 0.01} for i in range(5)]
        decision = self.runs(astro, norm)
        self.assertEqual(decision["verdict"], "go")
        self.assertTrue(decision["wins"]["long@4T"]["win"])

    def test_no_go_when_astro_loses_in_range(self):
        astro = [{"in@T": 0.80, "long@4T": 0.60} for _ in range(5)]
        norm = [{"in@T": 0.90, "long@4T": 0.30} for _ in range(5)]
        self.assertEqual(self.runs(astro, norm)["verdict"], "no-go")

    def test_no_go_when_the_difference_is_within_noise(self):
        astro = [{"in@T": 0.9, "long@4T": value} for value in (0.2, 0.6, 0.3, 0.7, 0.45)]
        norm = [{"in@T": 0.9, "long@4T": value} for value in (0.4, 0.5, 0.35, 0.45, 0.42)]
        self.assertEqual(self.runs(astro, norm)["verdict"], "no-go")

    def test_no_go_when_astro_diverges_more_often(self):
        astro = [{"in@T": 0.9, "long@4T": 0.9}] * 5
        norm = [{"in@T": 0.9, "long@4T": 0.1}] * 5
        rows = [record("leaky-astro", value, diverged=index == 0) for index, value in enumerate(astro)]
        rows += [record("leaky-layernorm", value) for value in norm]
        decision = campaign.decide(campaign.aggregate(rows))
        self.assertEqual(decision["verdict"], "no-go")
        self.assertFalse(decision["checks"]["noMoreDivergence"])

    def test_incomplete_when_runs_are_missing_or_unfinished(self):
        astro = [{"in@T": 0.9}] * 4
        norm = [{"in@T": 0.9}] * 5
        self.assertEqual(self.runs(astro, norm)["verdict"], "incomplete")
        unfinished = self.runs([{"in@T": 0.9}] * 5, norm, astro_kwargs={"status": "time_limit"})
        self.assertEqual(unfinished["verdict"], "incomplete")


class StudyPlanTests(unittest.TestCase):
    def test_seed_major_order_keeps_arms_balanced_and_the_default_is_unchanged(self):
        arms = ["leaky-layernorm", "leaky-astro", "leaky-astro-pd"]
        result = plan(variants=arms, seeds_per_variant=10, base_seed=9_300_000, max_seconds=7200, parallel=10,
                      approved_max_cost_usd=14, seed_major=True, study="neuroglial-lattice-damping",
                      extra_args=["--deadline-utc", "2026-11-14T02:45:00Z"])
        self.assertEqual([run["variant"] for run in result["runs"][:6]], arms + arms)
        self.assertEqual([run["seed"] for run in result["runs"][:3]], [9_300_000, 9_300_001, 9_300_002])
        self.assertEqual((result["waves"], result["seedMajor"]), (3, True))
        self.assertEqual(result["runs"][0]["command"][-2:], ["--deadline-utc", "2026-11-14T02:45:00Z"])
        first_ten = [run["variant"] for run in result["runs"][:10]]
        self.assertTrue(all(first_ten.count(arm) >= 3 for arm in arms))
        default = plan()
        self.assertEqual(len(default["variants"]), 6)
        self.assertNotIn("leaky-astro-pd", default["variants"])
        self.assertEqual([run["variant"] for run in default["runs"][:5]], ["leaky-none"] * 5)

    def test_unknown_and_repeated_variants_are_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            plan(variants=["leaky-astro-magic"])
        with self.assertRaisesRegex(ValueError, "twice"):
            plan(variants=["leaky-astro", "leaky-astro"])


if __name__ == "__main__":
    unittest.main()
