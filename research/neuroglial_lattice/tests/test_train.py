import argparse
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from nglattice import tasks, train
    from nglattice.model import NeuroglialLattice


def tiny_sets(count=4):
    sets = {}
    for split in ("in", "long"):
        x, y, _ = tasks.eval_set(split, 2, count, 3)  # 2x2 rooms: in = paths of 2, long = paths of 4-6
        sets[split] = (torch.from_numpy(x), torch.from_numpy(y))
    return sets


@unittest.skipIf(torch is None, "PyTorch is not installed")
class EvaluateTests(unittest.TestCase):
    def build(self, variant):
        args = argparse.Namespace(channels=8, depth=4)
        torch.manual_seed(0)
        return NeuroglialLattice(train.build_config(variant, args))

    def test_reports_every_split_and_horizon(self):
        model = self.build("leaky-astro")
        result = train.evaluate(model, tiny_sets(), ticks=2, chunk=3)
        self.assertFalse(result["diverged"])
        self.assertTrue(model.training, "evaluation puts the model back in training mode")
        for split in ("in", "long"):
            entry = result["splits"][split]
            self.assertEqual(entry["count"], 4)
            self.assertEqual(sorted(entry["exact"]), ["2T", "4T", "T"])
            self.assertTrue(all(0.0 <= value <= 1.0 for value in entry["exact"].values()))
            self.assertTrue(all(0.0 <= value <= 1.0 for value in entry["openCellAccuracy"].values()))
            self.assertEqual(len(entry["energyPerTick"]), 8)

    def test_flags_exploding_activity_as_divergence(self):
        model = self.build("leaky-none")
        with torch.no_grad():
            model.neighbours.weight.mul_(1000.0)
        result = train.evaluate(model, tiny_sets(), ticks=4, chunk=4)
        self.assertTrue(result["diverged"])
        self.assertEqual(result["splits"]["in"]["exact"]["4T"], 0.0)

    def test_gru_variant_uses_its_parameter_matched_width(self):
        config = train.build_config("gru-none", argparse.Namespace(channels=32, depth=6))
        self.assertEqual(config.channels, 13)
        self.assertEqual(train.build_config("leaky-astro", argparse.Namespace(channels=32, depth=6)).channels, 32)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class RefusalTests(unittest.TestCase):
    def test_refuses_without_the_approval_flag_or_with_reserved_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "run")
            with self.assertRaises(SystemExit):
                train.main(["--variant", "leaky-astro", "--seed", "9100000", "--output", output])
            with self.assertRaises(SystemExit):
                train.main(["--approved-amd-mi300x", "--variant", "leaky-astro", "--seed", "8500001", "--output", output])
            self.assertFalse(Path(output).exists())

    @unittest.skipIf(torch is not None and torch.version.hip is not None, "this host has a ROCm GPU")
    def test_refuses_to_train_without_an_mi300x(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with self.assertRaises(SystemExit) as caught:
                train.main(["--approved-amd-mi300x", "--variant", "leaky-astro", "--seed", "9100000",
                            "--output", str(output)])
            self.assertIn("refusing", str(caught.exception))
            self.assertFalse(output.exists(), "nothing is written before the device check passes")


@unittest.skipIf(torch is None, "PyTorch is not installed")
class DeadlineAndStudyVariantTests(unittest.TestCase):
    def test_deadline_needs_a_timezone(self):
        self.assertIsNone(train.parse_deadline(None))
        self.assertEqual(train.parse_deadline("2026-11-14T02:45:00Z"), train.parse_deadline("2026-11-14T07:45:00+05:00"))
        self.assertAlmostEqual(train.parse_deadline("1970-01-02T00:00:00Z"), 86400.0)
        with self.assertRaises(ValueError):
            train.parse_deadline("2026-11-14T02:45:00")

    def test_damped_variant_builds_and_reports_its_learned_parameters(self):
        config = train.build_config("leaky-astro-pd", argparse.Namespace(channels=8, depth=4))
        self.assertTrue(config.astro_damping)
        model = NeuroglialLattice(config)
        summary = train.astro_summary(model)
        self.assertAlmostEqual(summary["kappaFast"], 0.5)
        self.assertEqual(len(summary["tau"]), 5)
        plain = NeuroglialLattice(train.build_config("leaky-layernorm", argparse.Namespace(channels=8, depth=4)))
        self.assertIsNone(train.astro_summary(plain))
        self.assertNotIn("kappaFast", train.astro_summary(NeuroglialLattice(
            train.build_config("leaky-astro", argparse.Namespace(channels=8, depth=4)))))


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ProgressiveSplitTests(unittest.TestCase):
    def test_split_follows_algorithm_1_of_bansal_et_al(self):
        import numpy as np
        rng = np.random.default_rng(0)
        pairs = [train.progressive_split(rng, 32) for _ in range(4000)]
        self.assertEqual(min(n for n, _ in pairs), 0)
        self.assertEqual(max(n for n, _ in pairs), 31)
        self.assertEqual(min(k for _, k in pairs), 1)
        self.assertEqual(max(n + k for n, k in pairs), 32, "never more ticks than the training horizon")
        self.assertTrue(all(1 <= k <= 32 - n for n, k in pairs))


if __name__ == "__main__":
    unittest.main()
