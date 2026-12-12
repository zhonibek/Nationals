"""Lightweight checks of the tasks, the territory lattice, the gates and a tiny fit, all on the CPU."""
import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from glplast import tasks
from glplast.model import TerritoryConfig, TerritoryLattice, per_territory_sum, scale_gradients
from glplast.train import (build_parser, check_args, diffuse, frozen_count, glia_frozen, parse_arm, random_frozen,
                           run)

LATTICE = Path(__file__).resolve().parents[2] / "neuroglial_lattice"


class TaskTests(unittest.TestCase):
    def test_maze_functions_match_the_first_paper(self):
        sys.path.insert(0, str(LATTICE))
        try:
            from nglattice import tasks as original
        except ImportError:
            self.skipTest("neuroglial_lattice is not next to this project")
        finally:
            sys.path.remove(str(LATTICE))
        for seed in range(5):
            a = tasks.sample_maze(np.random.default_rng(seed), 5, 2, 24)
            b = original.sample_maze(np.random.default_rng(seed), 5, 2, 24)
            self.assertTrue(np.array_equal(a[0], b[0]))
            self.assertEqual(a[1:], b[1:])

    def test_flood_target_is_the_connected_region(self):
        rng = np.random.default_rng(0)
        x, y = tasks.make_batch("flood", rng, 16)
        for i in range(16):
            open_cells = x[i, 0] > 0.5
            seed = tuple(int(v) for v in np.argwhere(x[i, 1] > 0.5)[0])
            dist, _ = tasks.distances(open_cells, seed)
            self.assertTrue(np.array_equal(y[i] > 0.5, dist >= 0))
            self.assertLessEqual(int(dist.max()), tasks.MAX_LEN)
            self.assertGreaterEqual(int((dist >= 0).sum()), tasks.MIN_COMPONENT)
            self.assertEqual(float(x[i, 2].sum()), 0.0)  # no goal marker: the task can be read from the input
            self.assertFalse(open_cells[0].any() or open_cells[:, 0].any() or open_cells[10].any())

    def test_maze_batch_and_fixed_eval_sets(self):
        x, y = tasks.make_batch("maze", np.random.default_rng(1), 8)
        self.assertEqual(x.shape, (8, 3, 12, 12))
        self.assertTrue(np.all(x[:, 1].reshape(8, -1).sum(1) == 1) and np.all(x[:, 2].reshape(8, -1).sum(1) == 1))
        self.assertTrue(np.all((y <= x[:, 0])))  # the path runs over open cells only
        a, b = tasks.eval_set("flood", 4), tasks.eval_set("flood", 4)
        self.assertTrue(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = TerritoryLattice(TerritoryConfig(channels=3))

    def test_layout_round_trip_and_partition(self):
        h = torch.randn(2, 5, 6, 12, 12)
        self.assertTrue(torch.equal(self.model.from_territories(self.model.to_territories(h)), h))
        top = torch.randn(2, 5, 12, 12)
        self.assertTrue(torch.equal(self.model.from_columns(self.model.to_columns(top)), top))
        total = sum(self.model.territory_cells(i) for i in range(self.model.territories))
        self.assertTrue(torch.equal(total, torch.ones(6, 12, 12)))
        # territory i of the layout is the block that territory_cells(i) marks
        marks = self.model.to_territories(torch.stack([self.model.territory_cells(i) for i in range(27)])[None])
        for i in range(27):
            self.assertTrue(torch.all(marks[0, i, i] == 1.0))

    def test_tied_kernels_equal_a_shared_convolution(self):
        weight = torch.randn(3, 3, 3, 3, 3)
        bias = torch.randn(3)
        with torch.no_grad():
            self.model.kernel.copy_(weight.reshape(3, 81)[None].expand(27, 3, 81))
            self.model.bias.copy_(bias[None].expand(27, 3))
        h = torch.randn(2, 3, 6, 12, 12)
        expected = F.conv3d(h, weight, bias, padding=1)
        self.assertTrue(torch.allclose(self.model.neighbours(h), expected, atol=1e-5))

    def test_owned_encoder_and_readout(self):
        w, b = torch.randn(3, 3), torch.randn(3)
        with torch.no_grad():
            self.model.enc_weight.copy_(w[None].expand(9, 3, 3))
            self.model.enc_bias.copy_(b[None].expand(9, 3))
        x = torch.randn(2, 3, 12, 12)
        self.assertTrue(torch.allclose(self.model.encode(x), F.conv2d(x, w[:, :, None, None], b), atol=1e-5))
        outputs, _ = self.model(x, (1, 2))
        self.assertEqual(outputs[2].shape, (2, 1, 12, 12))

    def test_gradient_gate_and_per_territory_sum(self):
        x = torch.randn(2, 3, 12, 12)
        outputs, _ = self.model(x, 8)  # the input needs 5 ticks to reach the top layer
        outputs[8].sum().backward()
        plastic = torch.ones(27)
        plastic[[0, 13, 26]] = 0.0
        scale_gradients(self.model, plastic)
        self.assertEqual(float(self.model.kernel.grad[13].abs().sum()), 0.0)
        self.assertEqual(float(self.model.enc_weight.grad[0].abs().sum()), 0.0)   # territory 0 owns encoder column 0
        self.assertEqual(float(self.model.read_weight.grad[8].abs().sum()), 0.0)  # territory 26 owns read-out column 8
        self.assertGreater(float(self.model.kernel.grad[1].abs().sum()), 0.0)
        ones = {n: torch.ones_like(p) for n, p in self.model.named_parameters()}
        sums = per_territory_sum(self.model, ones)
        self.assertEqual(float(sums.sum()), sum(p.numel() for p in self.model.parameters()))
        self.assertGreater(float(sums[0]), float(sums[13]))  # bottom territories also own the encoder


class GateTests(unittest.TestCase):
    def test_diffusion_conserves_and_smooths(self):
        importance = torch.zeros(27)
        importance[13] = 6.0
        smoothed = diffuse(importance, (3, 3, 3), 1.0 / 6.0)
        self.assertAlmostEqual(float(smoothed.sum()), 6.0, places=9)
        self.assertAlmostEqual(float(smoothed[13]), 0.0, places=9)
        self.assertAlmostEqual(float(smoothed[4]), 1.0, places=9)  # the neighbour below

    def test_selection(self):
        importance = torch.arange(27, dtype=torch.float64)
        self.assertEqual(glia_frozen(importance, (3, 3, 3), 0.0, 3), [24, 25, 26])
        self.assertEqual(frozen_count(0.5, 27), 14)
        small, large = random_frozen(7, 27, 9), random_frozen(7, 27, 18)
        self.assertTrue(set(small) <= set(large))
        self.assertNotEqual(random_frozen(7, 27, 9), random_frozen(8, 27, 9))

    def test_arm_specs(self):
        self.assertEqual(parse_arm("glia:0.5")["fraction"], 0.5)
        self.assertEqual(parse_arm("ewc:100")["lambda"], 100.0)
        for bad in ("glia", "random:1.5", "ewc:-1", "finetune:1", "other"):
            with self.assertRaises(ValueError):
                parse_arm(bad)


class FitTests(unittest.TestCase):
    def tiny(self, folder, **extra):
        args = build_parser().parse_args(["--mode", extra.pop("mode", "sequential"), "--seed", "123",
                                          "--output", str(folder), "--arms", *extra.pop("arms", [])])
        settings = dict(steps_per_task=3, batch=4, ticks=6, channels=2, eval_count=6, curve_count=4, eval_every=2,
                        eval_chunk=4, knockout_count=4, fisher_samples=2, log_every=1)
        settings.update(extra)
        for key, value in settings.items():
            setattr(args, key, value)
        return args

    def test_sequential_fit_on_the_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.tiny(Path(tmp) / "s", arms=["finetune", "random:0.5", "glia:0.5", "ewc:10"])
            record = run(args, torch.device("cpu"), "cpu (test)")
            self.assertEqual(record["status"], "completed")
            self.assertEqual(set(record["arms"]), {"finetune", "random:0.5", "glia:0.5", "ewc:10"})
            for spec in ("random:0.5", "glia:0.5"):
                self.assertEqual(len(record["arms"][spec]["frozen"]), 14)
                self.assertTrue(record["arms"][spec]["frozenUnchanged"])
            self.assertEqual(len(record["task1"]["importance"]), 27)
            self.assertEqual(len(record["arms"]["glia:0.5"]["knockout"]["silenced"]["maze"]), 27)
            saved = json.loads((Path(tmp) / "s" / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(set(saved["files"]), {"model-task1.pt", "model-finetune.pt", "model-random-0.5.pt",
                                                   "model-glia-0.5.pt", "model-ewc-10.pt", "metrics.jsonl"})

    def test_task1_is_shared_by_every_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = run(self.tiny(Path(tmp) / "a", arms=["finetune"], knockout_count=0), torch.device("cpu"), "cpu")
            b = run(self.tiny(Path(tmp) / "b", arms=["glia:0.3"], knockout_count=0), torch.device("cpu"), "cpu")
            self.assertEqual(a["task1"]["importance"], b["task1"]["importance"])

    def test_parts_equal_one_whole_fit(self):
        """Amendment 3: arms run in a continuation fit from the saved task-1 model end exactly where they would have
        ended inside one whole fit, and decide merges the parts into that fit's record."""
        from glplast import decide

        with tempfile.TemporaryDirectory() as tmp:
            whole = run(self.tiny(Path(tmp) / "whole", arms=["finetune", "random:0.5", "ewc:10"], knockout_count=0),
                        torch.device("cpu"), "cpu")
            first = run(self.tiny(Path(tmp) / "a", arms=["finetune"], knockout_count=0), torch.device("cpu"), "cpu")
            rest = self.tiny(Path(tmp) / "b", arms=["random:0.5", "ewc:10"], knockout_count=0)
            rest.task1_from = Path(tmp) / "a" / "model-task1.pt"
            second = run(rest, torch.device("cpu"), "cpu")
            self.assertEqual(second["task1"]["status"], "loaded")
            self.assertEqual(second["task1"]["eval"], first["task1"]["eval"])
            for spec in ("random:0.5", "ewc:10"):
                self.assertEqual(second["arms"][spec]["final"], whole["arms"][spec]["final"])
            self.assertEqual(second["fisherMean"], whole["fisherMean"])
            alone = self.tiny(Path(tmp) / "c", arms=["ewc:10"], knockout_count=0)  # amendment 4: one arm per fit
            alone.task1_from = Path(tmp) / "a" / "model-task1.pt"
            self.assertEqual(run(alone, torch.device("cpu"), "cpu")["arms"]["ewc:10"]["final"],
                             whole["arms"]["ewc:10"]["final"])
            runs = [json.loads((Path(tmp) / name / "run.json").read_text(encoding="utf-8")) for name in ("a", "b")]
            merged = decide.merge_continuations(runs)
            self.assertEqual(len(merged), 1)
            self.assertEqual({s: a["final"] for s, a in merged[0]["arms"].items()},
                             {s: a["final"] for s, a in whole["arms"].items()})
            self.assertEqual(merged[0]["status"], "completed")
            runs = [json.loads((Path(tmp) / name / "run.json").read_text(encoding="utf-8")) for name in ("a", "b")]
            runs[1]["task1"]["sha256"] = "0" * 64
            with self.assertRaises(SystemExit):
                decide.merge_continuations(runs)

    def test_continuation_arguments(self):
        parser = build_parser()
        for argv in (["--mode", "joint", "--seed", "1", "--output", "x", "--task1-from", "m.pt"],
                     ["--mode", "sequential", "--seed", "1", "--output", "x", "--arms", "glia:0.5", "--task1-from",
                      "m.pt"]):
            with self.assertRaises(SystemExit):
                check_args(parser, parser.parse_args(argv))

    def test_joint_fit_on_the_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = run(self.tiny(Path(tmp) / "j", mode="joint", knockout_count=0), torch.device("cpu"), "cpu")
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["stepsCompleted"], 6)
            self.assertIsNone(record["compiled"])  # eager on the CPU; compile only on a CUDA device

    def test_compiled_layer_is_checked_against_the_eager_one(self):
        from unittest import mock

        from glplast.train import compile_layer

        model = TerritoryLattice(TerritoryConfig(channels=2))
        with mock.patch("torch.compile", lambda fn, **options: fn):  # the bookkeeping, no compiler here
            report = compile_layer(model, torch.device("cpu"))
        self.assertEqual(report["relativeDifference"], {"output": 0.0, "kernelGradient": 0.0})
        model = TerritoryLattice(TerritoryConfig(channels=2))
        wrong = lambda fn, **options: (lambda h: fn(h) * 1.01)  # noqa: E731
        with mock.patch("torch.compile", wrong), self.assertRaises(SystemExit):
            compile_layer(model, torch.device("cpu"))
        compiled_with = []
        model = TerritoryLattice(TerritoryConfig(channels=2))
        with mock.patch("torch.compile", lambda fn, **options: compiled_with.append(options) or fn):
            compile_layer(model, torch.device("cpu"))
        self.assertEqual(compiled_with, [{"dynamic": False}])  # amendment 2: static shapes

    def test_argument_checks(self):
        parser = build_parser()
        for argv in (["--mode", "sequential", "--seed", "8700001", "--output", "x", "--arms", "finetune"],
                     ["--mode", "sequential", "--seed", "1", "--output", "x"],
                     ["--mode", "joint", "--seed", "1", "--output", "x", "--arms", "finetune"],
                     ["--mode", "sequential", "--seed", "1", "--output", "x", "--arms", "glia:0.5", "glia:0.5"]):
            with self.assertRaises(SystemExit):
                check_args(parser, parser.parse_args(argv))


if __name__ == "__main__":
    unittest.main()
