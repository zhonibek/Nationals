import argparse
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from nglattice import colab

if torch is not None:
    from nglattice import heldout, tasks, train
    from nglattice.dtnet import DTConfig, DTRecall, build_model, config_from_dict
    from nglattice.model import parameter_count

ARGS = argparse.Namespace(channels=32, depth=6)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class DTRecallTests(unittest.TestCase):
    def test_parameter_counts_match_the_design(self):
        self.assertEqual(parameter_count(DTRecall(DTConfig(width=128))), 783_432)
        self.assertEqual(parameter_count(DTRecall(DTConfig(width=20))), 27_216)
        self.assertEqual(train.build_config("dt-recall-w20", ARGS), DTConfig(in_channels=3, width=20))

    def test_has_the_lattice_interface(self):
        torch.manual_seed(0)
        model = DTRecall(DTConfig(width=8))
        x, _, _ = tasks.make_batch(__import__("numpy").random.default_rng(0), 3, 2, 2, 4)
        x = torch.from_numpy(x)
        outputs, energy = model(x, (2, 5), record_energy=True)
        self.assertEqual(sorted(outputs), [2, 5])
        self.assertEqual(tuple(outputs[5].shape), (3, 1, x.shape[2], x.shape[3]))
        self.assertEqual(tuple(energy.shape), (3, 5))
        self.assertIsNone(model.astro)
        with self.assertRaises(ValueError):
            model(x, 3, no_grad_ticks=3)

    def test_recall_feeds_the_input_every_tick(self):
        torch.manual_seed(0)
        model = DTRecall(DTConfig(width=8))
        x = torch.zeros(1, 3, 8, 8)
        x[0, 0, 2:6, 2:6] = 1.0
        y = x.clone()
        y[0, 1, 3, 3] = 1.0
        with torch.no_grad():
            model.projection[0].weight.zero_()  # the first thought ignores the input; any effect comes from recall
            a, _ = model(x, 3)
            b, _ = model(y, 3)
        self.assertFalse(torch.equal(a[3], b[3]))

    def test_no_grad_ticks_train_only_the_later_ticks(self):
        torch.manual_seed(0)
        model = DTRecall(DTConfig(width=8))
        x = torch.rand(2, 3, 8, 8)
        outputs, _ = model(x, 4, no_grad_ticks=3)
        outputs[4].sum().backward()
        self.assertIsNone(model.projection[0].weight.grad, "the projection runs before the gradient ticks")
        self.assertIsNotNone(model.recur[0].weight.grad)
        model.zero_grad(set_to_none=True)
        outputs, _ = model(x, 4)
        outputs[4].sum().backward()
        self.assertIsNotNone(model.projection[0].weight.grad)

    def test_evaluate_and_heldout_loading_accept_the_reference_network(self):
        torch.manual_seed(0)
        config = train.build_config("dt-recall-w20", ARGS)
        model = build_model(config)
        sets = {}
        for split in ("in", "long"):
            x, y, _ = tasks.eval_set(split, 2, 4, 3)
            sets[split] = (torch.from_numpy(x), torch.from_numpy(y))
        result = train.evaluate(model, sets, ticks=2, chunk=3)
        self.assertEqual(len(result["splits"]["in"]["energyPerTick"]), 8)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "dt" / "run-00"
            run_dir.mkdir(parents=True)
            path = run_dir / "model-final.pt"
            torch.save({"config": config.to_dict(), "state_dict": model.state_dict()}, path)
            (run_dir / "run.json").write_text(json.dumps({"config": config.to_dict(),
                                                          "files": {"model-final.pt": train.sha256(path)}}))
            loaded, _, _ = heldout.load_model(run_dir, torch.device("cpu"))
            self.assertIsInstance(loaded, DTRecall)
            self.assertEqual(loaded.config, config)
        self.assertEqual(config_from_dict(config.to_dict()), config)
        lattice = train.build_config("leaky-astro", ARGS)
        self.assertEqual(config_from_dict(lattice.to_dict()), lattice)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class RecipeTests(unittest.TestCase):
    def test_warmup_follows_their_epoch_schedule_mapped_onto_steps(self):
        import math
        self.assertAlmostEqual(train.dt_warmup_factor(1, 10000), 1 - math.exp(-0.1))
        self.assertAlmostEqual(train.dt_warmup_factor(200, 10000), 1 - math.exp(-0.1))  # still epoch 0 of 50
        self.assertAlmostEqual(train.dt_warmup_factor(201, 10000), 1 - math.exp(-0.2))
        self.assertAlmostEqual(train.dt_warmup_factor(2000, 10000), 1 - math.exp(-1.0))  # epoch 9
        self.assertEqual(train.dt_warmup_factor(2001, 10000), 1.0)
        self.assertEqual(train.dt_warmup_factor(10000, 10000), 1.0)

    def test_dt_recipe_throttles_the_recurrent_layers(self):
        model = DTRecall(DTConfig(width=8))
        args = argparse.Namespace(recipe="dt", lr=1e-3, ticks=32, steps=10000)
        optimizer, schedule = train.make_optimizer(model, args)
        self.assertIsInstance(optimizer, torch.optim.Adam)
        recur, other = optimizer.param_groups
        self.assertAlmostEqual(recur["lr"], 1e-3 / 32)
        self.assertAlmostEqual(other["lr"], 1e-3)
        self.assertEqual(recur["weight_decay"], 2e-4)
        names = {id(p): n for n, p in model.named_parameters()}
        self.assertTrue(all(names[id(p)].startswith("recur.") for p in recur["params"]))
        self.assertEqual(len(recur["params"]) + len(other["params"]), len(names))
        schedule(1)
        self.assertAlmostEqual(other["lr"], 1e-3 * train.dt_warmup_factor(1, 10000))
        schedule(5000)
        self.assertAlmostEqual(recur["lr"], 1e-3 / 32)
        lattice_opt, none = train.make_optimizer(model, argparse.Namespace(recipe="lattice", lr=1e-3))
        self.assertIsNone(none)
        self.assertIsInstance(lattice_opt, torch.optim.AdamW)

    def test_dt_recipe_is_refused_for_lattice_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with self.assertRaises(SystemExit):
                train.main(["--approved-colab-t4", "--variant", "leaky-astro", "--recipe", "dt", "--seed", "9400000",
                            "--output", str(output)])
            self.assertFalse(output.exists())


@unittest.skipIf(torch is None, "PyTorch is not installed")
class DeviceFlagTests(unittest.TestCase):
    def test_needs_exactly_one_approval_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "run")
            for flags in ([], ["--approved-amd-mi300x", "--approved-colab-t4"]):
                with self.assertRaises(SystemExit):
                    train.main([*flags, "--variant", "dt-recall-w20", "--seed", "9400000", "--output", output])
            self.assertFalse(Path(output).exists())

    @unittest.skipIf(torch is not None and torch.cuda.is_available(), "this host has a CUDA GPU")
    def test_refuses_the_t4_path_without_a_t4(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with self.assertRaises(SystemExit) as caught:
                train.main(["--approved-colab-t4", "--variant", "dt-recall-w20", "--seed", "9400000",
                            "--output", str(output)])
            self.assertIn("refusing", str(caught.exception))
            self.assertFalse(output.exists())


class BatchTests(unittest.TestCase):
    def test_runs_every_index_with_at_most_one_fit_per_gpu(self):
        import subprocess
        import sys
        import time

        live, peak, seen = set(), [0], []

        class Proc:
            def __init__(self, index, gpu):
                self.index, self.gpu, self.p = index, gpu, subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.15)"])
                live.add(gpu)
                peak[0] = max(peak[0], len(live))
                seen.append((index, gpu))

            def poll(self):
                code = self.p.poll()
                if code is not None:
                    live.discard(self.gpu)
                return code

        with tempfile.TemporaryDirectory() as tmp:
            done = colab.batch(Path(tmp), [3, 5, 7, 9, 11], Path(tmp) / "work", gpus=2, poll=0.05,
                               launch=lambda index, gpu: Proc(index, gpu))
            record = json.loads((Path(tmp) / "work" / "batch.json").read_text())
        self.assertEqual(sorted(d["index"] for d in done), [3, 5, 7, 9, 11])
        self.assertTrue(all(d["exitCode"] == 0 for d in done))
        self.assertLessEqual(peak[0], 2)
        self.assertTrue(all(gpu in (0, 1) for _, gpu in seen))
        self.assertEqual(len(record["done"]), 5)
        self.assertEqual(record["pending"], [])


class ColabPlanTests(unittest.TestCase):
    def test_plan_orders_seeds_and_refuses_overlaps(self):
        result = colab.plan(study="dt-recall", variants=["dt-recall-w128", "dt-recall-w20"], seeds_per_variant=2,
                            base_seed=9_400_000, steps=100, max_seconds=600, train_args=["--progressive", "0.01"],
                            seed_major=True, consumed=[])
        self.assertEqual([r["variant"] for r in result["runs"]],
                         ["dt-recall-w128", "dt-recall-w20", "dt-recall-w128", "dt-recall-w20"])
        self.assertEqual([r["seed"] for r in result["runs"]], list(range(9_400_000, 9_400_004)))
        self.assertIn("--progressive", result["runs"][0]["trainArgs"])
        with self.assertRaises(ValueError):
            colab.plan(study="x", variants=["dt-recall-w20"], seeds_per_variant=2, base_seed=9_100_000, steps=100,
                       max_seconds=600)  # the pilot's consumed range
        with self.assertRaises(ValueError):
            colab.plan(study="x", variants=["dt-recall-w20"], seeds_per_variant=1, base_seed=8_500_000, steps=100,
                       max_seconds=600, consumed=[])  # the reserved final range
        with self.assertRaises(ValueError):
            colab.plan(study="x", variants=["dt-recall-w20"], seeds_per_variant=1, base_seed=9_400_000, steps=100,
                       max_seconds=600, train_args=["--seed", "1"], consumed=[])
        with self.assertRaises(ValueError):
            colab.plan(study="x", variants=["nope"], seeds_per_variant=1, base_seed=9_400_000, steps=100,
                       max_seconds=600, consumed=[])

    def test_pack_and_verify_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            campaign = tmp / "campaign.json"
            campaign.write_text(json.dumps(colab.plan(study="dt", variants=["dt-recall-w20"], seeds_per_variant=1,
                                                      base_seed=9_400_000, steps=10, max_seconds=600, consumed=[])))
            packet = tmp / "packet.zip"
            manifest = colab.pack(campaign, packet, "abc")
            self.assertIn("nglattice/dtnet.py", manifest["files"])
            self.assertIn("nglattice/colab.py", manifest["files"])
            root = tmp / "unpacked"
            with zipfile.ZipFile(packet) as bundle:
                bundle.extractall(root)
            self.assertEqual(colab.verify(root), 0)
            (root / "nglattice" / "dtnet.py").write_text("tampered")
            self.assertEqual(colab.verify(root), 1)

    @unittest.skipIf(torch is None or torch.cuda.is_available(), "needs PyTorch on a host without a GPU")
    def test_a_failed_fit_is_still_archived_with_its_log(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            campaign = tmp / "campaign.json"
            campaign.write_text(json.dumps(colab.plan(study="dt", variants=["dt-recall-w20"], seeds_per_variant=1,
                                                      base_seed=9_400_000, steps=10, max_seconds=600, consumed=[])))
            packet = tmp / "packet.zip"
            colab.pack(campaign, packet, None)
            root = tmp / "unpacked"
            with zipfile.ZipFile(packet) as bundle:
                bundle.extractall(root)
            # The parent's device check is bypassed; the training subprocess still refuses, as it must on this host.
            with mock.patch("nglattice.train.require_t4", return_value="test"), \
                    mock.patch.object(colab, "PROGRESS_SECONDS", 0.2), mock.patch.object(colab, "gpu_identity", dict):
                archive = colab.fit(root, 0, tmp / "work")
                with self.assertRaises(FileExistsError):
                    colab.fit(root, 0, tmp / "work")  # never twice into the same place
            with zipfile.ZipFile(archive) as bundle:
                names = bundle.namelist()
                record = json.loads(bundle.read("dt-run-00/fit.json"))
                log = bundle.read("dt-run-00/train.log").decode()
            self.assertIn("dt-run-00/train.log", names)
            self.assertNotEqual(record["train"]["exitCode"], 0)
            self.assertNotIn("heldout", record, "nothing is evaluated after a failed training")
            self.assertIn("refusing", log)


if __name__ == "__main__":
    unittest.main()
