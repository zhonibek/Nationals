import argparse
import io
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from nglattice import heldout, tasks

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from nglattice import train
    from nglattice.model import NeuroglialLattice


class SeedTests(unittest.TestCase):
    def test_seeds_are_reserved_unique_and_unused_by_evaluation(self):
        seeds = heldout.all_seeds()
        low, high = tasks.FINAL_RESERVED_SEEDS
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(all(low <= s <= high for s in seeds))
        self.assertFalse(set(seeds) & set(tasks.EVAL_SEEDS.values()))

    def test_sets_are_deterministic_and_sized(self):
        a = heldout.build_sets(5, 24, count_override=3)
        b = heldout.build_sets(5, 24, count_override=3)
        for name in ("same-in", "same-long", "larger"):
            self.assertEqual(heldout.fingerprint(*a[name][:2]), heldout.fingerprint(*b[name][:2]))
        self.assertEqual(a["same-in"][0].shape, (3, 3, 12, 12))
        self.assertEqual(a["larger"][0].shape, (3, 3, 20, 20))  # 9x9 rooms: 19x19 grid padded to 20
        self.assertEqual(a["larger"][2], (1, 2, 4, 8))
        big = heldout.build_sets(7, 48, count_override=2)
        self.assertEqual(big["larger"][0].shape, (2, 3, 28, 28))  # 13x13 rooms: 27x27 grid padded to 28

    def test_set_paths_respect_length_bounds(self):
        sets = heldout.build_sets(5, 24, count_override=8)
        lengths = {name: sets[name][1].reshape(8, -1).sum(1) - 1 for name in sets}  # path cells minus one
        self.assertTrue(((lengths["same-in"] >= 2) & (lengths["same-in"] <= 24)).all())
        self.assertTrue(((lengths["same-long"] >= 25) & (lengths["same-long"] <= 48)).all())
        self.assertTrue(((lengths["larger"] >= 2) & (lengths["larger"] <= 96)).all())

    def test_unknown_training_task_is_refused(self):
        with self.assertRaises(ValueError):
            heldout.build_sets(6, 30)


def entry(study, variant, value, status="evaluated"):
    if status != "evaluated":
        return {"study": study, "run": "run-00", "variant": variant, "status": status}
    exact = {"T": 1.0, "2T": value, "4T": value}
    sets = {"same-in": {"exact": exact}, "same-long": {"exact": exact},
            "larger": {"exact": {"T": 0.1, "2T": 0.2, "4T": 0.3, "8T": 0.4}, "diverged": False}}
    return {"study": study, "run": "run-00", "variant": variant, "seed": 1, "status": status,
            "result": {"diverged": False, "sets": sets}}


class DecisionTests(unittest.TestCase):
    def arms(self, ref_values, cand_values):
        entries = []
        for i, v in enumerate(ref_values):
            entries.append(entry("pilot" if i < 5 else "damping", "leaky-layernorm", v))
        for i, v in enumerate(cand_values):
            entries.append(entry("pilot" if i < 5 else "damping", "leaky-astro", v))
        return entries

    def test_confirmed_when_gap_exceeds_two_pooled_se(self):
        ref = [0.9 + 0.01 * (i % 3) for i in range(15)]
        cand = [0.6 + 0.01 * (i % 3) for i in range(15)]
        self.assertEqual(heldout.decide(self.arms(ref, cand))["verdict"], "confirmed")

    def test_not_confirmed_when_gap_is_small(self):
        ref = [0.5 + 0.3 * (i % 2) for i in range(15)]
        cand = [0.45 + 0.3 * (i % 2) for i in range(15)]
        self.assertEqual(heldout.decide(self.arms(ref, cand))["verdict"], "not-confirmed")

    def test_incomplete_when_a_model_is_missing_or_rejected(self):
        entries = self.arms([0.9] * 15, [0.5] * 14)
        self.assertEqual(heldout.decide(entries)["verdict"], "incomplete")
        entries = self.arms([0.9] * 15, [0.5] * 15)
        entries[-1] = entry("damping", "leaky-astro", 0.0, status="rejected")
        self.assertEqual(heldout.decide(entries)["verdict"], "incomplete")

    def test_other_studies_do_not_enter_the_rule(self):
        entries = self.arms([0.9] * 15, [0.5] * 14) + [entry("progressive", "leaky-astro", 0.5)]
        self.assertEqual(heldout.decide(entries)["verdict"], "incomplete")


class PackTests(unittest.TestCase):
    def test_pack_reads_only_run_files_of_the_named_study(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for study in heldout.STUDIES:
                with tarfile.open(root / f"{study}.tar.gz", "w:gz") as tar:
                    for name, data in ((f"{study}/run-00/run.json", b"{}"), (f"{study}/run-00/model-final.pt", b"w"),
                                       (f"{study}/run-00/metrics.jsonl", b"m"), ("../evil/run-00/run.json", b"x"),
                                       (f"other/run-01/run.json", b"y")):
                        info = tarfile.TarInfo(name)
                        info.size = len(data)
                        tar.addfile(info, io.BytesIO(data))
            out = root / "packet.zip"
            manifest = heldout.pack(root, out, "abc")
            with zipfile.ZipFile(out) as bundle:
                names = set(bundle.namelist())
            models = {n for n in names if n.startswith("models/")}
            self.assertEqual(models, {f"models/{s}/run-00/{f}" for s in heldout.STUDIES
                                      for f in ("run.json", "model-final.pt")})
            self.assertIn("nglattice/heldout.py", names)
            self.assertIn("packet.json", names)
            self.assertEqual(manifest["commit"], "abc")
            self.assertEqual(set(manifest["files"]), names - {"packet.json"})


@unittest.skipIf(torch is None, "PyTorch is not installed")
class EvaluateTests(unittest.TestCase):
    def build(self, variant):
        torch.manual_seed(0)
        return NeuroglialLattice(train.build_config(variant, argparse.Namespace(channels=8, depth=4)))

    def test_matches_the_training_evaluation(self):
        model = self.build("leaky-astro")
        raw = {}
        for split in ("in", "long"):
            x, y, _ = tasks.eval_set(split, 2, 5, 3)
            raw[split] = (x, y)
        theirs = train.evaluate(model, {s: (torch.from_numpy(x), torch.from_numpy(y)) for s, (x, y) in raw.items()},
                                ticks=2, chunk=3)
        ours = heldout.evaluate_sets(model, {s: (x, y, (1, 2, 4)) for s, (x, y) in raw.items()}, ticks=2, chunk=3,
                                     device=torch.device("cpu"))
        for split in raw:
            self.assertEqual(ours["sets"][split]["exact"], theirs["splits"][split]["exact"])
            self.assertEqual(ours["sets"][split]["openCellAccuracy"], theirs["splits"][split]["openCellAccuracy"])
            np.testing.assert_allclose(ours["sets"][split]["energyPerTick"], theirs["splits"][split]["energyPerTick"],
                                       rtol=1e-6)
        self.assertEqual(ours["diverged"], theirs["diverged"])

    def test_load_model_checks_the_recorded_hash(self):
        model = self.build("leaky-layernorm")
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "pilot" / "run-00"
            run_dir.mkdir(parents=True)
            path = run_dir / "model-final.pt"
            torch.save({"config": model.config.to_dict(), "state_dict": model.state_dict()}, path)
            record = {"variant": "leaky-layernorm", "seed": 1, "status": "completed", "config": model.config.to_dict(),
                      "args": {"maze_cells": 5, "train_max_len": 24, "ticks": 2},
                      "files": {"model-final.pt": heldout.sha256_file(path)}}
            (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
            loaded, _, digest = heldout.load_model(run_dir, torch.device("cpu"))
            self.assertEqual(digest, record["files"]["model-final.pt"])
            for a, b in zip(loaded.state_dict().values(), model.state_dict().values()):
                self.assertTrue(torch.equal(a, b))
            record["files"]["model-final.pt"] = "0" * 64
            (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(ValueError):
                heldout.load_model(run_dir, torch.device("cpu"))

    def test_run_refuses_without_the_flag_or_a_t4(self):
        with self.assertRaises(SystemExit):
            heldout.main(["run", "--models", "m", "--output", "o"])
        if not torch.cuda.is_available():
            with self.assertRaises(SystemExit):
                heldout.require_t4()


if __name__ == "__main__":
    unittest.main()
