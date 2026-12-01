import json
import tempfile
import unittest
from pathlib import Path

from nglattice import platform_check as pc

SETS = {"same-in": "a" * 64, "same-long": "b" * 64, "larger": "c" * 64}
ARGS = {"variant": None, "seed": None, "steps": 10000, "batch": 64, "ticks": 32, "maze_cells": 5, "train_max_len": 24,
        "channels": 32, "depth": 6, "lr": 0.001, "clip": 1.0, "eval_count": 512, "eval_every": 1000, "eval_chunk": 128}
CONFIG = {"astro": {"regulator": "astro", "territory": [2, 4, 4], "astro_tau_min": 4.0, "astro_fixed_tau": None},
          "layernorm": {"regulator": "layernorm"}}


def held(ex):
    sets = {name: {"exact": {"T": 1.0, "2T": ex, "4T": ex}} for name in ("same-in", "same-long")}
    return {"status": "evaluated", "result": {"sets": sets, "diverged": False}}


def run_record(variant, seed, dev=0.5, gpu="AMD Instinct MI300X VF", extra_config=None):
    split = {"exact": {"T": 1.0, "2T": dev, "4T": dev}}
    config = dict(CONFIG["astro" if variant == pc.ASTRO else "layernorm"], **(extra_config or {}))
    return {"variant": variant, "seed": seed, "status": "completed", "stepsCompleted": 10000, "config": config,
            "args": dict(ARGS, variant=variant, seed=seed), "final": {"splits": {"in": split, "long": split}},
            "runtime": {"gpu": gpu, "torch": "2.14.0+rocm"}}


def write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")


def seed_of(study, run):
    return (9100000 if study == "pilot" else 9300000) + int(run[4:])


class PlatformCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.runs, self.held, self.metrics = self.tmp / "runs", self.tmp / "heldout", self.tmp / "metrics"
        write(self.held / "heldout.json", {"sets": {pc.SET_KEY: {k: {"sha256": v} for k, v in SETS.items()}}})
        for k, (astro, ln) in enumerate(pc.PAIRS):
            for variant, (study, run), value in ((pc.ASTRO, astro, 0.7), (pc.LAYERNORM, ln, 0.9)):
                write(self.runs / study / run / "run.json", run_record(variant, seed_of(study, run)))
                write(self.held / "models" / study / f"{run}.json", held(value + 0.01 * (k % 3)))
                write(self.metrics / study / run / "metrics.jsonl",
                      json.dumps({"kind": "train", "step": 1, "loss": 0.6 + 0.001 * k, "gradNorm": 4.0 + k}) + "\n")
        self.campaign = pc.plan(pc.Tree(self.runs), pc.read_metrics([self.metrics]))

    def reruns(self, shift, ln_shift=0.0, bad=()):
        """Rerun records: astrocyte held-out lowered by `shift` (plus a small seed-dependent wobble)."""
        out = {}
        for entry in self.campaign["runs"]:
            study, run = entry["original"]["study"], entry["original"]["run"]
            base = pc.extrapolation(pc.Tree(self.held).json(f"models/{study}/{run}.json")["result"])
            wobble = 0.002 * (entry["index"] % 5 - 2)  # zero mean over each regulator
            value = base - (shift if entry["variant"] == pc.ASTRO else ln_shift) + wobble
            step1 = dict(entry["original"]["step1"])
            if entry["index"] in bad:
                step1["loss"] += 0.01
            out[entry["index"]] = {
                "record": {"index": entry["index"], "variant": entry["variant"], "seed": entry["seed"]},
                "run": run_record(entry["variant"], entry["seed"], gpu="Tesla T4",
                                  extra_config={"astro_damping": False}),
                "held": held(value), "step1": step1,
                "manifest": {"family": pc.FAMILY, "sets": {pc.SET_KEY: {k: {"sha256": v} for k, v in SETS.items()}}}}
        return out

    def decide(self, reruns):
        return pc.decide(self.campaign, reruns, pc.Tree(self.runs), pc.Tree(self.held))

    def test_plan_pairs_the_heldout_seeds(self):
        runs = self.campaign["runs"]
        self.assertEqual(len(runs), 30)
        self.assertEqual([r["seed"] for r in runs[:4]], [9100010, 9100005, 9100011, 9100006])
        self.assertEqual([r["seed"] for r in runs[10:12]], [9300001, 9300000])
        self.assertEqual([r["seed"] for r in runs[-2:]], [9300028, 9300027])
        self.assertTrue(all(r["variant"] == (pc.ASTRO if r["index"] % 2 == 0 else pc.LAYERNORM) for r in runs))
        self.assertEqual(runs[0]["trainArgs"], ["--variant", pc.ASTRO, "--seed", "9100010", "--steps", "10000",
                                                "--max-seconds", "10800"])
        self.assertEqual(self.campaign["jobs"]["P2"], list(range(10, 20)))
        self.assertEqual(self.campaign["heldoutSets"], "heldout-2026-11-17")

    def test_readings(self):
        result = self.decide(self.reruns(0.3))
        self.assertEqual(result["readings"]["q1-astrocyte"], "T4-lower")
        self.assertEqual(result["readings"]["q1-layernorm"], "no-difference-detected")
        self.assertEqual(result["readings"]["q2"], "astrocyte-more-affected")
        self.assertEqual(result["readings"]["q3"], "replicated")
        self.assertAlmostEqual(result["regulators"]["astrocyte"]["delta"]["mean"], 0.3, places=6)
        both = self.decide(self.reruns(0.3, ln_shift=0.3))
        self.assertEqual(both["readings"]["q1-layernorm"], "T4-lower")
        self.assertEqual(both["readings"]["q2"], "not-shown")
        same = self.decide(self.reruns(0.0))
        self.assertEqual(same["readings"]["q1-astrocyte"], "no-difference-detected")
        higher = self.decide(self.reruns(-0.2))
        self.assertEqual(higher["readings"]["q1-astrocyte"], "T4-higher")
        self.assertEqual(higher["readings"]["q2"], "layernorm-more-affected")

    def test_invalid_pairs_are_left_out_and_too_few_is_incomplete(self):
        result = self.decide(self.reruns(0.3, bad=(0, 2)))
        rows = {r["index"]: r for r in result["rows"]}
        self.assertFalse(rows[0]["valid"])
        self.assertIn("step-1 loss or gradient norm differs", rows[0]["problems"])
        self.assertEqual(result["regulators"]["astrocyte"]["validPairs"], 13)
        self.assertEqual(result["readings"]["q1-astrocyte"], "T4-lower")
        lost = self.reruns(0.3)
        for index in (0, 2, 4, 6):
            del lost[index]
        result = self.decide(lost)
        self.assertEqual(result["regulators"]["astrocyte"]["validPairs"], 11)
        self.assertEqual(result["readings"]["q1-astrocyte"], "incomplete")
        self.assertEqual(result["readings"]["q2"], "incomplete")
        self.assertEqual(result["readings"]["q1-layernorm"], "no-difference-detected")
        self.assertEqual(result["rows"][0]["problems"], ["rerun not preserved"])

    def test_other_held_out_sets_or_arguments_are_invalid(self):
        reruns = self.reruns(0.3)
        reruns[1]["manifest"]["sets"][pc.SET_KEY]["same-in"]["sha256"] = "d" * 64
        reruns[3]["run"]["args"]["lr"] = 0.002
        rows = {r["index"]: r for r in self.decide(reruns)["rows"]}
        self.assertEqual(rows[1]["problems"], ["held-out sets differ from the 2026-11-17 sets"])
        self.assertEqual(rows[3]["problems"], ["computing arguments differ"])

    def test_tree_finds_files_under_a_prefix(self):
        write(self.tmp / "z" / "models" / "pilot" / "run-10" / "run.json", {"x": 1})
        write(self.tmp / "z" / "models" / "smoke-pilot" / "run-10" / "run.json", {"x": 2})
        self.assertEqual(pc.Tree(self.tmp / "z").json("pilot/run-10/run.json"), {"x": 1})


if __name__ == "__main__":
    unittest.main()
