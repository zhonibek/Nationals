import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import change, heldout, readout, swap, swap_wide

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
WANTED = {  # (study, variant, maze size): models, the 99 networks
    **{("damping", v, 5): 10 for v in ("leaky-astro", "leaky-astro-pd", "leaky-layernorm")},
    **{("progressive", v, 5): 5 for v in ("leaky-astro", "leaky-astro-pd", "leaky-layernorm")},
    **{("pilot", v, 5): 5 for v in ("gru-none", "leaky-astro", "leaky-astro-fast", "leaky-astro-nodiff", "leaky-layernorm", "leaky-none")},
    **{("h1-7x7", v, 7): 5 for v in ("gru-none", "leaky-astro-fast", "leaky-astro-nodiff")},
    ("dt-recall", "dt-recall-w128", 5): 4, ("dt-recall", "dt-recall-w20", 5): 5,
}


def entry(study, run, variant, cells, own, after):
    T = 32 if cells == 5 else 64
    curve = lambda value, ticks: [None] * 13 + [value] * (ticks - 13)
    sets = {k: {"single": [own] * 4 * T, "averaged": {"14": curve(own, 4 * T)}, "energyPerTick": [1.0] * 4 * T} for k in swap.SWAPPED}
    swapped = {k: {"single": [after] * 8 * T, "averaged": curve(after, 8 * T)} for k in swap.SWAPPED}
    out = {"study": study, "run": f"run-{run:02d}", "variant": variant, "seed": run, "status": "evaluated", "cells": cells,
           "ticks": T, "sets": sets, "swap": swapped}
    if cells == 5:
        first = {v: [1, 0] for v in ("zero", *swap_wide.SMALL[6])}
        out["change"] = {"sets": {"5x5": {"budget": 128, "first": first}}}
    return out


def project(after=None, own=0.97):
    """The 99 networks; `after` maps (study, variant) to the score after the swap, or to a list of scores."""
    after, out = after or {}, []
    for (study, variant, cells), n in WANTED.items():
        value = after.get((study, variant), 0.95 if "astro" in variant else 0.2)
        for k in range(n):
            score = value[k % len(value)] if isinstance(value, list) else value + 0.01 * (k % 3)
            out.append(entry(study, k, variant, cells, own, score))
    return out


class RuleTests(unittest.TestCase):
    def words(self, entries):
        r = swap_wide.decide(entries)
        json.dumps(r)
        return r["verdict"], {k: g["verdict"] for k, g in r["groups"].items()}

    def test_the_parts_are_the_99_networks(self):
        self.assertEqual(sum(WANTED.values()), 99)
        self.assertEqual(sum(n for part in swap_wide.PARTS.values() for n in part.values()), 99)
        members = [m for group, _ in swap_wide.GROUPS.values() for m in group]
        self.assertEqual(len(members), len(set(members)))  # no network decides two groups
        for name, (group, n) in swap_wide.GROUPS.items():
            self.assertEqual(sum(c for (s, v, _), c in WANTED.items() if (s, v) in group), n, name)
        primary = {("pilot", v) for v in (swap_wide.LAYERNORM, swap_wide.ASTRO)} | {("damping", v) for v in (swap_wide.LAYERNORM, swap_wide.ASTRO)}
        self.assertFalse(primary & set(members))
        self.assertEqual(sum(c for (s, v, _), c in WANTED.items() if (s, v) in primary), 2 * swap_wide.PLATFORM_ARM)

    def test_primary_verdict(self):
        self.assertEqual(self.words(project())[0], "astrocyte-recovers")
        same = {(s, v): 0.95 for s in ("pilot", "damping") for v in (swap_wide.LAYERNORM, swap_wide.ASTRO)}
        self.assertEqual(self.words(project(same))[0], "not-shown")
        turned = {**same, **{(s, swap_wide.ASTRO): 0.2 for s in ("pilot", "damping")}}
        self.assertEqual(self.words(project(turned))[0], "layernorm-recovers")

    def test_group_verdicts(self):
        words = self.words(project({("progressive", swap_wide.LAYERNORM): 0.95, ("dt-recall", "dt-recall-w128"): [0.95, 0.95, 0.95, 0.3]}))[1]
        self.assertEqual(words, {"progressive loss": "keeps", "deep thinking": "unclear", "no diffusion": "keeps",
                                 "damped": "keeps", "fast": "keeps"})
        words = self.words(project({("progressive", swap_wide.LAYERNORM): 0.3, ("damping", swap_wide.DAMPED): 0.3}))[1]
        self.assertEqual((words["progressive loss"], words["damped"]), ("loses", "loses"))

    def test_only_able_models_decide_and_a_missing_one_blocks(self):
        entries = project()
        for e in entries:
            if e["variant"] == "leaky-astro-fast" and (e["study"] == "pilot" or e["run"] not in ("run-00", "run-01")):
                for s in e["sets"].values():
                    s["averaged"]["14"] = [None] * 13 + [0.1] * (4 * e["ticks"] - 13)
        r = swap_wide.decide(entries)["groups"]["fast"]
        self.assertEqual((r["verdict"], r["models"], r["able"]), ("too-few", 10, 2))
        entries = project()
        for k, e in enumerate(entries):
            if (e["study"], e["variant"], e["run"]) in (("progressive", swap_wide.LAYERNORM, "run-02"), ("pilot", swap_wide.ASTRO, "run-04")):
                entries[k] = {"study": e["study"], "run": e["run"], "status": "rejected", "error": "x"}
        verdict, words = self.words(entries)
        self.assertEqual((verdict, words["progressive loss"], words["deep thinking"]), ("incomplete", "incomplete", "loses"))

    def test_no_network_was_in_the_swap_check(self):
        old = list((ROOT / "runs/swap/out").glob("swap-*-results/models/*/run-*.json"))
        if not old or not (ROOT / "runs/colab-heldout/heldout-packet.zip").exists():
            self.skipTest("the records of the swap check are not in this checkout")
        seen = {json.loads(p.read_text(encoding="utf-8"))["modelSha256"] for p in old}
        with tempfile.TemporaryDirectory() as tmp:
            for part in swap_wide.PARTS:
                manifest = swap_wide.pack(part, Path(tmp) / f"{part}.zip", None, ROOT)
                mine = {h for name, h in manifest["files"].items() if name.endswith("/model-final.pt")}
                self.assertEqual(len(mine), sum(swap_wide.PARTS[part].values()))
                self.assertFalse(mine & seen)


@unittest.skipIf(torch is None, "needs torch")
class EvaluationTests(unittest.TestCase):
    def setUp(self):
        from nglattice.dtnet import DTConfig, DTRecall
        torch.manual_seed(0)
        self.net = DTRecall(DTConfig(width=6))
        self.x, self.y, _ = heldout.build_sets(5, 24, count_override=4, family=swap.FAMILY)["same-in"]

    def test_the_wrapped_network_is_the_network(self):
        x = torch.from_numpy(self.x)
        with torch.no_grad():
            logits, energy = swap.trajectory(swap_wide.AsLattice(self.net), [(x, 9), (x, 7)])
            out, e = self.net(x, range(1, 17), record_energy=True)
        self.assertTrue(torch.allclose(logits, torch.stack([out[t][:, 0].flatten(1) for t in range(1, 17)]), atol=1e-6))
        self.assertTrue(torch.allclose(energy, e.T, atol=1e-6))

    def test_a_new_maze_reaches_the_network_through_recall_only(self):
        a, b = torch.from_numpy(self.x[:1]), torch.from_numpy(self.x[1:2])
        with torch.no_grad():
            logits, _ = swap.trajectory(swap_wide.AsLattice(self.net), [(a, 5), (b, 6)])
            thought = self.net.projection(a)
            for t in range(11):
                thought = self.net.recur(torch.cat([thought, a if t < 5 else b], 1))
                self.assertTrue(torch.allclose(logits[t], self.net.head(thought)[:, 0].flatten(1), atol=1e-6))

    def test_small_changes_run_on_the_wrapped_network(self):
        r = change.evaluate(swap_wide.AsLattice(self.net), change.build("5x5", 3), 2, torch.device("cpu"))
        self.assertEqual(set(r["first"]), {"zero", *swap_wide.SMALL[6]})
        self.assertTrue(all(len(v) == 3 for v in r["first"].values()))

    def test_run_writes_what_decide_reads(self):
        nets = sorted((ROOT / "runs/dt-reference").glob("*/models/*/run-*/run.json"))
        nets = [p for p in nets if json.loads(p.read_bytes())["variant"] == "dt-recall-w20"][:1]
        if not nets:
            self.skipTest("the preserved reference networks are not in this checkout")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "models" / nets[0].parent.parent.name / nets[0].parent.name
            root.mkdir(parents=True)
            for name in ("run.json", "model-final.pt"):
                (root / name).write_bytes((nets[0].parent / name).read_bytes())
            manifest = swap_wide.run(Path(tmp) / "models", Path(tmp) / "out", count=2, device="cpu")
            (e,) = readout.load(Path(tmp) / "out")
        self.assertEqual(e["status"], "evaluated")
        self.assertEqual(manifest["sets"], swap_wide.fingerprints(2))
        for f in (swap.own_score, swap.swap_score, swap.loss, readout.energy_range):
            self.assertIsInstance(f(e), float)
        self.assertEqual((len(e["swap"]["same-in"]["averaged"]), len(e["swap"]["same-long"]["averaged"])), (128, 256))
        self.assertEqual(swap_wide.decide([e])["verdict"], "incomplete")
        self.assertTrue(np.isfinite(change.solved(e["change"], "5x5", "goal-4")))


if __name__ == "__main__":
    unittest.main()
