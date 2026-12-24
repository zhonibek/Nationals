import json
import tempfile
import unittest
from pathlib import Path

from nglattice import heldout, readout, rhythm, swap, tasks

try:
    import torch
except ImportError:
    torch = None

T = 32


def entry(study, run, variant, seed, own, after, flat, big=0.5, peak=0.9, single=0.5):
    """A model that scores `own` before the swap and `after` on the new mazes."""
    def curve(value, ticks):
        return [None] * 13 + [value] * (ticks - 13)

    energy = [1.0 if flat else 1.0 + (t % 2) for t in range(4 * T)]
    sets = {k: {"single": [single] * 4 * T, "averaged": {"14": curve(own, 4 * T)}, "peak": curve(peak, 4 * T),
                "energyPerTick": energy} for k in swap.SWAPPED}
    sets.update({k: {"averaged": {"14": curve(big, 8 * T)}} for k in ("larger", "largest")})
    swapped = {k: {"averaged": curve(after, f * T), "peak": curve(after, f * T), "oldAnswer": curve(0.0, f * T)}
               for k, f in swap.AFTER.items()}
    return {"study": study, "run": f"run-{run:02d}", "variant": variant, "seed": seed, "status": "evaluated", "cells": 5,
            "ticks": T, "trainingStatus": "completed", "sets": sets, "swap": swapped}


def project(astro=0.95, ln=0.1, settled=0.1, big=(0.8, 0.6), gain=0.4, seen_astro=None):
    wobble = lambda k: 0.01 * (k % 3)
    out = []
    for k in range(20):
        seed = 9_530_000 + k
        value = seen_astro if seen_astro is not None and seed in swap.SEEN_SEEDS else astro
        out.append(entry("astro-rhythm", k, swap.CANDIDATE, seed, 0.97, value + wobble(k), False, big[0] + wobble(k), 0.5 + gain + wobble(k)))
    for k in range(60):
        seed, study = (9_520_000 + 2 * k + 1, "astro-confirm-a") if k < 30 else (9_400_000 + k, "platform-t4")
        out.append(entry(study, k, swap.REFERENCE, seed, 0.97, ln + wobble(k), True, big[1] + wobble(k)))
    for k in range(45):
        study = "astro-confirm-b" if k < 30 else "astro-tuning-b"
        still = k % 3 == 0
        out.append(entry(study, k, swap.TUNED, 9_600_000 + k, 0.97, (settled if still else astro) + wobble(k // 3), still, peak=0.5 + gain + wobble(k)))
    out += [entry("platform-t4", 60 + k, swap.CANDIDATE, 9_100_000 + k, 0.97, astro + wobble(k), False) for k in range(15)]
    return out


class RuleTests(unittest.TestCase):
    def verdicts(self, entries):
        r = swap.decide(entries)
        json.dumps(r)
        return r["verdict"], r["rhythmQuestion"]["verdict"], r["largerVerdict"], r["peakQuestion"]["verdict"]

    def test_family_is_reserved_and_new(self):
        low, high = tasks.FINAL_RESERVED_SEEDS
        mine = [e[1] for sets in heldout.FAMILIES[swap.FAMILY].values() for e in sets]
        others = {e[1] for name, family in heldout.FAMILIES.items() if name != swap.FAMILY for sets in family.values() for e in sets}
        self.assertEqual(len(set(mine)), 6)
        self.assertTrue(all(low <= s <= high for s in mine) and not set(mine) & others)

    def test_seen_models_are_the_twelve_of_the_look(self):
        self.assertEqual(sum(s >= 9_530_000 for s in swap.SEEN_SEEDS), 6)
        self.assertEqual(len(swap.SEEN_SEEDS), 12)
        r = swap.decide(project())
        self.assertEqual([r["primary"]["arms"][v]["n"] for v in (swap.REFERENCE, swap.CANDIDATE)], [54, 14])

    def test_verdicts(self):
        self.assertEqual(self.verdicts(project()), ("astrocyte-recovers", "rhythm-frees", "astrocyte-transfers-better", "recovers"))
        self.assertEqual(self.verdicts(project(astro=0.1, ln=0.95, settled=0.95, big=(0.5, 0.7), gain=-0.2)),
                         ("layernorm-recovers", "settled-frees", "layernorm-transfers-better", "no-gain"))
        self.assertEqual(self.verdicts(project(astro=0.5, ln=0.5, settled=0.5, big=(0.5, 0.5)))[:3], ("not-shown",) * 3)
        self.assertEqual(self.verdicts(project(astro=0.6, ln=0.1))[0], "astrocyte-recovers-on-means-only")

    def test_the_look_cannot_carry_the_verdict(self):
        r = swap.decide(project(astro=0.1, ln=0.1, seen_astro=1.0))
        self.assertEqual(r["verdict"], "not-shown")
        self.assertEqual(r["allModels"]["wouldBe"], "astrocyte-recovers")

    def test_incomplete_and_few(self):
        entries = project()
        entries[25] = {"study": "astro-confirm-a", "run": "run-05", "status": "rejected", "error": "x"}
        self.assertEqual(self.verdicts(entries), ("incomplete", "rhythm-frees", "incomplete", "recovers"))
        entries = [e for e in project() if not (e["variant"] == swap.TUNED and readout.energy_range(e) < readout.SETTLED)]
        self.assertEqual(self.verdicts(entries)[1], "incomplete")
        few = project()
        for e in few:
            if e["variant"] == swap.TUNED and e["run"] not in ("run-00", "run-03"):
                e["sets"]["same-in"]["energyPerTick"] = [1.0 + (t % 2) for t in range(4 * T)]
        self.assertEqual(self.verdicts(few)[1], "too-few")


@unittest.skipIf(torch is None, "needs torch")
class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        from nglattice.model import LatticeConfig, NeuroglialLattice
        torch.manual_seed(0)
        self.models = [NeuroglialLattice(LatticeConfig(channels=8, depth=2, territory=(1, 2, 2), regulator=r, cell="leaky"))
                       for r in ("astro", "layernorm")]
        self.sets = heldout.build_sets(5, 24, count_override=6, family=swap.FAMILY)

    def test_without_a_swap_it_is_the_forward_pass(self):
        x = torch.from_numpy(self.sets["same-in"][0])
        for m in self.models:
            with torch.no_grad():
                logits, energy = swap.trajectory(m, [(x, 9), (x, 7)])
                out, e = m(x, range(1, 17), record_energy=True)
            self.assertTrue(torch.allclose(logits, torch.stack([out[t][:, 0].flatten(1) for t in range(1, 17)]), atol=1e-6))
            self.assertTrue(torch.allclose(energy, e.T, atol=1e-6))

    def test_new_mazes_are_scored_against_their_own_solution(self):
        x, y, _ = self.sets["same-in"]
        for m in self.models:
            scratch, swapped, arrays = swap.evaluate(m, x, y, 20, 4, torch.device("cpu"), after=18)
            xt, yt = torch.from_numpy(x), torch.from_numpy(y).flatten(1) > 0.5
            solved = torch.zeros(18, 6)
            with torch.no_grad():
                for i in range(6):  # one maze at a time, the slow and obvious way
                    j = (i + 1) % 6
                    logits, energy = swap.trajectory(m, [(xt[i:i + 1], 20), (xt[j:j + 1], 18)])
                    solved[:, i] = ((logits[20:, 0] > 0) == yt[j]).all(1)
            self.assertEqual(len(swapped["single"]), 18)
            for a, b in zip(swapped["single"], solved.mean(1).tolist()):
                self.assertAlmostEqual(a, b, places=6)
            self.assertEqual(swapped["averaged"][:13], [None] * 13)

    def test_score_reads_the_three_ways(self):
        target = torch.tensor([[True, False]])
        good, bad = torch.tensor([[3.0, -3.0]]), torch.tensor([[-0.5, -3.0]])
        logits = torch.stack([good if t % 2 else bad for t in range(20)])
        energy = torch.tensor([[2.0 if t % 2 else 1.0] for t in range(20)])
        single, averaged, peak = swap.score(logits, energy, target)
        self.assertEqual(single[:, 0].tolist(), [bool(t % 2) for t in range(20)])
        self.assertTrue(averaged[13:].all() and peak[13:].all())  # the right cell averages 0.66, and the peak is a good tick
        self.assertFalse(averaged[:13].any() or peak[:13].any())

    def test_run_writes_what_decide_reads(self):
        from nglattice.dtnet import build_model  # noqa: F401  the packets load through heldout.load_model
        root = Path(__file__).resolve().parents[1] / "runs/rhythm/fits/astro-rhythm-run-01/models"
        if not root.is_dir():
            self.skipTest("the preserved fits are not in this checkout")
        with tempfile.TemporaryDirectory() as tmp:
            swap.run(root, Path(tmp) / "out", count_override=4, device="cpu")
            (e,) = readout.load(Path(tmp) / "out")
        self.assertEqual(e["status"], "evaluated")
        self.assertTrue(rhythm.belongs(e))
        for f in (swap.own_score, swap.swap_score, swap.loss, swap.big_score, swap.peak_gain, readout.energy_range):
            self.assertIsInstance(f(e), float)
        self.assertEqual(len(e["swap"]["same-long"]["averaged"]), 8 * T)
        swap.table([e])


if __name__ == "__main__":
    unittest.main()
