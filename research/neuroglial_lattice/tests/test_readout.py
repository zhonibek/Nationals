import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import heldout, readout, tasks

try:
    import torch
except ImportError:
    torch = None


class FamilyTests(unittest.TestCase):
    def test_fresh_family_is_reserved_and_new(self):
        low, high = tasks.FINAL_RESERVED_SEEDS
        mine = [e[1] for sets in heldout.FAMILIES[readout.FAMILY].values() for e in sets]
        others = [e[1] for name, family in heldout.FAMILIES.items() if name != readout.FAMILY
                  for sets in family.values() for e in sets]
        self.assertTrue(all(low <= s <= high for s in mine))
        self.assertFalse(set(mine) & set(others))

    def test_twenty_seen_models(self):
        self.assertEqual(len(readout.SEEN_SEEDS), 20)
        self.assertEqual(sum(s % 2 == 0 for s in readout.SEEN_SEEDS), 16)  # even seeds of these campaigns: astrocyte


def fake_set(single, averaged, flat):
    n = 256
    return {"single": [single] * n, "averaged": {str(w): [averaged] * n for w in readout.WINDOWS},
            "confident": [averaged] * n, "solvedAtSomeTickFromT": 1.0, "flipsPerMazeAfterT": 0.0, "diverged": False,
            "energyPerTick": [1.0 if flat else 1.0 + (t % 2) for t in range(n)]}


def fake(study, variant, seed, single, averaged, flat=True):
    return {"study": study, "run": f"run-{seed % 100:02d}", "variant": variant, "seed": seed, "status": "evaluated",
            "ticks": 32, "sets": {k: fake_set(single, averaged, flat) for k in ("same-in", "same-long", "larger")}}


def arms(astro_single, astro_averaged, ln=0.95):
    jitter = lambda k: 0.001 * (k % 5)
    out = []
    for k in range(30):
        out.append(fake("astro-confirm-a", readout.SELECTED, 9_520_000 + 2 * k, astro_single - jitter(k),
                        astro_averaged - 2 * jitter(k), flat=False))
        out.append(fake("astro-confirm-a", readout.REFERENCE, 9_520_001 + 2 * k, ln - jitter(k), ln - jitter(k)))
    return out


class DecisionTests(unittest.TestCase):
    def test_gap_holds_and_recovers(self):
        r = readout.decide(arms(0.5, 0.8))
        self.assertEqual((r["gapVerdict"], r["recoveryVerdict"]), ("gap-holds", "recovers"))
        self.assertEqual((r["gain"]["all"]["n"], r["gain"]["unseen"]["n"]), (30, 14))
        self.assertTrue(0.6 < r["shareOfGapClosed"] < 0.7)

    def test_gap_not_shown_reversed_and_no_gain(self):
        self.assertEqual(readout.decide(arms(0.5, 0.952))["gapVerdict"], "gap-not-shown")
        self.assertEqual(readout.decide(arms(0.5, 0.99, ln=0.85))["gapVerdict"], "reversed")
        same = arms(0.5, 0.5)
        for e in same:
            for s in e["sets"].values():
                s["averaged"] = {w: s["single"] for w in s["averaged"]}
        self.assertEqual(readout.decide(same)["recoveryVerdict"], "no-gain")
        self.assertEqual(readout.decide(arms(0.5, 0.3))["recoveryVerdict"], "hurts")

    def test_unseen_models_must_agree(self):
        entries = arms(0.5, 0.9)
        for e in entries:
            if e["variant"] == readout.SELECTED and e["seed"] not in readout.SEEN_SEEDS:
                for s in e["sets"].values():
                    s["averaged"] = {w: s["single"] for w in s["averaged"]}
        self.assertEqual(readout.decide(entries)["recoveryVerdict"], "recovers-only-overall")

    def test_incomplete_when_a_model_is_missing(self):
        entries = arms(0.5, 0.8)
        entries[3] = {"study": "astro-confirm-a", "run": "run-03", "status": "rejected", "error": "x"}
        self.assertEqual(readout.decide(entries)["verdict"], "incomplete")
        self.assertEqual(readout.decide(arms(0.5, 0.8)[:-1])["verdict"], "incomplete")

    def test_settling_split_and_replication(self):
        other = arms(0.5, 0.8)
        for e in other:
            e["study"] = "astro-tuning-b"
        r = readout.decide(arms(0.5, 0.8), other)
        self.assertIn("leaky-astro-t2-244 oscillating", r["report"]["bySettling"])
        self.assertIn("leaky-layernorm settled", r["report"]["bySettling"])
        self.assertIn("stage B", r["replication"])
        json.dumps(r)


@unittest.skipIf(torch is None, "torch is not installed")
class EvaluationTests(unittest.TestCase):
    def scripted(self, logits):
        """A stand-in model that returns scripted logits: (ticks, mazes, H, W)."""
        class Scripted(torch.nn.Module):
            start = 0

            def forward(self, x, ticks, record_energy=False):
                begin = Scripted.start
                Scripted.start += x.shape[0]
                part = logits[:, begin:begin + x.shape[0]]
                return {t: part[t - 1][:, None] for t in ticks}, torch.ones(x.shape[0], len(list(ticks)))
        return Scripted()

    def test_reads_match_a_brute_force_computation(self):
        rng = np.random.default_rng(3)
        last, mazes, size = 40, 6, 4
        x = np.zeros((mazes, 3, size, size), dtype=np.float32)
        y = (rng.random((mazes, size, size)) > 0.5).astype(np.float32)
        clean = np.where(y > 0.5, 2.0, -2.0)
        logits = np.stack([clean + rng.normal(0, 1.4, clean.shape) for _ in range(last)]).astype(np.float32)
        logits[30, 0, 0, 0] = np.nan
        result, bits, traces = readout.evaluate_ticks(self.scripted(torch.from_numpy(logits)), x, y, 8, last, 4, "cpu", 5)
        prob, truth = 1 / (1 + np.exp(-logits.astype(np.float64))), y > 0.5
        solved = np.array([[(np.isfinite(logits[t, m]).all() and ((logits[t, m] > 0) == truth[m]).all())
                            for m in range(mazes)] for t in range(last)])
        np.testing.assert_allclose(result["single"], solved.mean(1))
        np.testing.assert_array_equal(np.unpackbits(bits, axis=1)[:, :mazes].astype(bool), solved)
        self.assertEqual(traces.shape, (5, last))
        seen = set()
        for w in readout.WINDOWS:
            for t in range(1, last + 1):
                if t < w:
                    self.assertIsNone(result["averaged"][str(w)][t - 1])
                    continue
                mean = prob[t - w:t].mean(0)
                good = np.array([np.isfinite(mean[m]).all() and ((mean[m] > 0.5) == truth[m]).all() for m in range(mazes)])
                self.assertAlmostEqual(result["averaged"][str(w)][t - 1], good.mean(), places=9)
                seen.add(good.mean())
        self.assertGreater(len(seen), 1)  # the scripted case separates good windows from bad ones
        for t in range(readout.WINDOW, last + 1):
            sure = np.nan_to_num(np.abs(prob[t - readout.WINDOW:t] - 0.5).mean((2, 3)), nan=-1.0).argmax(0)
            expected = np.mean([solved[t - readout.WINDOW + sure[m], m] for m in range(mazes)])
            self.assertAlmostEqual(result["confident"][t - 1], expected, places=9)
        self.assertAlmostEqual(result["solvedAtSomeTickFromT"], solved[7:].any(0).mean())
        self.assertAlmostEqual(result["flipsPerMazeAfterT"], (solved[8:] != solved[7:-1]).sum(0).mean())

    def test_a_small_run_agrees_with_the_earlier_evaluation(self):
        from nglattice.model import LatticeConfig, NeuroglialLattice
        from nglattice.variants import ALL_VARIANTS

        models = {}
        for variant in (readout.SELECTED, readout.REFERENCE):
            torch.manual_seed(1)
            models[variant] = NeuroglialLattice(LatticeConfig(**ALL_VARIANTS[variant]))
        sets = heldout.build_sets(5, 24, count_override=3, family=readout.FAMILY)
        for model in models.values():
            old = heldout.evaluate_sets(model, sets, 4, 2, "cpu")["sets"]
            for name, (x, y, factors) in sets.items():
                new, _, _ = readout.evaluate_ticks(model, x, y, 4, 4 * max(factors), 2, "cpu")
                for f in factors:
                    self.assertEqual(new["single"][4 * f - 1], old[name]["exact"][heldout.label(f)])
                np.testing.assert_allclose(new["energyPerTick"], old[name]["energyPerTick"], rtol=1e-6)

    def test_run_refuses_a_device_that_is_not_a_t4(self):
        if torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0):
            self.skipTest("this machine has a T4")
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SystemExit):
            readout.run(Path(folder), Path(folder) / "out")


if __name__ == "__main__":
    unittest.main()
