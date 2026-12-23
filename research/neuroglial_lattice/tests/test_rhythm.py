import tempfile
import unittest
from pathlib import Path

from nglattice import colab, heldout, readout, rhythm, tasks


def entry(study, variant, seed, averaged, big=0.6, status="completed"):
    n = 256
    one = lambda v: {"single": [0.5] * n, "averaged": {str(w): [v] * n for w in readout.WINDOWS}, "confident": [v] * n,
                     "solvedAtSomeTickFromT": 1.0, "flipsPerMazeAfterT": 0.0, "diverged": False,
                     "energyPerTick": [1.0 + (t % 2) for t in range(n)]}
    return {"study": study, "run": f"run-{seed % 100:02d}", "variant": variant, "seed": seed, "status": "evaluated",
            "trainingStatus": status, "ticks": 32,
            "sets": {"same-in": one(averaged), "same-long": one(averaged), "larger": one(big)}}


def study(good, bad=0, value=0.97, low=0.6, big=0.88):
    ref = [entry("astro-confirm-a", rhythm.REFERENCE, 1000 + k, 0.985 - 0.001 * (k % 7) if k < 43 else 0.67, 0.62)
           for k in range(60)]
    astro = [entry(rhythm.STUDY, rhythm.CANDIDATE, 9_530_000 + k, value - 0.001 * (k % 5) if k < good else low, big)
             for k in range(good + bad)]
    return ref + astro


class RuleTests(unittest.TestCase):
    def test_family_and_seeds_are_new(self):
        low, high = tasks.FINAL_RESERVED_SEEDS
        mine = {e[1] for sets in heldout.FAMILIES[rhythm.FAMILY].values() for e in sets}
        others = {e[1] for name, family in heldout.FAMILIES.items() if name != rhythm.FAMILY
                  for sets in family.values() for e in sets}
        self.assertTrue(all(low <= s <= high for s in mine))
        self.assertFalse(mine & others)
        colab.check_seed_range(*rhythm.REPLACEMENT_SEEDS)

    def test_verdicts(self):
        r = rhythm.decide(study(20))
        self.assertEqual((r["verdict"], r["largerVerdict"]), ("astrocyte-better", "astrocyte-better-on-larger"))
        self.assertEqual(rhythm.decide(study(18, 2, low=0.85))["verdict"], "astrocyte-better-on-means-only")
        self.assertEqual(rhythm.decide(study(12, 8))["verdict"], "not-confirmed")
        self.assertEqual(rhythm.decide(study(0, 20))["verdict"], "layernorm-better")
        self.assertEqual(rhythm.decide(study(20, big=0.62))["largerVerdict"], "not-confirmed-on-larger")

    def test_direction_of_counts_uses_shares(self):
        self.assertEqual(rhythm.counts_side(43, 60, 20, 20)[0], "astrocyte")  # 20 is fewer than 43 but a larger share
        self.assertEqual(rhythm.counts_side(43, 60, 5, 20)[0], "layernorm")
        self.assertEqual(rhythm.bar()[20], 19)
        self.assertEqual(rhythm.bar()[15], 15)

    def test_incomplete_and_foreign_fits(self):
        self.assertEqual(rhythm.decide(study(14))["verdict"], "incomplete")
        self.assertEqual(rhythm.decide(study(20)[1:])["verdict"], "incomplete")
        entries = study(20) + [entry("platform-t4", rhythm.CANDIDATE, 9_100_005, 0.1),
                               entry(rhythm.STUDY, rhythm.CANDIDATE, 9_530_100, 0.1)]
        r = rhythm.decide(entries)
        self.assertEqual((r["evaluated"][rhythm.CANDIDATE], len(r["notCounted"])), (20, 2))
        entries = study(19) + [entry("astro-rhythm-r1", rhythm.CANDIDATE, 9_530_100, 0.97)]
        self.assertEqual(rhythm.decide(entries)["evaluated"][rhythm.CANDIDATE], 20)

    def test_run_refuses_a_device_that_is_not_a_t4(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        if torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0):
            self.skipTest("this machine has a T4")
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SystemExit):
            readout.run(Path(folder), Path(folder) / "out", family=rhythm.FAMILY)


if __name__ == "__main__":
    unittest.main()
