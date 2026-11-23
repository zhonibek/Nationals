import unittest

from nglattice import heldout, tuning
from nglattice.variants import ALL_VARIANTS, TUNING_VARIANTS


def run_record(variant, seed, ex, status="completed"):
    """A run.json whose development extrapolation (in@4T, long@2T, long@4T) is ex."""
    split = lambda: {"exact": {"T": 1.0, "2T": ex, "4T": ex}, "energyPerTick": [1.0] * 128}
    return {"variant": variant, "seed": seed, "status": status, "final": {"splits": {"in": split(), "long": split()}}}


def held_entry(ex):
    sets = {name: {"exact": {"T": 1.0, "2T": ex, "4T": ex}} for name in ("same-in", "same-long")}
    return {"status": "evaluated", "result": {"sets": sets, "diverged": False}}


class VariantTests(unittest.TestCase):
    def test_grid_has_six_candidates_including_the_published_one(self):
        self.assertEqual(len(TUNING_VARIANTS), 6)
        published = TUNING_VARIANTS[tuning.PUBLISHED]
        self.assertEqual(published["astro_tau_min"], ALL_VARIANTS["leaky-astro"].get("astro_tau_min", 4.0))
        self.assertEqual(published["territory"], (2, 4, 4))
        for settings in TUNING_VARIANTS.values():
            tz, ty, tx = settings["territory"]
            self.assertEqual(6 % tz, 0)
            for padded in (12, 20):  # 5x5 training mazes and 9x9 held-out mazes
                self.assertEqual(padded % ty, 0)
                self.assertEqual(padded % tx, 0)

    def test_fresh_held_out_family_is_separate_and_reserved(self):
        fresh = [entry[1] for entries in heldout.TUNING_SETS.values() for entry in entries]
        old = [entry[1] for entries in heldout.HELDOUT_SETS.values() for entry in entries]
        self.assertFalse(set(fresh) & set(old))
        low, high = __import__("nglattice.tasks", fromlist=["x"]).FINAL_RESERVED_SEEDS
        self.assertTrue(all(low <= s <= high for s in fresh))
        a = heldout.build_sets(5, 24, count_override=2, family="tuning-2026-11-23")
        b = heldout.build_sets(5, 24, count_override=2)
        self.assertFalse((a["same-in"][0] == b["same-in"][0]).all())


class SelectTests(unittest.TestCase):
    def fits(self, table):
        return [({}, run_record(v, i, ex), None) for v, values in table.items() for i, ex in enumerate(values)]

    def test_highest_mean_wins_and_published_wins_ties(self):
        names = list(tuning.CANDIDATES)
        other = [n for n in names if n != tuning.PUBLISHED]
        result = tuning.select(self.fits({other[0]: [0.9, 0.8, 0.7], tuning.PUBLISHED: [0.5, 0.6, 0.7]}))
        self.assertEqual(result["selected"], other[0])
        tie = tuning.select(self.fits({other[0]: [0.8, 0.6, 0.7], tuning.PUBLISHED: [0.7, 0.7, 0.7]}))
        self.assertEqual(tie["selected"], tuning.PUBLISHED)

    def test_needs_two_seeds_and_ignores_unfinished_runs(self):
        names = [n for n in tuning.CANDIDATES if n != tuning.PUBLISHED]
        fits = self.fits({names[0]: [0.99], names[1]: [0.4, 0.5]})
        fits.append(({}, run_record(names[2], 9, 1.0, status="diverged"), None))
        result = tuning.select(fits)
        self.assertEqual(result["eligible"], [names[1]])
        self.assertEqual(result["selected"], names[1])
        self.assertIsNone(tuning.select([])["selected"])


class DecideTests(unittest.TestCase):
    def fits(self, ln, cand, selected):
        out = [({}, run_record(tuning.REFERENCE, i, 0.0), held_entry(v)) for i, v in enumerate(ln)]
        out += [({}, run_record(selected, 100 + i, 0.0), held_entry(v)) for i, v in enumerate(cand)]
        return out

    def test_verdicts(self):
        sel = tuning.PUBLISHED
        high, low = [0.95, 0.9, 1.0] * 5, [0.3, 0.4, 0.5] * 5
        self.assertEqual(tuning.decide(self.fits(high, low, sel), sel)["verdict"], "gap-remains")
        self.assertEqual(tuning.decide(self.fits(low, high, sel), sel)["verdict"], "tuned-better")
        self.assertEqual(tuning.decide(self.fits(high, high, sel), sel)["verdict"], "not-resolved")
        self.assertEqual(tuning.decide(self.fits(high[:12], low, sel), sel)["verdict"], "incomplete")
        result = tuning.decide(self.fits(high, low, sel), sel)
        self.assertEqual(result["seedsAtLeast09"], {tuning.REFERENCE: 15, sel: 0})
        self.assertLess(result["fisherP"], 1e-6)
        with self.assertRaises(ValueError):
            tuning.decide([], "leaky-astro")

    def test_fisher_matches_known_value(self):
        # 12 of 15 against 2 of 15, the counts of the 2026-11-17 held-out evaluation (reported p = 0.0007)
        self.assertAlmostEqual(tuning.fisher_two_sided(12, 15, 2, 15), 0.000679, places=6)


if __name__ == "__main__":
    unittest.main()
