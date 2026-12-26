import math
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

    def test_fisher_has_no_absolute_tolerance(self):
        # 35 of 35 against 12 of 60: only the observed table counts; until 2026-12-27 a tolerance of 1e-12 let less likely ones in
        exact = math.comb(60, 12) / math.comb(95, 47)
        self.assertAlmostEqual(tuning.fisher_two_sided(35, 35, 12, 60) / exact, 1.0, places=6)


class ReproduceTests(unittest.TestCase):
    SEL = "leaky-astro-t2-244"

    def fits(self, values, gpu="GPU-aaaa", checkpoint="c0", dev=0.5):
        """values: {fit index: held-out extrapolation}."""
        out = []
        for index, v in values.items():
            record = {"index": index, "variant": self.SEL, "seed": 9510000 + index,
                      "identity": {"nvidiaSmi": f"Tesla T4, 15360 MiB, 580.178.04, {gpu}"},
                      "files": {f"models/astro-tuning-b/run-{index:02d}/model-final.pt": f"{checkpoint}{index}"}}
            out.append((record, run_record(self.SEL, 9510000 + index, dev), held_entry(v)))
        return out

    def originals(self):
        b1 = dict(zip(tuning.REPRO_GROUPS["B1"], [0.94, 0.98, 0.99, 0.72, 0.87]))
        b3 = dict(zip(tuning.REPRO_GROUPS["B3"], [0.61, 0.02, 0.00, 0.19, 0.13]))
        return self.fits({**b1, **b3})

    def test_identical_reruns_follow_the_seed(self):
        result = tuning.reproduce(self.originals(), self.originals(), self.SEL)
        self.assertEqual(result["reading"], "follows-seed")
        self.assertAlmostEqual(result["D"], result["originalD"])
        self.assertAlmostEqual(result["originalD"], 0.900 - 0.190)
        self.assertEqual((result["crossings09"], result["crossings05"]), (0, 0))
        self.assertEqual((result["developmentIdentical"], result["checkpointIdentical"], result["preserved"]),
                         (10, 10, 10))

    def test_reruns_that_no_longer_split_do_not_follow_the_seed(self):
        mixed = {i: v for i, v in zip(sum(tuning.REPRO_GROUPS.values(), ()),
                                      [0.2, 0.92, 0.45, 0.1, 0.95, 0.92, 0.3, 0.97, 0.2, 0.6])}
        result = tuning.reproduce(self.originals(), self.fits(mixed, gpu="GPU-bbbb", checkpoint="c1", dev=0.4),
                                  self.SEL)
        self.assertEqual(result["reading"], "does-not-follow-seed")
        self.assertLessEqual(result["D"], 2 * result["pooledSe"])
        self.assertEqual(result["developmentIdentical"], 0)
        self.assertEqual(result["checkpointIdentical"], 0)
        row = next(r for r in result["rows"] if r["index"] == 0)
        self.assertAlmostEqual(row["original"], 0.94)
        self.assertAlmostEqual(row["rerun"], 0.2)
        self.assertEqual((row["crosses09"], row["crosses05"]), (True, True))
        self.assertEqual((row["originalGpus"], row["rerunGpus"]), (["GPU-aaaa"], ["GPU-bbbb"]))
        original = {r[0]["index"]: tuning.extrapolation(r[2]["result"]) for r in self.originals()}
        for threshold, key in ((0.9, "crossings09"), (0.5, "crossings05")):
            expected = sum((original[i] >= threshold) != (v >= threshold) for i, v in mixed.items())
            self.assertEqual(result[key], expected)
        self.assertEqual((result["crossings09"], result["crossings05"]), (5, 5))

    def test_too_few_reruns_is_incomplete_and_lost_reruns_are_not_replaced(self):
        keep = {i: 0.5 for i in tuning.REPRO_GROUPS["B1"]}
        keep.update({i: 0.5 for i in tuning.REPRO_GROUPS["B3"][:3]})
        result = tuning.reproduce(self.originals(), self.fits(keep), self.SEL)
        self.assertEqual(result["reading"], "incomplete")
        self.assertNotIn("D", result)
        self.assertEqual(result["preserved"], 8)

    def test_rejects_reruns_that_do_not_match_the_plan(self):
        with self.assertRaises(ValueError):
            tuning.reproduce(self.originals(), self.fits({1: 0.5}), self.SEL)  # fit 1 is LayerNorm, not planned
        wrong_seed = self.fits({0: 0.5})
        wrong_seed[0][0]["seed"] = 1
        with self.assertRaises(ValueError):
            tuning.reproduce(self.originals(), wrong_seed, self.SEL)

    def test_first_loss_difference(self):
        a = [(1, 0.5), (100, 0.2), (200, 0.1)]
        self.assertIsNone(tuning.first_loss_difference(a, list(a)))
        self.assertEqual(tuning.first_loss_difference(a, [(1, 0.5), (100, 0.21), (200, 0.1)]), 100)


if __name__ == "__main__":
    unittest.main()
