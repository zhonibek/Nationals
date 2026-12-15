import unittest

from nglattice import confirm, heldout, tasks

from test_tuning import held_entry, run_record


def record(variant, index, family=confirm.FAMILY, gpu="GPU-aaaa", study="astro-confirm-a"):
    return {"study": study, "index": index, "variant": variant, "seed": 9520000 + index,
            "identity": {"nvidiaSmi": f"Tesla T4, 15360 MiB, 580.82.07, {gpu}"},
            "heldout": {"command": ["python", "-m", "nglattice.heldout", "run", "--sets", family], "exitCode": 0}}


def fits(ln, astro, **kw):
    out = [(record(confirm.REFERENCE, 2 * i + 1, **kw), run_record(confirm.REFERENCE, i, 0.0), held_entry(v))
           for i, v in enumerate(ln)]
    out += [(record(confirm.SELECTED, 2 * i, **kw), run_record(confirm.SELECTED, i, 0.0), held_entry(v))
            for i, v in enumerate(astro)]
    return out


class FamilyTests(unittest.TestCase):
    def test_fresh_family_is_reserved_and_unused(self):
        fresh = [e[1] for entries in heldout.CONFIRM_SETS.values() for e in entries]
        others = [e[1] for name, fam in heldout.FAMILIES.items() if name != confirm.FAMILY
                  for entries in fam.values() for e in entries]
        self.assertFalse(set(fresh) & set(others))
        low, high = tasks.FINAL_RESERVED_SEEDS
        self.assertTrue(all(low <= s <= high for s in fresh))
        a = heldout.build_sets(5, 24, count_override=2, family=confirm.FAMILY)
        b = heldout.build_sets(5, 24, count_override=2, family="tuning-2026-11-23")
        self.assertFalse((a["same-in"][0] == b["same-in"][0]).all())


class DecideTests(unittest.TestCase):
    HIGH = [0.95, 0.92, 1.0] * 10   # 30 seeds, all >= 0.9
    LOW = [0.3, 0.4, 0.5] * 10       # 30 seeds, none >= 0.9

    def test_confirmed_reversed_and_not_confirmed(self):
        self.assertEqual(confirm.decide(fits(self.HIGH, self.LOW))["verdict"], "confirmed")
        self.assertEqual(confirm.decide(fits(self.LOW, self.HIGH))["verdict"], "reversed")
        self.assertEqual(confirm.decide(fits(self.HIGH, self.HIGH))["verdict"], "not-confirmed")

    def test_means_only_and_counts_only(self):
        # LayerNorm higher on average, but both arms have the same number of seeds >= 0.9
        ln, astro = [0.89] * 30, [0.2] * 30
        result = confirm.decide(fits(ln, astro))
        self.assertEqual((result["means"], result["counts"]), ("layernorm", "neither"))
        self.assertEqual(result["verdict"], "confirmed-on-means-only")
        # many more LayerNorm seeds at 0.9, but means within 2 pooled s.e. (astrocyte seeds sit just below 0.9)
        ln = [0.95] * 20 + [0.5] * 10   # mean 0.80, 20 seeds >= 0.9
        astro = [0.85] * 25 + [0.95] * 5  # mean 0.87, 5 seeds >= 0.9; gap -0.07 = -1.7 pooled s.e.
        result = confirm.decide(fits(ln, astro))
        self.assertEqual((result["means"], result["counts"]), ("neither", "layernorm"))
        self.assertEqual(result["verdict"], "confirmed-on-counts-only")

    def test_incomplete_below_26_seeds_and_wrong_family_not_counted(self):
        self.assertEqual(confirm.decide(fits(self.HIGH[:25], self.LOW))["verdict"], "incomplete")
        wrong = fits(self.HIGH, self.LOW, family="tuning-2026-11-23")
        result = confirm.decide(wrong)
        self.assertEqual(result["verdict"], "incomplete")
        self.assertEqual(len(result["notCounted"]), 60)

    def test_rejects_other_variants_and_studies(self):
        bad = fits(self.HIGH, self.LOW)
        bad[0][1]["variant"] = "leaky-astro"
        with self.assertRaises(ValueError):
            confirm.decide(bad)
        with self.assertRaises(ValueError):
            confirm.decide(fits(self.HIGH, self.LOW, study="astro-tuning-b"))

    def test_replacement_studies_count_only_with_reserved_seeds(self):
        fits_ = fits(self.HIGH[:29], self.LOW)
        replacement = record(confirm.REFERENCE, 0, study="astro-confirm-r1")
        replacement["seed"] = 9520100
        fits_.append((replacement, run_record(confirm.REFERENCE, 9520100, 0.0), held_entry(0.95)))
        result = confirm.decide(fits_)
        self.assertEqual(result["arms"][confirm.REFERENCE]["n"], 30)
        wrong_seed = dict(replacement, seed=9520060)
        with self.assertRaises(ValueError):
            confirm.decide(fits_[:-1] + [(wrong_seed, run_record(confirm.REFERENCE, 9520060, 0.0), held_entry(0.95))])

    def test_without_exposed_fit_is_descriptive(self):
        clean = confirm.decide(fits(self.HIGH, self.LOW))
        self.assertNotIn("withoutExposed", clean)
        fits_ = fits(self.HIGH[:29], self.LOW)
        replacement = record(confirm.REFERENCE, 0, study="astro-confirm-r1")
        replacement["seed"] = 9520100
        fits_.append((replacement, run_record(confirm.REFERENCE, 9520100, 0.0), held_entry(0.95)))
        result = confirm.decide(fits_)
        self.assertEqual(result["verdict"], "confirmed")
        self.assertEqual(result["arms"][confirm.REFERENCE]["n"], 30)
        without = result["withoutExposed"]
        self.assertEqual(without["left out"], [{"study": "astro-confirm-r1", "index": 0, "seed": 9520100}])
        self.assertEqual(without["arms"][confirm.REFERENCE]["n"], 29)
        self.assertEqual(without["verdict"], "confirmed")
        # with only 26 LayerNorm seeds in all, leaving the exposed one out reads incomplete, the verdict does not change
        small = fits(self.HIGH[:25], self.LOW) + [fits_[-1]]
        result = confirm.decide(small)
        self.assertEqual(result["verdict"], "confirmed")
        self.assertEqual(result["withoutExposed"]["verdict"], "incomplete")

    def test_counts_fisher_and_machines(self):
        result = confirm.decide(fits(self.HIGH, self.LOW))
        self.assertEqual(result["seedsAtLeast09"], {confirm.REFERENCE: 30, confirm.SELECTED: 0})
        self.assertLess(result["fisherP"], 1e-6)
        self.assertEqual(list(result["byMachine"]), ["GPU-aaaa"])
        self.assertEqual(result["mannWhitney"]["U"], 900.0)

    def test_pool_with_stage_b_is_descriptive(self):
        earlier = [({}, run_record(confirm.REFERENCE, i, 0.0), held_entry(0.9)) for i in range(15)]
        earlier += [({}, run_record(confirm.SELECTED, i, 0.0), held_entry(0.5)) for i in range(15)]
        result = confirm.decide(fits(self.HIGH, self.LOW), earlier)
        self.assertEqual(result["pooledWithStageB"]["arms"][confirm.REFERENCE]["n"], 45)
        self.assertEqual(result["verdict"], "confirmed")


class HelperTests(unittest.TestCase):
    def test_mann_whitney_matches_a_hand_count(self):
        result = confirm.mann_whitney([3, 4, 5], [1, 2, 4])
        self.assertEqual(result["U"], 7.5)  # 3>1,2; 4>1,2,=4; 5>1,2,4
        self.assertEqual(result["of"], 9)

    def test_power_grows_with_seeds_and_gap(self):
        sd = confirm.STAGE_B_SD
        self.assertLess(confirm.power(0.16, sd["ln"], sd["astro"], 15), confirm.power(0.16, sd["ln"], sd["astro"], 30))
        self.assertLess(confirm.power(0.16, sd["ln"], sd["astro"], 30), confirm.power(0.32, sd["ln"], sd["astro"], 30))
        self.assertAlmostEqual(confirm.power(0.0, 1.0, 1.0, 30), 0.0228, places=4)


if __name__ == "__main__":
    unittest.main()
