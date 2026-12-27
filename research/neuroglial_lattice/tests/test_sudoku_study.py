import json
import tempfile
import unittest
from pathlib import Path

from nglattice import heldout, sudoku_study as study

try:
    import torch

    from nglattice import sudoku
except ImportError:
    torch = None


def network(arm, k, blank=0.95, used=0.3, loud=0.85, shaken=0.35, loudness=0.3, quiet=0.2, slope=0.01):
    used, loud, shaken = (v + 0.002 * (k % 5) for v in (used, loud, shaken))
    test = {"scores": {"blank": blank, "used": used + slope * k, "loud": loud, "shaken": shaken}, "loudness": loudness + 0.01 * k, "quiet": quiet + 0.001 * k,
            "belowQuarter": 0.0, "oneDigitAdds": 0.4, "oldDigits": 0.3, "shown": {t: 0.5 for t in ("blank", "used", "loud", "shaken")}}
    return {"arm": arm, "seed": study.SEEDS[k], "status": "completed", "steps": study.STEPS, "tests": {name: test for name in study.SETS}}


def networks(**changes):
    """Every arm but the reference recovers, unless `changes` says otherwise: {arm: {argument: value}}."""
    good = {"used": 0.93, "loudness": 0.8, "quiet": 0.7, "slope": 0.0}
    return [network(arm, k, **{**({} if arm == study.REFERENCE else good), **changes.get(arm, {})}) for arm in study.ARMS for k in range(20)]


class RuleTests(unittest.TestCase):
    def test_the_expected_case(self):
        r = study.decide(networks())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["failure"]["verdict"], r["sign"]["verdict"], r["sound"]["verdict"]), ("as-in-mazes", "fails", "warns", "heard"))
        self.assertEqual({a: (v["verdict"], v["loudness"]["verdict"], v["silence"]["verdict"], v["price"]["verdict"]) for a, v in r["arms"].items()},
                         {a: ("repairs", "louder", "more-silent", "no-cost-shown") for a in ("box", "grid", "loud", "used")})

    def test_other_cases(self):
        r = study.decide(networks(grid={"used": 0.3}))
        self.assertEqual((r["verdict"], r["arms"]["grid"]["verdict"]), ("failure-only", "worse"))  # below the reference, whose scores rise with the seed
        r = study.decide(networks(cell={"used": 0.93, "slope": 0.0}))
        self.assertEqual((r["verdict"], r["failure"]["verdict"], r["sound"]["verdict"]), ("no-failure", "keeps", "too-few"))
        r = study.decide(networks(cell={"blank": 0.3, "used": 0.1}))
        self.assertEqual((r["verdict"], r["failure"]["verdict"]), ("open", "cannot-solve"))
        r = study.decide(networks(grid={"blank": 0.4, "used": 0.4}, loud={"used": 0.7}, box={"blank": 0.8, "used": 0.75}))
        self.assertEqual([r["arms"][a]["verdict"] for a in ("grid", "loud", "box")], ["cannot-solve", "not-shown", "repairs"])
        self.assertEqual(r["arms"]["box"]["price"]["verdict"], "costs")
        r = study.decide(networks(cell={"loud": 0.4, "slope": -0.01}))
        self.assertEqual((r["sound"]["verdict"], r["sign"]["verdict"]), ("not-heard", "no-warning"))
        self.assertEqual(study.decide(networks(cell={"shaken": 0.9}))["sound"]["verdict"], "shaking")

    def test_rule_names_its_numbers(self):
        for text in ("Five arms of 20", "10,000 steps of 64", "learning rate 0.001", "128 channels", "at most 8 rounds", "256 of 9 to 16", "4T ticks", "for 16 ticks",
                     "at least 0.5", "at least 0.9 of its blank", "above 0.1", "fewer than 10", "p < 0.05", "fewer than 5"):
            self.assertIn(text, study.DECISION_RULE)
        self.assertEqual((study.STEPS, study.RATE, len(study.SEEDS), len(study.ARMS)), (10_000, 1e-3, 20, 5))

    def test_incomplete(self):
        self.assertEqual(study.decide(networks()[1:])["verdict"], "incomplete")
        early = networks()
        early[3]["steps"] -= 1
        self.assertEqual(study.decide(early)["verdict"], "incomplete")


@unittest.skipIf(torch is None, "needs PyTorch")
class RunTests(unittest.TestCase):
    def test_networks_are_tested_one_by_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            for arm, seeds in (("cell", [1, 2]), ("grid", [1])):
                folder = Path(tmp) / "networks" / f"{arm}-0"
                folder.mkdir(parents=True)
                pool, gain, _ = sudoku.ARMS[arm]
                nets = sudoku.Networks(seeds, 8, pool, gain)
                torch.save({"config": nets.config(), "arm": arm, "seeds": seeds, "step": 5, "state_dict": nets.state_dict()}, folder / "model-final.pt")
                usual = {s: {t: {"solved": [0.5] * len(seeds), "cells": [0.5] * len(seeds)} for t in ("T", "2T", "4T")} for s in ("in", "long")}
                (folder / "run.json").write_text(json.dumps({"files": {"model-final.pt": heldout.sha256_file(folder / "model-final.pt")}, "status": "completed",
                                                             "steps": 5, "finite": [True] * len(seeds), "usual": usual}))
            r = study.run(Path(tmp) / "networks", Path(tmp) / "out", device="cpu", count=6, before=16, after=16)
            self.assertEqual([(n["arm"], n["seed"]) for n in r["networks"]], [("cell", 1), ("cell", 2), ("grid", 1)])
            self.assertEqual(sorted(r["networks"][0]["tests"]), sorted(study.SETS))
            json.loads((Path(tmp) / "out" / "results.json").read_text())
            self.assertEqual(study.decide(r["networks"])["verdict"], "incomplete")
            with (Path(tmp) / "networks" / "grid-0" / "model-final.pt").open("ab") as handle:
                handle.write(b"x")
            with self.assertRaises(ValueError):
                study.run(Path(tmp) / "networks", Path(tmp) / "again", device="cpu", count=6, before=16, after=16)


if __name__ == "__main__":
    unittest.main()
