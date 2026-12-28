import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from nglattice import heldout, sudoku_quiet as q, sudoku_study as study

from test_sudoku_study import network, networks as made_up

try:
    import torch

    from nglattice import sudoku
except ImportError:
    torch = None

KEEPS = {"used": 0.9, "loudness": 0.45, "slope": 0.0}


def networks(quarter=None, sixteenth=None):
    quiet = {"used": 0.3, "loudness": 0.1, "slope": 0.01}
    return [network(arm, k, **{**(KEEPS if arm == "cell" else quiet), **(change or {})}) for arm, change in (("cell", None), ("quarter", quarter), ("sixteenth", sixteenth)) for k in range(20)]


class RuleTests(unittest.TestCase):
    def test_verdicts(self):
        r = q.decide(networks())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["sign"]["verdict"], r["reference"]["verdict"]), ("quiet-fails", "warns", "keeps"))
        self.assertEqual({(a["verdict"], a["sound"], a["loudness"]["verdict"]) for a in r["arms"].values()}, {("fails", "heard", "quieter")})
        self.assertEqual(q.decide(networks(quarter={"used": 0.9, "slope": 0.0}))["verdict"], "quiet-fails")
        keeps = {"used": 0.9, "slope": 0.0}
        r = q.decide(networks(quarter=keeps, sixteenth=keeps))
        self.assertEqual((r["verdict"], r["arms"]["quarter"]["sound"]), ("quiet-keeps", "too-few"))
        loud = {"loudness": 0.6}
        self.assertEqual(q.decide(networks(quarter=loud, sixteenth=loud))["verdict"], "open")  # a failure without a quieter board says nothing
        none = {"blank": 0.3, "used": 0.1}
        r = q.decide(networks(quarter=none, sixteenth=none))
        self.assertEqual((r["verdict"], r["arms"]["sixteenth"]["verdict"]), ("open", "cannot-solve"))
        self.assertEqual(q.decide(networks()[:-1])["verdict"], "incomplete")
        self.assertEqual(q.decide(made_up())["verdict"], "incomplete")

    def test_an_arm_may_stop_after_its_first_part(self):
        with_usual = lambda score: [{**n, "usual": {s: {"4T": score} for s in ("in", "long")}} for n in networks(sixteenth={"blank": 0.2, "used": 0.1}) if n["arm"] != "sixteenth" or n["seed"] < study.SEEDS[10]]
        r = q.decide(with_usual(0.2))
        self.assertEqual((r["verdict"], r["arms"]["sixteenth"]["verdict"], r["networks"]["sixteenth"]), ("quiet-fails", "cannot-solve", 10))
        self.assertEqual(q.decide(with_usual(0.8))["verdict"], "incomplete")

    def test_rule_names_its_numbers(self):
        for text in ("Two arms of 20", "one quarter", "one sixteenth", "fewer than 10", "above 0.1", "p < 0.01", "for 16 ticks", "fewer than 5", "all 40", "two parts of 10", "fewer than 5 of the 10"):
            self.assertIn(text, q.DECISION_RULE)


@unittest.skipIf(torch is None, "needs PyTorch")
class RunTests(unittest.TestCase):
    def test_reference_is_unpacked_and_tested(self):
        self.assertEqual((sudoku.ARMS["quarter"], sudoku.ARMS["sixteenth"]), (("cell", 0.25, 0.0), ("cell", 0.0625, 0.0)))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)

            def files(arm, seeds):
                pool, gain, _ = sudoku.ARMS[arm]
                nets = sudoku.Networks(seeds, 8, pool, gain)
                buffer = io.BytesIO()
                torch.save({"config": nets.config(), "arm": arm, "seeds": seeds, "step": 5, "state_dict": nets.state_dict()}, buffer)
                usual = {s: {t: {"solved": [0.5] * len(seeds), "cells": [0.5] * len(seeds)} for t in ("T", "2T", "4T")} for s in ("in", "long")}
                record = {"files": {"model-final.pt": heldout.sha256_bytes(buffer.getvalue())}, "status": "completed", "steps": 5, "finite": [True] * len(seeds), "usual": usual}
                return {"model-final.pt": buffer.getvalue(), "run.json": json.dumps(record).encode()}

            (tmp / "networks" / "quarter-0").mkdir(parents=True)
            for name, data in files("quarter", [1, 2]).items():
                (tmp / "networks" / "quarter-0" / name).write_bytes(data)
            with zipfile.ZipFile(tmp / "ref.zip", "w") as z:
                for name, data in files("cell", [1]).items():
                    z.writestr(name, data)
            archives = {"ref.zip": ("cell-0", heldout.sha256_file(tmp / "ref.zip"))}
            with mock.patch.object(q, "ARCHIVES", archives):
                r = q.run(tmp / "networks", tmp, tmp / "out", device="cpu", count=4, before=20, after=20)
            self.assertEqual([(n["arm"], n["seed"]) for n in r["networks"]], [("cell", 1), ("quarter", 1), ("quarter", 2)])
            self.assertEqual(json.loads((tmp / "out" / "results.json").read_text())["rule"], q.DECISION_RULE)
            self.assertLess(r["networks"][1]["tests"]["change-in"]["oneDigitAdds"], 0.3 * r["networks"][0]["tests"]["change-in"]["oneDigitAdds"])
            with mock.patch.object(q, "ARCHIVES", {"ref.zip": ("cell-1", "0" * 64)}), self.assertRaises(ValueError):
                q.run(tmp / "networks", tmp, tmp / "out2", device="cpu")


if __name__ == "__main__":
    unittest.main()
