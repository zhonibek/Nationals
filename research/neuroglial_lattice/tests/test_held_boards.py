import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from nglattice import held_boards as hb

try:
    import torch

    from nglattice import sudoku
except ImportError:
    torch = None


def entry(arm, k, work=0.05, held=0.6, blank=0.9, held_blank=0.8, stays=0.95):
    wobble = 0.02 * (k % 3 - 1)
    scores = {}
    for way, loss, start in (("", work, blank), ("held-", held, held_blank)):
        scores |= {f"{way}blank-1": 0.98, f"{way}used-1": 0.95, f"{way}blank-0.5": start, f"{way}used-0.5": start * (1 - loss - wobble * (way == ""))}
    return {"arm": arm, "file": f"{arm}-{k // 10}", "seed": k, "sets": {n: {"before": 0.97, "stays": stays, "size": 1.0, "scores": scores} for n in hb.SETS}}


def study(grid=(0.05, 0.6), box=(0.3, 0.05), weak=20, broken=20):
    out = [entry("grid", k, *grid, held_blank=0.8 if k < weak else 0.1) for k in range(20)] + [entry("box", k, *box) for k in range(20)]
    return out + [entry("cell", k, stays=0.0 if k < broken else 0.97) for k in range(20)]


class RuleTests(unittest.TestCase):
    def test_verdicts(self):
        r = hb.verdict(study())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["box"]["verdict"], r["cell"]["verdict"], r["networks"], r["cell"]["broken"]), ("the-other-way-round", "as-on-mazes", "cannot-be-held", 20, 20))
        self.assertAlmostEqual(r["harm"]["mean"], -0.55, delta=0.01)
        self.assertEqual(hb.verdict(study(grid=(0.3, 0.3)))["verdict"], "unclear")
        self.assertEqual(hb.verdict(study(weak=7))["verdict"], "cannot-tell")
        self.assertEqual(hb.verdict(study(broken=10))["cell"]["verdict"], "mixed")
        self.assertEqual(hb.verdict(study(broken=5))["cell"]["verdict"], "can-be-held")
        self.assertEqual(hb.verdict(study()[1:])["verdict"], "incomplete")

    def test_a_network_that_cannot_be_held_does_not_count(self):
        entries = study()
        for e in entries[:6]:
            for s in e["sets"].values():
                s["stays"] = 0.4
        self.assertEqual(hb.verdict(entries)["networks"], 14)

    def test_the_rule_names_its_numbers(self):
        for text in ("60 networks", "20 each", "512 fresh puzzles, 256 that singles solve in at most 8 rounds and 256 in 9 to 16", "4T = 128 ticks", "last 14 ticks", "256 held ticks", "at least a quarter", "at least half of its score", "fewer than 8", "three quarters"):
            self.assertIn(text, hb.DECISION_RULE)
        self.assertEqual((hb.T4, hb.WINDOW, hb.HOLD, hb.ABLE, hb.MIN_ABLE), (128, 14, 256, 0.25, 8))

    def test_command_line_on_a_whole_study(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "sudoku").mkdir()
            (Path(folder) / "sudoku" / "measures.json").write_text(json.dumps({"rule": hb.DECISION_RULE, "entries": study()}), encoding="utf-8")
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(hb.main(["decide", folder]), 0)
            self.assertEqual(json.loads(said.getvalue()), {"board": "the-other-way-round", "box": "as-on-mazes", "cell": "cannot-be-held"})


@unittest.skipIf(torch is None, "needs PyTorch")
class MeasureTests(unittest.TestCase):
    def nets(self, pool):
        return sudoku.Networks([1, 2], 16, pool)

    def boards(self, n=3):
        torch.manual_seed(5)
        return torch.randint(0, 10, (n, 81), dtype=torch.uint8), torch.randint(1, 10, (n, 81), dtype=torch.uint8)

    def test_fresh_puzzles(self):
        seeds = {v[0] for v in hb.SETS.values()}
        self.assertFalse(seeds & (set(sudoku.EVAL_SEEDS.values()) if isinstance(sudoku.EVAL_SEEDS, dict) else set(sudoku.EVAL_SEEDS)))
        self.assertEqual(hb.ARMS, {k: sudoku.POOLS[k] for k in hb.ARMS})

    def test_what_is_held_is_what_layernorm_did(self):
        """A tick with the values read in this very tick is the tick of the network, for all three pools."""
        for pool in hb.ARMS:
            nets = self.nets(pool)
            with torch.no_grad():
                holder, (x, _) = hb.Holder(nets), self.boards()
                sound, h = nets.encode(x.expand(2, -1, -1)), torch.randn(2, 3, 81, 16).relu()
                self.assertTrue(torch.allclose(holder.tick(h, sound, holder.read(nets.drive(h, sound))), nets.tick(h, sound), atol=1e-4), pool)

    def test_one_value_for_all_puzzles_and_the_same_scores_as_the_study(self):
        nets, (x, y) = self.nets("grid"), self.boards(4)
        found = hb.one(nets, x, y, ticks=20, hold=16)
        self.assertEqual((len(found), set(found[0]["scores"])), (2, {f"{w}{s}-{q:g}" for w in ("", "held-") for s in ("blank", "used") for q in hb.SIZES}))
        with torch.no_grad():
            same = sudoku.change(nets, x, y, before=20, after=20)["solved"]
        for k in range(2):
            self.assertAlmostEqual(found[k]["scores"]["used-1"], float(same["used"][k].mean()))
            self.assertAlmostEqual(found[k]["scores"]["blank-1"], float(same["blank"][k].mean()))

    def test_whole_run_on_the_real_networks(self):
        """The real files, 2 puzzles per set. No result is looked at."""
        folder = Path("runs/sudoku/study")
        if not (folder / "grid-0" / "model-final.pt").exists():
            self.skipTest("the networks are not on this computer")
        with tempfile.TemporaryDirectory() as scratch:
            hb.run(folder, Path(scratch) / "sudoku", device="cpu", count=2, ticks=15, hold=15)
            found = json.loads((Path(scratch) / "sudoku" / "measures.json").read_text(encoding="utf-8"))["entries"]
            self.assertEqual({a: sum(e["arm"] == a for e in found) for a in hb.ARMS}, {a: 20 for a in hb.ARMS})
            self.assertEqual(len({(e["arm"], e["seed"]) for e in found}), 60)


if __name__ == "__main__":
    unittest.main()
