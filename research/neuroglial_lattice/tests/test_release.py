import json
import tempfile
import unittest
from pathlib import Path

from nglattice import heldout, release as r

try:
    import torch

    from nglattice import sudoku
except ImportError:
    torch = None


def networks(**change):
    """Made-up networks that solve 0.9 from a blank state and nothing after another puzzle; the third puzzle does not help."""
    score = {"blank": 0.9, "used": 0.0, "four": 0.05, "sixteen": 0.8, "sixtyfour": 0.8, "other": 0.05, "four_blank": 0.9, "sixteen_blank": 0.85, "sixtyfour_blank": 0.7, **change}
    part = lambda k, c: {"solved": max(0.0, score[c] + (0.01 * (k % 3) if score[c] else 0.0)), "old": 1.0 - score[c], "printed": score[c]}
    return [{"seed": s, "tests": {name: {c: part(k, c) for c in r.CONDITIONS} for name in r.SETS}} for k, s in enumerate(r.SEEDS)]


class RuleTests(unittest.TestCase):
    def verdict(self, **change):
        got = r.decide(networks(**change))
        json.dumps(got)
        return got["verdict"], got.get("why")

    def test_verdicts(self):
        self.assertEqual(self.verdict(), ("lets-go", "by-the-board"))
        self.assertEqual(self.verdict(other=0.8), ("lets-go", "by-a-jolt"))
        self.assertEqual(self.verdict(sixteen=0.1), ("holds", None))
        self.assertEqual(self.verdict(sixteen=0.446), ("unclear", None))
        self.assertEqual(self.verdict(sixteen_blank=0.2), ("not-usable", None))
        self.assertEqual(self.verdict(used=0.88), ("too-few", None))
        self.assertEqual(r.decide(networks()[:-1])["verdict"], "incomplete")

    def test_rule_names_its_numbers(self):
        for text in ("20 sudoku networks", "one sixteenth", "512 fresh", "128", "first 16 ticks", "4, 16 or 64 times", "at least 0.1", "one half", "fewer than 10"):
            self.assertIn(text, r.DECISION_RULE)


@unittest.skipIf(torch is None, "needs PyTorch")
class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.nets = sudoku.Networks([1, 2], channels=8, gain=0.0625)
        self.x, self.y = (torch.from_numpy(a).long() for a in sudoku.make_puzzles(3, 5, "cpu", 1, 8)[:2])

    def test_the_kept_state_and_a_normal_board_are_those_of_the_sudoku_study(self):
        got = r.evaluate(self.nets, self.x, self.y, chunk=5, before=20, after=20)
        want = sudoku.change(self.nets, self.x, self.y, chunk=5, before=20, after=20)
        self.assertEqual(set(got), set(r.CONDITIONS))
        for a, b in zip(got["used"]["old"], want["oldDigits"]):
            self.assertAlmostEqual(a, b, places=6)
        for a, b in zip(got["used"]["printed"], want["shown"]["used"]):
            self.assertAlmostEqual(a, b, places=6)
        for a, b in zip(got["four"]["printed"], want["shown"]["loud"]):
            self.assertAlmostEqual(a, b, places=6)

    def test_run_writes_what_decide_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            for part, seeds in enumerate((r.SEEDS[:10], r.SEEDS[10:])):
                folder = Path(tmp) / "networks" / f"sixteenth-{part}"
                folder.mkdir(parents=True)
                nets = sudoku.Networks(seeds, channels=4, gain=0.0625)
                torch.save({"config": nets.config(), "seeds": list(seeds), "state_dict": nets.state_dict()}, folder / "model-final.pt")
                (folder / "run.json").write_text(json.dumps({"arm": "sixteenth", "status": "completed", "files": {"model-final.pt": heldout.sha256_file(folder / "model-final.pt")}}), encoding="utf-8")
            r.run(Path(tmp) / "networks", Path(tmp) / "out", device="cpu", count=3, before=15, after=15)
            saved = json.loads((Path(tmp) / "out" / "results.json").read_text(encoding="utf-8"))
        self.assertEqual([n["seed"] for n in saved["networks"]], list(r.SEEDS))
        self.assertIn(r.decide(saved["networks"])["verdict"], ("too-few", "not-usable"))


if __name__ == "__main__":
    unittest.main()
