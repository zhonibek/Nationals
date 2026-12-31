import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import further as fu
from nglattice import listening, reading

try:
    import torch
    import torch.nn.functional as F

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None


def entry(k, asked=0.9, small=0.3, on=0.1, blank=0.95, longer=5.0, louder=0.1, price=0.0):
    """Scores on the next maze after each arm; before it is 0.1."""
    wobble = 0.03 * (k % 3 - 1)
    after = lambda nxt, b=blank, l=12.0, d=0.3: {"blank": b, "next": nxt + wobble, "loudness": d + wobble / 10, "listening": l + wobble}
    arm = lambda a: {"status": "completed", "after": a, "course": {str(s): {"blank": 0.9, "next": 0.1, "loudness": 0.3} for s in fu.COURSE}}
    return {"seed": fu.NETWORKS[k], "growth": 3.4, "before": {"blank": 0.95, "next": 0.1, "loudness": 0.3, "listening": 12.0},
            "arms": {"on": arm(after(on)), "asked": arm(after(asked, blank - price, 12.0 + longer, 0.3 + louder)), "small": arm(after(small, blank - price))}}


def study(**options):
    return [entry(k, **options) for k in range(10)]


class RuleTests(unittest.TestCase):
    def test_verdicts(self):
        r = fu.verdict(study())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["small"]["verdict"], r["control"]["verdict"], r["how"], r["price"]["verdict"]), ("repairs", "helps", "stays", {"listening": "listens-longer", "loudness": "louder"}, "no-cost-shown"))
        self.assertAlmostEqual(r["restored"]["mean"], 0.8 / 0.85, delta=0.01)
        self.assertEqual(fu.verdict(study(asked=0.4))["verdict"], "helps")
        self.assertEqual(fu.verdict(study(asked=0.1))["verdict"], "not-shown")
        self.assertEqual(fu.verdict(study(blank=0.4))["verdict"], "cannot-solve")
        self.assertEqual(fu.verdict(study(small=0.95))["small"]["verdict"], "repairs")
        self.assertEqual(fu.verdict(study(on=0.5))["control"]["verdict"], "moves")
        self.assertEqual(fu.verdict(study(on=0.3125))["control"]["verdict"], "unclear")
        self.assertEqual(fu.verdict(study(price=0.05))["price"]["verdict"], "costs")
        self.assertEqual(fu.verdict(study(longer=0.0, louder=0.0))["how"], {"listening": "not-shown", "loudness": "not-shown"})
        self.assertEqual(fu.verdict(study()[1:])["verdict"], "incomplete")
        broken = study()
        broken[3]["arms"]["asked"]["status"] = "diverged"
        self.assertEqual(fu.verdict(broken)["verdict"], "incomplete")

    def test_the_networks_are_the_first_ten_of_the_rule(self):
        folder = Path("runs/reading/out")
        if not folder.exists():
            self.skipTest("the records are not on this computer")
        mean = lambda e, k: np.mean([s["scores"][k] for s in e["reading"].values()])
        entries = [e for e in (json.loads(p.read_text(encoding="utf-8")) for p in folder.rglob("run-*.json")) if e["group"] == "layernorm" and e["seed"] not in reading.LOOKED and mean(e, "blank") >= 0.9 and mean(e, "blank") - mean(e, "used") >= 0.5]
        self.assertEqual((len(entries), tuple(sorted(e["seed"] for e in entries)[:10])), (26, fu.NETWORKS))

    def test_the_rule_names_its_numbers(self):
        for text in ("Ten trained networks", "first ten", "of the 26", "at least 0.9 of the mazes", "at least one half after", "1,000 more steps", "64 mazes of 5x5 rooms with paths of 2 to 24", "T = 32", "learning rate 0.001", "clipping at 1", "probability one half", "512 fresh mazes (256 with", "averaged over 14 ticks",
                     "above one half", "fewer than 7 of the 10", "below one quarter", "0, 250 and 500 steps on 128 other", "five parts"):
            self.assertIn(text, fu.DECISION_RULE)
        self.assertEqual((len(fu.NETWORKS), fu.PART, fu.STEPS, fu.BATCH, fu.T, fu.LEARNING_RATE, fu.CLIP, fu.USED, fu.COURSE, fu.HALF, fu.STILL, fu.ABLE), (10, 2, 1000, 64, 32, 1e-3, 1.0, 0.5, (0, 250, 500), 0.5, 0.25, 0.5))
        self.assertEqual(sum(v[4] for v in fu.SETS.values()), 512)

    def test_fresh_mazes(self):
        new = [v[0] for m in (fu.SETS, fu.SMALL_SETS, fu.LISTEN) for v in m.values()] + [fu.STREAM]
        old = {v[0] for m in (listening.MAZES, listening.AFTER, listening.BOARDS, listening.BOARDS_AFTER, reading.SETS) for v in m.values()}
        self.assertEqual(len(new), len(set(new)))
        self.assertFalse(set(new) & old)
        a, b = fu.stream(7, 2, 3), fu.stream(7, 2, 3)
        self.assertTrue(all(np.array_equal(u, v) for p, q in zip(a, b) for u, v in zip(p, q)))
        self.assertFalse(np.array_equal(a[0][0], fu.stream(8, 2, 3)[0][0]))

    def test_command_line_on_a_whole_study(self):
        with tempfile.TemporaryDirectory() as folder:
            for part in range(5):
                (Path(folder) / str(part)).mkdir()
                (Path(folder) / str(part) / "measures.json").write_text(json.dumps({"rule": fu.DECISION_RULE, "sets": fu.fingerprints(2), "countOverride": 2, "entries": study()[part * 2:part * 2 + 2]}), encoding="utf-8")
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(fu.main(["decide", folder]), 0)
            self.assertEqual(json.loads(said.getvalue()), {"asked": "repairs", "small": "helps", "on": "stays", "how": {"listening": "listens-longer", "loudness": "louder"}})


@unittest.skipIf(torch is None, "needs PyTorch")
class FitTests(unittest.TestCase):
    """A few steps with tiny batches, to see that the steps are the right ones. Nothing is learned here."""
    CPU = torch.device("cpu") if torch else None

    def model(self, seed=3):
        torch.manual_seed(seed)
        return NeuroglialLattice(LatticeConfig(channels=8, regulator="layernorm"))

    def test_a_smaller_recurrent_signal_is_a_louder_maze(self):
        """With LayerNorm only the sizes against each other count."""
        x = torch.from_numpy(fu.stream(1, 1, 3)[0][0])
        a, b = self.model(), self.model()
        fu.shrink(a, 2.5)
        with torch.no_grad():
            sound = b.encode(x).unsqueeze(2)
            sound = torch.cat([sound, sound.new_zeros(3, 8, 5, *x.shape[-2:])], 2)
            h = torch.randn(3, 8, 6, 12, 12).relu()
            self.assertTrue(torch.allclose(a.tick(h, sound, None)[0], b.tick(h, sound * 2.5, None)[0], atol=1e-2))  # up to the small constant in LayerNorm

    def test_growth(self):
        model = self.model(seed=5)
        self.assertAlmostEqual(fu.growth(model, 5), 1.0, places=5)
        with torch.no_grad():
            model.neighbours.weight.mul_(3)
        self.assertAlmostEqual(fu.growth(model, 5), 3.0, places=5)

    def test_a_step_is_that_of_the_first_training(self):
        mazes = fu.stream(1, 2, 3)
        ours, theirs = self.model(), self.model()
        fu.train(ours, "on", mazes, self.CPU, 1)
        optimizer = torch.optim.AdamW(theirs.parameters(), lr=1e-3, weight_decay=0.0)
        for x, y in mazes:
            loss = F.binary_cross_entropy_with_logits(theirs(torch.from_numpy(x), 32)[0][32][:, 0], torch.from_numpy(y))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(theirs.parameters(), 1.0)
            optimizer.step()
        self.assertTrue(all(torch.allclose(a, b, atol=1e-6) for a, b in zip(ours.parameters(), theirs.parameters())))

    def test_asked_starts_from_used_states_half_of_the_time(self):
        begins, model = [], self.model()
        forward = model.forward
        model.forward = lambda x, ticks, start=None, **k: (begins.append(start is not None), forward(x, ticks, start=start, **k))[1]
        fu.train(model, "asked", fu.stream(1, 12, 1), self.CPU, 1)
        self.assertFalse(begins[0])  # there is no state yet
        self.assertTrue(2 <= sum(begins) <= 10)
        begins.clear()
        fu.train(model, "on", fu.stream(1, 3, 1), self.CPU, 1)
        self.assertEqual(sum(begins), 0)

    def test_whole_part_on_the_real_networks(self):
        """One part with the real networks, two steps, two mazes. No result is looked at."""
        folder = Path("runs/reading/parts")
        if not folder.exists():
            self.skipTest("the packets are not on this computer")
        with tempfile.TemporaryDirectory() as scratch:
            fu.go(3, folder, Path(scratch) / "3", device="cpu", count=2, steps=2, batch=2, ticks=32)
            found = json.loads((Path(scratch) / "3" / "measures.json").read_text(encoding="utf-8"))
            self.assertEqual([e["seed"] for e in found["entries"]], [9_510_001, 9_510_003])
            self.assertEqual(len(list((Path(scratch) / "3").glob("*.pt"))), 6)
            for e in found["entries"]:
                self.assertTrue(2 < e["growth"] < 6)
                self.assertEqual({a: v["status"] for a, v in e["arms"].items()}, {a: "completed" for a in fu.ARMS})
            saved = torch.load(Path(scratch) / "3" / "9510001-asked.pt", map_location="cpu", weights_only=True)
            self.assertEqual((saved["arm"], saved["steps"]), ("asked", 2))


if __name__ == "__main__":
    unittest.main()
