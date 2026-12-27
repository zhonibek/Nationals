import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import answers as a, heldout, reading

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None

COUNT = 60


def made_up(sets, mix):
    """Answers of a network: `mix(old route, new route)` after a change, the right answer from a blank state."""
    out = {}
    for name, (x, y) in sets.items():
        route = (y > 0.5).reshape(len(y), -1)
        now = np.roll(route, -1, 0)
        for t in a.TREATMENTS:
            out[f"{name}_{t}"] = np.packbits(now if t == "blank" else mix(route, now), axis=1)
    return out


class CountTests(unittest.TestCase):
    def setUp(self):
        self.sets = reading.build(COUNT)

    def test_shares(self):
        right, stuck = a.network(made_up(self.sets, lambda old, new: new), self.sets), a.network(made_up(self.sets, lambda old, new: old), self.sets)
        self.assertEqual((right["counted"], right["used"]), (2 * COUNT, {"score": 1.0, "wrong": 0.0, "old": 0.0, "new": 1.0, "other": 0.0}))
        self.assertEqual({k: stuck["used"][k] for k in ("old", "new", "other")}, {"old": 1.0, "new": 0.0, "other": 0.0})
        self.assertGreater(stuck["used"]["wrong"], 5)
        full = a.network(made_up(self.sets, lambda old, new: np.ones_like(new)), self.sets)
        self.assertEqual({k: full["used"][k] for k in ("score", "old", "new", "other")}, {"score": 0.0, "old": 1.0, "new": 1.0, "other": 1.0})

    def test_only_mazes_after_a_solved_one_count(self):
        answers = made_up(self.sets, lambda old, new: new)
        for name, (x, y) in self.sets.items():
            route = (y > 0.5).reshape(len(y), -1)
            blank = np.roll(route, -1, 0)
            blank[4] = ~blank[4]  # maze 5 was not solved, so the change from maze 5 to maze 6 does not count
            used = np.roll(route, -1, 0)
            used[5] = False
            answers[f"{name}_blank"], answers[f"{name}_used"] = np.packbits(blank, axis=1), np.packbits(used, axis=1)
        got = a.network(answers, self.sets)
        self.assertEqual((got["counted"], got["used"]["new"], got["used"]["wrong"]), (2 * COUNT - 2, 1.0, 0.0))

    def decide(self, mix):
        with tempfile.TemporaryDirectory() as tmp:
            folder, networks = Path(tmp), []
            good, bad = made_up(self.sets, lambda old, new: new), made_up(self.sets, mix)
            for group, n in reading.GROUPS.items():
                for k in range(n):
                    name = f"{group}-{k}.npz"
                    np.savez(folder / name, **(bad if group == "layernorm" and k % 2 else good))
                    networks.append({"study": group, "run": f"run-{k:02d}", "seed": 9_520_000 + k if group == "layernorm" else k, "group": group, "answers": name, "sha256": heldout.sha256_file(folder / name)})
            (folder / "record.json").write_text(json.dumps({"countOverride": COUNT, "sets": reading.fingerprints(COUNT), "networks": networks}))
            result = a.decide(folder)
            json.dumps(result)
            (folder / "record.json").write_text(json.dumps({"countOverride": COUNT, "sets": reading.fingerprints(COUNT), "networks": networks[:-1]}))
            self.assertEqual(a.decide(folder)["verdict"], "incomplete")
            return result

    def test_verdicts(self):
        r = self.decide(lambda old, new: old)
        self.assertEqual((r["verdict"], r["fresh"], r["losing"]), ({"old": "holds-on", "new": "mostly-missing"}, 54, 24))  # 30 odd numbers, 6 of them in the look
        r = self.decide(lambda old, new: new & (np.arange(new.shape[1]) % 7 > 0))
        self.assertEqual(r["verdict"], {"old": "lets-go", "new": "mostly-shown"})

    def test_rule_names_its_numbers(self):
        for text in ("185 trained", "512 mazes", "128 ticks", "last 14 ticks", "needs 50", "at least 0.1", "one half", "16 ticks"):
            self.assertIn(text, a.DECISION_RULE)


@unittest.skipIf(torch is None, "needs PyTorch")
class LatticeTests(unittest.TestCase):
    def test_answers(self):
        x, _ = reading.build(4)["read-in"]
        for regulator in ("layernorm", "astro"):
            torch.manual_seed(0)
            model = NeuroglialLattice(LatticeConfig(channels=8, regulator=regulator)).eval()
            with torch.no_grad():
                model.readout.bias += -float(model.readout(torch.ones(1, 8, 12, 12) * 0.2).mean())  # answers of both kinds
            got = a.lattice(model, x, torch.device("cpu"), change=20, after=20)
            with torch.no_grad():
                sound = torch.zeros(4, 8, 6, 12, 12)
                sound[:, :, 0] = model.encode(torch.from_numpy(x))
                new, h = sound.roll(-1, 0), torch.zeros_like(sound)
                s = model.astro.init_state(h) if model.astro is not None else None
                for _ in range(20):
                    h, s = model.tick(h, sound, s)
                for loud, treatment in ((1.0, "used"), (4.0, "loud")):
                    g, r, seen = h, s, []
                    for t in range(20):
                        g, r = model.tick(g, new * (loud if t < 16 else 1.0), r)
                        seen.append(torch.sigmoid(model.readout(g[:, :, -1])[:, 0]))
                    np.testing.assert_array_equal(got[treatment], (torch.stack(seen[-14:]).mean(0) > 0.5).numpy())


if __name__ == "__main__":
    unittest.main()
