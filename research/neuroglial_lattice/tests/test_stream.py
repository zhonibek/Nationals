import json
import unittest

import numpy as np

from nglattice import reading, stream

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None


def networks(level, slope=0.0, spread=0.02):
    out = []
    for g in stream.GROUPS:
        for k in range(reading.GROUPS[g]):
            base = (level if g == "layernorm" else 0.93) + spread * ((k % 5) - 2) / 2
            scores = [0.95, base] + [base + (slope * (0.8 + 0.1 * (k % 5)) if g == "layernorm" else 0.0)] * 6
            out.append({"group": g, "seed": 9_520_000 + k if g == "layernorm" else k, "scores": {name: scores for name in reading.SETS}})
    return out


class RuleTests(unittest.TestCase):
    def test_verdicts(self):
        r = stream.decide(networks(0.4))
        json.dumps(r)
        self.assertEqual((r["verdict"], r["primary"]["n"], r["pool"]["verdict"], r["others"]["astro"]["verdict"]), ("stays", 54, "helps", "stays"))
        self.assertEqual([round(p["mean"], 2) for p in r["places"]["fresh"]][:3], [0.95, 0.4, 0.4])
        self.assertEqual(stream.decide(networks(0.4, slope=-0.2))["verdict"], "gets-worse")
        self.assertEqual(stream.decide(networks(0.4, slope=0.2))["verdict"], "recovers")
        self.assertEqual(stream.decide(networks(0.93))["pool"]["verdict"], "not-shown")
        self.assertEqual(stream.decide(networks(0.4)[:-1])["verdict"], "incomplete")

    def test_rule_names_its_numbers(self):
        for text in ("60 LayerNorm", "the 20 with one", "35 original", "256 in and 256 long", "eight", "128 ticks", "last 14 ticks", "within 0.05", "p < 0.05", "mazes 3 to 8"):
            self.assertIn(text, stream.DECISION_RULE)


@unittest.skipIf(torch is None, "needs PyTorch")
class LatticeTests(unittest.TestCase):
    def test_play(self):
        x, _ = reading.build(4)["read-in"]
        for regulator in ("layernorm", "astro"):
            torch.manual_seed(0)
            model = NeuroglialLattice(LatticeConfig(channels=8, regulator=regulator)).eval()
            with torch.no_grad():
                model.readout.bias += -float(model.readout(torch.ones(1, 8, 12, 12) * 0.2).mean())
            got = stream.play(model, x, torch.device("cpu"), length=3, ticks=16)
            with torch.no_grad():
                sound = torch.zeros(4, 8, 6, 12, 12)
                sound[:, :, 0] = model.encode(torch.from_numpy(x))
                h = torch.zeros_like(sound)[:1]  # stream 3: maze 3, then the first two
                s = model.astro.init_state(h) if model.astro is not None else None
                for place, maze in enumerate((3, 0, 1)):
                    seen = []
                    for _ in range(16):
                        h, s = model.tick(h, sound[maze:maze + 1], s)
                        seen.append(torch.sigmoid(model.readout(h[:, :, -1])[:, 0]))
                    np.testing.assert_array_equal(got[place][3], (torch.stack(seen[-14:]).mean(0) > 0.5)[0].numpy())


if __name__ == "__main__":
    unittest.main()
