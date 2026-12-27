import json
import unittest

import numpy as np

from nglattice import reading, silence

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None

SEEDS = {"layernorm": 9_520_000, "territory": 9_550_000, "astro": 9_530_000, "onecell": 9_560_000}  # the astrocytes of another study get seeds far away


def network(group, k, quiet, wall=0.45, slope=1.0):
    q = quiet + 0.002 * k
    m = {"quiet": q, "belowQuarter": 0.0, "belowTenth": 0.0, "quietByLayer": [q] * 6, "top": 1.0, "wallAdds": wall, "drive": 1.0,
         "loudness": 0.3 + slope * 0.01 * k}
    seed = SEEDS.get(group, 1) + (k if group != "astro" or k < 20 else k + 1000)
    return {"group": group, "seed": seed, "silence": {name: m for name in reading.SETS}}


def entries(quiet=None, wall=None, **kwargs):
    quiet = {"layernorm": 0.3, "territory": 0.7, "astro": 0.7, "onecell": 0.2, **(quiet or {})}
    return [network(g, k, quiet.get(g, 0.3), (wall or {}).get(g, 0.45), **kwargs) for g, n in reading.GROUPS.items() for k in range(n)]


class RuleTests(unittest.TestCase):
    def test_verdicts(self):
        r = silence.decide(entries())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["fresh"], r["secondPlatform"]["verdict"]), ("silence", silence.FRESH, "goes-with-loudness"))
        r = silence.decide(entries(quiet={"territory": 0.3}))
        self.assertEqual((r["verdict"], r["answers"]["pool"]), ("partly", "not-shown"))
        r = silence.decide(entries(wall={"astro": 0.6}))
        self.assertEqual((r["verdict"], r["answers"]["input"]), ("partly", "other-input"))
        r = silence.decide(entries(slope=-1.0))
        self.assertEqual((r["verdict"], r["answers"]["within"], r["secondPlatform"]["verdict"]), ("partly", "not-shown", "not-shown"))
        self.assertEqual(silence.decide(entries(quiet={"astro": 0.1}, wall={"territory": 0.9}, slope=0.0))["verdict"], "no")
        self.assertEqual(silence.decide(entries()[:-1])["verdict"], "incomplete")

    def test_rule_names_its_numbers(self):
        for text in ("128 ticks", "last 14", "below half of the 95th percentile", "54 LayerNorm", "17 with one per territory", "33 original", "18 whose",
                     "between 0.8 and 1.25", "p < 0.01", "p < 0.05"):
            self.assertIn(text, silence.DECISION_RULE)


@unittest.skipIf(torch is None, "needs PyTorch")
class MeasureTests(unittest.TestCase):
    def test_measures(self):
        x, _ = reading.build(4)["read-in"]
        for regulator, territory in (("layernorm", (2, 4, 4)), ("layernorm-territory", (2, 4, 4)), ("astro", (2, 4, 4)), ("astro", (1, 1, 1))):
            torch.manual_seed(0)
            model = NeuroglialLattice(LatticeConfig(channels=8, regulator=regulator, territory=territory))
            m = silence.measure(model, x, torch.device("cpu"), ticks=20)
            with torch.no_grad():
                sound = torch.zeros(4, 8, 6, 12, 12); sound[:, :, 0] = model.encode(torch.from_numpy(x))
                h, s, seen, loud = torch.zeros_like(sound), None, [], []
                s = model.astro.init_state(h) if model.astro is not None else None
                w = model.encode.weight[:, 0, 0, 0]; step = (w - w.mean()).pow(2).mean().sqrt()
                for t in range(20):
                    d = (model.neighbours(h) + sound)[:, :, 0]; d = (d - d.mean(1, keepdim=True)).pow(2).mean().sqrt()
                    h, s = model.tick(h, sound, s)
                    if t >= 6:
                        seen.append(h.pow(2).mean(1).sqrt()); loud.append(float(step / d))
                a = torch.stack(seen).mean(0).numpy()
            top = np.quantile(a.astype(float), 0.95)
            self.assertAlmostEqual(m["quiet"], float((a < 0.5 * top).mean()), places=3)
            self.assertAlmostEqual(m["loudness"], float(np.mean(loud)), places=4)
            self.assertAlmostEqual(m["wallAdds"], float(step), places=5)
            self.assertAlmostEqual(float(np.mean(m["quietByLayer"])), m["quiet"], places=6)
            self.assertLessEqual(m["belowTenth"], m["belowQuarter"])


if __name__ == "__main__":
    unittest.main()
