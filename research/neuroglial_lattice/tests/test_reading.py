import json
import unittest
from pathlib import Path

import numpy as np

from nglattice import reading

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None

NAMES = {"layernorm": [("astro-confirm-a", 60, reading.LAYERNORM)], "progressive": [("cause-progressive", 20, reading.LAYERNORM)],
         "layernorm-mi300x": [("pilot", 5, reading.LAYERNORM), ("damping", 10, reading.LAYERNORM)],
         "territory": [("cause-territory", 20, reading.TERRITORY)], "astro": [("astro-rhythm", 20, reading.ASTRO), ("platform-t4", 15, reading.ASTRO)],
         "onecell": [("onecell", 20, reading.ONECELL)], "astro-mi300x": [("pilot", 5, reading.ASTRO), ("damping", 10, reading.ASTRO)]}
BASE = {"blank": 0.98, "bottom": 0.95, "upper": 0.2, "loud": 0.9, "shaken": 0.2, "loud2": 0.5, "loud8": 0.95}


def networks(group, loud=0.3, slope=1.0, **scores):
    """`used` runs from 0 to 0.6 over the group and loudness follows it with the given slope."""
    out, n = [], reading.GROUPS[group]
    first = {"layernorm": 9_520_000}.get(group, 1)
    names = [(study, variant) for study, count, variant in NAMES[group] for _ in range(count)]
    for k, (study, variant) in enumerate(names):
        used = 0.6 * k / n
        values = {**BASE, "used": used, **{t: v(used) if callable(v) else v for t, v in scores.items()}}
        reads = {"scores": values, "loudness": loud + slope * 0.1 * used + 0.001 * (k * 7 % 5), "readIn": 0.5, "changedWalls": 10}
        out.append({"study": study, "run": f"run-{k:02d}", "variant": variant, "seed": first + k, "group": group, "status": "evaluated",
                    "reading": {name: reads for name in reading.SETS}})
    return out


def entries(**layernorm):
    """All groups; `layernorm` changes the scores of the T4 LayerNorm networks, `slope` how loudness follows the used score."""
    out = []
    for group in reading.GROUPS:
        loud = {"territory": 0.8, "astro": 0.8, "onecell": 0.1}.get(group, 0.3)
        extra = dict(layernorm) if group == "layernorm" else {}
        got = networks(group, loud, extra.pop("slope", 1.0))
        for e in got:
            for t, v in extra.items():
                for k in reading.SETS:
                    e["reading"][k] = {**e["reading"][k], "scores": {**e["reading"][k]["scores"], t: v}}
        out += got
    return out


class RuleTests(unittest.TestCase):
    def decide(self, **layernorm):
        r = reading.decide(entries(**layernorm))
        json.dumps(r)
        return r

    def test_the_expected_case(self):
        r = self.decide()
        self.assertEqual((r["verdict"], r["place"]["verdict"], r["sound"]["verdict"], r["warning"]["verdict"]), ("not-read-in", "bottom", "heard", "warns"))
        self.assertEqual((r["pool"]["verdict"], r["secondPlatform"]["verdict"], r["fresh"]), ("pool-sets-it", "warns", 54))

    def test_places(self):
        self.assertEqual(self.decide(upper=0.95)["place"]["verdict"], "everywhere")
        self.assertEqual(self.decide(upper=0.95, bottom=0.2)["place"]["verdict"], "upper")
        self.assertEqual(self.decide(upper=0.95)["verdict"], "partly")

    def test_sounds(self):
        self.assertEqual(self.decide(shaken=0.95)["sound"]["verdict"], "shaking")
        self.assertEqual(self.decide(loud=0.2)["sound"]["verdict"], "not-heard")
        self.assertEqual(self.decide(loud=0.2, bottom=0.2, slope=-1.0)["verdict"], "no")

    def test_the_sign_must_be_positive(self):
        self.assertEqual(self.decide(slope=-1.0)["warning"]["verdict"], "no-warning")
        self.assertEqual(self.decide(slope=0.0)["warning"]["verdict"], "no-warning")

    def test_too_few_and_incomplete(self):
        self.assertEqual(self.decide(blank=0.0)["verdict"], "too-few")
        for k in (0, 70, -1):
            e = entries()
            del e[k]
            self.assertEqual(reading.decide(e)["verdict"], "incomplete")

    def test_restored_share(self):
        e = networks("layernorm")[0]
        self.assertAlmostEqual(reading.loss(e), 0.98)
        self.assertAlmostEqual(reading.restored([e], "bottom")["mean"], 0.95 / 0.98)

    def test_spearman(self):
        a = np.arange(20.0)
        self.assertAlmostEqual(reading.spearman(a, a ** 3)["r"], 1.0)
        self.assertAlmostEqual(reading.spearman(a, -a, 1000)["p"], 1 / 1001)
        self.assertEqual(reading.ranks([3, 1, 3]).tolist(), [1.5, 0.0, 1.5])
        rng = np.random.default_rng(1)
        self.assertGreater(reading.spearman(rng.random(54), rng.random(54), 2000)["p"], 0.01)

    def test_who_belongs(self):
        for group, names in NAMES.items():
            for study, _, variant in names:
                self.assertEqual(reading.group_of(study, variant, 0.01 if group == "progressive" else 0.0), group)
        for other in (("progressive", reading.LAYERNORM, 0.01), ("astro-tuning-b", "leaky-astro-t2-244", 0.0), ("h1-7x7", reading.ASTRO, 0.0)):
            self.assertIsNone(reading.group_of(*other))


class MazeTests(unittest.TestCase):
    def test_mazes_are_fixed_and_new(self):
        a, b = reading.build(8), reading.build(8)
        self.assertTrue(all(np.array_equal(a[k][0], b[k][0]) for k in reading.SETS))
        source = Path(reading.__file__).parent
        for seed, *_ in reading.SETS.values():
            self.assertEqual([p.name for p in source.glob("*.py") if f"{seed:_}" in p.read_text(encoding="utf-8")], ["reading.py"])


@unittest.skipIf(torch is None, "PyTorch is not installed")
class RunTests(unittest.TestCase):
    def test_treatments_match_runs_written_out(self):
        torch.manual_seed(3)
        x, y = reading.build(6)["read-in"]
        tx, ty = torch.from_numpy(x), torch.from_numpy(y) > 0.5
        for settings in ({"regulator": "layernorm"}, {"regulator": "astro"}, {"regulator": "layernorm-territory"}):
            net = NeuroglialLattice(LatticeConfig(channels=8, depth=4, **settings))
            with torch.no_grad():
                net.readout.bias.fill_(-0.2)
            got = reading.evaluate(net, x, y, torch.device("cpu"), change=20, after=40)
            enc = lambda m: torch.cat([net.encode(m).unsqueeze(2), torch.zeros(6, 8, 3, 12, 12)], 2)
            with torch.no_grad():
                def play(h, s, inputs):
                    probs, trace = [], []
                    for u in inputs:
                        trace.append((net.neighbours(h) + u)[:, :, 0])
                        h, s = net.tick(h, u, s)
                        probs.append(torch.sigmoid(net.readout(h[:, :, -1])[:, 0]))
                    return h, s, torch.stack(probs[-14:]).mean(0) > 0.5, trace
                z = torch.zeros(6, 8, 4, 12, 12)
                s0 = net.astro.init_state(z) if net.astro is not None else None
                old, new, third = enc(tx), enc(tx.roll(-1, 0)), enc(tx.roll(-2, 0))
                h, s, _, trace = play(z, s0, [old] * 20)
                solved = lambda h, s, inputs: float((play(h, s, inputs)[2] == ty.roll(-1, 0)).flatten(1).all(1).double().mean())
                low, high = h.clone(), h.clone()
                low[:, :, :2], high[:, :, 2:] = 0, 0
                want = {"blank": solved(z, s0, [new] * 40), "used": solved(h, s, [new] * 40), "bottom": solved(low, s, [new] * 40), "upper": solved(high, s, [new] * 40),
                        "loud": solved(h, s, [new * 4] * 16 + [new] * 24), "shaken": solved(h, s, [third * 4] * 16 + [new] * 24),
                        "loud2": solved(h, s, [new * 2] * 16 + [new] * 24), "loud8": solved(h, s, [new * 8] * 16 + [new] * 24)}
                self.assertEqual(got["scores"], want)
                w = net.encode.weight[:, 0, 0, 0]
                step = (w - w.mean()).pow(2).mean().sqrt()
                ratios = [float(step / (d - d.mean(1, keepdim=True)).pow(2).mean().sqrt()) for d in trace[-14:]]
                self.assertAlmostEqual(got["loudness"], sum(ratios) / 14, places=5)
            self.assertEqual(got["changedWalls"], int(((tx[:, 0] > 0.5) != (tx.roll(-1, 0)[:, 0] > 0.5)).sum()))


if __name__ == "__main__":
    unittest.main()
