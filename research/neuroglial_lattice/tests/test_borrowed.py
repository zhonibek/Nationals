import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import borrowed

try:
    import torch

    from nglattice.dtnet import DTConfig, DTRecall, config_from_dict
    from nglattice.model import parameter_count
except ImportError:
    torch = None


def network(arm, k, blank=0.9, lost=0.5, loudness=0.3, loud=0.9, shaken=0.1):
    lost = min(max(lost + 0.01 * (k % 5 - 2), 0.0), blank)
    s = {"scores": {"blank": blank, "used": blank - lost, "loud": blank - lost + loud * lost, "shaken": blank - lost + shaken * lost}, "loudness": loudness + 0.003 * k, "quiet": 0.4, "wallAdds": 0.5}
    return {"arm": arm, "run": f"run-{k:02d}", "seed": k, "sets": {name: s for name in borrowed.SETS}}


def study(cell=None, map=None):
    return [network("cell", k, **(cell or {})) for k in range(10)] + [network("map", k, **{"lost": 0.03, "loudness": 0.6, **(map or {})}) for k in range(10)]


class RuleTests(unittest.TestCase):
    def test_verdicts(self):
        r = borrowed.decide(study())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["cell"]["verdict"], r["map"]["verdict"], r["loudness"]["side"], r["sound"]["verdict"], r["sign"]["verdict"]),
                         ("as-in-ours", "fails", "helps", "higher", "heard", "goes-with-the-score"))
        self.assertEqual(borrowed.decide(study(map={"lost": 0.5}))["verdict"], "failure-only")
        r = borrowed.decide(study(cell={"lost": 0.03}))
        self.assertEqual((r["verdict"], r["sound"]["verdict"]), ("no-failure", "too-few"))
        self.assertEqual(borrowed.decide(study(cell={"lost": 0.1}))["verdict"], "open")
        self.assertEqual(borrowed.decide(study(cell={"blank": 0.4, "lost": 0.3}))["verdict"], "cannot-solve")
        r = borrowed.decide(study(cell={"lost": 0.3}, map={"lost": 0.7}))
        self.assertEqual((r["verdict"], r["map"]["verdict"]), ("failure-only", "worse"))
        self.assertEqual(borrowed.decide(study(cell={"loud": 0.2}))["sound"]["verdict"], "not-heard")
        self.assertEqual(borrowed.decide(study()[1:])["verdict"], "incomplete")

    def test_an_arm_that_its_pilot_stopped(self):
        self.assertEqual(borrowed.decide([], {"cell": "cannot-solve"})["verdict"], "cannot-solve")
        r = borrowed.decide(study()[:10], {"map": "cannot-solve"})
        json.dumps(r)
        self.assertEqual((r["verdict"], r["map"]["verdict"]), ("failure-only", "not-shown"))

    def test_pilot(self):
        with tempfile.TemporaryDirectory() as folder:
            for k, (at_t, at_4t) in enumerate(((0.99, 0.4), (0.95, 0.8))):
                run = Path(folder) / f"fit-{k}/models/borrowed-cell/run-{k:02d}"
                run.mkdir(parents=True)
                split = lambda t, f: {"exact": {"T": t, "2T": f, "4T": f}}
                (run / "run.json").write_text(json.dumps({"status": "completed", "final": {"splits": {"in": split(at_t, at_4t), "long": split(0.5, at_4t)}}}), encoding="utf-8")
            self.assertEqual(borrowed.pilot(Path(folder), "cell")["verdict"], "goes-on")
            (Path(folder) / "fit-1/models/borrowed-cell/run-01/run.json").write_text((Path(folder) / "fit-0/models/borrowed-cell/run-00/run.json").read_text(encoding="utf-8"), encoding="utf-8")
            self.assertEqual(borrowed.pilot(Path(folder), "cell")["verdict"], "cannot-solve")
            with self.assertRaises(ValueError):
                borrowed.pilot(Path(folder), "map")

    def test_rule_names_its_numbers(self):
        for text in ("width 128", "10,000 steps", "weight 0.01", "10 fresh seeds", "512 fresh 5x5", "last 14", "nine tenths", "above 0.1", "fewer than 5", "2 pooled s.e.", "p < 0.05", "p < 0.01", "0.9 in the first and 0.5 in the second"):
            self.assertIn(text, borrowed.DECISION_RULE)


@unittest.skipIf(torch is None, "needs PyTorch")
class NetworkTests(unittest.TestCase):
    def test_one_added_line(self):
        """The arms differ from the reference by the normalization alone: its scale and shift are the only new weights, and the seed gives the others."""
        self.assertEqual(parameter_count(DTRecall(DTConfig(norm="cell"))), 783_432 + 2 * 128)
        nets = {}
        for norm in ("none", "cell", "map"):
            torch.manual_seed(5)
            nets[norm] = DTRecall(DTConfig(width=8, norm=norm))
        plain = nets["none"].state_dict()
        for norm in ("cell", "map"):
            state = nets[norm].state_dict()
            self.assertEqual(set(state) - set(plain), {"recur_norm.weight", "recur_norm.bias"})
            self.assertTrue(all(torch.equal(state[k], v) for k, v in plain.items()))
        self.assertEqual(config_from_dict({"arch": "dt-recall", "in_channels": 3, "width": 8, "blocks": 2}), DTConfig(width=8))  # the records from before
        with self.assertRaises(ValueError):
            DTRecall(DTConfig(norm="batch"))

    def test_what_is_normalized_together(self):
        d = torch.randn(2, 8, 5, 5) * torch.rand(2, 1, 5, 5) * 9 + 3
        for norm, over in (("cell", (1,)), ("map", (1, 2, 3))):
            torch.manual_seed(5)
            net = DTRecall(DTConfig(width=8, norm=norm))
            out = net.recur_norm(d)
            self.assertLess(float(out.mean(over).abs().max()), 1e-5)
            self.assertLess(float((out.pow(2).mean(over) - 1).abs().max()), 1e-3)
        spread = out.pow(2).mean(1)  # with one variance for the map the cells keep their differences
        self.assertGreater(float(spread.max() / spread.min()), 5)

    def test_step_is_the_tick_of_forward(self):
        x = torch.rand(2, 3, 6, 6).round()
        for norm in ("none", "cell", "map"):
            torch.manual_seed(5)
            net = DTRecall(DTConfig(width=8, norm=norm))
            with torch.no_grad():
                h = net.projection(x)
                for _ in range(3):
                    h = net.step(h, x)
                self.assertTrue(torch.allclose(net.head(h), net(x, 3)[0][3], atol=1e-6))

    def test_training_code_takes_the_arms(self):
        """One step with the recipe of the reference networks; the new weights learn at the rate of the recurrent layers."""
        from argparse import Namespace

        from nglattice import train

        args = Namespace(recipe="dt", lr=1e-3, ticks=32, steps=10_000, channels=32, depth=6)
        x, y = (torch.from_numpy(a[:2]) for a in borrowed.build(2)["borrowed-in"])
        for arm, (_, variant, _) in borrowed.ARMS.items():
            config = train.build_config(variant, args)
            self.assertEqual((config.width, config.norm), (128, arm))
            torch.manual_seed(5)
            net = train.build_model(DTConfig(width=8, norm=arm))
            optimizer, schedule = train.make_optimizer(net, args)
            schedule(5_000)
            slow = {id(p) for p in optimizer.param_groups[0]["params"]}
            self.assertTrue(all(id(p) in slow for p in net.recur_norm.parameters()))
            self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1e-3 / 32)
            before = net.recur_norm.weight.detach().clone()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x, 6, no_grad_ticks=2)[0][6][:, 0], y.float())
            loss.backward()
            optimizer.step()
            self.assertFalse(torch.equal(before, net.recur_norm.weight))

    def test_measures(self):
        x, y = borrowed.build(4)["borrowed-in"]
        for norm in ("cell", "map"):
            torch.manual_seed(5)
            net = DTRecall(DTConfig(width=8, norm=norm))
            m = borrowed.evaluate(net, x, y, torch.device("cpu"), ticks=20)
            json.dumps(m)
            self.assertEqual(set(m["scores"]), set(borrowed.STARTS))
            # what one opened wall adds, counted from two mazes that differ in one wall
            a = torch.from_numpy(x[:1]).clone()
            wall = (a[0, 0] == 0).nonzero()[0].tolist()
            b = a.clone(); b[0, 0, wall[0], wall[1]] = 1.0
            with torch.no_grad():
                zero = torch.zeros(1, 8, 12, 12)
                diff = (net.recur[0](torch.cat([zero, b], 1)) - net.recur[0](torch.cat([zero, a], 1)))[0, :, wall[0], wall[1]]
            self.assertAlmostEqual(m["wallAdds"], float((diff - diff.mean()).pow(2).mean().sqrt()), places=5)
            self.assertTrue(0 <= m["quiet"] <= 1 and m["loudness"] > 0)


if __name__ == "__main__":
    unittest.main()
