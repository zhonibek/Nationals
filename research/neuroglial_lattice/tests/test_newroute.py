import unittest

import numpy as np

from nglattice import newroute as r

try:
    import torch

    from nglattice.recursive import Recursive, Shape

    from test_published import NetworkTests as Published
except ImportError:
    torch = None


def shown(old, other, n=200):
    """Records of a network that solved three quarters of its old mazes; in the others the numbers say the opposite."""
    before = np.arange(n) % 4 != 0
    out = {"before": before, **{f"{k}_cells": np.full(n, 9) for k in ("old", "new", "other", "walls")}}
    noise = 0.01 * (np.arange(n) % 5)
    for start in r.STARTS:
        for t in r.READ_AT:
            out |= {f"{start}_solved_{t}": before, f"{start}_old_{t}": np.where(before, old + noise, 1 - old), f"{start}_new_{t}": noise, f"{start}_other_{t}": np.where(before, other, 1.0),
                    f"{start}_walls_{t}": np.ones(n)}
    out["old_cells"][1] = 0  # no old cell: the share says nothing and must not count
    for start in r.STARTS:
        for t in r.READ_AT:
            out[f"{start}_old_{t}"][1] = 1 - old
    return out


class RuleTests(unittest.TestCase):
    def test_verdicts(self):
        j = r.judge(shown(0.8, 0.1))
        self.assertEqual((j["verdict"], j["trace"], j["mazes"], j["old"]["n"]), ("holds-on", "trace", 150, 149))
        self.assertAlmostEqual(j["old"]["mean"], 0.82, places=2)
        j = r.judge(shown(0.1, 0.15))
        self.assertEqual((j["verdict"], j["trace"]), ("lets-go", "no-trace"))
        self.assertEqual(r.judge(shown(0.48, 0.1))["verdict"], "unclear")

    def test_rule_names_its_numbers(self):
        for text in ("256 mazes", "16 steps", "minus 2 s.e.", "above one half", "four times"):
            self.assertIn(text, r.DECISION_RULE)


@unittest.skipIf(torch is None, "needs PyTorch")
class NetworkTests(unittest.TestCase):
    def test_what_is_recorded(self):
        net = Recursive(Published().weights(levels=("H_level", "L_level"), layers=4, vocabulary=6), Shape(1, 2), 81, torch.device("cpu"))
        self.assertEqual(net.prefix, 1)
        rng = np.random.default_rng(0)
        boards = rng.integers(1, 3, (5, 81)).astype(np.uint8)
        solutions = np.where((boards == 2) & (rng.random((5, 81)) < 0.5), 5, boards).astype(np.uint8)
        with torch.no_grad():
            got = r.evaluate(net, boards, solutions, 2)
            self.assertEqual({len(v) for v in got.values()}, {5})
            x = torch.from_numpy(boards).long()
            state = net.blank(1)
            for _ in range(r.STEPS):
                state = net.step(state, net.embed(x[4:5]))
            for _ in range(4):
                state = net.step(state, net.embed(x[:1]))  # the new maze of the last one is the first
            a = net.answer(state)[0].numpy()
            was, now, new = solutions[4] == 5, solutions[0] == 5, boards[0]
            for key, mask, token in (("old", was & ~now & (new == 2), 5), ("new", now & ~was, 5), ("other", ~was & ~now & (new == 2), 5), ("walls", new == 1, 1)):
                self.assertEqual(int(got[f"{key}_cells"][4]), int(mask.sum()))
                self.assertAlmostEqual(float(got[f"kept_{key}_4"][4]), float((a == token)[mask].mean()), places=5)
            self.assertFalse(np.allclose(got["kept_old_1"], got["loud_old_1"]) and np.allclose(got["kept_walls_1"], got["loud_walls_1"]))


if __name__ == "__main__":
    unittest.main()
