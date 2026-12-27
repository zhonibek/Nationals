import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import heldout, oldanswer as o

try:
    import torch

    from nglattice.recursive import Recursive, Shape

    from test_published import NetworkTests as Published
except ImportError:
    torch = None


def shown(old, kept, scrambled, usual=0.9, n=200):
    """Records of a network that solved three quarters of its old puzzles; in the others the numbers say the opposite."""
    before = np.arange(n) % 4 != 0
    row = lambda share: np.where(before, (np.arange(n) * 7919 % n) / n < share, share < 0.5)
    out = {"before": before}
    for start, solved in (("usual", usual), ("kept", kept), ("scrambled", scrambled)):
        for t in o.READ_AT:
            out |= {f"{start}_solved_{t}": row(solved), f"{start}_old_{t}": np.where(before, old + 0.01 * (np.arange(n) % 5), 1 - old), f"{start}_new_{t}": np.full(n, 0.1), f"{start}_printed_{t}": np.full(n, 0.2)}
    return out


class RuleTests(unittest.TestCase):
    def test_one_network(self):
        j = o.judge(shown(0.8, 0.0, 0.85))
        self.assertEqual((j["verdict"], j["scrambled"]["verdict"], j["puzzles"]), ("holds-on", "sense-matters", 150))
        self.assertAlmostEqual(j["old"]["mean"], 0.82, places=2)
        j = o.judge(shown(0.2, 0.0, 0.05))
        self.assertEqual((j["verdict"], j["scrambled"]["verdict"]), ("lets-go", "any-state-holds"))
        self.assertEqual(o.judge(shown(0.8, 0.0, 0.45))["scrambled"]["verdict"], "unclear")

    def test_all_networks(self):
        with tempfile.TemporaryDirectory() as tmp:
            def write(name, records):
                folder = Path(tmp) / name
                folder.mkdir(exist_ok=True)
                np.savez_compressed(folder / "shown.npz", **records)
                (folder / "record.json").write_text(json.dumps({"network": name, "files": {"shown.npz": heldout.sha256_file(folder / "shown.npz")}}))
            for k, name in enumerate(o.NETWORKS):
                write(name, shown(0.8 if k < 6 else 0.2, 0.0, 0.8))
            self.assertEqual((len(o.NETWORKS), o.decide(Path(tmp))["verdict"]), (8, "old-answer"))
            write(o.NETWORKS[0], shown(0.2, 0.0, 0.8))
            self.assertEqual(o.decide(Path(tmp))["verdict"], "mixed")
            for name in o.NETWORKS[1:4]:
                write(name, shown(0.2, 0.0, 0.8))
            self.assertEqual(o.decide(Path(tmp))["verdict"], "not-old-answer")
            (Path(tmp) / o.NETWORKS[0] / "record.json").unlink()
            self.assertEqual(o.decide(Path(tmp))["verdict"], "incomplete")

    def test_rule_names_its_numbers(self):
        for text in ("512 sudokus", "16 steps", "minus 2 s.e.", "above one half", "three quarters", "one quarter", "10,000"):
            self.assertIn(text, o.DECISION_RULE)


@unittest.skipIf(torch is None, "needs PyTorch")
class NetworkTests(unittest.TestCase):
    def test_what_is_recorded(self):
        net = Recursive(Published().weights(), Shape(1, 2), 81, torch.device("cpu"))
        rng = np.random.default_rng(0)
        boards, solutions = rng.integers(1, 11, (5, 81)).astype(np.uint8), rng.integers(2, 11, (5, 81)).astype(np.uint8)
        with torch.no_grad():
            r = o.evaluate(net, boards, solutions, 2)
            self.assertEqual({len(v) for v in r.values()}, {5})
            x = torch.from_numpy(boards).long()
            state = net.blank(1)
            for _ in range(o.STEPS):
                state = net.step(state, net.embed(x[4:5]))
            for _ in range(4):
                state = net.step(state, net.embed(x[:1]))  # the new puzzle of the last one is the first
            a, old, new = net.answer(state)[0].numpy(), solutions[4], solutions[0]
            differ = old != new
            self.assertAlmostEqual(float(r["kept_old_4"][4]), float((a == old)[differ].mean()), places=5)
            self.assertAlmostEqual(float(r["kept_new_4"][4]), float((a == new)[differ].mean()), places=5)
            self.assertAlmostEqual(float(r["kept_printed_4"][4]), float((a == boards[0])[boards[0] > 1].mean()), places=5)
            self.assertFalse(np.allclose(r["kept_new_1"], r["scrambled_new_1"]))


if __name__ == "__main__":
    unittest.main()
