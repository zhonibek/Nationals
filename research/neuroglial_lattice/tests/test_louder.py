import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import heldout, louder as q

try:
    import torch

    from nglattice.recursive import Recursive, Shape

    from test_published import NetworkTests as Published
except ImportError:
    torch = None


def outcomes(long, strong, both, broken=(), blank=0.8, used=0.0, n=256):
    row = lambda share, k: (np.arange(n) * 97 + k * 31) % n < share * n
    out = {"blank": row(blank, 0), "used": row(used, 0)}
    for k, (name, share) in enumerate((("long", long), ("strong", strong), ("both", both))):
        out |= {name: row(share, k), f"{name}_blank": row(0.1 if name in broken else blank, k)}
    return out | {f"{name}_printed": np.full(n, 0.2) for name in list(out)}


class RuleTests(unittest.TestCase):
    def test_one_network(self):
        self.assertEqual(q.judge(outcomes(0.0, 0.1, 0.0))["verdict"], "holds")
        self.assertEqual(q.judge(outcomes(0.0, 0.7, 0.0))["verdict"], "freed")
        self.assertEqual(q.judge(outcomes(0.0, 0.4, 0.0))["verdict"], "unclear")
        broken = q.judge(outcomes(0.0, 0.7, 0.0, broken=("strong",)))
        self.assertEqual((broken["verdict"], broken["treatments"]["strong"]["usable"]), ("holds", False))
        self.assertEqual(q.judge(outcomes(0.7, 0.7, 0.7, broken=q.LOUDER))["verdict"], "unclear")

    def test_all_networks(self):
        with tempfile.TemporaryDirectory() as tmp:
            def write(name, records):
                folder = Path(tmp) / name
                folder.mkdir(exist_ok=True)
                np.savez_compressed(folder / "solved.npz", **records)
                (folder / "record.json").write_text(json.dumps({"network": name, "files": {"solved.npz": heldout.sha256_file(folder / "solved.npz")}}))
            for name in q.NETWORKS:
                write(name, outcomes(0.0, 0.0, 0.0 if name in q.PRIMARY else 0.8))
            r = q.decide(Path(tmp))
            json.dumps(r)
            self.assertEqual((len(q.PRIMARY), r["verdict"], r["holds"], r["freed"]), (6, "holds-itself", 6, 0))
            for k, name in enumerate(q.PRIMARY):
                write(name, outcomes(0.0, 0.8, 0.8))
                self.assertEqual(q.decide(Path(tmp))["verdict"], ("holds-itself", "mixed", "mixed", "mixed", "louder-frees", "louder-frees")[k])
            (Path(tmp) / q.NETWORKS[0] / "record.json").unlink()
            self.assertEqual(q.decide(Path(tmp))["verdict"], "incomplete")

    def test_rule_names_its_numbers(self):
        for text in ("256 sudokus", "4 times as large for 4", "16 times for 1 step", "16 times for 4 steps", "10,000", "one half", "at least five", "then 16 steps"):
            self.assertIn(text, q.DECISION_RULE)


@unittest.skipIf(torch is None, "needs PyTorch")
class NetworkTests(unittest.TestCase):
    def test_what_is_recorded(self):
        net = Recursive(Published().weights(), Shape(1, 2), 81, torch.device("cpu"))
        rng = np.random.default_rng(0)
        boards, solutions = rng.integers(1, 11, (3, 81)).astype(np.uint8), rng.integers(2, 11, (3, 81)).astype(np.uint8)
        with torch.no_grad():
            got = q.evaluate(net, boards, solutions, 2)
            self.assertEqual({len(v) for v in got.values()}, {3})
            x = torch.from_numpy(boards).long()
            for start in ("", "_blank"):
                state, new = net.blank(1), net.embed(x[:1])
                for _ in range(0 if start else 16):
                    state = net.step(state, net.embed(x[2:3]))
                loud = new.clone()
                loud[:, net.prefix:] *= 16
                for t in range(20):
                    state = net.step(state, loud if t < 4 else new)
                a = net.answer(state)[0].numpy()
                self.assertAlmostEqual(float(got[f"both{start}_printed"][2]), float((a == boards[0])[boards[0] > 1].mean()), places=5)


if __name__ == "__main__":
    unittest.main()
