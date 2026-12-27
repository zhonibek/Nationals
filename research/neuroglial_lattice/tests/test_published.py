import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from nglattice import heldout, published as p

try:
    import torch

    from nglattice.recursive import Recursive, Shape, rms_norm
except ImportError:
    torch = None


def outcomes(blank, used, loud, shaken, n=400, longer=None):
    """Booleans with the given shares; puzzles solved in the worse condition are also solved in the better one."""
    row = lambda share: np.arange(n) < round(share * n)
    steps = lambda share: {s: row(share) for s in p.READ_AT}
    solved = {"blank": steps(blank), "used": steps(used), "loud": steps(loud), "shaken": steps(shaken), "high": steps(used), "low": steps(used)}
    solved["used"][p.LONGER] = row(used if longer is None else longer)
    return solved


def record(task="sudoku", reported=0.8):
    return {"task": task, "weights": 5, "reported": reported, "shown": {"used": 0.5, "loud": 1.0}, "loudness": {"running": [0.3, 0.4], "start": [0.4]}}


class RuleTests(unittest.TestCase):
    def test_one_network(self):
        j = p.judge(record(), outcomes(0.8, 0.3, 0.75, 0.4))
        self.assertEqual((j["verdict"], j["sound"], j["time"]), ("loses", "heard", "still-behind"))
        self.assertAlmostEqual(j["restored"]["loud"]["share"], 0.9)
        self.assertAlmostEqual(j["loss"]["mean"], 0.5)
        self.assertEqual(p.judge(record(), outcomes(0.8, 0.3, 0.75, 0.7))["sound"], "shaking")
        self.assertEqual(p.judge(record(), outcomes(0.8, 0.3, 0.35, 0.3))["sound"], "not-heard")
        self.assertEqual(p.judge(record(), outcomes(0.8, 0.3, 0.55, 0.3))["sound"], "unclear")
        self.assertEqual(p.judge(record(), outcomes(0.8, 0.3, 0.75, 0.4, longer=0.76))["time"], "catches-up")
        self.assertEqual(p.judge(record(), outcomes(0.8, 0.8, 0.8, 0.8))["verdict"], "keeps")
        self.assertEqual(p.judge(record(), outcomes(0.8, 0.74, 0.8, 0.8))["verdict"], "unclear")
        self.assertEqual(p.judge(record(reported=0.95), outcomes(0.8, 0.3, 0.8, 0.8))["verdict"], "not-reproduced")

    def test_all_networks(self):
        lose, keep = p.judge(record(), outcomes(0.8, 0.3, 0.75, 0.4)), p.judge(record("maze"), outcomes(0.8, 0.8, 0.8, 0.8))
        shaken = p.judge(record(), outcomes(0.8, 0.3, 0.75, 0.7))
        self.assertEqual(p.overall([lose] * 9 + [keep] * 3)["word"], "general")
        self.assertEqual(p.overall([lose] * 8 + [keep] * 4)["word"], "some")
        self.assertEqual(p.overall([keep] * 4)["word"], "none")
        self.assertEqual(p.overall([lose] * 5 + [shaken] * 4)["sound"], "heard")
        self.assertEqual(p.overall([lose] * 4 + [shaken] * 4)["sound"], "mixed")
        self.assertEqual(p.overall([lose, p.judge(record(reported=0.1), outcomes(0.8, 0.3, 0.8, 0.8))])["counted"], 1)

    def test_decide_reads_a_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, (task, *_) in p.NETWORKS.items():
                folder = Path(tmp) / name
                folder.mkdir()
                solved = outcomes(0.8, 0.3, 0.75, 0.4) if task == "sudoku" else outcomes(0.8, 0.79, 0.8, 0.8)
                np.savez_compressed(folder / "solved.npz", **{f"{t}_{k}": v for t, per in solved.items() for k, v in per.items()})
                (folder / "record.json").write_text(json.dumps({**record(task), "network": name, "files": {"solved.npz": heldout.sha256_file(folder / "solved.npz")}}))
            r = p.decide(Path(tmp))
            self.assertEqual((r["verdict"], r["missing"], r["byTask"]["sudoku"]["word"], r["byTask"]["maze"]["word"]), ("some", [], "general", "none"))
            (Path(tmp) / "hrm-maze" / "record.json").unlink()
            self.assertEqual(p.decide(Path(tmp))["verdict"], "incomplete")
            np.savez_compressed(Path(tmp) / "hrm-sudoku" / "solved.npz", blank_16=np.ones(3))
            with self.assertRaises(ValueError):
                p.decide(Path(tmp))

    def test_registry_and_rule(self):
        self.assertEqual((len(p.NETWORKS), sum(v[0] == "maze" for v in p.NETWORKS.values()), len({v[4] for v in p.NETWORKS.values()})), (12, 4, 12))
        self.assertTrue(all(len(v[2]) == 40 and len(v[4]) == 64 for v in p.NETWORKS.values()) and all(len(v[3]) == 64 for v in p.PUZZLES.values()))
        self.assertTrue(all(any(name.startswith(k) for k in p.CYCLES) for name in p.NETWORKS))
        for text in ("1,024 sudokus", "256 mazes", "16 supervised steps", "within 0.1", "above 0.05", "10,000 resamplings", "after 32 steps", "fewer than 8"):
            self.assertIn(text, p.DECISION_RULE)


class FileTests(unittest.TestCase):
    def test_fetch_checks_the_hash(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(p.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"abc")):
            path = p.fetch("a/b", "v", "f", heldout.sha256_bytes(b"abc"), Path(tmp))
            self.assertEqual(path.read_bytes(), b"abc")
            with self.assertRaises(ValueError):
                p.fetch("a/b", "v", "g", heldout.sha256_bytes(b"abd"), Path(tmp))
            self.assertFalse((Path(tmp) / "a--b--g").exists())

    def test_puzzles_are_drawn_once_and_outside_the_look(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.csv"
            digits = lambda i: f"{i:081d}"
            path.write_text("source,question,answer,rating\n" + "".join(f"x,{digits(i).replace('0', '.')},{digits(i)},1\n" for i in range(p.SKIP_LINES + 50)))
            boards, solutions = p.puzzles("sudoku", path, 40)
            numbers = [int("".join(str(v - 1) for v in row)) for row in solutions]
            self.assertTrue(min(numbers) >= p.SKIP_LINES and len(set(numbers)) == 40)
            self.assertTrue((boards == solutions).all())  # an empty cell and a zero are the same token
            path.write_text("source,question,answer,rating\n" + "".join(f",{'#' * i}{' ' * (9 - i)},{'SGo' * 3},1\n" for i in range(10)))
            boards, solutions = p.puzzles("maze", path, 6)
            looked = set(np.random.default_rng(0).choice(10, p.LOOKED_MAZES, replace=False).tolist())
            self.assertEqual(sorted((boards == 1).sum(1).tolist()), sorted(set(range(10)) - looked))
            self.assertEqual(solutions[0].tolist(), [3, 4, 5] * 3)


@unittest.skipIf(torch is None, "needs PyTorch")
class NetworkTests(unittest.TestCase):
    def weights(self, tokens=81, width=32, mixing=False, levels=("L_level",), layers=2, vocabulary=11):
        g = torch.Generator().manual_seed(0)
        r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5
        w = {"H_init": r(width) * width ** 0.5, "L_init": r(width) * width ** 0.5, "embed_tokens.embedding_weight": r(vocabulary, width), "lm_head.weight": r(vocabulary, width),
             "q_head.weight": r(2, width), "q_head.bias": r(2), "puzzle_emb.weights": r(1, width)}
        for level in levels:
            for i in range(layers):
                base = f"{level}.layers.{i}."
                if mixing:
                    w[base + "mlp_t.gate_up_proj.weight"], w[base + "mlp_t.down_proj.weight"] = r(64, tokens + 16), r(tokens + 16, 32)
                else:
                    w[base + "self_attn.qkv_proj.weight"], w[base + "self_attn.o_proj.weight"] = r(3 * width, width), r(width, width)
                w[base + "mlp.gate_up_proj.weight"], w[base + "mlp.down_proj.weight"] = r(128, width), r(width, 64)
        return {f"_orig_mod.model.inner.{k}": v for k, v in w.items()}

    def test_shapes_and_order(self):
        cpu = torch.device("cpu")
        for kwargs, prefix in ((dict(), 16), (dict(mixing=True), 16), (dict(levels=("H_level", "L_level"), layers=4), 1)):
            net = Recursive(self.weights(**kwargs), Shape(3, 4), 81, cpu)
            self.assertEqual((net.prefix, net.blank(2)[0].shape), (prefix, (2, 81 + prefix, 32)))
            calls, real = [], net.level
            net.level = lambda name, x: calls.append(name) or real(name, x)
            high, low = net.step(net.blank(2), net.embed(torch.ones(2, 81, dtype=torch.long)))
            self.assertEqual(calls, (["L_level"] * 4 + ["H_level"]) * 3)
            self.assertTrue(torch.allclose(high.pow(2).mean(-1), torch.ones(2, 81 + prefix), atol=1e-3))  # every token has unit size
            self.assertEqual(net.answer((high, low)).shape, (2, 81))
        v = torch.randn(2, 3, 8)
        self.assertTrue(torch.allclose(rms_norm(v), v / (v.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()))

    def test_evaluation(self):
        net = Recursive(self.weights(), Shape(1, 2), 81, torch.device("cpu"))
        boards = np.random.default_rng(0).integers(1, 11, (6, 81)).astype(np.uint8)
        x = torch.from_numpy(boards).long()
        state = net.blank(6)
        for _ in range(p.STEPS):
            state = net.step(state, net.embed(x))
        solutions = net.answer(state).numpy().astype(np.uint8)  # what the network says from its usual start is called right
        solutions[2] = 0
        with torch.no_grad():
            for chunk in (6, 4):
                r = p.evaluate(net, "sudoku", boards, solutions, chunk)
                self.assertEqual(r["solved"]["blank"][p.STEPS].tolist(), [True, False, True, True, True, True])  # puzzle 2 comes second as a new puzzle
                self.assertEqual({t: sorted(v) for t, v in r["solved"].items()}, {t: list(p.READ_AT) + ([p.LONGER] if t == "used" else []) for t in p.TREATMENTS})
                self.assertTrue(all(len(v) == 6 for per in r["solved"].values() for v in per.values()))
                self.assertEqual((len(r["loudness"]["running"]), len(r["loudness"]["start"])), (2, 1))


if __name__ == "__main__":
    unittest.main()
