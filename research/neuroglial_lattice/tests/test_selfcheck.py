import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from nglattice import heldout, published, reading, selfcheck as s, tasks

try:
    import torch

    from nglattice import sudoku
    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None


def outcome(never, told, regained, rules=None, streams=40):
    """Outcomes with the given scores on problems 2 to 8, spread evenly over the streams."""
    share = lambda v: (np.arange(streams * 7).reshape(7, streams).T % 20 < round(20 * v))
    wanted = [never, told, never + regained * (told - never)] + ([] if rules is None else [never + rules * (told - never)])
    solved = np.stack([np.concatenate([np.ones((streams, 1), bool), share(v)], 1) for v in wanted])
    return {"solved": solved, "clears": np.zeros(solved.shape, int), "first": np.zeros(solved.shape, int)}


def study(folder, kind, networks, records):
    s.save(Path(folder), kind, networks, records, "x", 0.0, __import__("datetime").datetime.now(__import__("datetime").timezone.utc), {})


def whole(tmp, sudoku_share=1.0, maze_share=1.0, lattice=0.2, arms=None):
    for name, (task, *_, reported) in published.NETWORKS.items():
        keeps = name.startswith("trm-maze")
        study(Path(tmp) / "published" / name, "published", [{"network": name, "task": task, "reported": reported, "sha256": "0"}],
              [outcome(reported if keeps else 0.0, reported, sudoku_share if task == "sudoku" else maze_share)])
    seeds = [*sorted(reading.LOOKED), *range(1, 55)]
    study(Path(tmp) / "lattices", "lattices", [{"study": "x", "run": "r", "seed": k} for k in seeds], [outcome(0.2, 0.9, lattice + 0.1 * (i % 3), 1.0) for i in range(60)])
    arms = {"cell": 0.0, "quarter": 0.0, "sixteenth": 1.0, **(arms or {})}
    study(Path(tmp) / "own", "own", [{"arm": a, "seed": k} for a in arms for k in range(20)], [outcome(0.9 if a == "cell" else 0.2, 0.9, v, 1.0) for a, v in arms.items() for _ in range(20)])


class RuleTests(unittest.TestCase):
    def decide(self, **settings):
        with tempfile.TemporaryDirectory() as tmp:
            whole(tmp, **settings)
            r = s.decide(Path(tmp))
        json.dumps(r)
        return r

    def test_verdicts(self):
        r = self.decide()
        self.assertEqual((r["question1"], r["counted"], r["noticing"], r["harmed"]), ("they-notice", 9, 9, []))
        self.assertEqual((r["lattices"]["verdict"], r["lattices"]["rules"], r["lattices"]["losing"]), ("do-not-notice", "notice", 54))
        self.assertEqual({a: v["verdict"] for a, v in r["own"].items()}, {"cell": "too-few", "quarter": "do-not-notice", "sixteenth": "notice"})
        self.assertFalse(r["published"]["trm-maze-1"]["loses"])
        self.assertEqual(self.decide(sudoku_share=0.0)["question1"], "they-do-not")
        self.assertEqual(self.decide(lattice=0.8)["lattices"]["verdict"], "notice")

    def test_harm_is_named(self):
        r = self.decide(arms={"cell": 0.0, "quarter": -0.9})
        self.assertEqual(r["harmed"], [f"quarter {k}: input" for k in range(20)])

    def test_a_missing_network_is_seen(self):
        with tempfile.TemporaryDirectory() as tmp:
            whole(tmp)
            for f in (Path(tmp) / "published" / "hrm-maze").iterdir():
                f.unlink()
            self.assertEqual(s.decide(Path(tmp))["question1"], "incomplete")

    def test_times_of_the_changes(self):
        last = s.ends(50, 8)
        long = np.diff(np.concatenate([np.zeros((50, 1), int), last], 1), axis=1)
        self.assertEqual((long.min(), long.max(), last.shape), (24, 32, (50, 8)))
        self.assertTrue((last == s.ends(50, 8)).all())

    def test_rule_names_its_numbers(self):
        for text in ("eight problems", "3b and 4b", "b = 64 ticks", "8 supervised", "at most 14 ticks", "2b in a row", "at least 0.1", "one half", "three quarters", "one quarter", "fewer than 10", "0.05", "problems 2 to 8"):
            self.assertIn(text, s.DECISION_RULE)


@unittest.skipIf(torch is None, "needs PyTorch")
class LoopTests(unittest.TestCase):
    def test_patience_doubles_until_an_answer_agrees(self):
        loop, seen = s.Loop(1, 3), []
        for t in range(1, 25):
            if bool(loop.look(torch.tensor([t != 16]))[0]):
                seen.append(t)
        self.assertEqual(seen, [3, 9, 15, 19])  # after 3, then after 6 each; step 16 agrees, so the next one comes after 3 again

    def test_a_toy_network_that_holds_on(self):
        """It copies the first input it sees and keeps it. Only a cleared state takes the next one."""
        streams, base, last = 6, 4, s.ends(6, 4)
        boards = torch.arange(1, streams * s.PROBLEMS + 1).view(streams, s.PROBLEMS, 1)
        tick = lambda state, sound: (torch.where(state[0] == 0, sound, state[0]),)
        got = s.live(("never", "told", "input"), last, base, lambda n: (torch.zeros(n, 1, dtype=torch.long),), tick, lambda st: st[0], lambda v: v, boards, boards,
                     {"input": lambda a, b: (a != b).any(1)}, lambda a, i, p: (a == boards[i, p]).all(1), torch.device("cpu"), window=1)
        self.assertTrue(got["solved"][0, :, 0].all() and not got["solved"][0, :, 1:].any())
        self.assertTrue(got["solved"][1].all() and got["solved"][2].all())
        self.assertTrue((got["clears"][2, :, 1:] == 1).all() and (got["first"][2, :, 1:] == base).all())
        self.assertFalse(got["clears"][:2].any() or got["clears"][2, :, 0].any())

    def test_the_checks_on_solutions_and_on_damaged_ones(self):
        x, y = tasks.make_batch(np.random.default_rng(5), 40, 5, 2, 48)[:2]
        maze, route = torch.from_numpy(x), torch.from_numpy(y) > 0.5
        for check in (s.maze_input, s.maze_rules):
            self.assertFalse(check(route, maze).any())
            self.assertTrue(check(route.roll(-1, 0), maze).float().mean() > 0.9)
        inner = route & (maze[:, 1] + maze[:, 2] < 0.5)
        cut = route.clone()
        for i in range(len(cut)):
            r, c = inner[i].nonzero()[0].tolist()
            cut[i, r, c] = False
        self.assertFalse(s.maze_input(cut, maze).any())  # one cell of the route is missing: the input alone does not tell
        self.assertTrue(s.maze_rules(cut, maze).all())
        b, a = (torch.from_numpy(v.astype(np.int64)) for v in sudoku.make_puzzles(6, 20, "cpu", 1, 8)[:2])
        for check in (s.sudoku_input, s.sudoku_rules):
            self.assertFalse(check(a, b).any())
            self.assertTrue(check(a.roll(1, 0), b).all())
        wrong = a.clone()
        for i in range(len(wrong)):
            k = int((b[i] == 0).nonzero()[0])
            wrong[i, k] = wrong[i, k] % 9 + 1
        self.assertFalse(s.sudoku_input(wrong, b).any())
        self.assertTrue(s.sudoku_rules(wrong, b).all())

    def test_the_tokens_of_the_published_networks(self):
        board = torch.tensor([[1, 2, 3, 2, 4]])
        check = s.tokens_input("maze")
        self.assertEqual([bool(check(torch.tensor([a]), board)[0]) for a in ([1, 5, 3, 5, 4], [1, 2, 3, 2, 4], [1, 5, 3, 4, 4], [5, 5, 3, 5, 4])], [False, False, True, True])
        check = s.tokens_input("sudoku")
        self.assertEqual([bool(check(torch.tensor([a]), torch.tensor([[1, 5, 1]]))[0]) for a in ([2, 5, 9], [2, 6, 9])], [False, True])

    def test_told_is_the_usual_run_of_every_problem(self):
        """A cleared state at the change gives the answer that the network has from a blank state after the same time."""
        torch.manual_seed(0)
        x, y = tasks.make_batch(np.random.default_rng(7), 2 * s.PROBLEMS, 5, 2, 24)[:2]
        x, y = (v.reshape(2, s.PROBLEMS, *v.shape[1:]) for v in (x, y))
        for regulator in ("layernorm", "astro"):
            net, last = NeuroglialLattice(LatticeConfig(channels=6, regulator=regulator)), s.ends(2, 5)
            seen = []
            with mock.patch.object(s, "maze_input", side_effect=lambda a, b: torch.zeros(len(a), dtype=torch.bool)), mock.patch.object(s, "maze_rules", side_effect=lambda a, b: torch.zeros(len(a), dtype=torch.bool)):
                real = s.live
                with mock.patch.object(s, "live", side_effect=lambda *a, **k: real(*a[:10], lambda answer, i, p: (seen.append((answer.clone(), i, p)), torch.zeros(len(answer), dtype=torch.bool))[1], *a[11:], **k)):
                    s.one_lattice(net, x, y, torch.device("cpu"), base=5, last=last)
            long = np.diff(np.concatenate([np.zeros((2, 1), int), last], 1), axis=1)
            for answer, i, p in seen:
                half = len(answer) // 4  # the second quarter is `told`
                for a, stream, place in zip(answer[half:2 * half], i[half:2 * half].tolist(), p[half:2 * half].tolist()):
                    n = int(long[stream, place])
                    with torch.no_grad():
                        out = net(torch.from_numpy(x[stream, place])[None], range(max(1, n - s.WINDOW + 1), n + 1))[0]
                    self.assertTrue(torch.equal(a, torch.stack([torch.sigmoid(v[0, 0]) for v in out.values()]).mean(0) > 0.5))

    def test_our_networks_write_what_decide_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            for arm, gain in (("cell", 1.0), ("quarter", 0.25), ("sixteenth", 0.0625)):
                folder = Path(tmp) / "networks" / f"{arm}-0"
                folder.mkdir(parents=True)
                nets = sudoku.Networks([1, 2], channels=4, gain=gain)
                torch.save({"config": nets.config(), "seeds": [1, 2], "state_dict": nets.state_dict()}, folder / "model-final.pt")
                (folder / "run.json").write_text(json.dumps({"arm": arm, "status": "completed", "files": {"model-final.pt": heldout.sha256_file(folder / "model-final.pt")}}), encoding="utf-8")
            with mock.patch.dict(s.PATIENCE, {"own": 5}), mock.patch.object(s, "one_sudoku", side_effect=lambda net, x, y, device, real=s.one_sudoku: real(net, x, y, device, base=5)):
                s.own(Path(tmp) / "networks", Path(tmp) / "out" / "own", device="cpu", count=8, streams=2)
            r = s.decide(Path(tmp) / "out")
        self.assertEqual((r["own"]["cell"]["networks"], r["question1"], r["lattices"]["verdict"]), (2, "incomplete", "incomplete"))

    def test_fresh_problems_are_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, rng = Path(tmp) / "test.csv", np.random.default_rng(1)
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["source", "question", "answer", "rating"])
                for _ in range(published.SKIP_LINES + 3000):
                    q = "".join(map(str, rng.integers(1, 10, 81)))
                    w.writerow(["x", q, q, 1])
            with mock.patch.dict(s.DRAW, {"sudoku": 2900}):
                boards, answers = s.fresh_published("sudoku", path, 512)
            old = {row.tobytes() for row in published.puzzles("sudoku", path, 1024)[0]}
        self.assertEqual((len(boards), len({b.tobytes() for b in boards}), sum(b.tobytes() in old for b in boards)), (512, 512, 0))


if __name__ == "__main__":
    unittest.main()
