import contextlib
import copy
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import test_asked
import test_further
from nglattice import asked, further, heldout, listening, published, reading, sudoku_study
from nglattice import noise as n

try:
    import torch

    from nglattice import exchange
except ImportError:
    torch = None

ALL = ("blank", "next", "noise", "loudness", "listening")


def lattices(noise=0.9, price=0.0, start=0.5, **options):
    """(entries of the new arm, {seed: entry of further training}): next is 0.1 before, 0.1 with `on` and 0.9 with `asked`."""
    recorded = {e["seed"]: e for e in test_further.study(**options)}
    entries = []
    for seed, e in recorded.items():
        wobble = 0.03 * (1 - further.NETWORKS.index(seed) % 3)  # against that of the arms on record, so that the differences vary
        after = {**e["arms"]["on"]["after"], "next": noise + wobble, "noise": 0.9}
        entries.append({"seed": seed, "status": "completed", "modelSha256": "x", "before": {**e["before"], "noise": start}, "after": {**after, "blank": after["blank"] - price},
                        "course": {str(s): {"blank": 0.9, "next": 0.5, "loudness": 0.3} for s in further.COURSE}})
        e["modelSha256"] = "x"
    return entries, recorded


def solver(noise=0.7, price=0.0, **options):
    """(run of the new arm, {arm: run on record}): next is 0 before and with `on`, and 0.7 with `asked`."""
    recorded = {arm: ({**r, "checkpoint": "c", "sets": {"test": "t"}}, v) for arm, (r, v) in test_asked.runs(**options).items()}
    before = {**recorded["on"][1]["before"], "noise": test_asked.outcomes(0.5)}
    after = {"blank": test_asked.outcomes(0.75 - price), "next": test_asked.outcomes(noise), "noise": test_asked.outcomes(0.7)}
    return ({**recorded["on"][0], "used": 4}, {"before": before, "after": after}), recorded


class RuleTests(unittest.TestCase):
    def test_lattices(self):
        r = n.ten_lattices(*lattices())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["enough"]["verdict"], r["price"]["verdict"], r["able"]), ("repairs", "noise-is-enough", "no-cost-shown", 10))
        self.assertAlmostEqual(r["restored"]["mean"], 0.8 / 0.85, delta=0.01)
        self.assertEqual((set(r["table"]), set(r["table"]["before"]), set(r["table"]["asked"])), ({"before", "noise", "on", "asked"}, set(ALL), set(ALL) - {"noise"}))
        words = lambda **k: [n.ten_lattices(*lattices(**k))[w] for w in ("verdict", "enough")]
        for options, said, enough in ((dict(noise=0.4), "helps", "a-used-state-does-more"), (dict(noise=0.1), "not-shown", "a-used-state-does-more"), (dict(noise=0.8), "repairs", "unclear"), (dict(noise=0.65), "repairs", "a-used-state-does-more"), (dict(noise=0.95), "repairs", "noise-is-enough")):
            got = words(**options)
            self.assertEqual((got[0], got[1]["verdict"]), (said, enough), options)
        self.assertEqual(n.ten_lattices(*lattices(price=0.5))["verdict"], "cannot-solve")
        self.assertEqual(n.ten_lattices(*lattices(price=0.05))["price"]["verdict"], "costs")

    def test_lattices_that_cannot_be_compared(self):
        entries, recorded = lattices()
        self.assertEqual(n.ten_lattices(entries[1:], recorded)["verdict"], "incomplete")
        broken = copy.deepcopy(entries)
        broken[2]["status"] = "diverged"
        self.assertEqual(n.ten_lattices(broken, recorded)["verdict"], "incomplete")
        for key, value in (("modelSha256", "y"), ("before", {**entries[4]["before"], "next": 0.13})):
            other = copy.deepcopy(entries)
            other[4][key] = value
            self.assertEqual(n.ten_lattices(other, recorded)["verdict"], "not-comparable", key)

    def test_published_networks(self):
        r = n.one_solver(*solver())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["enough"]["verdict"], r["price"]["verdict"]), ("repairs", "noise-is-enough", "no-cost-shown"))
        for share, said, enough in ((0.3, "helps", "a-used-state-does-more"), (0.0, "not-shown", "a-used-state-does-more"), (0.6, "repairs", "unclear"), (0.5, "repairs", "a-used-state-does-more")):
            r = n.one_solver(*solver(noise=share))
            self.assertEqual((r["verdict"], r["enough"]["verdict"]), (said, enough), share)
        self.assertEqual(n.one_solver(*solver(price=0.45))["verdict"], "cannot-solve")
        self.assertEqual(n.one_solver(*solver(price=0.1))["price"]["verdict"], "costs")
        run, recorded = solver()
        self.assertEqual(n.one_solver(None, recorded)["verdict"], "incomplete")
        self.assertEqual(n.one_solver(({**run[0], "status": "diverged"}, run[1]), recorded)["verdict"], "incomplete")
        self.assertEqual(n.one_solver(({**run[0], "checkpoint": "d"}, run[1]), recorded)["verdict"], "not-comparable")
        moved = {**run[1], "before": {**run[1]["before"], "next": np.arange(512) < 8}}
        self.assertEqual(n.one_solver((run[0], moved), recorded)["verdict"], "not-comparable")

    def test_the_rule_names_its_numbers(self):
        for text in ("1,000 more steps", "probability one half", "root mean square of 1 in every token", "absolute values of normal numbers", "ten lattices", *asked.SOLVERS, "same 512 problems", "above one half", "fewer than 7 of the 10", "10,000 resamples",
                     "below 0.1", "above 0.1", "within 0.02", "at least 0.99", "250 and 500 steps", "Anil et al. (2022)"):
            self.assertIn(text, n.DECISION_RULE)
        self.assertEqual((n.MARGIN, n.NEAR, n.SAME, further.USED, asked.USED, further.STEPS, asked.STEPS, further.HALF, asked.HALF), (0.1, 0.02, 0.99, 0.5, 0.5, 1000, 1000, 0.5, 0.5))

    def test_fresh_noise(self):
        new = [n.LATTICE_SEED, n.LATTICE_TEST, n.SOLVER_SEED, n.SOLVER_TEST]
        old = {v[0] for m in (further.SETS, further.SMALL_SETS, further.LISTEN, asked.SETS, asked.SMALL_SETS, listening.MAZES, listening.AFTER, listening.BOARDS, listening.BOARDS_AFTER, sudoku_study.SETS, reading.SETS) for v in m.values()}
        old |= {further.STREAM, asked.STREAM, asked.TEST_SEED, asked.SMALL_SEED, asked.SOLVER_STREAM, asked.SOLVER_STREAM + 1, 8_600_055, published.SEED}
        self.assertEqual(len(new), len(set(new)))
        self.assertFalse(set(new) & old)

    def test_command_line_on_a_whole_study(self):
        with tempfile.TemporaryDirectory() as folder:
            new, first, second = (Path(folder) / k for k in ("noise", "further", "asked"))

            def put(where, record, arrays=None):
                where.mkdir(parents=True)
                if arrays:
                    np.savez_compressed(where / "solved.npz", **{f"{w}_{k}": v for w, d in arrays.items() for k, v in d.items()})
                    record = {**record, "files": {"solved.npz": heldout.sha256_file(where / "solved.npz")}}
                (where / "measures.json").write_text(json.dumps(record), encoding="utf-8")

            entries, recorded = lattices()
            for k in range(5):
                put(new / str(k), {"rule": n.DECISION_RULE, "kind": "lattices", "part": k, "sets": {"a": 1}, "entries": entries[2 * k:2 * k + 2]})
                put(first / str(k), {"rule": further.DECISION_RULE, "sets": {"a": 1}, "entries": list(recorded.values())[2 * k:2 * k + 2]})
            for name in asked.SOLVERS:
                (record, arrays), old = solver()
                put(new / name, {**record, "rule": n.DECISION_RULE, "kind": "published", "part": name, "network": name}, arrays)
                for arm, run in old.items():
                    put(second / f"{name}-{arm}", *run)

            def said():
                text = io.StringIO()
                with contextlib.redirect_stdout(text):
                    self.assertEqual(n.main(["decide", str(new), "--further", str(first), "--asked", str(second)]), 0)
                return json.loads(text.getvalue())

            word = {"noise": "repairs", "enough": "noise-is-enough", "price": "no-cost-shown"}
            self.assertEqual(said(), {"lattices": word, "published": "repairs-elsewhere", **{k: word for k in asked.SOLVERS}})
            shutil.rmtree(new / asked.SOLVERS[0])
            self.assertEqual(said()["published"], "incomplete")
            with open(new / asked.SOLVERS[1] / "solved.npz", "ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                said()


@unittest.skipIf(torch is None, "needs PyTorch")
class NoiseTests(unittest.TestCase):
    """A few steps with tiny batches, to see that the starts are the right ones. Nothing is learned here."""
    CPU = torch.device("cpu") if torch else None
    model, source = test_further.FitTests.model, test_asked.FitTests.source

    def test_as_large_as_the_state_of_a_lattice(self):
        model = self.model()
        with torch.no_grad():
            model(torch.from_numpy(further.stream(1, 1, 64)[0][0]), 32, keep=True)
        cells, regulator = model.kept
        self.assertIsNone(regulator)
        self.assertGreaterEqual(float(cells.min()), 0)
        make = n.lattice_noise(n.LATTICE_SEED, 7, self.CPU)
        made, state = make(model.kept)
        self.assertIsNone(state)
        size = lambda h: h.pow(2).mean((0, 1, 3, 4)).sqrt()
        self.assertGreaterEqual(float(made.min()), 0)
        self.assertEqual((made.shape, made.dtype), (cells.shape, cells.dtype))
        self.assertTrue(torch.allclose(size(made), size(cells), rtol=0.02))
        self.assertGreater(float(size(cells).max() / size(cells).min()), 1.05)  # the layers do differ in size
        flat = lambda h: (h - h.mean((0, 3, 4), keepdim=True)).flatten()  # what differs from maze to maze and from place to place
        self.assertLess(abs(float(torch.corrcoef(torch.stack([flat(made), flat(cells)]))[0, 1])), 0.02)
        self.assertFalse(torch.equal(make(model.kept)[0], made))
        self.assertTrue(torch.equal(n.lattice_noise(n.LATTICE_SEED, 7, self.CPU)(model.kept)[0], made))
        self.assertFalse(torch.equal(n.lattice_noise(n.LATTICE_SEED, 8, self.CPU)(model.kept)[0], made))
        with self.assertRaises(ValueError):
            make((cells, cells))

    def test_as_large_as_the_state_of_a_published_network(self):
        for name in asked.SOLVERS:
            net = asked.build(asked.clean(test_asked.tiny(name), self.CPU), name, self.CPU, torch.float32)
            with torch.no_grad():
                used = net.step(net.blank(3), net.embed(torch.randint(1, 11, (3, 81))))
            for old, new in zip(used, n.token_noise(n.SOLVER_SEED, self.CPU)(used)):
                size = lambda z: z.pow(2).mean(-1).sqrt()
                self.assertTrue(torch.allclose(size(old), torch.ones(old.shape[:2]), atol=1e-2), name)
                self.assertTrue(torch.allclose(size(new), torch.ones(old.shape[:2]), atol=1e-4))
                self.assertEqual(new.shape, old.shape)
            high, low = n.token_noise(n.SOLVER_SEED, self.CPU)(tuple(z.half() for z in used))
            self.assertEqual(high.dtype, torch.float16)
            self.assertFalse(torch.equal(high, low))

    def test_a_lattice_starts_from_noise_where_it_would_have_started_from_a_used_state(self):
        found = {}
        for kind in ("used", "same", "noise"):
            model, begins, made = self.model(), [], []
            forward = model.forward
            model.forward = lambda x, ticks, start=None, **k: (begins.append(start), forward(x, ticks, start=start, **k))[1]
            make = n.lattice_noise(n.LATTICE_SEED, 1, self.CPU)
            other = {"used": None, "same": lambda left: left, "noise": lambda left: made.append(make(left)) or made[-1]}[kind]
            further.train(model, "asked", further.stream(1, 12, 1), self.CPU, 1, other=other)
            found[kind] = begins, made, [p.detach().clone() for p in model.parameters()]
        same = lambda a, b: all(torch.equal(p, q) for p, q in zip(found[a][2], found[b][2]))
        self.assertTrue(same("used", "same"))  # without noise nothing about the check has changed
        self.assertFalse(same("used", "noise"))
        where = lambda k: [b is not None for b in found[k][0]]
        self.assertEqual(where("used"), where("noise"))
        self.assertTrue(2 <= sum(where("noise")) <= 10)
        begins, made, _ = found["noise"]
        self.assertEqual(len(made), len(begins) - 1)  # noise for every batch but the first, used or not
        self.assertTrue(all(b is None or b is made[i - 1] for i, b in enumerate(begins)))

    def test_a_published_network_starts_from_noise_where_it_would_have_started_from_a_used_state(self):
        for name in ("hrm-sudoku", "trm-sudoku-mlp-4"):
            found = {}
            for kind in ("used", "same", "noise"):
                begins, made, step = [], [], asked.supervised
                make = n.token_noise(n.SOLVER_SEED, self.CPU)
                other = {"used": None, "same": lambda s: s, "noise": lambda s: made.append((make(s), s)) or made[-1][0]}[kind]
                asked.supervised = lambda net, state, sound: (begins.append((state, net.blank(4))), step(net, state, sound))[1]
                try:
                    average, r = asked.train(test_asked.tiny(name), name, "asked", asked.Stream(self.source(), self.CPU, chunk=64), self.CPU, torch.float32, 20, 4, other=other)
                finally:
                    asked.supervised = step
                found[kind] = average, r, begins, made
            self.assertEqual(found["used"][1], found["same"][1])
            self.assertTrue(all(torch.equal(v, found["same"][0][k]) for k, v in found["used"][0].items()))
            _, r, begins, made = found["noise"]
            self.assertEqual((r["status"], len(made)), ("completed", 19))
            kinds = {"noise": 0, "on": 0, "blank": 0}
            for (state, blank), (new, left) in zip(begins[1:], made):
                for i in range(4):
                    whole = [k for k, v in (("noise", new), ("on", left), ("blank", blank)) if all(torch.equal(z[i], q[i]) for z, q in zip(state, v))]
                    self.assertEqual(len(whole), 1)  # each puzzle goes on, starts blank or starts from noise, with both of its states
                    kinds[whole[0]] += 1
            self.assertEqual(kinds["noise"], r["used"])
            self.assertEqual(kinds["blank"] + 4, r["new"] - r["used"])
            self.assertGreater(kinds["noise"], 0)

    def test_solved_from_noise(self):
        """The noise start gets the right puzzle and the right answer: a network whose state is its answer."""
        name = "trm-sudoku-att-3"
        x, y = (v.numpy() for v in asked.Stream(self.source(), self.CPU, chunk=8).take(5))
        w = asked.clean(test_asked.tiny(name), self.CPU)
        net = asked.build(w, name, self.CPU, torch.float32)
        state = n.token_noise(n.SOLVER_TEST, self.CPU)(net.blank(5))
        with torch.no_grad():
            for _ in range(16):
                state = net.step(state, net.embed(torch.from_numpy(x)))
        said = net.answer(state).numpy()
        y[[1, 3]] = said[[1, 3]]
        self.assertEqual(n.puzzles_from_noise(w, name, (x, y), self.CPU, torch.float32).tolist(), [True, False, True, False, False])  # entry i is puzzle i + 1

    def test_mazes_from_noise(self):
        model, sets = self.model(), further.build(further.SMALL_SETS, 3)
        share, seen = n.mazes_from_noise(model, sets, self.CPU, 16, 1), []
        solved = exchange.Lattice.solved
        exchange.Lattice.solved = lambda net, h, state, size: seen.append((h, size)) or solved(net, h, state, size)
        try:
            self.assertEqual(n.mazes_from_noise(model, sets, self.CPU, 16, 1), share)
        finally:
            exchange.Lattice.solved = solved
        self.assertEqual([(s, tuple(h.shape)) for h, s in seen], [(1.0, (3, 8, 6, 12, 12))] * 2)
        self.assertFalse(any(torch.equal(seen[0][0][0], h) for h in seen[0][0][1:]))

    def test_whole_part_of_lattices(self):
        """Two real networks, two steps, two mazes. No result is looked at."""
        folder = Path("runs/reading/parts")
        if not folder.exists():
            self.skipTest("the packets are not on this computer")
        with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()):
            here = Path(scratch) / "ten"
            for _, study, run in exchange.networks(folder, scratch, ("layernorm",)):
                if json.loads((run / "run.json").read_text(encoding="utf-8"))["seed"] in further.NETWORKS:
                    shutil.copytree(run, here / study / run.name)
            r = n.lattices(3, here, Path(scratch) / "3", device="cpu", count=2, steps=2, batch=2, ticks=32)
            self.assertEqual([e["seed"] for e in r["entries"]], [9_510_001, 9_510_003])
            self.assertEqual(r["sets"], further.fingerprints(2))
            for e in r["entries"]:
                self.assertEqual((e["status"], set(e["before"]), set(e["after"]), set(e["course"])), ("completed", set(ALL), set(ALL), {"0"}))
                self.assertEqual(heldout.sha256_file(Path(scratch) / "3" / f"{e['seed']}-noise.pt"), e["weightsSha256"])
            shutil.rmtree(next(here.glob("*/run-*")))
            with self.assertRaises(ValueError):
                n.ten(here)

    def test_whole_part_of_a_published_network(self):
        if not test_asked.BLOCKS.exists():
            self.skipTest("the pieces are not on this computer")
        x, y = (v.numpy().astype(np.uint8) for v in asked.Stream(self.source(), self.CPU, chunk=8).take(4))
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            r = n.solver("hrm-sudoku", Path(folder) / "x", test_asked.BLOCKS.parent, "cpu", steps=2, batch=2, weights=test_asked.tiny("hrm-sudoku"), arrays=((x, y), (x, y)))
            self.assertEqual({p.name for p in (Path(folder) / "x").iterdir()}, {"measures.json", "solved.npz", "weights.pt"})
            self.assertEqual((r["kind"], r["part"], r["arm"], r["status"]), ("published", "hrm-sudoku", "noise", "completed"))
            record, found = n.outcomes(Path(folder) / "x")
            self.assertEqual({w: {k: v.shape for k, v in d.items()} for w, d in found.items()}, {w: {k: (4,) for k in ("blank", "next", "noise")} for w in ("before", "after")})
            old = asked.solver("hrm-sudoku", "asked", Path(folder) / "y", test_asked.BLOCKS.parent, "cpu", steps=2, batch=2, weights=test_asked.tiny("hrm-sudoku"), arrays=((x, y), (x, y)))
            self.assertEqual((record["sets"], record["checkpoint"]), (old["sets"], old["checkpoint"]))


if __name__ == "__main__":
    unittest.main()
