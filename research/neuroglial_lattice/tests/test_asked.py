import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import asked as a
from nglattice import heldout, listening, published, sudoku_study

try:
    import torch
    import torch.nn.functional as F

    from nglattice import sudoku
except ImportError:
    torch = None

BLOCKS = Path("runs/asked/data/train-blocks.bin")


def entry(seed, board="sixteenth", asked=0.9, on=0.05, blank=0.93, price=0.0):
    wobble = 0.02 * (seed % 3 - 1)
    scores = lambda b, n: {"blank": b, "next": n, "loudness": 0.05, "oldDigits": 0.9}
    arm = lambda b, n: {"status": "completed", "after": scores(b, n + wobble), "course": {str(s): scores(b, n) for s in a.COURSE}}
    return {"seed": seed, "board": board, "before": scores(0.93, 0.0), "arms": {"on": arm(blank, on), "asked": arm(blank - price, asked)}}


def study(**options):
    return [entry(s, **options) for s in a.SEEDS]


def outcomes(share, count=512):
    return np.arange(count) % 64 < round(64 * share)


def runs(asked=0.7, on=0.0, blank=0.75, price=0.0):
    record = {"status": "completed", "course": {}, "new": 9, "used": 4, "skipped": 0}
    before = {"blank": outcomes(0.75), "next": outcomes(0.0)}
    return {"on": (record, {"before": before, "after": {"blank": outcomes(blank), "next": outcomes(on)}}), "asked": (record, {"before": before, "after": {"blank": outcomes(blank - price), "next": outcomes(asked)}})}


class RuleTests(unittest.TestCase):
    def test_our_networks(self):
        r = a.one_board(study())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["control"]["verdict"], r["price"]["verdict"], r["able"]), ("repairs", "stays", "no-cost-shown", 20))
        self.assertAlmostEqual(r["restored"]["mean"], 0.9 / 0.93, delta=0.01)
        self.assertEqual(a.one_board(study(asked=0.4))["verdict"], "helps")
        self.assertEqual(a.one_board(study(asked=0.05))["verdict"], "not-shown")
        self.assertEqual(a.one_board(study(price=0.5))["verdict"], "cannot-solve")
        self.assertEqual(a.one_board(study(price=0.05))["price"]["verdict"], "costs")
        self.assertEqual(a.one_board(study(on=0.5))["control"]["verdict"], "moves")
        self.assertEqual(a.one_board(study(on=0.25 * 0.93))["control"]["verdict"], "unclear")
        self.assertEqual(a.one_board(study()[1:])["verdict"], "incomplete")
        broken = study()
        broken[4]["arms"]["asked"]["status"] = "diverged"
        self.assertEqual(a.one_board(broken)["verdict"], "incomplete")

    def test_published_networks(self):
        r = a.one_solver(runs())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["control"]["verdict"], r["price"]["verdict"], r["beforeAgrees"]), ("repairs", "stays", "no-cost-shown", True))
        self.assertEqual(a.one_solver(runs(asked=0.3))["verdict"], "helps")
        self.assertEqual(a.one_solver(runs(asked=0.0))["verdict"], "not-shown")
        self.assertEqual(a.one_solver(runs(price=0.45))["verdict"], "cannot-solve")
        self.assertEqual(a.one_solver(runs(price=0.1))["price"]["verdict"], "costs")
        self.assertEqual(a.one_solver(runs(on=0.5))["control"]["verdict"], "moves")
        self.assertEqual(a.one_solver({"on": runs()["on"]})["verdict"], "incomplete")
        for words, said in ((["repairs"] * 3, "repairs-elsewhere"), (["repairs", "helps", "not-shown"], "some"), (["helps", "not-shown", "cannot-solve"], "helps-elsewhere"), (["not-shown"] * 3, "not-shown"), (["repairs", "incomplete", "helps"], "incomplete")):
            self.assertEqual(a.overall(words), said)

    def test_the_rule_names_its_numbers(self):
        for text in ("1,000 more steps", "probability one half", "64 puzzles", "32 ticks", "learning rate 0.001", "256 with 1 to 8 rounds, 256 with 9 to 16", "above one half", "fewer than 15 of the 20", "below one quarter", *a.SOLVERS, "16 supervised steps",
                     "exploration 0.1", "weight decay 1", "96 puzzles", "0.000035", "100 steps of warm-up", "0.99 per step", "4,044 puzzles", "512 fresh puzzles of the public test file", "10,000 resamples", "250 and 500 steps on 128 other"):
            self.assertIn(text, a.DECISION_RULE)
        self.assertEqual((a.STEPS, a.USED, a.COURSE, a.RATE, a.BATCH, a.SOLVER_BATCH, a.WARMUP, a.DECAY, a.EMA, a.EXPLORE, a.TEST, a.SMALL, a.HALF, a.STILL, a.ABLE, a.MIN_ABLE), (1000, 0.5, (250, 500), 1e-3, 64, 96, 100, 1.0, 0.99, 0.1, 512, 128, 0.5, 0.25, 0.5, 15))
        for rate, batch in a.RATES.values():
            self.assertAlmostEqual(rate * (a.SOLVER_BATCH / batch) ** 0.5, 3.5e-5, delta=5e-7)
        self.assertEqual(sum(v[3] for v in a.SETS.values()), 512)
        self.assertEqual(a.SEEDS, sudoku_study.SEEDS)

    def test_the_networks_are_those_of_the_rule(self):
        path = Path("runs/published/out/published.json")
        if not path.exists():
            self.skipTest("the records are not on this computer")
        found = {n: r for n, r in json.loads(path.read_text(encoding="utf-8"))["networks"].items() if r["task"] == "sudoku" and r["verdict"] == "loses"}
        most = tuple(max((n for n in found if n.startswith(kind)), key=lambda n: found[n]["loss"]["mean"]) for kind in ("hrm", "trm-sudoku-att", "trm-sudoku-mlp"))
        self.assertEqual(most, a.SOLVERS)

    def test_fresh_puzzles(self):
        new = [v[0] for m in (a.SETS, a.SMALL_SETS) for v in m.values()] + [a.STREAM, a.TEST_SEED, a.SMALL_SEED, a.SOLVER_STREAM]
        old = {v[0] for m in (listening.BOARDS, listening.BOARDS_AFTER, sudoku_study.SETS) for v in m.values()} | {published.SEED}
        self.assertEqual(len(new), len(set(new)))
        self.assertFalse(set(new) & old)

    def test_command_line_on_a_whole_study(self):
        with tempfile.TemporaryDirectory() as folder:
            def put(name, record, arrays=None):
                (Path(folder) / name).mkdir()
                if arrays:
                    np.savez_compressed(Path(folder) / name / "solved.npz", **{f"{w}_{k}": v for w, d in arrays.items() for k, v in d.items()})
                    record["files"] = {"solved.npz": heldout.sha256_file(Path(folder) / name / "solved.npz")}
                (Path(folder) / name / "measures.json").write_text(json.dumps({"rule": a.DECISION_RULE, "part": name, "sets": {}, **record}), encoding="utf-8")

            for part in a.PARTS:
                board, half = part.split("-")
                put(part, {"kind": "boards", "entries": study(board=board)[int(half) * 10:int(half) * 10 + 10]})
            for name in a.SOLVERS:
                for arm, (record, arrays) in runs().items():
                    put(f"{name}-{arm}", {"kind": "published", "network": name, "arm": arm, **record}, arrays)
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(a.main(["decide", folder]), 0)
            word = {"asked": "repairs", "on": "stays", "price": "no-cost-shown"}
            self.assertEqual(json.loads(said.getvalue()), {"sixteenth": word, "quarter": word, "published": "repairs-elsewhere", **{n: word for n in a.SOLVERS}})


def tiny(name, seed=0, width=16):
    """Random weights with the names and the layout of a published network, but small."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5
    w = {"H_init": r(width) * 4, "L_init": r(width) * 4, "embed_tokens.embedding_weight": r(11, width), "lm_head.weight": r(11, width), "q_head.weight": r(2, width), "q_head.bias": torch.zeros(2), "puzzle_emb.weights": r(1, width)}
    for level in ("H_level", "L_level") if name.startswith("hrm") else ("L_level",):
        for i in range(4 if name.startswith("hrm") else 2):
            p = f"{level}.layers.{i}."
            if "mlp" in name:
                w |= {p + "mlp_t.gate_up_proj.weight": r(32, 97), p + "mlp_t.down_proj.weight": r(97, 16)}
            else:
                w |= {p + "self_attn.qkv_proj.weight": r(3 * width, width), p + "self_attn.o_proj.weight": r(width, width)}
            w |= {p + "mlp.gate_up_proj.weight": r(4 * width, width), p + "mlp.down_proj.weight": r(width, 2 * width)}
    return {"_orig_mod.model.inner." + k: v for k, v in w.items()}


@unittest.skipIf(torch is None, "needs PyTorch")
class FitTests(unittest.TestCase):
    """A few steps with tiny batches and small random networks, to see that the steps are the right ones. Nothing is learned here."""
    CPU = torch.device("cpu") if torch else None

    def source(self):
        boards, solutions, _ = sudoku.make_puzzles(3, 6, "cpu", 1, 8)
        rows = sudoku.PLACE.flatten()
        return tuple(np.asarray(v, dtype=np.int64)[:, rows] for v in (boards, solutions))

    def valid(self, x, y):
        grid = np.asarray(y).reshape(-1, 9, 9) - 1
        for g, b in zip(grid, np.asarray(x).reshape(-1, 9, 9) - 1):
            whole = set(range(1, 10))
            for k in range(9):
                self.assertEqual((set(g[k]), set(g[:, k]), set(g[k // 3 * 3:k // 3 * 3 + 3, k % 3 * 3:k % 3 * 3 + 3].flatten())), (whole,) * 3)
            self.assertTrue(((b == 0) | (b == g)).all())

    def test_the_stream_gives_valid_puzzles_in_a_fixed_order(self):
        one, two = a.Stream(self.source(), self.CPU, chunk=8), a.Stream(self.source(), self.CPU, chunk=8)
        x, y = one.take(11)
        self.valid(x, y)
        parts = [two.take(n) for n in (3, 8)]
        self.assertTrue(torch.equal(x, torch.cat([p[0] for p in parts])))
        self.assertGreater(len({tuple(v) for v in x.tolist()}), 9)

    def test_the_training_file(self):
        if not BLOCKS.exists():
            self.skipTest("the pieces are not on this computer")
        x, y = a.training_puzzles(a.blocks(BLOCKS.parent))
        self.assertEqual(x.shape, (4044, 81))
        self.valid(x[:200] + 1, y[:200] + 1)

    def test_the_loss_is_that_of_the_authors(self):
        logits, labels = torch.randn(3, 5, 11) * 4, torch.randint(0, 11, (3, 5))
        s = lambda v: 1 / (1 - v) if v < 0 else v + 1
        want = [np.mean([-np.log(s(float(logits[i, j, labels[i, j]])) / sum(s(float(v)) for v in logits[i, j])) for j in range(5)]) for i in range(3)]
        self.assertTrue(np.allclose(a.stablemax_loss(logits, labels).numpy(), want, atol=1e-6))

    def test_a_supervised_step_is_the_step_of_the_study(self):
        for name in a.SOLVERS:
            w = a.clean(tiny(name), self.CPU)
            for k, v in w.items():
                v.requires_grad_(k not in a.FIXED)
            net = a.build(w, name, self.CPU, torch.float32)
            self.assertEqual(net.prefix, 1 if name.startswith("hrm") else 16)
            calls, level = [], net.level
            net.level = lambda which, x: (calls.append((which, torch.is_grad_enabled())), level(which, x))[1]
            sound, state = net.embed(torch.randint(1, 11, (2, 81))), net.blank(2)
            ours, theirs = a.supervised(net, state, sound), net.step(state, sound)
            self.assertTrue(all(torch.allclose(p, q, atol=1e-5) for p, q in zip(ours, theirs)))
            mine = calls[:len(calls) // 2]
            self.assertEqual([c for c in mine if c[1]], [("L_level", True), ("H_level", True)] if name.startswith("hrm") else [("L_level", True)] * 6 + [("H_level", True)])
            self.assertTrue(all(c[1] for c in mine[-2:]))
            ours[0].sum().backward()
            self.assertTrue(w["L_level.layers.0.mlp.down_proj.weight"].grad.abs().sum() > 0)

    def test_only_asked_keeps_states_and_both_arms_draw_the_same(self):
        for name in a.SOLVERS:
            found = {}
            for arm in a.ARMS:
                stream = a.Stream(self.source(), self.CPU, chunk=64)
                average, r = a.train(tiny(name), name, arm, stream, self.CPU, torch.float32, 20, 4)
                found[arm] = r
                self.assertEqual((r["status"], r["skipped"], r["new"]), ("completed", 0, stream.used))
                first = a.clean(tiny(name), self.CPU)
                for k in average:
                    self.assertEqual(torch.equal(average[k], first[k]), k in a.FIXED, k)
            self.assertEqual(found["on"]["used"], 0)
            self.assertGreater(found["asked"]["used"], 0)
            self.assertLess(found["asked"]["used"], found["asked"]["new"])
            self.assertEqual(found["on"]["losses"][0], found["asked"]["losses"][0])  # the first step has no used state yet

    def test_half_precision_goes_the_same_way(self):
        """On the graphics card the network runs in half precision, with scaled gradients into weights of full precision."""
        name, found = "trm-sudoku-mlp-4", []
        for dtype in (torch.float32, torch.float16):
            average, r = a.train(tiny(name), name, "asked", a.Stream(self.source(), self.CPU, chunk=64), self.CPU, dtype, 6, 4)
            self.assertEqual((r["status"], r["skipped"]), ("completed", 0))
            self.assertTrue(all(v.dtype == torch.float32 for v in average.values()))
            found.append(r["losses"][0])
        self.assertAlmostEqual(*found, delta=0.02)

    def test_a_blank_start_forgets_and_a_used_one_does_not(self):
        """`solve` keeps the state for the next puzzle and pairs every score with the right puzzle."""
        x, y = (v.numpy() for v in a.Stream(self.source(), self.CPU, chunk=8).take(4))
        w = a.clean(tiny("trm-sudoku-att-3"), self.CPU)
        net = a.build(w, "trm-sudoku-att-3", self.CPU, torch.float32)
        state = net.blank(1)
        for board in (x[1], x[2]):
            for _ in range(16):
                state = net.step(state, net.embed(torch.from_numpy(board)[None]))
        said = net.answer(state).numpy()[0]
        y[2] = said
        got = a.solve(w, "trm-sudoku-att-3", (x, y), self.CPU, torch.float32, chunk=4)
        self.assertTrue(got["next"][1])
        self.assertEqual(got["blank"].shape, (4,))

    def test_a_whole_published_part(self):
        if not BLOCKS.exists():
            self.skipTest("the pieces are not on this computer")
        x, y = (v.numpy().astype(np.uint8) for v in a.Stream(self.source(), self.CPU, chunk=8).take(4))
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            r = a.solver("hrm-sudoku", "asked", Path(folder) / "x", BLOCKS.parent, "cpu", steps=2, batch=2, weights=tiny("hrm-sudoku"), arrays=((x, y), (x, y)))
            self.assertEqual({p.name for p in (Path(folder) / "x").iterdir()}, {"measures.json", "solved.npz", "weights.pt"})
            self.assertEqual((r["part"], r["status"]), ("hrm-sudoku-asked", "completed"))
            again = torch.load(Path(folder) / "x" / "weights.pt", weights_only=True)
            self.assertEqual(set(again), set(a.clean(tiny("hrm-sudoku"), self.CPU)))

    def test_a_whole_part_of_our_networks(self):
        """The real networks, two steps, two puzzles. No result is looked at."""
        folder = Path("runs/quiet/networks")
        if not folder.exists():
            self.skipTest("the networks are not on this computer")
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
            r = a.boards("sixteenth-1", folder, Path(out) / "x", "cpu", count=2, steps=2, batch=2, ticks=16, pool=8)
            self.assertEqual([e["seed"] for e in r["entries"]], list(a.SEEDS[10:]))
            self.assertTrue(all(e["arms"][arm]["status"] == "completed" for e in r["entries"] for arm in a.ARMS))
            saved = {arm: torch.load(Path(out) / "x" / f"{arm}.pt", weights_only=True) for arm in a.ARMS}
            first = torch.load(folder / "sixteenth-1/model-final.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["asked"]["seeds"], first["seeds"])
            self.assertFalse(torch.equal(saved["on"]["state_dict"]["own"], first["state_dict"]["own"]))


if __name__ == "__main__":
    unittest.main()
