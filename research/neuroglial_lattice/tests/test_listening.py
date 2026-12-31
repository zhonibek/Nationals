import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import change, exchange, held, held_boards, hum, notice, pulse, reading, selfcheck, way
from nglattice import listening as ls

try:
    import torch

    from nglattice import sudoku
    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None


def entry(group, k, needs, lost1=0.0, lost5=0.0, swing=2.0, whole=1.0, seed=None):
    """A network that solves nothing if the maze is there for less than `needs` ticks, and everything from then on."""
    dull = [whole if t >= needs else 0.0 for t in ls.TICKS]
    scores = {"blank-1": 0.95, "used-1": 0.95 * (1 - lost1), "blank-0.5": 0.6, "used-0.5": 0.6 * (1 - lost5)}
    return {"group": group, "study": group, "run": f"run-{k:02d}", "seed": k if seed is None else seed, "listen": {"whole": whole, "dull": dull}, "sets": {n: {"scores": scores, "swing": swing} for n in ls.AFTER}}


def study(slope=1.0, swing_gap=8, astro=22, territory=lambda k: 4 + k, own=0.0):
    """`slope`: how closely the lost share follows the listening time. `own`: what the kind of network costs LayerNorm on top of it."""
    out, rng = [], np.random.default_rng(3)
    cost = lambda n: float(np.clip(slope * (28 - n) / 28 + (1 - slope) * rng.random(), 0, 1))
    for g, n in {**ls.PARTS["seen"], **ls.PARTS["new"]}.items():
        for k in range(n):
            calm = g in ls.OTHER and k % 2 == 0
            needs = astro + k % 3 * 2 if g == "astro" else territory(k) if g == "territory" else 14 - swing_gap // 2 + k % 5 if calm else 14 + swing_gap // 2 + k % 5 if g in ls.OTHER else 2 + (k * 7) % 25
            c = cost(needs)
            out.append(entry(g, k, needs, c, float(np.clip(0.8 * (28 - needs) / 28 + (own if g == "territory" else 0) + rng.normal(0, 0.03), -1, 1)) if g in ("astro", "territory") else c, 0.0 if calm else 2.0))
    return out


def boards(loud=20, quiet=6):
    out = []
    for arm, needs in (("cell", loud), ("quarter", 12), ("sixteenth", quiet)):
        for k in range(20):
            e = entry(arm, k, needs + k % 4)
            out.append({"arm": arm, "seed": k, "listen": e["listen"], "sets": {n: {"scores": {"blank-1": 0.95, "used-1": 0.9}} for n in ls.BOARDS_AFTER}})
    return out


class RuleTests(unittest.TestCase):
    def setUp(self):
        """Fewer permutations and resamplings than in the check: the words on these studies do not depend on them."""
        kept = ls.PERMUTATIONS, ls.DRAWS
        ls.PERMUTATIONS, ls.DRAWS = 3000, 1000
        self.addCleanup(lambda: (setattr(ls, "PERMUTATIONS", kept[0]), setattr(ls, "DRAWS", kept[1])))

    def test_listening_time(self):
        e = entry("astro", 0, 9)
        e["listen"]["dull"] = [0.0, 0.0, 0.0, 0.1, 0.2, 0.4, 0.6, *[0.9] * 9]  # 0.4 after 8 ticks and 0.6 after 10
        self.assertAlmostEqual(ls.listening_time(e), 9.0)
        e["listen"] = {"whole": 0.8, "dull": [0.8] * 16}
        self.assertAlmostEqual(ls.listening_time(e), 0.5)  # half of it on the line from nothing at tick 0
        e["listen"] = {"whole": 1.0, "dull": [0.0] * 16}
        self.assertEqual(ls.listening_time(e), 30.0)
        self.assertFalse(ls.able({"listen": {"whole": 0.4}}))

    def test_verdicts(self):
        r = ls.verdict(study(), boards())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["swing"]["verdict"], r["lead"]["verdict"], r["sudoku"]["verdict"]), ("goes-with-it", "the-swing-keeps-them-listening", "explains-the-lead", "quieter-is-shorter"))
        self.assertEqual((r["networks"], len(r["groups"]), r["lead"]["networks"]), (115, 4, 55))
        self.assertLess(r["r"], -0.9)
        self.assertEqual(ls.verdict(study(slope=0.0), boards())["verdict"], "does-not-go-with-it")
        self.assertEqual(ls.verdict(study(swing_gap=0), boards())["swing"]["verdict"], "not-shown")
        self.assertEqual(ls.verdict(study(swing_gap=-8), boards())["swing"]["verdict"], "not-shown")
        self.assertEqual(ls.verdict(study(own=0.5), boards())["lead"]["verdict"], "does-not-explain-it")
        self.assertEqual(ls.verdict(study(territory=lambda k: 22 + k % 3 * 2), boards())["lead"]["verdict"], "no-lead")
        self.assertEqual(ls.verdict(study(), boards(quiet=20))["sudoku"]["verdict"], "not-shown")
        self.assertEqual(ls.verdict(study()[1:], boards())["verdict"], "incomplete")
        self.assertEqual(ls.verdict(study(), boards()[1:])["verdict"], "incomplete")

    def test_who_counts(self):
        entries = study()
        for e in entries:
            if e["group"] == "progressive" and e["seed"] < 5:
                e["listen"]["whole"] = 0.3  # does not solve the mazes at tick 32
            if e["group"] == "astro-mi300x" and e["seed"] < 6:
                for s in e["sets"].values():
                    s["scores"]["blank-0.5"] = 0.1  # cannot be tested at half size
        r = ls.verdict(entries, boards())
        self.assertEqual((r["networks"], r["groups"]["progressive"]["networks"], r["groups"]["astro-mi300x"]["networks"]), (104, 15, 9))

    def test_within_groups(self):
        """A difference between two groups alone does not make a correlation within them."""
        a, b = [1, 2, 3, 4, 5], [11, 12, 13, 14, 15]
        r = ls.within([("a", a, [2, 1, 3, 5, 4]), ("b", b, [22, 25, 21, 24, 23])], 2000)
        self.assertLess(abs(r["r"]), 0.6)
        self.assertGreater(r["p"], 0.05)
        self.assertAlmostEqual(ls.within([("a", a, [5, 4, 3, 2, 1])], 100)["r"], -1.0)
        self.assertEqual(ls.within([("a", a, [1, 1, 1, 1, 1])], 100)["r"], None)

    def test_the_rule_names_its_numbers(self):
        for text in ("115 networks of three kinds on 20 old mazes", "1, 2, 3, 4 or any even number up to 28", "read at tick 32", "half of what the network solves", "30 if it does not by tick 28", "less than half of the mazes", "256 fresh 5x5 mazes", "128 and 128 further mazes", "at least a quarter", "15 networks with LayerNorm per cell",
                     "20 trained with the progressive loss", "the 65 networks", "p < 0.001 (100,000 permutations", "less than 0.1 decades over the last 32 of 128", "p < 0.01 in a rank test", "35 original astrocytes and 20 networks", "95% interval of the kind (10,000", "less than a third", "at most 8 rounds"):
            self.assertIn(text, ls.DECISION_RULE)
        self.doCleanups()
        self.assertEqual((ls.T, ls.T4, ls.NEVER, ls.ABLE, ls.TESTABLE, ls.ALPHA, ls.DRAWS, ls.PERMUTATIONS, pulse.SETTLED), (32, 128, 30.0, 0.5, 0.25, 0.01, 10_000, 100_000, 0.1))
        self.assertEqual(ls.TICKS, (1, 2, 3, 4, *range(6, 29, 2)))
        self.assertEqual(sum(ls.PARTS["new"][g] for g in ls.OTHER), 65)

    def test_fresh_problems(self):
        seen = {v[0] for m in (reading.SETS, change.SETS, notice.SETS, exchange.SMALL, exchange.LARGE, hum.SETS, selfcheck.MAZES, pulse.ROW, pulse.QUIET, held.SETS, way.SETS, held_boards.SETS) for v in m.values()} | {notice.MOVED_SEED, hum.DRAW, selfcheck.SEED, pulse.ORDER}
        new = [v[0] for m in (ls.MAZES, ls.AFTER, ls.BOARDS, ls.BOARDS_AFTER) for v in m.values()]
        self.assertFalse(seen & set(new))
        self.assertEqual(len(new), len(set(new)))

    def test_command_line_on_a_whole_study(self):
        with tempfile.TemporaryDirectory() as folder:
            entries = study()
            for part, groups in ls.PARTS.items():
                (Path(folder) / part).mkdir()
                (Path(folder) / part / "measures.json").write_text(json.dumps({"part": part, "rule": ls.DECISION_RULE, "sets": ls.fingerprints(2), "countOverride": 2, "entries": [e for e in entries if e["group"] in groups]}), encoding="utf-8")
            (Path(folder) / "boards").mkdir()
            (Path(folder) / "boards" / "measures.json").write_text(json.dumps({"part": "boards", "rule": ls.DECISION_RULE, "sets": {}, "countOverride": 2, "entries": boards()}), encoding="utf-8")
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(ls.main(["decide", folder]), 0)
            self.assertEqual(json.loads(said.getvalue()), {"listening": "goes-with-it", "swing": "the-swing-keeps-them-listening", "lead": "explains-the-lead", "sudoku": "quieter-is-shorter"})


@unittest.skipIf(torch is None, "needs PyTorch")
class MeasureTests(unittest.TestCase):
    CPU = torch.device("cpu") if torch else None

    def test_the_input_is_taken_away(self):
        """A counter: the state is the sum of what came in, so the answer after k ticks of 1 and then 0 is k."""
        found = ls.listen(lambda s, u: s + u, lambda s: s, 0, 1, 0, ticks=8, at=(1, 3, 8))
        self.assertEqual(found, {"whole": 8, "dull": [1, 3, 8]})

    def test_mazes_by_hand(self):
        x, y = ls.build(ls.MAZES, 5)["listen-short"]
        for regulator in ("layernorm", "astro"):
            torch.manual_seed(3)
            model = NeuroglialLattice(LatticeConfig(channels=8, regulator=regulator, territory=(2, 4, 4))).eval()
            found = ls.listen_mazes(model, x, y, self.CPU, ticks=9, at=(2, 9))
            with torch.no_grad():
                sound = model.encode(torch.from_numpy(x)).unsqueeze(2)
                sound = torch.cat([sound, sound.new_zeros(5, 8, 5, *x.shape[-2:])], 2)
                h, s = torch.zeros_like(sound), model.astro.init_state(torch.zeros_like(sound)) if model.astro is not None else None
                for t in range(1, 10):
                    h, s = model.tick(h, sound if t <= 2 else sound.mean(0, keepdim=True).expand_as(sound), s)
                right = float((((model.readout(h[:, :, -1])[:, 0] > 0) == (torch.from_numpy(y) > 0.5)).flatten(1).all(1)).double().mean())
                logits, _ = model(torch.from_numpy(x), 9)
                whole = float((((logits[9][:, 0] > 0) == (torch.from_numpy(y) > 0.5)).flatten(1).all(1)).double().mean())
            self.assertAlmostEqual(found["dull"][0], right)
            self.assertAlmostEqual(found["whole"], whole)
            self.assertAlmostEqual(found["dull"][1], whole)

    def test_whole_run_on_a_few_networks(self):
        """The real packets, one network of every kind, 2 mazes per set; two files of sudoku networks. No result is looked at."""
        folder = Path("runs/pulse/check-packets")
        parts, extra = Path("runs/reading/parts"), Path("runs/pulse/pulse-packet.zip")
        boards_folder = {"cell": Path("runs/sudoku/study"), "quarter": Path("runs/quiet/networks"), "sixteenth": Path("runs/quiet/networks")}
        if not parts.exists() or not extra.exists() or not (boards_folder["cell"] / "cell-0").exists() or not (boards_folder["quarter"] / "quarter-0").exists():
            self.skipTest("the packets are not on this computer")
        import shutil

        every = ls.networks

        def few(*a):
            found = every(*a)
            self.assertEqual({g: sum(n[0] == g for n in found) for g in ls.PARTS[a[2]]}, ls.PARTS[a[2]])
            return [n for i, n in enumerate(found) if n[0] not in {m[0] for m in found[:i]}]

        ls.networks = few
        try:
            with tempfile.TemporaryDirectory() as scratch:
                folder = Path(scratch) / "packets"
                folder.mkdir()
                for p in [*parts.glob("*.bin"), extra]:
                    shutil.copyfile(p, folder / p.name)
                for arm, place in boards_folder.items():
                    for half in (0, 1):
                        (Path(scratch) / "nets" / f"{arm}-{half}").mkdir(parents=True)
                        shutil.copyfile(place / f"{arm}-{half}" / "model-final.pt", Path(scratch) / "nets" / f"{arm}-{half}" / "model-final.pt")
                for part in ls.PARTS:
                    ls.go(part, folder, Path(scratch) / "out" / part, device="cpu", count=2, ticks=32)
                ls.boards(Path(scratch) / "nets", Path(scratch) / "out" / "boards", device="cpu", count=2, ticks=15)
                r = ls.decide(Path(scratch) / "out")
                self.assertEqual((r["verdict"], sum(r["networks"].values())), ("incomplete", 10 + 60))
        finally:
            ls.networks = every


if __name__ == "__main__":
    unittest.main()
