import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import change, exchange, held, hum, notice, pulse, reading, selfcheck, way

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None


def entry(group, k, blank=0.95, used=0.1, maze=0.9, whole=0.95, third=0.1, between=0.1, quieter=None, seed=None):
    """`maze`, `whole`, `third`, `between`: scores with these treatments. `quieter`: (from a blank state, from the used one)."""
    wobble = 0.01 * (k % 3 - 1)
    q = quieter or (blank, used)
    scores = {"blank": blank, "used": used, "maze": maze + wobble, "way": whole + wobble, "between": between + wobble, "third": third + wobble, "quieter-blank": q[0], "quieter-used": q[1]}
    return {"group": group, "study": group, "run": f"run-{k:02d}", "seed": seed if seed is not None else k, "sets": {n: {"scores": scores, "news": [0.1, 0.4, 0.4, 0.5, 0.4, 0.5], "memory": [0.7] * 6, "loudness": 0.3 + wobble} for n in way.SETS}}


def study(stuck=13, whole=0.9, third=0.1, quieter=0.6, losing=41, easy=0.95):
    """60 networks per cell, of which the last four are those that nothing freed; `stuck` of the losing ones are not freed by the louder maze."""
    out = []
    for k in range(60):
        seed = way.UNFREED[k - 56] if k >= 56 else k
        if k < 60 - losing:
            out.append(entry("layernorm", k, used=0.94, maze=0.95, whole=0.95, third=0.94, quieter=(0.9, 0.9 * (quieter + 0.02 * (k % 2))), seed=seed))
        else:
            out.append(entry("layernorm", k, maze=0.2 if k >= 60 - stuck else 0.9, whole=whole if k >= 60 - stuck else easy, third=third, seed=seed))
    out += [entry("territory", k, used=0.93 if k < 14 else 0.3, quieter=(0.9, 0.9 * quieter)) for k in range(20)]
    return out + [entry("layernorm-mi300x", k) for k in range(15)] + [entry("larger", k, used=0.9, maze=0.95) for k in range(5)]


class RuleTests(unittest.TestCase):
    def test_verdicts(self):
        r = way.verdict(study())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["whole"]["verdict"], r["control"]["verdict"], r["quieter"]["verdict"]), ("higher-up", "nearly-all", "the-right-maze", "a-quieter-way-costs"))
        self.assertEqual((r["losing"], r["stuck"], r["freed"], r["whole"]["freed"], r["quieter"]["networks"]), (41, 13, 13, 41, 33))
        self.assertAlmostEqual(r["back"]["mean"], 0.8 / 0.85, delta=0.02)
        self.assertEqual(way.verdict(study(whole=0.2))["verdict"], "not-higher-up")
        self.assertEqual(way.verdict(study(whole=0.2))["whole"]["verdict"], "most")
        self.assertEqual(way.verdict(study(whole=0.525))["verdict"], "unclear")
        self.assertEqual(way.verdict(study(stuck=7))["verdict"], "too-few")
        self.assertEqual(way.verdict(study(whole=0.1, easy=0.4))["whole"]["verdict"], "not-most")
        self.assertEqual(way.verdict(study(third=0.9))["control"]["verdict"], "any-signal")
        self.assertEqual(way.verdict(study(third=0.4))["control"]["verdict"], "unclear")
        self.assertEqual(way.verdict(study(quieter=0.99))["quieter"]["verdict"], "not-shown")
        self.assertEqual(way.verdict(study()[1:])["verdict"], "incomplete")
        self.assertEqual(set(r["unfreed"]), {str(s) for s in way.UNFREED})
        self.assertTrue(all(v["loses"] and v["way"] > 0.8 for v in r["unfreed"].values()))

    def test_a_network_that_does_not_solve_the_quieter_way_from_a_blank_state_does_not_count(self):
        entries = study()
        for e in entries[:10]:
            for s in e["sets"].values():
                s["scores"]["quieter-blank"] = 0.4
        self.assertEqual(way.verdict(entries)["quieter"]["networks"], 23)

    def test_networks_of_the_looks_do_not_count(self):
        entries = study()
        for group, seeds in (("layernorm", sorted(reading.LOOKED)), ("territory", [9_550_002, 9_550_005, 9_550_006]), ("layernorm-mi300x", [9_300_000, 9_300_003, 9_300_006, 9_300_009])):
            for e, seed in zip([e for e in entries if e["group"] == group], seeds):
                e["seed"] = seed
        table = way.verdict(entries)["table"]
        self.assertEqual({g: v["networks"] for g, v in table.items()}, {"layernorm": 54, "territory": 17, "layernorm-mi300x": 11, "larger": 5})

    def test_another_network_from_the_same_seed_counts(self):
        """Four seeds of the looks on the other platform were trained on a T4, too. The first count left these networks out."""
        entries = study()
        for group, seeds in (("layernorm", [*sorted(reading.LOOKED), 9_300_000, 9_300_003, 9_300_006, 9_300_009]), ("layernorm-mi300x", [9_300_000, 9_300_003, 9_300_006, 9_300_009])):
            for e, seed in zip([e for e in entries if e["group"] == group], seeds):
                e["seed"] = seed
        table = way.verdict(entries)["table"]
        self.assertEqual((table["layernorm"]["networks"], table["layernorm-mi300x"]["networks"]), (54, 11))

    def test_the_real_groups_have_the_sizes_of_the_rule(self):
        folder = Path("runs/way/out")
        if not (folder / "cell" / "measures.json").exists():
            self.skipTest("the records are not on this computer")
        seeds = [e["seed"] for e in json.loads((folder / "cell" / "measures.json").read_text(encoding="utf-8"))["entries"]]
        self.assertEqual(sum(s not in way.LOOKED["layernorm"] for s in seeds), 54)

    def test_the_four_are_those_of_the_reading_check(self):
        folder = Path("runs/reading/out")
        if not folder.exists():
            self.skipTest("the records are not on this computer")
        mean = lambda e, k: np.mean([s["scores"][k] for s in e["reading"].values()])
        entries = [e for e in (json.loads(p.read_text(encoding="utf-8")) for p in folder.rglob("run-*.json")) if e["group"] == "layernorm" and e["seed"] not in reading.LOOKED]
        losing = [e for e in entries if mean(e, "blank") - mean(e, "used") >= 0.1]
        free = lambda e: any(mean(e, k) - mean(e, "used") > 0.5 * (mean(e, "blank") - mean(e, "used")) for k in ("bottom", "loud", "loud8"))
        self.assertEqual((len(losing), tuple(sorted(e["seed"] for e in losing if not free(e)))), (41, way.UNFREED))

    def test_the_rule_names_its_numbers(self):
        for text in ("384 fresh 5x5 mazes, 192 with", "60 networks with LayerNorm per cell", "20 with LayerNorm per 32 cells, 15 with LayerNorm per cell from another platform and 5", "4T = 128 ticks", "last 14 ticks", "first 16 ticks", "4 times as large", "54 networks", "at least 0.1",
                     "less than half of the loss", "above one half", "fewer than 8", "above 0.8", "below 0.25", "0.75 times", "less than a tenth", "at least half of the mazes"):
            self.assertIn(text, way.DECISION_RULE)
        self.assertEqual((way.T4, way.WINDOW, way.LOUD, way.LOUD_TICKS, way.QUIETER, way.MIN_LOSS, way.HALF, way.NEARLY, way.WRONG, way.MIN_STUCK), (128, 14, 4.0, 16, 0.75, 0.1, 0.5, 0.8, 0.25, 8))
        self.assertEqual({g: len(s) for g, s in way.LOOKED.items()}, {"layernorm": 6, "territory": 3, "layernorm-mi300x": 4, "larger": 0})
        self.assertFalse(way.LOOKED["layernorm"] & set(way.UNFREED))

    def test_fresh_mazes(self):
        seen = {v[0] for m in (reading.SETS, change.SETS, notice.SETS, exchange.SMALL, exchange.LARGE, hum.SETS, selfcheck.MAZES, pulse.ROW, pulse.QUIET, held.SETS) for v in m.values()} | {notice.MOVED_SEED, hum.DRAW, selfcheck.SEED, pulse.ORDER}
        self.assertFalse(seen & {v[0] for v in way.SETS.values()})

    def test_command_line_on_a_whole_study(self):
        with tempfile.TemporaryDirectory() as folder:
            entries = study()
            for part, groups in way.PARTS.items():
                (Path(folder) / part).mkdir()
                (Path(folder) / part / "measures.json").write_text(json.dumps({"part": part, "rule": way.DECISION_RULE, "sets": way.fingerprints(2), "countOverride": 2, "entries": [e for e in entries if e["group"] in groups]}), encoding="utf-8")
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(way.main(["decide", folder]), 0)
            self.assertEqual(json.loads(said.getvalue()), {"way": "higher-up", "whole": "nearly-all", "control": "the-right-maze", "quieter": "a-quieter-way-costs"})


@unittest.skipIf(torch is None, "needs PyTorch")
class MeasureTests(unittest.TestCase):
    CPU = torch.device("cpu") if torch else None

    def model(self, regulator):
        torch.manual_seed(3)
        m = NeuroglialLattice(LatticeConfig(channels=8, regulator=regulator, territory=(2, 4, 4)))
        with torch.no_grad():
            m.readout.bias += 0.3  # so that some mazes differ
        return m

    def test_the_part_from_below(self):
        """What a layer gets from the layer below, by hand: it is what changes in its drive if only the layer below has a state."""
        model = self.model("layernorm")
        w, h = way.Way(model), torch.randn(3, 8, 6, 12, 12)
        with torch.no_grad():
            for z in range(1, 6):
                only = torch.zeros_like(h)
                only[:, :, z - 1] = h[:, :, z - 1]
                self.assertTrue(torch.allclose(w.up(h)[:, :, z], (model.neighbours(only) - model.neighbours(only * 0))[:, :, z], atol=1e-5))
            self.assertEqual(float(w.up(h)[:, :, 0].abs().max()), 0.0)
            self.assertTrue(torch.allclose(w.up(h) + w.up(h, w.rest), model.neighbours(h) - model.neighbours(h * 0), atol=1e-5))

    def test_ticks(self):
        x, _ = way.build(4)["way-in"]
        for regulator in ("layernorm", "layernorm-territory"):
            model = self.model(regulator)
            with torch.no_grad():
                lattice, w, h = exchange.Lattice(model, x, x[:, 0], self.CPU, 16), way.Way(model), torch.randn(4, 8, 6, 12, 12).relu()
                self.assertTrue(torch.equal(w.tick(h, lattice.older, None)[0], model.tick(h, lattice.older, None)[0]))
                self.assertTrue(torch.allclose(w.tick(h, lattice.older, None, 4.0)[0], model.tick(h, lattice.older * 4, None)[0], atol=1e-6))
                strong = w.tick(h, lattice.older, None, 4.0, 4.0)[0]
                by_hand = 0.5 * h + 0.5 * torch.relu(model.norm(w.up(h, w.rest) + model.neighbours(h * 0) + 4 * (w.up(h) + lattice.older)))
                self.assertTrue(torch.allclose(strong, by_hand, atol=1e-4))

    def test_plays(self):
        x, y = way.build(6)["way-in"]
        model = self.model("layernorm")
        new = way.one(model, x, y, self.CPU, ticks=32)
        self.assertEqual(set(new["scores"]), set(way.PLAYS))
        self.assertEqual((len(new["news"]), len(new["memory"])), (6, 6))
        with torch.no_grad():
            lattice = exchange.Lattice(model, x, y, self.CPU, 32)
            h, state = lattice.usual()
            self.assertEqual((new["scores"]["blank"], new["scores"]["used"]), (lattice.solved(lattice.blank, lattice.blank_state, 1.0), lattice.solved(h, state, 1.0)))
            loud = notice.Player(model, self.CPU, 32)
            _, solved = loud.run((h, state), lambda t: lattice.newer * (4.0 if t <= 4 else 1.0), lattice.y_new)
            self.assertAlmostEqual(new["scores"]["maze"], solved.count("1") / 6)

    def test_news_by_hand(self):
        x, y = way.build(4)["way-in"]
        model = self.model("layernorm")
        with torch.no_grad():
            lattice, w, h = exchange.Lattice(model, x, y, self.CPU, 16), way.Way(model), torch.randn(4, 8, 6, 12, 12).relu()
            news, memory = w.news(h, lattice.older, lattice.newer)
            centre, rms = (lambda v: v - v.mean(1, keepdim=True)), (lambda v: float(v.pow(2).mean().sqrt()))
            drive, other = centre(model.neighbours(h) + lattice.older), h - h.roll(-1, 0)
            self.assertAlmostEqual(news[0], rms(centre((lattice.older - lattice.newer)[:, :, 0])) / rms(drive[:, :, 0]), places=5)
            self.assertAlmostEqual(news[3], rms(centre(w.up(other)[:, :, 3])) / rms(drive[:, :, 3]), places=5)
            self.assertAlmostEqual(memory[2], rms(centre(w.up(other, w.rest)[:, :, 2])) / rms(drive[:, :, 2]), places=5)

    def test_whole_run_on_a_few_networks(self):
        """The real packets, one network of every kind, 2 mazes per set. No result is looked at."""
        folder, packet = Path("runs/reading/parts"), Path("runs/larger/larger-packet.zip")
        if not folder.exists() or not packet.exists():
            self.skipTest("the packets are not on this computer")
        every, big = way.exchange.networks, way.larger

        def few(*a):
            found = every(*a)
            self.assertEqual({g: sum(n[0] == g for n in found) for g in a[2] if g != "larger"}, {g: n for g, n in a[2].items() if g != "larger"})
            return [n for i, n in enumerate(found) if n[0] not in {m[0] for m in found[:i]}]

        def one_of(*a):
            found = big(*a)
            self.assertEqual(len(found), 5)
            return found[:1]

        way.exchange.networks, way.larger = few, one_of
        try:
            with tempfile.TemporaryDirectory() as scratch:
                for part in way.PARTS:
                    way.go(part, folder, Path(scratch) / part, packet, device="cpu", count=2, ticks=32)
                r = way.decide(Path(scratch))
                self.assertEqual((r["verdict"], r["networks"]), ("incomplete", {"layernorm": 1, "territory": 1, "layernorm-mi300x": 1, "larger": 1}))
        finally:
            way.exchange.networks, way.larger = every, big


if __name__ == "__main__":
    unittest.main()
