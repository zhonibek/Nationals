import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import exchange, reading

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None

RNG = np.random.default_rng(1)


def cells_entry(group, k, own, other):
    wobble = 0.002 * (k % 5)
    m = {"asIs": own + wobble, "own": own + wobble, "other": other + 1.5 * wobble}
    return {"group": group, "study": group, "run": f"run-{k:02d}", "sets": {s: {h: {"loudness": v, "quiet": 0.5} for h, v in m.items()} for s in exchange.SMALL}}


def cells(single=(0.32, 0.45), pool=(0.60, 0.45), one=(0.09, 0.3), astro=(0.60, 0.3)):
    values = {"layernorm": single, "territory": pool, "onecell": one, "astro": astro}
    return [cells_entry(g, k, *values[g]) for g, n in exchange.KINDS.items() for k in range(n)]


def loud_entry(group, k, losses, blank=0.95):
    wobble = 0.004 * (k % 7)
    scores = {f"blank-{s:g}": blank for s in exchange.SIZES} | {f"used-{s:g}": blank - min(max(losses[s] + wobble, 0), blank) for s in exchange.SIZES}
    return {"group": group, "study": group, "run": f"run-{k:02d}", "sets": {name: {"loudness": 0.3, "scores": scores} for name in exchange.SMALL}}


def loud(pool, astro=None, single=None, blank=0.95):
    single = single or {0.25: 0.9, 0.5: 0.8, 1.0: 0.5, 2.0: 0.2}
    groups = {"layernorm": single, "territory": pool, "astro": astro or pool}
    return [loud_entry(g, k, groups[g], blank if g != "layernorm" else 0.95) for g in groups for k in range(exchange.KINDS[g])]


def size_entry(group, k, boards):
    e = {"group": group, "study": group, "run": f"run-{k:02d}", "boards": {}}
    for board, (blank, lost, loudness) in boards.items():
        s = {"loudness": loudness + 0.004 * k, "scores": {"blank-1": blank, "used-1": blank - lost + 0.004 * k}}
        e["boards"][board] = {"a": s, "b": s}
    return e


def sizes(small5=(0.95, 0.6, 0.32), small7=(0.9, 0.6, 0.3), large7=(0.97, 0.1, 0.35), n=15):
    return ([size_entry(exchange.TRAINED_SMALL, k, {"5x5": small5, "7x7": small7}) for k in range(n)] + [size_entry("larger", k, {"5x5": (0.9, 0.1, 0.3), "7x7": large7}) for k in range(5)]
            + [size_entry("layernorm", k, {"7x7": small7}) for k in range(60)])


class RuleTests(unittest.TestCase):
    def test_quiet_cells(self):
        r = exchange.cells_part(cells())
        json.dumps(r)
        self.assertEqual((r["layernorm"]["verdict"], r["astrocyte"]["verdict"]), ("silence-counts", "silence-counts"))
        self.assertAlmostEqual(r["layernorm"]["share"]["share"], 0.14 / 0.28, delta=0.02)
        self.assertEqual(exchange.cells_part(cells(single=(0.32, 0.58), pool=(0.60, 0.34)))["layernorm"]["share"]["verdict"], "most")
        self.assertEqual(exchange.cells_part(cells(single=(0.32, 0.36), pool=(0.60, 0.56)))["layernorm"]["share"]["verdict"], "part")
        self.assertEqual(exchange.cells_part(cells(single=(0.32, 0.30)))["layernorm"]["verdict"], "one-way")
        self.assertEqual(exchange.cells_part(cells(single=(0.32, 0.30), pool=(0.60, 0.62)))["layernorm"]["verdict"], "not-shown")
        self.assertEqual(exchange.cells_part(cells()[1:])["layernorm"]["verdict"], "incomplete")

    def test_loudness(self):
        r = exchange.loudness_part(loud({0.25: 0.8, 0.5: 0.4, 1.0: 0.1, 2.0: 0.05}, astro={0.25: 0.1, 0.5: 0.02, 1.0: 0.0, 2.0: 0.0}))
        json.dumps(r)
        self.assertEqual((r["verdict"], r["astro"]["verdict"], r["share"]["verdict"]), ("misses-when-quiet", "takes-it-anyway", "mostly-loudness"))
        self.assertAlmostEqual(r["share"]["share"], 0.3 / 0.4, delta=0.02)
        self.assertEqual(exchange.loudness_part(loud({0.25: 0.8, 0.5: 0.12, 1.0: 0.1, 2.0: 0.05}, single={0.25: 0.9, 0.5: 0.8, 1.0: 0.5, 2.0: 0.45}))["share"]["verdict"], "mostly-something-else")
        self.assertEqual(exchange.loudness_part(loud({0.25: 0.4, 0.5: 0.4, 1.0: 0.1, 2.0: 0.05}, blank=0.45))["verdict"], "cannot-tell")
        self.assertEqual(exchange.loudness_part(loud({0.25: 0.8, 0.5: 0.4, 1.0: 0.1, 2.0: 0.05})[1:])["verdict"], "incomplete")

    def test_sizes(self):
        r = exchange.size_part(sizes())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["sign"]["verdict"], r["able"]), ("the-training", "goes-with-the-score", [15, 15, 5]))
        self.assertEqual(exchange.size_part(sizes(small7=(0.9, 0.11, 0.3)))["verdict"], "the-maze")
        self.assertEqual(exchange.size_part(sizes(small7=(0.9, 0.35, 0.3)))["verdict"], "both")
        self.assertEqual(exchange.size_part(sizes(small5=(0.95, 0.1, 0.3), small7=(0.9, 0.1, 0.3)))["verdict"], "unclear")
        self.assertEqual(exchange.size_part(sizes(small7=(0.4, 0.3, 0.3)))["verdict"], "cannot-tell")
        self.assertEqual(exchange.size_part(sizes(n=14))["verdict"], "incomplete")

    def test_command_line_on_a_whole_study(self):
        """All parts complete: the file is written and the words are printed (the first real run stopped at the print, after the file)."""
        with tempfile.TemporaryDirectory() as folder:
            for part, entries in (("measure", loud({0.25: 0.5, 0.5: 0.4, 1.0: 0.1, 2.0: 0.05})), ("profiles", cells()), ("sizes", sizes())):
                (Path(folder) / part).mkdir()
                record = {"part": part, "rule": exchange.DECISION_RULE, "entries": entries, "sets": exchange.fingerprints(2), "countOverride": 2}
                (Path(folder) / part / "measures.json").write_text(json.dumps(record), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(exchange.main(["decide", folder]), 0)
            written = json.loads((Path(folder) / "exchange.json").read_text(encoding="utf-8"))
        words = json.loads(printed.getvalue())
        self.assertEqual(words, {"cells": {k: written["cells"][k]["verdict"] for k in ("layernorm", "astrocyte")}, "loudness": written["loudness"]["verdict"], "size": written["size"]["verdict"]})
        self.assertEqual(words["loudness"], "misses-when-quiet")

    def test_rule_names_its_numbers(self):
        for text in ("512 fresh 5x5", "256 fresh 7x7", "last 14 ", "95th percentile", "10,000 resamplings", "more than 2 s.e.", "at least 0.1", "fewer than 10", "60 LayerNorm", "20 per 32 cells", "35 original",
                     "15 networks trained on 5x5", "5 trained on 7x7", "fewer than 8 of the 15 or 4 of the 5", "75 LayerNorm", "p < 0.01", "128 ticks on 5x5 mazes and 256 on 7x7"):
            self.assertIn(text, exchange.DECISION_RULE)


@unittest.skipIf(torch is None, "needs PyTorch")
class MeasureTests(unittest.TestCase):
    def test_same_numbers_as_the_reading_check(self):
        x, y = reading.build(4)["read-in"]
        for regulator, territory in (("layernorm", (2, 4, 4)), ("layernorm-territory", (2, 4, 4)), ("astro", (2, 4, 4))):
            torch.manual_seed(3)
            model = NeuroglialLattice(LatticeConfig(channels=8, regulator=regulator, territory=territory))
            old = reading.evaluate(model, x, y, torch.device("cpu"), change=20, after=20)
            new = exchange.measure_one(model, x, y, torch.device("cpu"), "layernorm", ticks=20)
            self.assertAlmostEqual(new["loudness"], old["loudness"], places=5)
            self.assertEqual((new["scores"]["blank-1"], new["scores"]["used-1"]), (old["scores"]["blank"], old["scores"]["used"]))
            self.assertEqual(len(new["profile"]), exchange.POINTS)
            self.assertNotIn("scores", exchange.measure_one(model, x, y, torch.device("cpu"), "onecell", ticks=20))

    def test_plays_see_the_size_of_the_maze(self):
        """With a size of 0 the maze never enters; the state still runs on."""
        x, y = reading.build(4)["read-in"]
        torch.manual_seed(3)
        model = NeuroglialLattice(LatticeConfig(channels=8, regulator="layernorm"))
        with torch.no_grad():
            net = exchange.Lattice(model, x, y, torch.device("cpu"), 16)
            sounds = []
            model.tick, plain = (lambda h, sound, state: (sounds.append(sound), plain(h, sound, state))[1]), model.tick
            net.solved(net.blank, None, 0.5)
            self.assertEqual(len(sounds), 16)
            self.assertTrue(all(torch.equal(s, net.newer * 0.5) for s in sounds))

    def test_profile(self):
        h = torch.randn(3, 8, 6, 12, 12).abs() * (0.1 + 0.9 * torch.rand(3, 1, 6, 12, 12)) ** 3
        h[0, :, 0, 0, 0] = 0.0  # a dead cell
        a = exchange.activity(h)
        top, own = exchange.profile_of(a.double().numpy().ravel())
        same = exchange.reshaped(h, top, own)
        self.assertLess(float((same - h).abs().max()), 0.02 * float(h.abs().max()))
        flat = exchange.reshaped(h, top, np.linspace(0.6, 1.1, exchange.POINTS))  # a kind without quiet cells
        b = exchange.activity(flat)
        self.assertEqual(int((b < 0.5 * top).sum()), 1)  # only the dead one
        self.assertTrue(torch.equal(flat[:, :, 2:], h[:, :, 2:]))
        alive = a.flatten() > 0
        self.assertTrue(torch.equal(a.flatten()[alive].argsort(), b.flatten()[alive].argsort()))
        cos = torch.nn.functional.cosine_similarity(flat[:, :, :2], h[:, :, :2], dim=1)
        self.assertGreater(float(cos[a > 0].min()), 0.9999)

    def test_whole_run_on_a_few_networks(self):
        """The real packets, a few networks of each part, 2 mazes per set. No result is looked at. (All 135 and 80 networks ran like this on 2026-12-29, two minutes.)"""
        folder, larger = Path("runs/reading/parts"), Path("runs/larger/larger-packet.zip")
        if not folder.exists() or not larger.exists():
            self.skipTest("the packets are not on this computer")
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            ticks = exchange.T4, exchange.LARGE_TICKS
            exchange.T4, exchange.LARGE_TICKS = 16, 16
            defaults = [f.__defaults__ for f in (exchange.measure_one, exchange.profiles_one)]
            exchange.measure_one.__defaults__, exchange.profiles_one.__defaults__ = (16,), (16, None)
            try:
                every = exchange.networks
                # two networks of every kind
                def few(*a):
                    found = every(*a)
                    return [n for i, n in enumerate(found) if sum(m[0] == n[0] for m in found[:i]) < 2]

                exchange.networks = few
                for half in (0, 1):
                    exchange.go("measure", folder, out / f"m{half}", half=half, device="cpu", count=2)
                exchange.go("profiles", folder, out / "p", measures=[out / "m0", out / "m1"], device="cpu", count=2)
                exchange.go("sizes", folder, out / "s", larger=larger, device="cpu", count=2)
            finally:
                exchange.networks = every
                exchange.T4, exchange.LARGE_TICKS = ticks
                exchange.measure_one.__defaults__, exchange.profiles_one.__defaults__ = defaults
            r = exchange.decide(out)
            json.dumps(r)
            self.assertEqual({r["cells"]["layernorm"]["verdict"], r["loudness"]["verdict"], r["size"]["verdict"]}, {"incomplete"})
            parts = [json.loads(q.read_text(encoding="utf-8")) for q in sorted(out.rglob("measures.json"))]
            self.assertEqual(sorted((q["part"], len(q["entries"])) for q in parts), [("measure", 4), ("measure", 4), ("profiles", 8), ("sizes", 9)])


if __name__ == "__main__":
    unittest.main()
