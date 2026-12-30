import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import change, exchange, hum, notice, reading

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None


def bits(share, n=256):
    ones = round(min(max(share, 0.0), 1.0) * n)
    return "1" * ones + "0" * (n - ones)


def entry(group, k, back, part, loud=(0.32, 0.42), used=0.2, blank=0.9):
    """`back`: restored shares of cleared, hum, traces and dimmed."""
    wobble = 0.02 * (k % 3 - 1)
    solved = {"blank": bits(blank), "used": bits(used), **{p: bits(used + (blank - used) * (v + wobble)) for p, v in zip(hum.PLAYS[2:], back)}}
    s = {"solved": solved, "loudness": {"asIs": loud[0] * (1 + wobble), "withoutHum": loud[1] * (1 + wobble), "exchanged": loud[0]}, "parts": {"hum": part, "differs": 0.4, "input": 0.1},
         "course": {p: {str(t): 0.3 for t in hum.WATCH} for p in hum.PLAYS}, "readIn": {p: 0.8 for p in hum.PLAYS}, "dimmedTo": 0.7}
    return {"group": group, "study": group, "run": f"run-{k:02d}", "seed": k, "sets": {name: s for name in hum.SETS}}


def study(weak=(1.0, 0.9, 0.0, 0.0), strong=(1.0, 0.1, 0.0, 0.0), few=60, pool=(0.60, 0.66), **more):
    """Half of the networks per cell have a weak hum, half a strong one; only the first `few` lose anything."""
    out = [entry("layernorm", k, strong if k % 2 else weak, 0.65 + 0.001 * k if k % 2 else 0.35 + 0.001 * k, used=0.2 if k < few else 0.88, **more) for k in range(60)]
    return out + [entry("territory", k, weak, 0.2, loud=pool, used=0.88) for k in range(20)] + [entry("astro", k, weak, 0.2, used=0.89) for k in range(35)]


class RuleTests(unittest.TestCase):
    def test_two_kinds(self):
        r = hum.words(study())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["traces"], r["hum"], r["fresh"], r["losing"], r["freed"]), ("tells-them-apart", "they-suffice", "unclear", 60, 60, 60))
        self.assertEqual(r["limit"], {"right": 60, "of": 60, "strong": 30, "blocked": 30})
        self.assertLess(r["kinds"]["r"], -0.7)
        self.assertEqual(hum.words(study(weak=(1.0, 0.1, 0.0, 0.0), strong=(1.0, 0.9, 0.0, 0.0)))["verdict"], "does-not-tell")  # the other way round
        self.assertEqual(hum.words(study(strong=(1.0, 0.9, 0.0, 0.0)))["verdict"], "does-not-tell")

    def test_one_part_alone(self):
        word = lambda **k: (lambda r: (r["traces"], r["hum"]))(hum.words(study(**k)))
        self.assertEqual(word(weak=(1.0, 0.9, 0.9, 0.0), strong=(1.0, 0.8, 0.8, 0.0)), ("they-do-not", "it-does-not"))
        self.assertEqual(word(weak=(1.0, 0.1, 0.5, 0.0), strong=(1.0, 0.1, 0.5, 0.0)), ("unclear", "it-suffices"))
        self.assertEqual(word(weak=(1.0, 0.9, 0.0, 0.9), strong=(1.0, 0.8, 0.0, 0.8)), ("they-suffice", "louder-is-enough"))

    def test_who_counts(self):
        r = hum.words(study(strong=(0.3, 0.1, 0.0, 0.0)))  # clearing does not free half of them
        self.assertEqual((r["losing"], r["freed"], r["limit"]["of"]), (60, 30, 30))
        self.assertEqual(hum.words(study(few=9))["verdict"], "too-few")
        self.assertEqual(hum.words(study()[1:])["verdict"], "incomplete")
        entries = study()
        for e, seed in zip(entries, sorted(reading.LOOKED)):
            e["seed"] = seed
        self.assertEqual(hum.words(entries)["fresh"], 60 - len(reading.LOOKED))

    def test_gap(self):
        share = lambda **k: hum.words(study(**k))["gap"]
        g = share()
        self.assertAlmostEqual(g["share"], 1 - np.log(0.66 / 0.42) / np.log(0.60 / 0.32), delta=0.01)
        self.assertEqual(g["verdict"], "part")
        self.assertEqual(share(loud=(0.32, 0.55))["verdict"], "most")
        self.assertEqual(share(loud=(0.32, 0.33), pool=(0.60, 0.66))["share"] < 0, True)
        self.assertLess(g["low"], g["share"])
        self.assertLess(g["share"], g["high"])

    def test_the_rule_names_its_numbers(self):
        for text in ("60 with LayerNorm per cell, 20 with LayerNorm per 32 cells, 35 original astrocytes", "512 fresh 5x5 mazes", "4T = 128 ticks", "last 14 ticks", "54 networks per cell", "fewer than 10", "at least 0.1", "one half",
                     "p < 0.01 (100,000 permutations)", "10,000 resamplings", "limit 0.54"):
            self.assertIn(text, hum.DECISION_RULE)
        self.assertEqual((hum.T4, hum.WINDOW, hum.STRONG, hum.MIN_FREED, hum.MIN_LOSS, hum.ALPHA, hum.DRAWS, reading.PERMUTATIONS), (128, 14, 0.54, 10, 0.1, 0.01, 10_000, 100_000))

    def test_fresh_mazes(self):
        seen = {v[0] for m in (reading.SETS, change.SETS, notice.SETS, exchange.SMALL, exchange.LARGE) for v in m.values()} | {notice.MOVED_SEED}
        self.assertFalse(seen & ({v[0] for v in hum.SETS.values()} | {hum.DRAW}))

    def test_command_line_on_a_whole_study(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "measures.json").write_text(json.dumps({"part": "hum", "rule": hum.DECISION_RULE, "sets": hum.fingerprints(2), "countOverride": 2, "entries": study()}), encoding="utf-8")
            pause = Path(folder) / "pause.json"
            pause.write_text(json.dumps({"entries": [{"study": e["study"], "run": e["run"], "sets": {"a": {"solved": {"blank": bits(0.9), "used": bits(0.2), "empty": bits(0.2 if k % 2 else 0.85)}}}} for k, e in enumerate(study())]}), encoding="utf-8")
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(hum.main(["decide", folder, "--pause", str(pause)]), 0)
            self.assertEqual(json.loads(said.getvalue()), {"verdict": "tells-them-apart", "traces": "they-suffice", "hum": "unclear", "gap": "part"})
            self.assertGreater(json.loads((Path(folder) / "verdict.json").read_text(encoding="utf-8"))["emptyField"]["r"], 0.8)


@unittest.skipIf(torch is None, "needs PyTorch")
class MeasureTests(unittest.TestCase):
    def model(self, regulator="layernorm"):
        torch.manual_seed(3)
        return NeuroglialLattice(LatticeConfig(channels=8, regulator=regulator, territory=(2, 4, 4)))

    def state(self):
        torch.manual_seed(5)
        h = torch.rand(6, 8, 6, 12, 12)
        h[1, :, 0, 3, 4] = 0  # a cell without any activity
        return h

    def test_exchanged(self):
        h, keys = self.state(), torch.from_numpy(hum.draws("hum-in", 6, 144)[0])
        new = hum.exchanged(h, keys)
        self.assertTrue(torch.equal(new[:, :, 2:], h[:, :, 2:]))
        size = lambda v: v[:, :, :2].norm(dim=1)
        self.assertTrue(torch.allclose(size(new), size(h), atol=1e-5))
        self.assertEqual(float(new[1, :, 0, 3, 4].abs().max()), 0.0)
        ways = lambda v: (v[2, :, 1].flatten(1) / v[2, :, 1].flatten(1).norm(dim=0))[0].sort().values
        self.assertTrue(torch.allclose(ways(new), ways(h), atol=1e-5))  # the same directions, in other places
        self.assertGreater(float((new[2, :, 1] - h[2, :, 1]).abs().mean()), 0.05)

    def test_hum_and_traces(self):
        h = self.state()
        common = hum.hum_of(h)
        self.assertEqual(tuple(common.shape), (1, 8, 2, 1, 1))
        self.assertTrue(torch.allclose(common[0, :, 1, 0, 0], h[:, :, 1].mean((0, 2, 3))))
        only, rest = hum.entrance(h, common.expand_as(h[:, :, :2])), hum.entrance(h, h[:, :, :2] - common)
        self.assertTrue(torch.allclose(only[:, :, :2] + rest[:, :, :2], h[:, :, :2], atol=1e-6))
        self.assertTrue(torch.allclose(hum.hum_of(rest), torch.zeros_like(common), atol=1e-6))
        self.assertEqual(float((only[0, :, :2] - only[3, :, :2]).abs().max()), 0.0)  # nothing tells the mazes apart
        self.assertTrue(torch.equal(only[:, :, 2:], h[:, :, 2:]) and torch.equal(rest[:, :, 2:], h[:, :, 2:]))

    def test_the_ear(self):
        x, y = hum.build(5)["hum-in"]
        for regulator in ("layernorm", "layernorm-territory", "astro"):
            model, h = self.model(regulator), self.state()[:5]
            with torch.no_grad():
                ear, sound = hum.Ear(model, 3, torch.device("cpu")), notice.Player(model, torch.device("cpu"), 16).sound(x)
                lattice = exchange.Lattice(model, x, y, torch.device("cpu"), 16)
                self.assertAlmostEqual(ear.loudness(h, sound), lattice.loudness(h), places=6)  # that of the reading check
                like = hum.entrance(h, hum.hum_of(h).expand_as(h[:, :, :2]) * 0.8)
                less, factor = ear.dimmed(h, sound, like)
                self.assertTrue(0 < factor < 1)
                self.assertAlmostEqual(ear.loudness(less, sound), ear.loudness(like, sound), places=4)
                self.assertTrue(torch.allclose(less[:, :, :2], factor * h[:, :, :2]) and torch.equal(less[:, :, 2:], h[:, :, 2:]))
                parts = ear.parts(like, sound)
                recurrent, heard = ear.signals(like, sound)
                self.assertAlmostEqual(parts["hum"] + parts["differs"], float(recurrent.pow(2).mean() / (recurrent + heard).pow(2).mean()), places=5)

    def test_same_answers_as_the_reading_check(self):
        x, y = hum.build(6)["hum-in"]
        keys = hum.draws("hum-in", 6, 144)
        for regulator in ("layernorm", "layernorm-territory", "astro"):
            model = self.model(regulator)
            with torch.no_grad():
                model.readout.bias += 0.3  # so that some mazes differ
            old = reading.evaluate(model, x, y, torch.device("cpu"), change=20, after=20)
            new = hum.one(model, x, y, torch.device("cpu"), keys, ticks=20)
            self.assertEqual([notice.share(new["solved"][k]) for k in ("blank", "used", "cleared")], [old["scores"][k] for k in ("blank", "used", "bottom")])
            self.assertAlmostEqual(new["loudness"]["asIs"], old["loudness"], places=5)

    def test_a_trained_network_gives_the_known_answers(self):
        run = Path("runs/confirm/fits/astro-confirm-a-run-09/models/astro-confirm-a/run-09")
        if not run.exists():
            self.skipTest("the trained networks are not on this computer")
        model, x, y = notice.heldout.load_model(run, torch.device("cpu"))[0], *(v[:6] for v in reading.build()["read-in"])
        old = reading.evaluate(model, x, y, torch.device("cpu"))
        new = hum.one(model, x, y, torch.device("cpu"), hum.draws("hum-in", 6, 144))
        self.assertEqual([notice.share(new["solved"][k]) for k in ("blank", "used", "cleared")], [old["scores"][k] for k in ("blank", "used", "bottom")])
        self.assertAlmostEqual(new["loudness"]["asIs"], old["loudness"], places=5)
        self.assertAlmostEqual(new["readIn"]["used"], old["readIn"], places=5)

    def test_whole_run_on_a_few_networks(self):
        """The real packets, two networks of every kind, 2 mazes per set, 16 ticks. No result is looked at."""
        folder = Path("runs/reading/parts")
        if not folder.exists():
            self.skipTest("the packets are not on this computer")
        every = hum.exchange.networks

        def few(*a):
            found = every(*a)
            return [n for i, n in enumerate(found) if sum(m[0] == n[0] for m in found[:i]) < 2]

        hum.exchange.networks = few
        try:
            with tempfile.TemporaryDirectory() as scratch:
                for part in hum.PARTS:
                    hum.go(part, folder, Path(scratch) / part, device="cpu", count=2, ticks=16)
                r = hum.decide(Path(scratch))
                self.assertEqual((r["verdict"], r["networks"]), ("incomplete", 6))
                with self.assertRaises(SystemExit):
                    hum.go("others", folder, Path(scratch) / "others", device="cpu", count=2, ticks=16)
        finally:
            hum.exchange.networks = every


if __name__ == "__main__":
    unittest.main()
