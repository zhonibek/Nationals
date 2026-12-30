import contextlib
import io
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import change, exchange, hum, notice, pulse, reading, selfcheck

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None


def row_entry(group, k, scores, first=0.95, pulsed=0.95):
    """64 streams of 8 problems with these shares solved among problems 2 to 8, a little different from network to network."""
    row, rng = {}, np.random.default_rng(k)
    for m in pulse.MODES:
        solved = np.zeros((64, 8), int)
        share = min(max(scores[m] + 0.03 * (k % 3 - 1), 0.0), 1.0)
        rest = np.zeros(64 * 7, int)
        rest[:round(share * rest.size)] = 1
        solved[:, 1:] = rng.permutation(rest).reshape(64, 7)
        solved[:round((pulsed if m == "pulse" else first) * 64), 0] = 1
        row[m] = "".join(map(str, solved.flatten()))
    return {"group": group, "study": group, "run": f"run-{k:02d}", "seed": k, "row": row}


def rows(pulsed=0.85, steady=0.5, never=0.2, told=0.9, few=60, others=0.88, first=0.95, usual=0.95):
    out = []
    for k in range(60):
        scores = {"never": never, "told": told, "pulse": pulsed, "steady": steady} if k < few else dict.fromkeys(pulse.MODES, told)
        out.append(row_entry("layernorm", k, scores, usual, first))
    return out + [row_entry("territory", k, {"never": 0.85, "told": 0.9, "pulse": others, "steady": 0.8}, usual, first) for k in range(20)]


def swings(settled=0.3, swinging=0.05, control=0.4, able=60, blank=0.6):
    """Of the 65 networks every second one has settled; only the first `able` solve enough mazes of half size."""
    out, k = [], 0
    for group, n in pulse.PARTS["swing"].items():
        for i in range(n):
            both = group in pulse.BOTH
            calm = both and i % 2 == 0
            loss = (settled if calm else swinging) if both else control if group == "territory" else 0.02
            loss, b = loss + 0.02 * (i % 3 - 1), blank if not both or k < able else 0.1
            k += both
            scores = {"blank-1": 0.95, "used-1": 0.93, "blank-0.5": b, "used-0.5": b * (1 - loss)}
            s = {"scores": scores, "swing": 0.01 if calm or group == "territory" else 1.5, "loudness": 0.6, "loudest": 0.8}
            out.append({"group": group, "study": group, "run": f"run-{i:02d}", "seed": k, "sets": {name: s for name in pulse.QUIET}})
    return out


class RuleTests(unittest.TestCase):
    def test_row(self):
        r = pulse.row_part(rows())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["rhythm"], r["price"]["verdict"], r["harmed"], r["fresh"], r["losing"]), ("helps", "the-rhythm", "no-cost-shown", [], 60, 60))
        self.assertAlmostEqual(r["regained"]["pulse"]["mean"], 0.65 / 0.7, delta=0.03)
        self.assertEqual(pulse.row_part(rows(pulsed=0.3))["verdict"], "does-not-help")
        self.assertEqual(pulse.row_part(rows(pulsed=0.85)[:30] + rows(pulsed=0.25)[30:])["verdict"], "unclear")
        self.assertEqual(pulse.row_part(rows(pulsed=0.8, steady=0.8))["rhythm"], "not-shown")
        self.assertEqual(pulse.row_part(rows(first=0.8))["price"]["verdict"], "costs")
        self.assertEqual(pulse.row_part(rows(few=9))["verdict"], "too-few")
        self.assertEqual(pulse.row_part(rows()[1:])["verdict"], "incomplete")

    def test_harm_is_named(self):
        r = pulse.row_part(rows(others=0.4))
        self.assertEqual(len(r["harmed"]), 20)
        self.assertTrue(all(h["network"].startswith("territory") for h in r["harmed"]))

    def test_networks_of_the_look_do_not_count(self):
        entries = rows()
        for e, seed in zip(entries, sorted(reading.LOOKED)):
            e["seed"] = seed
        self.assertEqual(pulse.row_part(entries)["fresh"], 60 - len(reading.LOOKED))

    def test_swing(self):
        word = lambda **k: pulse.swing_part(swings(**k))["verdict"]
        r = pulse.swing_part(swings())
        json.dumps(r)
        self.assertEqual((r["verdict"], sum(r["settled"][g] for g in pulse.BOTH), r["settled"]["astro"]), ("needs-the-swing", 34, 0))
        self.assertAlmostEqual(r["settledLost"]["mean"], 0.3, delta=0.01)
        self.assertEqual(word(settled=0.03), "takes-it-without")
        self.assertEqual(word(settled=0.3, swinging=0.3), "unclear")
        self.assertEqual(word(settled=0.095, swinging=0.02), "unclear")  # more than the others, but too little
        self.assertEqual(word(able=14), "cannot-tell")
        self.assertEqual(word(settled=0.03, control=0.05), "control-fails")
        self.assertEqual(pulse.swing_part(swings()[1:])["verdict"], "incomplete")

    def test_the_rule_names_its_numbers(self):
        for text in ("60 networks with LayerNorm per cell and 20 with LayerNorm per 32 cells", "eight mazes in a row, 64 streams", "between 192 and 256 ticks", "at most 14 ticks", "8 times as large in the first 4 of every 32 ticks", "1.875 times",
                     "mazes 2 to 8", "at least 0.1", "54 networks per cell", "fewer than 10", "more than 0.05", "the tuned one (45), the damped one (15)", "at once (5); 35 original", "0.1 decades over the last 32", "at least a quarter", "fewer than 8"):
            self.assertIn(text, pulse.DECISION_RULE)
        self.assertEqual((3 * pulse.BASE, 4 * pulse.BASE, pulse.PROBLEMS, pulse.STREAMS, pulse.WINDOW), (192, 256, 8, 64, 14))
        self.assertEqual((pulse.LOUD, pulse.LOUD_TICKS, pulse.CYCLE, pulse.STEADY, pulse.T4 // 4), (8.0, 4, 32, 1.875, 32))
        self.assertEqual((pulse.MIN_LOSS, pulse.MIN_LOSING, pulse.HALF, pulse.HARM, pulse.ABLE, pulse.MIN_ABLE, pulse.KEEPS, pulse.SETTLED), (0.1, 10, 0.5, 0.05, 0.25, 8, 0.1, 0.1))

    def test_fresh_mazes(self):
        seen = {v[0] for m in (reading.SETS, change.SETS, notice.SETS, exchange.SMALL, exchange.LARGE, hum.SETS, selfcheck.MAZES) for v in m.values()} | {notice.MOVED_SEED, hum.DRAW, selfcheck.SEED}
        self.assertFalse(seen & ({v[0] for m in (pulse.ROW, pulse.QUIET) for v in m.values()} | {pulse.ORDER}))

    def test_command_line_on_a_whole_study(self):
        with tempfile.TemporaryDirectory() as folder:
            for part, entries in (("row", rows()), ("swing", swings())):
                (Path(folder) / part).mkdir()
                (Path(folder) / part / "measures.json").write_text(json.dumps({"part": part, "rule": pulse.DECISION_RULE, "sets": pulse.fingerprints(2), "countOverride": 2, "entries": entries}), encoding="utf-8")
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(pulse.main(["decide", folder]), 0)
            self.assertEqual(json.loads(said.getvalue()), {"row": "helps", "rhythm": "the-rhythm", "price": "no-cost-shown", "swing": "needs-the-swing"})


@unittest.skipIf(torch is None, "needs PyTorch")
class MeasureTests(unittest.TestCase):
    CPU = torch.device("cpu") if torch else None

    def model(self, regulator="layernorm"):
        torch.manual_seed(3)
        m = NeuroglialLattice(LatticeConfig(channels=8, regulator=regulator, territory=(2, 4, 4)))
        with torch.no_grad():
            m.readout.bias += 0.3  # so that some mazes differ
        return m

    def short(self, streams=3):
        x, y, _ = pulse.rows(12, streams)
        return x, y, np.random.default_rng(1).integers(15, 21, (streams, pulse.PROBLEMS)).cumsum(1)

    def test_same_answers_as_the_self_check(self):
        x, y, last = self.short()
        for regulator in ("layernorm", "layernorm-territory", "astro"):
            model = self.model(regulator)
            old = selfcheck.one_lattice(model, x, y, self.CPU, last=last)["solved"]
            new = pulse.row_one(model, x, y, last, self.CPU)
            for m in ("never", "told"):
                self.assertEqual(new[m], "".join(str(int(v)) for v in old[selfcheck.MODES["lattices"].index(m)].flatten()))

    def test_what_enters(self):
        """The sound of every mode at every tick: the maze of the stream, 8 times as large in the first 4 of 32 ticks, or 1.875 times all the time."""
        x, y, last = self.short(2)
        model, sounds = self.model(), []
        plain = model.tick
        model.tick = lambda h, sound, state: (sounds.append(sound.clone()), plain(h, sound, state))[1]
        pulse.row_one(model, x, y, last, self.CPU)
        with torch.no_grad():
            code = model.encode(torch.from_numpy(x).flatten(0, 1)).unflatten(0, x.shape[:2])
        self.assertEqual(len(sounds), last.max())
        for t, sound in enumerate(sounds):
            self.assertEqual(float(sound[:, :, 1:].abs().max()), 0.0)  # only the bottom layer hears it
            for s in range(2):
                here = code[s, min(int((last[s] <= t).sum()), pulse.PROBLEMS - 1)]
                for k, gain in enumerate((1.0, 1.0, 8.0 if t % 32 < 4 else 1.0, 1.875)):
                    self.assertTrue(torch.allclose(sound[2 * k + s, :, 0], gain * here, atol=1e-5))

    def test_swing_and_quiet_maze(self):
        x, y = pulse.build(pulse.QUIET, 5)["pulse-in"]
        for regulator in ("layernorm-territory", "astro"):
            model = self.model(regulator)
            new = pulse.swing_one(model, x, y, self.CPU, ticks=20)
            with torch.no_grad():
                lattice = exchange.Lattice(model, x, y, self.CPU, 20)
                h, state = lattice.usual()
                self.assertEqual([new["scores"][k] for k in ("blank-0.5", "used-0.5", "used-1")], [lattice.solved(lattice.blank, lattice.blank_state, 0.5), lattice.solved(h, state, 0.5), lattice.solved(h, state, 1.0)])
                energy = model(torch.from_numpy(x), 20, record_energy=True)[1].mean(0)[-5:]
            self.assertAlmostEqual(new["swing"], math.log10(float(energy.max() / energy.min())), places=4)

    def test_whole_run_on_a_few_networks(self):
        """The real packets, two networks of every kind, a few mazes. No result is looked at."""
        folder, more = Path("runs/reading/parts"), Path("runs/pulse/pulse-packet.zip")
        if not folder.exists() or not more.exists():
            self.skipTest("the packets are not on this computer")
        every, ends = pulse.networks, selfcheck.ends

        def few(*a):
            found = every(*a)
            self.assertEqual({g: sum(n[0] == g for n in found) for g in pulse.PARTS[a[2]]}, pulse.PARTS[a[2]])
            return [n for i, n in enumerate(found) if sum(m[0] == n[0] for m in found[:i]) < 2]

        pulse.networks, selfcheck.ends = few, lambda streams, base, seed: ends(streams, 4, seed)
        try:
            with tempfile.TemporaryDirectory() as scratch:
                packets = Path(scratch) / "packets"
                packets.mkdir()
                for p in [*folder.glob("*.bin"), more]:
                    shutil.copyfile(p, packets / p.name)
                for part in pulse.PARTS:
                    pulse.go(part, packets, Path(scratch) / "out" / part, device="cpu", count=8, streams=2, ticks=16)
                r = pulse.decide(Path(scratch) / "out")
                self.assertEqual((r["row"]["verdict"], r["row"]["networks"], r["swing"]["verdict"], r["swing"]["networks"]), ("incomplete", 4, "incomplete", 10))
        finally:
            pulse.networks, selfcheck.ends = every, ends


if __name__ == "__main__":
    unittest.main()
