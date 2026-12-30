import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import change, exchange, held, hum, notice, pulse, reading, selfcheck

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None


def pool_entry(group, k, usual, kept, swing=2.0, still=0.2, blank=0.6):
    """`usual` and `kept`: lost shares at half size as usual and with the regulator held."""
    wobble = 0.02 * (k % 3 - 1)
    scores = {}
    for way, loss in (("", usual), ("held-", kept)):
        scores |= {f"{way}blank-1": 0.95, f"{way}used-1": 0.93, f"{way}blank-0.5": blank, f"{way}used-0.5": blank * (1 - loss - wobble)}
    s = {"before": 0.95, "swing": swing, "stays": 0.9, "heldSwing": still, "scores": scores}
    return {"group": group, "study": group, "run": f"run-{k:02d}", "seed": k, "sets": {name: s for name in held.SETS}}


def pool(astro=0.02, other=0.4, usual_other=0.4, platform=0.02, able=35, calm=35, weak=20):
    out = [pool_entry("astro", k, 0.02, astro, still=0.2 if k < calm else 0.8, blank=0.6 if k < able else 0.1) for k in range(35)]
    out += [pool_entry("territory", k, usual_other, other, swing=0.0, still=0.0, blank=0.6 if k < weak else 0.1) for k in range(20)]
    return out + [pool_entry("astro-mi300x", k, 0.02, platform) for k in range(15)]


def cell(stays=0.0, broken=60, before=0.95):
    s = lambda k: {"before": before, "swing": 0.0, "stays": stays if k < broken else before, "heldSwing": None if k % 2 else 5.0}
    return [{"group": "layernorm", "study": "x", "run": f"run-{k:02d}", "seed": k, "sets": {name: s(k) for name in held.SETS}} for k in range(60)]


class RuleTests(unittest.TestCase):
    def test_pool(self):
        r = held.pool_part(pool())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["swing"]["verdict"], r["contrast"]["verdict"], r["platform"]["verdict"], r["able"], r["calmed"]), ("takes-it-held", "takes-it-held", "in-the-network", "takes-it-held", 35, 35))
        self.assertAlmostEqual(r["lost"]["mean"], 0.02, delta=0.005)
        self.assertAlmostEqual(r["contrast"]["difference"], 0.38, delta=0.01)
        r = held.pool_part(pool(astro=0.4))
        self.assertEqual((r["verdict"], r["contrast"]["verdict"]), ("loses-it", "not-shown"))
        self.assertEqual(held.pool_part(pool(astro=0.1))["verdict"], "unclear")
        self.assertEqual(held.pool_part(pool(usual_other=0.05))["verdict"], "control-fails")
        self.assertEqual(held.pool_part(pool(able=9))["verdict"], "cannot-tell")
        self.assertEqual(held.pool_part(pool(weak=7))["contrast"]["verdict"], "cannot-tell")
        r = held.pool_part(pool(calm=9))
        self.assertEqual((r["verdict"], r["swing"]["verdict"], r["calmed"]), ("takes-it-held", "cannot-tell", 9))
        self.assertEqual(held.pool_part(pool()[1:])["verdict"], "incomplete")

    def test_networks_of_the_look_do_not_count(self):
        entries = pool()
        for group, seeds in (("astro", [s for s in held.LOOKED if 9_530_000 <= s < 9_540_000]), ("territory", [s for s in held.LOOKED if s >= 9_550_000])):
            for e, seed in zip([e for e in entries if e["group"] == group], sorted(seeds)):
                e["seed"] = seed
        self.assertEqual(held.pool_part(entries)["fresh"], {"astro": 29, "territory": 17, "astro-mi300x": 15})

    def test_cell(self):
        self.assertEqual(held.cell_part(cell())["verdict"], "cannot-be-held")
        self.assertEqual(held.cell_part(cell(broken=30))["verdict"], "mixed")
        self.assertEqual(held.cell_part(cell(broken=15))["verdict"], "can-be-held")
        self.assertEqual(held.cell_part(cell()[1:])["verdict"], "incomplete")
        self.assertEqual(held.cell_part(cell())["networks"], 60)

    def test_the_rule_names_its_numbers(self):
        for text in ("35 networks with the original astrocyte, 20 with LayerNorm per 32 cells", "15 with the original astrocyte trained on another platform", "4T = 128 ticks", "last 14 ticks", "256 held ticks", "512 fresh 5x5 mazes", "at least a quarter",
                     "leaves 29 with the original astrocyte and 17", "below 0.1", "fewer than 10", "less than 0.5 decades over the last 32", "fewer than 8 networks", "60 networks with LayerNorm per cell", "held for 128 ticks", "54 not in the look", "three quarters"):
            self.assertIn(text, held.DECISION_RULE)
        self.assertEqual((held.T4, held.WINDOW, held.TAIL, held.HOLD, held.ABLE, held.MIN_ABLE, held.KEEPS, held.CALM), (128, 14, 32, 256, 0.25, 10, 0.1, 0.5))
        self.assertEqual((sum(9_530_000 <= s < 9_540_000 for s in held.LOOKED), sum(s >= 9_550_000 for s in held.LOOKED), len(reading.LOOKED)), (6, 3, 6))

    def test_fresh_mazes(self):
        seen = {v[0] for m in (reading.SETS, change.SETS, notice.SETS, exchange.SMALL, exchange.LARGE, hum.SETS, selfcheck.MAZES, pulse.ROW, pulse.QUIET) for v in m.values()} | {notice.MOVED_SEED, hum.DRAW, selfcheck.SEED, pulse.ORDER}
        self.assertFalse(seen & {v[0] for v in held.SETS.values()})

    def test_command_line_on_a_whole_study(self):
        with tempfile.TemporaryDirectory() as folder:
            for part, entries in (("pool", pool()), ("cell", cell())):
                (Path(folder) / part).mkdir()
                (Path(folder) / part / "measures.json").write_text(json.dumps({"part": part, "rule": held.DECISION_RULE, "sets": held.fingerprints(2), "countOverride": 2, "entries": entries}), encoding="utf-8")
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(held.main(["decide", folder]), 0)
            self.assertEqual(json.loads(said.getvalue()), {"held": "takes-it-held", "swing": "takes-it-held", "contrast": "in-the-network", "platform": "takes-it-held", "cell": "cannot-be-held"})


@unittest.skipIf(torch is None, "needs PyTorch")
class MeasureTests(unittest.TestCase):
    CPU = torch.device("cpu") if torch else None

    def model(self, regulator):
        torch.manual_seed(3)
        m = NeuroglialLattice(LatticeConfig(channels=8, regulator=regulator, territory=(2, 4, 4)))
        with torch.no_grad():
            m.readout.bias += 0.3  # so that some mazes differ
            if m.astro is not None:
                m.astro.modulate.weight.normal_(0, 0.3)  # so that the gain differs from channel to channel
        return m

    def test_what_is_held_is_what_the_regulator_did(self):
        """A tick with the values read in this very tick is the tick of the network."""
        x, y = held.build(5)["held-in"]
        for regulator in ("layernorm", "layernorm-territory", "astro"):
            model = self.model(regulator)
            with torch.no_grad():
                lattice, holder = exchange.Lattice(model, x, y, self.CPU, 16), held.Holder(model)
                h, state = lattice.blank, lattice.blank_state
                for _ in range(6):
                    pre = model.neighbours(h) + lattice.older
                    after, state = model.tick(h, lattice.older, state)
                    values = holder.read(pre, state)
                    exact = (values[0].exp(),) if model.astro is not None else values
                    self.assertTrue(torch.allclose(holder.tick(h, lattice.older, exact), after, atol=1e-5), regulator)
                    h = after

    def test_one_value_for_all_mazes(self):
        x, y = held.build(5)["held-in"]
        for regulator, count in (("layernorm", 2), ("layernorm-territory", 2), ("astro", 1)):
            model = self.model(regulator)
            with torch.no_grad():
                lattice, holder, seen = exchange.Lattice(model, x, y, self.CPU, 16), held.Holder(model), []
                h, state = lattice.blank, lattice.blank_state
                for _ in range(4):
                    pre = model.neighbours(h) + lattice.older
                    h, state = model.tick(h, lattice.older, state)
                    seen.append(holder.read(pre, state))
                values = holder.mean(seen)
            self.assertEqual(len(values), count)
            self.assertTrue(all(v.shape[0] == 1 for v in values))
            by_hand = sum(s[0][m] for s in seen for m in range(5)) / 20
            self.assertTrue(torch.allclose(values[0][0], by_hand.exp() if regulator == "astro" else by_hand, atol=1e-5))

    def test_not_held_is_the_exchange(self):
        x, y = held.build(6)["held-in"]
        for regulator in ("layernorm-territory", "astro"):
            model = self.model(regulator)
            new = held.one(model, x, y, self.CPU, "pool", ticks=36, hold=36)
            with torch.no_grad():
                lattice = exchange.Lattice(model, x, y, self.CPU, 36)
                h, state = lattice.usual()
                for size in held.SIZES:
                    self.assertEqual((new["scores"][f"blank-{size:g}"], new["scores"][f"used-{size:g}"]), (lattice.solved(lattice.blank, lattice.blank_state, size), lattice.solved(h, state, size)))
                energy = model(torch.from_numpy(x), 36, record_energy=True)[1].mean(0)[-32:]
            self.assertAlmostEqual(new["swing"], math.log10(float(energy.max() / energy.min())), places=4)
            self.assertEqual(set(new["scores"]), {f"{w}{s}-{z:g}" for w in ("", "held-") for s in ("blank", "used") for z in held.SIZES})
        self.assertNotIn("scores", held.one(self.model("layernorm"), x, y, self.CPU, "cell", ticks=36))

    def test_whole_run_on_a_few_networks(self):
        """The real packets, two networks of every kind, 2 mazes per set. No result is looked at."""
        folder = Path("runs/reading/parts")
        if not folder.exists():
            self.skipTest("the packets are not on this computer")
        every = held.exchange.networks

        def few(*a):
            found = every(*a)
            part = next(p for p in held.PARTS.values() if set(p) == set(a[2]))
            self.assertEqual({g: sum(n[0] == g for n in found) for g in part}, part)
            return [n for i, n in enumerate(found) if sum(m[0] == n[0] for m in found[:i]) < 2]

        held.exchange.networks = few
        try:
            with tempfile.TemporaryDirectory() as scratch:
                for part in held.PARTS:
                    held.go(part, folder, Path(scratch) / part, device="cpu", count=2, ticks=34, hold=34)
                r = held.decide(Path(scratch))
                self.assertEqual((r["pool"]["verdict"], r["pool"]["networks"], r["cell"]["verdict"], r["cell"]["networks"]), ("incomplete", 6, "incomplete", 2))
        finally:
            held.exchange.networks = every


if __name__ == "__main__":
    unittest.main()
