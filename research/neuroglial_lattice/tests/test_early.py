import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import early

try:
    import torch

    from nglattice import change, swap
    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None

NAMES = {"arm": [("onecell", 20, "leaky-astro-onecell")], "reference": [("astro-rhythm", 20, "leaky-astro"), ("platform-t4", 15, "leaky-astro")],
         "layernorm": [("astro-confirm-a", 60, "leaky-layernorm")], "territory": [("cause-territory", 20, "leaky-layernorm-territory")]}


def share(value, within=20):
    """The ticks of 100 mazes of which `value` are solved, each `within` ticks after the change."""
    return [within] * round(100 * value) + [0] * (100 - round(100 * value))


def networks(group, after, blank=0.98):
    value = lambda v, k: v[k % len(v)] if isinstance(v, (list, tuple)) else v + 0.01 * (k % 2)
    out = []
    for study, n, variant in NAMES[group]:
        for k in range(n):
            times = {str(b): {"first": share(value(blank if b == 0 else after, k)), "knew": [1] * 100, "new": [0.5] * early.AFTER, "old": [0.1] * early.AFTER}
                     for b in early.BEFORE}
            out.append({"study": study, "run": f"run-{k:02d}", "variant": variant, "seed": k, "status": "evaluated", "cells": 5,
                        "ticks": early.T, "early": {name: times for name in early.SETS}, "zero": [3, 4, k]})
    return out


def everything(arm=0.2, reference=(0.97, 0.98, 0.96, 0.8), layernorm=(0.1, 0.3, 0.95), territory=(0.95, 0.96, 0.8), blank=0.98):
    return (networks("arm", arm, blank) + networks("reference", reference, (0.99, 0.98, 0.98, 0.83)) + networks("layernorm", layernorm)
            + networks("territory", territory))


class RuleTests(unittest.TestCase):
    def verdict(self, **groups):
        r = early.decide(everything(**groups))
        json.dumps(r)
        return r["verdict"]

    def test_verdicts(self):
        self.assertEqual(self.verdict(arm=[0.1, 0.2, 0.95]), "loses")
        self.assertEqual(self.verdict(arm=0.97), "keeps")
        self.assertEqual(self.verdict(arm=[0.6, 0.62], blank=[0.61, 0.63]), "weaker")  # solves less, but not because of the change
        self.assertEqual(self.verdict(arm=[0.97, 0.97, 0.97, 0.2]), "unclear")
        self.assertEqual(self.verdict(arm=0.0, blank=[0.1, 0.1, 0.9]), "cannot-solve")

    def test_control(self):
        """Without the known failure of LayerNorm in it, the measure decides nothing."""
        r = early.decide(everything(arm=[0.1, 0.2, 0.95], layernorm=0.97))
        self.assertEqual((r["verdict"], r["primary"]["verdict"], r["control"]["verdict"]), ("control-fails", "loses", "keeps"))

    def test_the_first_direction(self):
        self.assertEqual(early.decide(everything())["territory"]["verdict"], "helps")
        self.assertEqual(early.decide(everything(territory=(0.1, 0.3, 0.95)))["territory"]["verdict"], "not-shown")
        self.assertEqual(early.decide(everything(layernorm=(0.3, 0.6, 0.95), territory=0.05))["territory"]["verdict"], "worse")

    def test_incomplete(self):
        for k in (0, 25, 60, -1):
            entries = everything()
            del entries[k]
            self.assertEqual(early.decide(entries)["verdict"], "incomplete")

    def test_a_maze_solved_at_any_tick_counts_once(self):
        e = networks("arm", 0.4)[0]
        self.assertAlmostEqual(early.after_score(e), 0.4)
        self.assertAlmostEqual(early.solved(e, early.T, within=19), 0.0)

    def test_who_belongs(self):
        self.assertEqual([early.group_of(s, v) for s, v in (("onecell", "leaky-astro-onecell"), ("platform-t4", "leaky-astro"), ("platform-t4", "leaky-layernorm"),
                                                             ("cause-territory", "leaky-layernorm-territory"))], list(early.GROUPS))
        for other in (("cause-progressive", "leaky-layernorm"), ("damping", "leaky-astro"), ("astro-tuning-b", "leaky-astro-t2-244")):
            self.assertIsNone(early.group_of(*other))

    def test_repeats_are_counted(self):
        entries = everything()
        older = [{**e, "change": {"sets": {"5x5": {"first": {"zero": [3, 4, e["seed"]]}}}}} for e in entries]
        self.assertEqual(early.decide(entries, older)["repeated"], {"networks": 135, "identical": 135})
        older[0]["change"]["sets"]["5x5"]["first"]["zero"][0] = 9
        self.assertEqual(early.repeated(entries, older)["identical"], 134)


class MazeTests(unittest.TestCase):
    def test_mazes_are_fixed_and_new(self):
        a, b = early.build(8), early.build(8)
        self.assertTrue(all(np.array_equal(a[k][0], b[k][0]) for k in early.SETS))
        source = Path(early.__file__).parent
        for seed, *_ in early.SETS.values():
            text = f"{seed:_}"
            self.assertEqual([p.name for p in source.glob("*.py") if text in p.read_text(encoding="utf-8")], ["early.py"])


@unittest.skipIf(torch is None, "PyTorch is not installed")
class RunTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.x, self.y = early.build(6)["early-in"]

    def nets(self):
        for settings in ({"regulator": "layernorm"}, {"regulator": "astro"}):
            yield NeuroglialLattice(LatticeConfig(channels=8, depth=2, **settings))

    def test_states_are_kept_and_every_time_matches_a_run_of_its_own(self):
        cpu = torch.device("cpu")
        for net in self.nets():
            got = early.evaluate(net, self.x, self.y, 4, cpu, before=(0, 3, 8), after=20)
            x, y = torch.from_numpy(self.x), torch.from_numpy(self.y).flatten(1) > 0.5
            for before in (0, 3, 8):
                segments = [(x, before)] * bool(before) + [(x.roll(-1, 0), 20)]
                with torch.no_grad():
                    logits, _ = swap.trajectory(net, segments)
                shown = logits[before:] > 0
                for key, target in (("new", y.roll(-1, 0)), ("old", y)):
                    want = (shown == target).all(2).double().mean(1)
                    self.assertTrue(torch.allclose(torch.tensor(got[str(before)][key], dtype=torch.double), want))

    def test_first_tick(self):
        """A network that shows the older answer until the change and the new one from the third tick on."""
        case = self

        class Echo:
            config, astro = LatticeConfig(channels=1, depth=1), None
            targets = {case.x[k].tobytes(): case.y[k] for k in range(len(case.x))}

            def eval(self):
                return self

            def encode(self, x):
                return torch.from_numpy(np.stack([self.targets[a.numpy().tobytes()] for a in x])).float().reshape(len(x), 1, *x.shape[-2:])

            def tick(self, h, inject, state):
                count, shown, last = state or (0, torch.zeros_like(inject), inject)
                count = 1 if not torch.equal(last, inject) else count + 1
                shown = inject if count >= 3 else shown
                return shown * 2 - 1, (count, shown, inject)

            def readout(self, top):
                return top

        got = early.evaluate(Echo(), self.x, self.y, 6, torch.device("cpu"), before=(0, 5), after=6)
        self.assertEqual((got["0"]["first"], got["5"]["first"]), ([3] * 6, [3] * 6))
        self.assertEqual((got["5"]["knew"], got["0"]["knew"]), ([1] * 6, [0] * 6))
        self.assertEqual((got["5"]["old"][:3], got["5"]["new"][-1]), ([1.0, 1.0, 0.0], 1.0))


if __name__ == "__main__":
    unittest.main()
