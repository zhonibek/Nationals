import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from nglattice import campaign, cause, swap
from nglattice.variants import ALL_VARIANTS

try:
    import torch

    from nglattice.model import ChannelLayerNorm, LatticeConfig, NeuroglialLattice, TerritoryLayerNorm, parameter_count
except ImportError:
    torch = None

T = 32


def entry(study, run, variant, own, after):
    curve = lambda value, ticks: [None] * 13 + [value] * (ticks - 13)
    sets = {k: {"single": [own] * 4 * T, "averaged": {"14": curve(own, 4 * T)}, "energyPerTick": [1.0] * 4 * T} for k in swap.SWAPPED}
    swapped = {k: {"single": [after] * 8 * T, "averaged": curve(after, 8 * T)} for k in swap.SWAPPED}
    return {"study": study, "run": f"run-{run:02d}", "variant": variant, "seed": run, "status": "evaluated", "cells": 5,
            "ticks": T, "sets": sets, "swap": swapped}


def reference(own=(0.90, 1.0), after=(0.1, 0.2, 0.3, 0.95, 0.2, 0.1)):
    others = [entry("astro-rhythm", k, "leaky-astro", 0.97, 0.95) for k in range(20)]  # also in the swap check's folder
    return others + [entry("platform-t4", k, "leaky-layernorm", own[k % len(own)], after[k % len(after)]) for k in range(60)]


def arm(name, after, own=0.95, n=20):
    study, variant, _, _ = cause.ARMS[name]
    value = lambda v, k: v[k % len(v)] if isinstance(v, (list, tuple)) else v + 0.002 * (k % 3)
    return [entry(study, k, variant, value(own, k), value(after, k)) for k in range(n)]


class RuleTests(unittest.TestCase):
    def verdicts(self, progressive, territory, ref=None):
        r = cause.decide(progressive + territory + (ref or reference()))
        json.dumps(r)
        return tuple(r["arms"][k]["verdict"] for k in ("progressive", "territory"))

    def test_verdicts(self):
        self.assertEqual(self.verdicts(arm("progressive", 0.93), arm("territory", [0.95, 0.95, 0.95, 0.3])), ("repairs", "helps"))
        self.assertEqual(self.verdicts(arm("progressive", [0.1, 0.2, 0.3, 0.95, 0.2]), arm("territory", 0.7)), ("not-shown", "not-shown"))
        high = reference(after=(0.95,))
        self.assertEqual(self.verdicts(arm("progressive", 0.2), arm("territory", 0.95), high), ("worse", "not-shown"))

    def test_an_arm_that_cannot_solve_the_task_is_not_judged_by_the_change(self):
        self.assertEqual(self.verdicts(arm("progressive", 0.95), arm("territory", 0.05, own=[0.1, 0.1, 0.9])), ("repairs", "cannot-solve"))

    def test_price_in_the_usual_test(self):
        r = cause.decide(arm("progressive", 0.9, own=0.95) + arm("territory", 0.6, own=0.7) + reference())["arms"]
        self.assertEqual((r["progressive"]["price"], r["territory"]["price"]), ("no-cost-shown", "costs"))

    def test_incomplete(self):
        self.assertEqual(self.verdicts(arm("progressive", 0.9, n=19), arm("territory", 0.9)), ("incomplete", "repairs"))
        self.assertEqual(self.verdicts(arm("progressive", 0.9), arm("territory", 0.9), reference()[:-1]), ("incomplete", "incomplete"))

    def test_earlier_records_check_the_evaluation_and_give_no_verdict(self):
        ref, networks = reference(), arm("progressive", 0.9) + arm("territory", 0.2)
        changed = [dict(e, swap=entry("", 0, "", 0.0, 0.31)["swap"]) if e["run"] == "run-02" else e for e in ref]
        r = cause.decide(networks + changed, ref)
        self.assertEqual((r["repeated"]["networks"], r["repeated"]["largestOwn"]), (60, 0))
        self.assertAlmostEqual(r["repeated"]["largestSwap"], 0.01)
        self.assertEqual(r["verdictsWithEarlierRecords"], {k: v["verdict"] for k, v in r["arms"].items()})
        self.assertEqual({k: v["verdict"] for k, v in cause.decide(networks, ref)["arms"].items()}, dict.fromkeys(cause.ARMS, "incomplete"))

    def test_replacement_fits_belong_to_their_arm(self):
        self.assertEqual(cause.arm_of("cause-progressive-r1", "leaky-layernorm"), "progressive")
        self.assertIsNone(cause.arm_of("cause-progressive", "leaky-layernorm-territory"))
        self.assertIsNone(cause.arm_of("progressive", "leaky-layernorm"))

    def test_seeds_are_used_once_and_apart(self):
        """Each range is in the ledger, is refused for a new campaign and overlaps nothing else."""
        ranges = [(first, first + cause.PER_ARM - 1) for _, _, _, first in cause.ARMS.values()]
        for first, last in ranges:
            with self.assertRaises(ValueError):
                campaign.check_seed_range(first, last)
            campaign.check_seed_range(first, last, [r for r in campaign.consumed_ranges() if tuple(r[:2]) != (first, last)])
        self.assertLess(ranges[0][1], ranges[1][0])
        self.assertTrue(all(v in ALL_VARIANTS for _, v, _, _ in cause.ARMS.values()))

    def test_the_pilot_reads_training_accuracy_only(self):
        record = {"status": "completed", "final": {"splits": {"in": {"exact": {"T": 0.93}}}}}
        self.assertTrue(cause.learns(record))
        self.assertFalse(cause.learns({**record, "status": "diverged"}))
        record["final"]["splits"]["in"]["exact"]["T"] = 0.89
        self.assertFalse(cause.learns(record))

    def test_pack_refuses_other_networks(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / cause.FITS / "x/models/cause-progressive/run-00"
            run.mkdir(parents=True)
            (run / "model-final.pt").write_bytes(b"w")
            (run / "run.json").write_text(json.dumps({"variant": "leaky-layernorm", "args": {"progressive": 0.0}, "files": {}}))
            with self.assertRaisesRegex(ValueError, "not a network of this study"):
                cause.pack("arms", Path(tmp) / "p.zip", None, Path(tmp))
            (run / "run.json").write_text(json.dumps({"variant": "leaky-layernorm", "args": {"progressive": 0.01},
                                                      "files": {"model-final.pt": hashlib.sha256(b"w").hexdigest()}}))
            with self.assertRaisesRegex(ValueError, "wanted 20 each"):
                cause.pack("arms", Path(tmp) / "p.zip", None, Path(tmp))


@unittest.skipIf(torch is None, "needs torch")
class TerritoryNormTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.x = torch.randn(2, 5, 4, 8, 8) * torch.logspace(-2, 1, 8)[None, None, None, None, :] + 0.3

    def test_a_territory_of_one_cell_is_layernorm(self):
        self.assertTrue(torch.allclose(TerritoryLayerNorm(5, (1, 1, 1))(self.x), ChannelLayerNorm(5)(self.x), atol=1e-5))

    def test_statistics_are_those_of_the_block(self):
        out = TerritoryLayerNorm(5, (2, 4, 4))(self.x)
        for z in range(0, 4, 2):
            for y in range(0, 8, 4):
                for x in range(0, 8, 4):
                    for b in range(2):
                        block = self.x[b, :, z:z + 2, y:y + 4, x:x + 4]
                        want = (block - block.mean()) / torch.sqrt(block.var(unbiased=False) + 1e-5)
                        self.assertTrue(torch.allclose(out[b, :, z:z + 2, y:y + 4, x:x + 4], want, atol=1e-4))

    def test_a_quiet_cell_stays_quiet(self):
        x = torch.randn(2, 5, 4, 8, 8)
        x[:, :, 0, 0, 0] *= 0.03  # well above the epsilon under the root
        spread = lambda layer: float(layer(x).detach()[:, :, 0, 0, 0].std(1).mean())
        self.assertGreater(spread(ChannelLayerNorm(5)), 0.9)  # one cell alone is always blown up to full size
        self.assertLess(spread(TerritoryLayerNorm(5, (2, 4, 4))), 0.1)

    def test_only_the_norm_differs_from_the_reference(self):
        nets = []
        for variant in ("leaky-layernorm", "leaky-layernorm-territory"):
            torch.manual_seed(11)
            nets.append(NeuroglialLattice(LatticeConfig(**ALL_VARIANTS[variant])))
        a, b = (n.state_dict() for n in nets)
        self.assertEqual(list(a), list(b))
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertEqual(*(parameter_count(n) for n in nets))

    def test_a_lattice_that_does_not_fit_is_refused(self):
        with self.assertRaisesRegex(ValueError, "multiple of the territory"):
            TerritoryLayerNorm(5, (2, 4, 4))(torch.randn(1, 5, 4, 6, 8))
        with self.assertRaises(ValueError):
            LatticeConfig(regulator="layernorm-territory", depth=5).validate()

    def test_old_checkpoints_keep_their_configuration(self):
        new = LatticeConfig(regulator="layernorm").to_dict()
        old = {"in_channels", "channels", "depth", "cell", "regulator", "leak", "territory", "astro_channels",
               "astro_tau_min", "astro_diffusion", "astro_fixed_tau", "astro_damping"}
        self.assertEqual(set(new) - old, {"input_gain", "norm_floor"})  # added 2026-12-27 and 28; a record without them means a gain of 1 and no floor
        self.assertEqual(LatticeConfig(**{k: v for k, v in new.items() if k in old}).to_dict(), new)


if __name__ == "__main__":
    unittest.main()
