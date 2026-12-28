import json
import tempfile
import unittest
from pathlib import Path

from nglattice import campaign, floor, reading, readout
from nglattice.variants import ALL_VARIANTS

from test_cause import entry
from test_remedies import record, with_loudness

try:
    import torch

    from nglattice.dtnet import config_from_dict
    from nglattice.model import ChannelLayerNorm, LatticeConfig, NeuroglialLattice, parameter_count
except ImportError:
    torch = None


def network(study, k, variant, own, after, loud, quiet):
    e = with_loudness(entry(study, k, variant, own, after), loud + 0.01 * (k % 3))
    return {**e, "silence": {s: {"quiet": quiet + 0.01 * (k % 3), "wallAdds": 0.45 + 0.001 * (k % 3)} for s in reading.SETS}}


def reference():
    after = (0.1, 0.2, 0.3, 0.95, 0.2, 0.1)
    return [network("platform-t4", k, "leaky-layernorm", 0.9 + 0.002 * (k % 5), after[k % 6], 0.3, 0.4) for k in range(60)]


def arm(after=0.93, own=0.95, loud=0.6, quiet=0.7, n=20, constant=1):
    study, variant, _ = floor.CONSTANTS[constant]
    return [network(study, k, variant, own, after + 0.002 * (k % 3), loud, quiet) for k in range(n)]


class RuleTests(unittest.TestCase):
    def verdict(self, **settings):
        r = floor.decide(arm(**settings) + reference())
        json.dumps(r)
        return r["verdict"]

    def test_verdicts(self):
        self.assertEqual(self.verdict(), "chain-holds")
        self.assertEqual(self.verdict(constant=2), "chain-holds")
        self.assertEqual(self.verdict(quiet=0.4), "no-test")  # training kept every cell busy, whatever the score is
        self.assertEqual(self.verdict(quiet=0.2), "no-test")
        self.assertEqual(self.verdict(loud=0.3), "silence-without-loudness")
        self.assertEqual(self.verdict(loud=0.3, after=0.6), "holds-in-part")
        self.assertEqual(self.verdict(loud=0.3, after=0.3), "breaks-at-loudness")
        self.assertEqual(self.verdict(after=0.6), "holds-in-part")  # better on the means, but no network at 0.9
        self.assertEqual(self.verdict(after=0.3), "breaks-at-reading")
        self.assertEqual(self.verdict(own=0.3, after=0.2), "cannot-solve")
        self.assertEqual(self.verdict(n=19), "incomplete")

    def test_what_is_reported(self):
        r = floor.decide(arm() + reference())
        self.assertEqual((r["constant"], r["steps"], r["price"]), (1, {"quieter-cells": True, "louder-input": True, "next-maze": "repairs"}, "gains"))
        self.assertAlmostEqual(r["quiet"]["difference"], 0.3, places=2)

    def test_the_pilot(self):
        good, forgets, fails = record(1.0, 0.8), record(1.0, 0.3), record(0.5, 0.2)
        self.assertEqual(floor.pilot_verdict([good, forgets], [0.7, 0.6])["verdict"], "goes-on")
        self.assertEqual(floor.pilot_verdict([good, good], [0.7, 0.2])["verdict"], "too-busy")
        self.assertEqual(floor.pilot_verdict([forgets, fails], [0.9, 0.9])["verdict"], "does-not-hold")

    def test_rule_names_its_numbers(self):
        for text in ("20 fresh seeds", "c = 1", "2 pooled s.e.", "fewer than 10 of the 20", "at least 0.9 in the first and 0.5 in the second", "above 0.5", "c = 2 and then with c = 4", "60 LayerNorm"):
            self.assertIn(text, floor.DECISION_RULE)
        self.assertEqual((floor.PER_ARM, floor.PILOT, floor.ENOUGH_QUIET), (20, 2, 0.5))

    def test_seeds_are_new_and_apart(self):
        for constant, (study, variant, first) in floor.CONSTANTS.items():
            last = first + floor.PER_ARM - 1
            used = [r for r in campaign.consumed_ranges() if first <= r[1] and r[0] <= last]
            if used:
                self.assertEqual([(a, b) for a, b, *_ in used], [(first, last)])
            else:
                campaign.check_seed_range(first, last)
            self.assertEqual(ALL_VARIANTS[variant]["norm_floor"], constant)
            self.assertEqual(floor.constant_of(study, variant), constant)
        self.assertIsNone(floor.constant_of("platform-t4", "leaky-layernorm"))


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ModelTests(unittest.TestCase):
    def net(self, name, seed=4):
        torch.manual_seed(seed)
        return NeuroglialLattice(LatticeConfig(channels=8, depth=4, **ALL_VARIANTS[name]))

    def test_same_weights_and_nothing_else_changes(self):
        plain, floored = self.net("leaky-layernorm"), self.net("leaky-layernorm-floor")
        self.assertTrue(all(torch.equal(v, floored.state_dict()[k]) for k, v in plain.state_dict().items()))
        self.assertEqual(parameter_count(plain), parameter_count(floored))
        self.assertEqual(plain.norm.eps, 1e-5)  # networks trained before this study are untouched
        self.assertAlmostEqual(floored.norm.eps, 1.0 + 1e-5)

    def test_a_weak_drive_stays_weak_and_a_strong_one_is_normalized(self):
        drive = torch.randn(1, 32, 1, 1, 1)
        drive = (drive - drive.mean(1, keepdim=True)) / drive.std(1, unbiased=False, keepdim=True)
        size = lambda norm, scale: float(norm(drive * scale).pow(2).mean().sqrt())
        plain, floored = ChannelLayerNorm(32), ChannelLayerNorm(32, 1.0 + 1e-5)
        with torch.no_grad():
            self.assertAlmostEqual(size(plain, 0.1), 1.0, places=2)  # plain LayerNorm turns it up to full size
            self.assertAlmostEqual(size(floored, 0.1), 0.1, places=2)
            self.assertAlmostEqual(size(floored, 1.0), 0.5 ** 0.5, places=3)
            self.assertGreater(size(floored, 10.0), 0.99)

    def test_gradients_reach_every_weight(self):
        """Three steps of the optimizer on a tiny network: the loss is finite and every weight moves."""
        x, y = (torch.from_numpy(v) for v in reading.build(4)["read-in"])
        net = self.net("leaky-layernorm-floor")
        before, optimizer = {k: v.clone() for k, v in net.state_dict().items()}, torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.0)
        for _ in range(3):
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x, 8)[0][8][:, 0], y.float())
            loss.backward()
            optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(not torch.equal(before[k], v) for k, v in net.state_dict().items()))

    def test_older_records_and_wrong_settings(self):
        record = LatticeConfig(regulator="layernorm").to_dict()
        record.pop("norm_floor")
        self.assertEqual(config_from_dict(record).norm_floor, 0.0)
        for bad in ({"regulator": "layernorm", "norm_floor": -1.0}, {"regulator": "astro", "norm_floor": 1.0}, {"regulator": "layernorm-split", "norm_floor": 1.0}):
            with self.assertRaises(ValueError):
                NeuroglialLattice(LatticeConfig(**bad))

    def test_run_writes_what_decide_reads(self):
        """Two untrained networks of the arm, saved as the trainer saves them."""
        from nglattice import heldout
        study, variant, first = floor.CONSTANTS[1]
        with tempfile.TemporaryDirectory() as tmp:
            for k in range(2):
                folder = Path(tmp) / "models" / study / f"run-{k:02d}"
                folder.mkdir(parents=True)
                torch.manual_seed(first + k)
                net = NeuroglialLattice(LatticeConfig(**ALL_VARIANTS[variant]))
                torch.save({"config": net.config.to_dict(), "state_dict": net.state_dict()}, folder / "model-final.pt")
                split = {"exact": {"T": 1.0, "2T": 0.9, "4T": 0.8}}
                (folder / "run.json").write_text(json.dumps({
                    "config": net.config.to_dict(), "variant": variant, "seed": first + k, "status": "completed", "args": {"maze_cells": 5, "train_max_len": 24, "ticks": 32},
                    "final": {"splits": {"in": split, "long": split}}, "files": {"model-final.pt": heldout.sha256_file(folder / "model-final.pt")}}), encoding="utf-8")
            read = floor.pilot(Path(tmp), 1, device="cpu", count=2)
            self.assertIn(read["verdict"], ("goes-on", "too-busy"))
            floor.run(Path(tmp) / "models", Path(tmp) / "out", count=2, device="cpu")
            entries = readout.load(Path(tmp) / "out")
        self.assertEqual([e["status"] for e in entries], ["evaluated"] * 2)
        self.assertTrue(all(set(e["silence"]) == set(e["reading"]) == set(reading.SETS) for e in entries))
        self.assertEqual(floor.decide(entries)["verdict"], "incomplete")


if __name__ == "__main__":
    unittest.main()
