import json
import unittest
from pathlib import Path

from nglattice import campaign, reading, remedies
from nglattice.variants import ALL_VARIANTS

from test_cause import entry

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice, parameter_count
    from nglattice.train import from_used_state
except ImportError:
    torch = None


def with_loudness(e, loud):
    scores = {t: 0.9 for t in reading.TREATMENTS}
    return {**e, "reading": {k: {"scores": {**scores, "used": 0.5}, "loudness": loud, "readIn": 0.5, "changedWalls": 9} for k in reading.SETS}}


def reference(after=(0.1, 0.2, 0.3, 0.95, 0.2, 0.1)):
    return [with_loudness(entry("platform-t4", k, "leaky-layernorm", 0.9 + 0.002 * (k % 5), after[k % len(after)]), 0.3 + 0.01 * (k % 3)) for k in range(60)]


def arm(name, after, own=0.95, loud=0.9, n=20):  # 0.6 beats the reference on the means but no network reaches 0.9
    study, variant, _, _ = remedies.ARMS[name]
    return [with_loudness(entry(study, k, variant, own, after + 0.002 * (k % 3)), loud + 0.01 * (k % 3)) for k in range(n)]


def record(learnt, kept, status="completed"):
    split = lambda t, four: {"exact": {"T": t, "2T": four, "4T": four}}
    return {"status": status, "final": {"splits": {"in": split(learnt, kept + 0.1), "long": split(0.5, kept - 0.1)}}}


class RuleTests(unittest.TestCase):
    def test_verdicts_and_loudness(self):
        r = remedies.decide(arm("loud", 0.93) + arm("split", 0.6, loud=0.3) + arm("used", 0.95, loud=0.1) + reference(after=(0.1, 0.2, 0.3, 0.5, 0.2, 0.1)))
        json.dumps(r)
        self.assertEqual([r["arms"][k]["verdict"] for k in ("loud", "split", "used")], ["repairs", "not-shown", "repairs"])
        self.assertEqual([r["arms"][k]["loudness"]["verdict"] for k in ("loud", "split", "used")], ["louder", "not-shown", "quieter"])
        self.assertEqual(set(r["reading"]), {"reference", "loud", "split", "used"})

    def test_incomplete(self):
        r = remedies.decide(arm("loud", 0.93, n=19) + arm("split", 0.2) + arm("used", 0.95) + reference())
        self.assertEqual(r["arms"]["loud"]["verdict"], "incomplete")
        self.assertNotIn("loudness", r["arms"]["loud"])

    def test_the_used_arm_is_not_taken_for_the_reference(self):
        """Its variant is plain LayerNorm, only its training differs."""
        entries = arm("used", 0.95) + reference()
        self.assertEqual(len(remedies.references(entries)), 60)
        self.assertEqual(remedies.arm_of("remedy-used-r1", "leaky-layernorm"), "used")
        self.assertIsNone(remedies.arm_of("platform-t4", "leaky-layernorm"))
        self.assertIsNone(remedies.arm_of("remedy-loud", "leaky-layernorm"))

    def test_the_pilot_reads_the_answer_at_4t_too(self):
        self.assertTrue(remedies.holds(record(1.0, 0.8))["passes"])
        self.assertFalse(remedies.holds(record(1.0, 0.3))["passes"])  # the reverse change would have been stopped here
        self.assertFalse(remedies.holds(record(0.5, 0.8))["passes"])
        self.assertFalse(remedies.holds(record(1.0, 0.8, status="time_limit"))["passes"])
        self.assertAlmostEqual(remedies.holds(record(1.0, 0.8))["inAndLongAt4T"], 0.8)

    def test_seeds_are_new_and_apart(self):
        ranges = [(first, first + remedies.PER_ARM - 1) for _, _, _, first in remedies.ARMS.values()]
        for first, last in ranges:
            used = [r for r in campaign.consumed_ranges() if first <= r[1] and r[0] <= last]
            if used:  # once the study has run, the ledger holds exactly this range
                self.assertEqual([(a, b) for a, b, *_ in used], [(first, last)])
            else:
                campaign.check_seed_range(first, last)
        self.assertEqual(len({s for a, b in ranges for s in range(a, b + 1)}), 60)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ModelTests(unittest.TestCase):
    def net(self, name, seed=4):
        settings = dict(ALL_VARIANTS[name])
        torch.manual_seed(seed)
        return NeuroglialLattice(LatticeConfig(channels=8, depth=4, **settings))

    def setUp(self):
        torch.manual_seed(1)
        self.x, self.other = (torch.rand(2, 3, 12, 12) > 0.5).float(), (torch.rand(2, 3, 12, 12) > 0.5).float()

    def test_all_arms_start_from_the_weights_of_plain_layernorm(self):
        plain = self.net("leaky-layernorm").state_dict()
        for name in ("leaky-layernorm-loud", "leaky-layernorm-split"):
            weights = self.net(name).state_dict()
            self.assertTrue(all(torch.equal(weights[k], v) for k, v in plain.items()), name)
        self.assertEqual(parameter_count(self.net("leaky-layernorm-loud")), parameter_count(self.net("leaky-layernorm")))
        self.assertEqual(parameter_count(self.net("leaky-layernorm-split")) - parameter_count(self.net("leaky-layernorm")), 16)

    def test_loud_is_plain_layernorm_with_input_weights_four_times_as_large(self):
        plain, loud = self.net("leaky-layernorm"), self.net("leaky-layernorm-loud")
        with torch.no_grad():
            plain.encode.weight *= 4
            plain.encode.bias *= 4
            a, b = plain(self.x, 9)[0][9], loud(self.x, 9)[0][9]
        self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_split_normalizes_the_two_terms_apart(self):
        net = self.net("leaky-layernorm-split")
        with torch.no_grad():
            inject = torch.cat([net.encode(self.x).unsqueeze(2), torch.zeros(2, 8, 3, 12, 12)], 2)
            h = torch.rand(2, 8, 4, 12, 12)
            pre = net.norm(net.neighbours(h))
            pre[:, :, :1] += net.norm_input(inject[:, :, :1])
            want = 0.5 * h + 0.5 * torch.relu(pre)
            self.assertTrue(torch.allclose(net.tick(h, inject, None)[0], want, atol=1e-6))
            recurrent, heard = net.drive(h, inject)
            self.assertTrue(torch.allclose(recurrent + heard, pre, atol=1e-6))
            louder = net.tick(h, inject * 4, None)[0]
        self.assertTrue(torch.allclose(louder, want, atol=1e-3))  # its input is as loud at any size

    def test_a_used_start_goes_on_from_the_state_that_was_left(self):
        for name in ("leaky-layernorm", "leaky-astro"):
            net = self.net(name)
            first, left = from_used_state(net, self.x, 7, None, True)  # nothing to go on from yet: a blank start
            self.assertTrue(torch.equal(first[7], net(self.x, 7)[0][7]))
            second, again = from_used_state(net, self.other, 5, left, True)
            fresh, _ = from_used_state(net, self.other, 5, left, False)
            self.assertTrue(torch.equal(fresh[5], net(self.other, 5)[0][5]))
            self.assertFalse(torch.equal(second[5], fresh[5]))
            with torch.no_grad():  # the same written out
                h, state = left
                inject = torch.cat([net.encode(self.other).unsqueeze(2), torch.zeros(2, 8, 3, 12, 12)], 2)
                for _ in range(5):
                    h, state = net.tick(h, inject, state)
                self.assertTrue(torch.allclose(second[5], net.readout(h[:, :, -1])))
            self.assertFalse(again[0].requires_grad)
            net.zero_grad()
            second[5].sum().backward()
            self.assertTrue(torch.isfinite(net.encode.weight.grad).all())

    def test_loudness_of_every_arm(self):
        x, y = reading.build(4)["read-in"]
        for name in ("leaky-layernorm", "leaky-layernorm-loud", "leaky-layernorm-split"):
            net = self.net(name)
            got = reading.evaluate(net, x, y, torch.device("cpu"), change=16, after=16)["loudness"]
            self.assertGreater(got, 0)
            with torch.no_grad():
                net.encode.weight *= 2
                net.encode.bias *= 2
            again = reading.evaluate(net, x, y, torch.device("cpu"), change=16, after=16)["loudness"]
            if name == "leaky-layernorm-split":
                self.assertAlmostEqual(got, again, places=3)
            else:
                self.assertGreater(again, got)


if __name__ == "__main__":
    unittest.main()
