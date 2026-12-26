import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from nglattice import campaign, onecell
from nglattice.variants import ALL_VARIANTS

from test_cause import entry

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice, parameter_count
except ImportError:
    torch = None


def networks(study, variant, n, after, own):
    value = lambda v, k: v[k % len(v)] if isinstance(v, (list, tuple)) else v + 0.002 * (k % 3)
    return [entry(study, k, variant, value(own, k), value(after, k)) for k in range(n)]


def reference(after=(0.95, 0.96, 0.97, 0.7), own=(0.96, 0.97, 0.98, 0.71)):
    return [e for study, n in onecell.REFERENCE_STUDIES.items() for e in networks(study, "leaky-astro", n, after, own)]


def arm(after, own=0.96, n=20, study="onecell"):
    return networks(study, "leaky-astro-onecell", n, after, own)


class RuleTests(unittest.TestCase):
    def verdict(self, entries, ref=None):
        others = networks("platform-t4", "leaky-layernorm", 15, 0.4, 0.9)  # in the same earlier folders, never counted
        r = onecell.decide(entries + others + (ref or reference()))
        json.dumps(r)
        return r["verdict"]

    def test_verdicts(self):
        self.assertEqual(self.verdict(arm([0.2, 0.3, 0.1, 0.95])), "loses")
        self.assertEqual(self.verdict(arm(0.95)), "keeps")
        self.assertEqual(self.verdict(arm([0.6, 0.62], own=[0.61, 0.63])), "weaker")  # solves less, but not because of the change
        self.assertEqual(self.verdict(arm([0.95, 0.95, 0.95, 0.2])), "unclear")
        self.assertEqual(self.verdict(arm(0.0, own=[0.1, 0.1, 0.9])), "cannot-solve")

    def test_incomplete(self):
        self.assertEqual(self.verdict(arm(0.95, n=19)), "incomplete")
        self.assertEqual(self.verdict(arm(0.95), reference()[:-1]), "incomplete")

    def test_price(self):
        self.assertEqual(onecell.decide(arm(0.6, own=0.62) + reference())["price"], "costs")
        self.assertEqual(onecell.decide(arm(0.9, own=[0.96, 0.97, 0.98, 0.71]) + reference())["price"], "no-cost-shown")

    def test_only_a_verdict_for_the_territory_starts_it(self):
        start = {v: onecell.may_start({"arms": {"territory": {"verdict": v}, "progressive": {"verdict": "repairs"}}})
                 for v in ("repairs", "helps", "not-shown", "worse", "cannot-solve", "incomplete")}
        self.assertEqual([v for v, ok in start.items() if ok], ["repairs", "helps"])

    def test_who_belongs(self):
        self.assertEqual(onecell.group_of("onecell-r1", "leaky-astro-onecell"), "arm")
        self.assertEqual(onecell.group_of("platform-t4", "leaky-astro"), "reference")
        for other in (("platform-t4", "leaky-layernorm"), ("damping", "leaky-astro"), ("astro-rhythm", "leaky-astro-onecell")):
            self.assertIsNone(onecell.group_of(*other))

    def test_earlier_records_check_the_evaluation(self):
        r = onecell.decide(arm(0.95) + reference(), reference())
        self.assertEqual((r["repeated"]["networks"], r["repeated"]["largestSwap"], r["verdictWithEarlierRecords"]), (35, 0, "keeps"))

    def test_seeds_are_used_once(self):
        """The range is in the ledger, is refused for a new campaign and overlaps nothing else."""
        first, last = onecell.FIRST_SEED, onecell.FIRST_SEED + onecell.PER_ARM - 1
        with self.assertRaises(ValueError):
            campaign.check_seed_range(first, last)
        campaign.check_seed_range(first, last, [r for r in campaign.consumed_ranges() if tuple(r[:2]) != (first, last)])
        self.assertIn(onecell.ARM, ALL_VARIANTS)

    def test_pack_refuses_other_networks(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / onecell.FITS / "x/models/onecell/run-00"
            run.mkdir(parents=True)
            (run / "model-final.pt").write_bytes(b"w")
            record = {"args": {"progressive": 0.0}, "files": {"model-final.pt": hashlib.sha256(b"w").hexdigest()}}
            (run / "run.json").write_text(json.dumps({"variant": "leaky-astro", **record}))
            with self.assertRaisesRegex(ValueError, "not a network of this study"):
                onecell.pack("arm", Path(tmp) / "p.zip", None, Path(tmp))
            (run / "run.json").write_text(json.dumps({"variant": "leaky-astro-onecell", **record}))
            with self.assertRaisesRegex(ValueError, "wanted 20"):
                onecell.pack("arm", Path(tmp) / "p.zip", None, Path(tmp))


@unittest.skipIf(torch is None, "needs torch")
class OneCellTests(unittest.TestCase):
    def build(self, variant):
        torch.manual_seed(11)
        return NeuroglialLattice(LatticeConfig(**ALL_VARIANTS[variant]))

    def test_same_weights_as_the_original_astrocyte(self):
        a, b = (self.build(v) for v in ("leaky-astro", "leaky-astro-onecell"))
        self.assertEqual(parameter_count(a), parameter_count(b))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values())))

    def touched(self, variant):
        """The cells whose gain changes within 6 ticks when the activity of one cell does."""
        astro = self.build(variant).astro
        torch.nn.init.normal_(astro.modulate.weight)  # the learned part of the gain speaks too
        h = torch.rand(1, 32, 6, 12, 12)
        other = h.clone()
        other[:, :, 2, 5, 5] *= 3
        gains = []
        for activity in (h, other):
            state = astro.init_state(activity)
            for _ in range(6):
                gain, state = astro.regulate(activity, state, activity.shape[2:])
            gains.append(gain)
        return (gains[0] - gains[1]).abs().amax((0, 1)) > 0

    def test_it_sees_one_cell_and_the_original_sees_more(self):
        one, original = self.touched("leaky-astro-onecell"), self.touched("leaky-astro")
        self.assertEqual(one.nonzero().tolist(), [[2, 5, 5]])
        self.assertGreater(int(original.sum()), 32)  # its own territory and, by diffusion, the next ones

    def test_it_trains_and_runs_on_other_sizes(self):
        net = self.build("leaky-astro-onecell")
        out, _ = net(torch.rand(2, 3, 12, 12), 8)
        out[8].mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
        self.assertEqual(net(torch.rand(1, 3, 20, 20), 4)[0][4].shape, (1, 1, 20, 20))


if __name__ == "__main__":
    unittest.main()
