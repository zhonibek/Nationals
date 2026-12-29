import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nglattice import change, notice, reading, stream

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None


def bits(share, n=128):
    ones = round(min(max(share, 0.0), 1.0) * n)
    return "1" * ones + "0" * (n - ones)


def entry(group, k, scores, extra=None):
    """The same outcomes in both sets; a small wobble from network to network."""
    wobble = 0.02 * (k % 3 - 1)
    solved = {t: bits(v + (wobble if t != "blank" else 0.0)) for t, v in scores.items()}
    return {"group": group, "study": group, "run": f"run-{k:02d}", "seed": k, "sets": {s: {"solved": solved, **(extra or {})} for s in notice.SETS}}


def pauses(after=0.2, empty=0.2, used=0.2, blank=0.9, few=0):
    scores = {"blank": blank, "used": used, **{f"pause-{p}": used for p in notice.PAUSES}, "pause-128": after, "empty": empty}
    fine = {**scores, "used": blank, "empty": blank, **{f"pause-{p}": blank for p in notice.PAUSES}}
    extra = {"trace": {str(p): 0.5 for p in notice.PAUSES}, "loudnessEmpty": 0.3}
    return [entry(g, k, fine if few and k >= few else scores, extra) for g in notice.GROUPS["pause"] for k in range(notice.SIZES[g])]


def changes(new=0.8, wrong=0.2, late=0.8, goal=0.8, used=0.2, blank=0.9, others=0.85):
    out = []
    for g in notice.GROUPS["change"]:
        whole = g == "layernorm"
        scores = {"blank": blank, "plain-2": used if whole else 0.85, "adapting-2": new if whole else others}
        if whole:
            scores |= {"wrong": wrong, "loud": new, **{f"plain-{p}": used for p in range(3, 9)}, **{f"adapting-{p}": late for p in range(3, 9)}}
        for k in range(notice.SIZES[g]):
            out.append({**entry(g, k, scores), "moved": {"solved": {"blank": bits(blank), "plain-2": bits(0.5), "adapting-2": bits(goal + 0.01 * (k % 3))}}})
    return out


class RuleTests(unittest.TestCase):
    def test_pause(self):
        r = notice.pause_part(pauses(after=0.8, empty=0.85))
        json.dumps(r)
        self.assertEqual((r["verdict"], r["way"], r["fresh"], r["losing"]), ("forgets", "the-old-maze", 60, 60))
        self.assertAlmostEqual(r["restored"]["128"]["mean"], 0.6 / 0.7, delta=0.03)
        self.assertAlmostEqual(r["alone"]["mean"], 0.05 / 0.7, delta=0.03)
        r = notice.pause_part(pauses())
        self.assertEqual((r["verdict"], r["way"]), ("does-not-forget", "any-activity"))
        self.assertEqual(notice.pause_part(pauses(after=0.55, empty=0.55))["verdict"], "unclear")
        self.assertEqual(notice.pause_part(pauses(few=9))["verdict"], "too-few")
        self.assertEqual(notice.pause_part(pauses()[1:])["verdict"], "incomplete")

    def test_networks_of_the_look_do_not_count(self):
        entries = pauses(after=0.8)
        for e, seed in zip(entries, sorted(reading.LOOKED)):
            e["seed"] = seed
        self.assertEqual(notice.pause_part(entries)["fresh"], 60 - len(reading.LOOKED))

    def test_change(self):
        r = notice.change_part(changes())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["row"], r["small"], r["harmed"]), ("notices", "lasts", "small-too", []))
        self.assertEqual(notice.change_part(changes(wrong=0.8))["verdict"], "jolt")
        self.assertEqual(notice.change_part(changes(wrong=0.55))["verdict"], "unclear")
        r = notice.change_part(changes(new=0.25, late=0.25, goal=0.52))
        self.assertEqual((r["verdict"], r["row"], r["small"]), ("does-not-notice", "fades", "not-small"))
        self.assertEqual(notice.change_part(changes(used=0.85))["verdict"], "too-few")
        self.assertEqual(notice.change_part(changes()[1:])["verdict"], "incomplete")

    def test_harm_is_named(self):
        r = notice.change_part(changes(others=0.5))
        self.assertEqual(len(r["harmed"]), 55)
        self.assertTrue(all(h["network"].split()[0] in ("territory", "astro") for h in r["harmed"]))
        self.assertEqual(notice.change_part(changes(others=0.8))["harmed"], [])  # 0.05 less is not beyond the margin

    def test_rules_name_their_numbers(self):
        for part, texts in {"pause": ("128 fresh", "4T = 128 ticks", "last 14 ", "at least 0.1", "54 LayerNorm", "fewer than 10", "16, 32, 64 or 128 ticks", "one half", "20 networks per 32 cells"),
                            "change": ("3 times its difference", "time of 16 ticks", "four times as large", "eight mazes in a row", "mazes 3 to 8", "by two cells", "128 fresh mazes with paths of 25 to 48",
                                       "115 networks (60 per cell, 20 per 32 cells, 35 original astrocytes)", "more than 0.05 beyond 2 s.e.")}.items():
            for text in texts:
                self.assertIn(text, notice.RULES[part])
        self.assertEqual((notice.GAIN, notice.TAU, notice.LENGTH, notice.PAUSES[-1], notice.T4), (3.0, 16.0, 8, 128, 128))

    def test_fresh_mazes(self):
        seen = {v[0] for m in (reading.SETS, stream.reading.SETS, change.SETS) for v in m.values()}
        self.assertFalse(seen & {v[0] for v in notice.SETS.values()} | seen & {notice.MOVED_SEED})
        p = notice.moved(3)
        x, old = p["x"], p["old"][notice.MOVED][0]
        self.assertTrue((x[:, :2] == old[:, :2]).all())  # the same walls and start
        self.assertTrue(((x[:, 2] != old[:, 2]).sum((1, 2)) == 2).all())  # one goal gone, one new


@unittest.skipIf(torch is None, "needs PyTorch")
class MeasureTests(unittest.TestCase):
    def model(self, regulator="layernorm"):
        torch.manual_seed(3)
        return NeuroglialLattice(LatticeConfig(channels=8, regulator=regulator, territory=(2, 4, 4)))

    def test_an_input_that_stays_enters_as_it_is(self):
        a, b = torch.randn(2, 3), torch.randn(2, 3)
        heard = notice.Adapting(a)
        self.assertTrue(all(torch.equal(heard(a), a) for _ in range(5)))
        out = [heard(b) for _ in range(400)]
        self.assertTrue(torch.allclose(out[0], a + 4 * (b - a)))
        self.assertTrue(torch.allclose(sum(o - b for o in out), notice.GAIN * notice.TAU * (b - a), atol=1e-3))
        self.assertAlmostEqual(notice.GAIN * notice.TAU, (reading.LOUD - 1) * reading.LOUD_TICKS)
        self.assertTrue(torch.allclose(out[-1], b, atol=1e-5))

    def test_same_numbers_as_the_reading_check_and_the_stream(self):
        x, y = notice.build(6)["notice-in"]
        for regulator in ("layernorm", "layernorm-territory", "astro"):
            model = self.model(regulator)
            with torch.no_grad():
                model.readout.bias += 0.3  # so that some mazes differ
            old = reading.evaluate(model, x, y, torch.device("cpu"), change=20, after=20)["scores"]
            new = notice.change_one(model, x, y, torch.device("cpu"), True, ticks=20, length=3)["solved"]
            self.assertEqual([notice.share(new[k]) for k in ("blank", "plain-2", "loud")], [old[k] for k in ("blank", "used", "loud")])
            paused = notice.pause_one(model, x, y, torch.device("cpu"), ticks=20, pauses=(0, 5))
            self.assertEqual((paused["solved"]["blank"], paused["solved"]["used"], paused["solved"]["pause-0"]), (new["blank"], new["plain-2"], new["plain-2"]))
            self.assertAlmostEqual(paused["trace"]["0"], 1.0, places=6)
            for place, answer in enumerate(stream.play(model, x, torch.device("cpu"), length=3, ticks=20)):
                if place:
                    right = (answer == np.roll(y > 0.5, -place, 0)).all((1, 2))
                    self.assertEqual(new[f"plain-{place + 1}"], "".join(str(int(r)) for r in right))

    def test_a_trained_network_gives_the_known_answers(self):
        """One network that misses the next maze, on mazes of the reading check: the same answers as in the check itself."""
        run = Path("runs/confirm/fits/astro-confirm-a-run-09/models/astro-confirm-a/run-09")
        if not run.exists():
            self.skipTest("the trained networks are not on this computer")
        model, x, y = notice.heldout.load_model(run, torch.device("cpu"))[0], *(v[:10] for v in reading.build()["read-in"])
        old = reading.evaluate(model, x, y, torch.device("cpu"))["scores"]
        new = notice.change_one(model, x, y, torch.device("cpu"), True, length=3)["solved"]
        self.assertEqual([notice.share(new[k]) for k in ("blank", "plain-2", "loud")], [old[k] for k in ("blank", "used", "loud")])
        self.assertGreater(old["blank"], old["used"])  # so the comparison means something
        for place, answer in enumerate(stream.play(model, x, torch.device("cpu"), length=3)):
            if place:
                self.assertEqual(new[f"plain-{place + 1}"], "".join(str(int(r)) for r in (answer == np.roll(y > 0.5, -place, 0)).all((1, 2))))

    def test_what_enters(self):
        """Every sound of the plays, as the network gets it."""
        x, y = notice.build(5)["notice-in"]
        model, sounds = self.model(), []
        plain = model.tick
        model.tick = lambda h, sound, state: (sounds.append(sound), plain(h, sound, state))[1]
        notice.change_one(model, x, y, torch.device("cpu"), True, ticks=20, length=3)
        p = notice.Player(self.model(), torch.device("cpu"), 20)
        with torch.no_grad():
            s = p.sound(x)
        a, b, c = s, s.roll(-1, 0), s.roll(-2, 0)
        plays = [sounds[i:i + 20] for i in range(0, len(sounds), 20)]
        self.assertEqual(len(plays), 8)  # blank, first, plain 2 and 3, adapting 2 and 3, wrong, loud
        self.assertTrue(all(torch.equal(v, b) for v in plays[0]) and all(torch.equal(v, a) for v in plays[1]) and all(torch.equal(v, c) for v in plays[3]))
        self.assertTrue(torch.allclose(plays[4][0], a + 4 * (b - a), atol=1e-6))
        self.assertTrue(torch.allclose(plays[4][3], b + 3 * (15 / 16) ** 3 * (b - a), atol=1e-5))
        left = (15 / 16) ** 20  # what the running mean still has of the first maze when the third one comes
        self.assertTrue(torch.allclose(plays[5][0], c + 3 * (c - (b + left * (a - b))), atol=1e-5))
        self.assertTrue(torch.allclose(plays[6][0], b + 3 * (c - a), atol=1e-6) and torch.allclose(plays[6][5], b + 3 * (15 / 16) ** 5 * (c - a), atol=1e-5))
        self.assertTrue(torch.equal(plays[7][15], 4 * b) and torch.equal(plays[7][16], b))
        sounds.clear()
        notice.pause_one(model, x, y, torch.device("cpu"), ticks=20, pauses=(5, 20))
        with torch.no_grad():
            empty = p.sound(np.zeros_like(x))
        order = "".join("e" if torch.equal(v, empty) else "a" if torch.equal(v, a) else "b" if torch.equal(v, b) else "?" for v in sounds)
        self.assertEqual(order, "b" * 20 + "a" * 20 + "b" * 20 + "e" * 5 + "b" * 20 + "e" * 15 + "b" * 20 + "e" * 20 + "b" * 20)

    def test_whole_run_on_a_few_networks(self):
        """The real packets, two networks of every kind, 2 mazes per set, 16 ticks. No result is looked at."""
        folder = Path("runs/reading/parts")
        if not folder.exists():
            self.skipTest("the packets are not on this computer")
        every = notice.exchange.networks

        def few(*a):
            found = every(*a)
            return [n for i, n in enumerate(found) if sum(m[0] == n[0] for m in found[:i]) < 2]

        notice.exchange.networks = few
        try:
            with tempfile.TemporaryDirectory() as scratch:
                for part, networks in (("pause", 4), ("change", 6)):
                    out = Path(scratch) / part
                    notice.go(part, folder, out, device="cpu", count=2, ticks=16)
                    r = notice.decide(out)
                    json.dumps(r)
                    self.assertEqual((r["verdict"], r["networks"], r["part"]), ("incomplete", networks, part))
        finally:
            notice.exchange.networks = every


if __name__ == "__main__":
    unittest.main()
