import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from nglattice import heldout, larger, reading

try:
    import torch

    from nglattice.model import LatticeConfig, NeuroglialLattice
except ImportError:
    torch = None


def measured(variant, seed, blank, used, loud, sets=larger.SETS, back=0.5, **more):
    scores = {t: used + back * (blank - used) for t in reading.TREATMENTS} | {"blank": blank, "used": used}
    return {"variant": variant, "seed": seed, "reading": {s: {"scores": scores, "loudness": loud, "readIn": 0.9} for s in sets}, **more}


def small(loud=0.3, blank=0.9, used=0.3):
    return [measured("leaky-layernorm", k, blank, used + 0.01 * (k % 3), loud + 0.01 * (k % 3), reading.SETS, group="layernorm-mi300x") for k in range(15)]


def large(loud=0.5, used=0.85, others=0.6):
    return [measured(kind, 10 * i + k, 0.95, (used if kind == "leaky-layernorm" else 0.94) + 0.01 * k, (loud if kind == "leaky-layernorm" else others) + 0.01 * k)
            for i, kind in enumerate(larger.KINDS) for k in range(5)]


class RuleTests(unittest.TestCase):
    def test_verdicts(self):
        r = larger.decide(large(), small())
        json.dumps(r)
        self.assertEqual((r["verdict"], r["loudness"]["beyond"], r["networks"]["leaky-none"], r["small"]), ("fits", True, 5, 15))
        self.assertAlmostEqual(r["loss"]["larger"]["mean"], 0.08)
        self.assertEqual(larger.decide(large(loud=0.3), small())["verdict"], "does-not-fit")
        self.assertEqual(larger.decide(large(loud=0.1), small())["verdict"], "does-not-fit")
        self.assertEqual(larger.decide(large(used=0.3), small())["verdict"], "nothing-to-explain")
        self.assertEqual(larger.decide(large()[:-1], small())["verdict"], "incomplete")
        self.assertEqual(larger.decide(large(), small()[:-1])["verdict"], "incomplete")
        self.assertEqual(larger.decide(large(), [dict(e, group="layernorm") for e in small()])["verdict"], "incomplete")

    def test_sign_and_restored(self):
        nets = large()
        for i, n in enumerate(nets):  # the louder, the more is kept
            for s in n["reading"].values():
                s["loudness"], s["scores"]["used"] = 0.1 + 0.02 * i, 0.3 + 0.02 * i
        r = larger.decide(nets, small())
        self.assertEqual((r["sign"]["verdict"], round(r["sign"]["r"], 6), r["sign"]["able"]), ("warns", 1.0, 25))
        nets = large(used=0.75)
        r = larger.decide(nets, small())
        self.assertEqual(len(r["restored"]), 5)
        self.assertAlmostEqual(r["restored"]["leaky-layernorm 10"]["loud"], 0.5)
        blind = [measured(n["variant"], n["seed"], 0.2, 0.1, 0.5) for n in nets]
        self.assertEqual(larger.decide(blind, small())["sign"]["able"], 0)

    def test_rule_names_its_numbers(self):
        for text in ("25 lattices", "T = 64", "five each", "512 fresh", "256 each", "4T = 256 ticks", "last 14 ticks", "16 ticks", "15 LayerNorm", "2 pooled s.e.", "p < 0.01", "one half"):
            self.assertIn(text, larger.DECISION_RULE)

    def test_mazes_are_new(self):
        used = {s[0] for name, s in reading.SETS.items()} | {s[1] for sets in (heldout.HELDOUT_SETS, heldout.TUNING_SETS, heldout.WIDE_SETS) for group in sets.values() for s in group}
        self.assertFalse(used & {s[0] for s in larger.SETS.values()})


@unittest.skipIf(torch is None, "needs PyTorch")
class RunTests(unittest.TestCase):
    def test_pack_and_run_on_made_up_networks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "runs/colab-heldout").mkdir(parents=True)
            with zipfile.ZipFile(root / larger.PACKET, "w") as z:
                for i, kind in enumerate((*larger.KINDS, "gru-none")):
                    for k in range(5):
                        torch.manual_seed(10 * i + k)
                        model = NeuroglialLattice(LatticeConfig(channels=4, regulator="layernorm"))
                        data = io.BytesIO()
                        torch.save({"config": model.config.to_dict(), "state_dict": model.state_dict()}, data)
                        base = f"models/{larger.STUDY}/run-{5 * i + k:02d}"
                        z.writestr(f"{base}/model-final.pt", data.getvalue())
                        z.writestr(f"{base}/run.json", json.dumps({"variant": kind, "seed": 5 * i + k, "status": "completed", "config": model.config.to_dict(), "args": {"maze_cells": 7, "ticks": 64},
                                                                   "files": {"model-final.pt": heldout.sha256_bytes(data.getvalue())}}))
            self.assertEqual(set(larger.pack(root / "packet.zip", root).values()), {5})
            r = larger.run(root / "packet.zip", root / "out", device="cpu", count=2, change=15)
            self.assertEqual([n["variant"] for n in r["networks"]], [k for k in larger.KINDS for _ in range(5)])
            self.assertTrue(all(np.isfinite(s["loudness"]) and s["loudness"] > 0 for n in r["networks"] for s in n["reading"].values()))
            self.assertEqual(json.loads((root / "out/measures.json").read_text(encoding="utf-8"))["packetSha256"], heldout.sha256_file(root / "packet.zip"))
            with self.assertRaises(FileExistsError):
                larger.pack(root / "packet.zip", root)


if __name__ == "__main__":
    unittest.main()
