import json
import tempfile
import unittest
from pathlib import Path

from nglattice import heldout, readout, readout_wide as wide, tasks

try:
    import torch
except ImportError:
    torch = None


def entry(study, variant, run, single, averaged, flat, ticks=32):
    n = 8 * ticks
    one = {"single": [single] * n, "averaged": {str(w): [averaged] * n for w in readout.WINDOWS},
           "energyPerTick": [1.0 if flat else 1.0 + (t % 2) for t in range(n)], "diverged": False}
    return {"study": study, "run": f"run-{run:02d}", "variant": variant, "seed": run, "status": "evaluated",
            "ticks": ticks, "sets": {k: one for k in ("same-in", "same-long", "larger")}}


def project(gain=0.3, seven=0.2, net=0.0, settled=0.0):
    wobble = lambda k: 0.01 * (k % 3)
    out = []
    for study, size, ticks in (("pilot", 30, 32), ("progressive", 15, 32), ("h1-7x7", 30, 64)):
        for k in range(size):
            astro = k % 3 == 0 if study != "h1-7x7" else k < 5
            up = (seven if study == "h1-7x7" else gain) if astro else settled
            out.append(entry(study, "leaky-astro" if astro else "leaky-layernorm", k, 0.5, 0.5 + up + wobble(k), not astro, ticks))
    out += [entry("dt-recall" if k else "dt-recall-replace", "dt-recall-w128" if k < 4 else "dt-recall-w20", k, 0.2,
                  0.2 + net + 0.01 * (-1) ** k, True) for k in range(9)]
    return out


class RuleTests(unittest.TestCase):
    def verdicts(self, entries):
        r = wide.decide(entries)
        json.dumps(r)
        return tuple(r[k]["verdict"] for k in ("rhythm", "sevenBySeven", "deepThinking"))

    def test_family_is_reserved_and_new(self):
        low, high = tasks.FINAL_RESERVED_SEEDS
        mine = [e[1] for sets in heldout.FAMILIES[wide.FAMILY].values() for e in sets]
        others = {e[1] for name, family in heldout.FAMILIES.items() if name != wide.FAMILY
                  for sets in family.values() for e in sets}
        self.assertEqual(len(set(mine)), 6)
        self.assertTrue(all(low <= s <= high for s in mine) and not set(mine) & others)
        for recipe, sets in heldout.FAMILIES[wide.FAMILY].items():  # the sizes used in the first held-out evaluation
            self.assertEqual([e[:1] + e[2:] for e in sets], [e[:1] + e[2:] for e in heldout.HELDOUT_SETS[recipe]])

    def test_verdicts(self):
        self.assertEqual(self.verdicts(project()), ("holds", "recovers", "no-gain"))
        self.assertEqual(self.verdicts(project(gain=0.0, seven=-0.3, net=0.2)), ("fails", "hurts", "recovers"))
        # averaging that helps settled models as much is not an effect of the rhythm
        self.assertEqual(self.verdicts(project(settled=0.3, seven=0.3))[0], "fails")

    def test_incomplete(self):
        entries = project()
        entries[0] = {"study": "pilot", "run": "run-00", "status": "rejected", "error": "x"}
        self.assertEqual(self.verdicts(entries), ("incomplete", "recovers", "no-gain"))
        self.assertEqual(self.verdicts([e for e in project() if e["study"] != "h1-7x7"]),
                         ("incomplete", "incomplete", "no-gain"))
        self.assertEqual(self.verdicts(project()[:-9])[2], "incomplete")


@unittest.skipIf(torch is None, "torch is not installed")
class RunTests(unittest.TestCase):
    def test_both_recipes_and_the_reference_network(self):
        from nglattice.dtnet import build_model, config_from_dict
        from nglattice.model import LatticeConfig
        from nglattice.variants import ALL_VARIANTS

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for study, variant, cells, longest, ticks in (("pilot", "leaky-astro", 5, 24, 32), ("h1-7x7", "gru-none", 7, 48, 64),
                                                          ("dt-recall", "dt-recall-w20", 5, 24, 32), ("pilot-x", "leaky-astro", 5, 24, 16)):
                target = root / "models" / study / "run-00"
                target.mkdir(parents=True)
                settings = ALL_VARIANTS[variant]
                config = config_from_dict(settings) if "arch" in settings else LatticeConfig(**settings)
                torch.save({"config": config.to_dict(), "state_dict": build_model(config).state_dict()}, target / "model-final.pt")
                (target / "run.json").write_text(json.dumps({
                    "variant": variant, "seed": 1, "status": "completed", "config": config.to_dict(),
                    "args": {"maze_cells": cells, "train_max_len": longest, "ticks": ticks},
                    "files": {"model-final.pt": heldout.sha256_file(target / "model-final.pt")}}))
            manifest = wide.run(root / "models", root / "out", count_override=1, device="cpu")
            entries = {e["study"]: e for e in readout.load(root / "out")}
        self.assertEqual({s: e["status"] for s, e in entries.items()},
                         {"pilot": "evaluated", "h1-7x7": "evaluated", "dt-recall": "evaluated", "pilot-x": "rejected"})
        self.assertEqual(len(entries["h1-7x7"]["sets"]["same-long"]["single"]), 256)
        self.assertEqual(len(entries["dt-recall"]["sets"]["larger"]["single"]), 256)
        self.assertEqual(set(manifest["sets"]), {"5x5/L24", "7x7/L48"})
        self.assertEqual(wide.decide(list(entries.values()))["rhythm"]["verdict"], "incomplete")

    def test_run_refuses_a_device_that_is_not_a_t4(self):
        if torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0):
            self.skipTest("this machine has a T4")
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SystemExit):
            wide.run(Path(folder), Path(folder) / "out")


if __name__ == "__main__":
    unittest.main()
