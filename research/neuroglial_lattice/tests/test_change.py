import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from nglattice import change, heldout, readout, swap, tasks

try:
    import torch
except ImportError:
    torch = None


def is_route(lit, x):
    """Can a user accept this answer without knowing the solution? One simple open route from start to goal."""
    open_cells, start, goal = x[0] > 0.5, *(tuple(np.argwhere(x[k] > 0.5)[0]) for k in (1, 2))
    if (lit & ~open_cells).any() or not lit[start] or not lit[goal]:
        return False
    pad = np.pad(lit, 1).astype(int)
    near = (pad[2:, 1:-1] + pad[:-2, 1:-1] + pad[1:-1, 2:] + pad[1:-1, :-2]) * lit
    if near[start] != 1 or near[goal] != 1 or (near[lit] == 2).sum() != lit.sum() - 2:
        return False
    return tasks.distances(lit, start)[0][goal] == lit.sum() - 1


def is_perfect(open_cells, cells):
    rooms = open_cells[1:2 * cells:2, 1:2 * cells:2]
    reached = (tasks.distances(open_cells, (1, 1))[0] >= 0).sum()
    return rooms.all() and reached == open_cells.sum() == 2 * cells * cells - 1  # rooms, and one passage less


def entry(study, run, variant, seed, ticks, zero=None, unsolved=0, cells=5):
    """`ticks`: {size: {variant: ticks}}; `unsolved` of the 100 small changes on 5x5 are never answered."""
    sets = {}
    for size, given in ticks.items():
        first = {v: [given.get(v, 40)] * 100 for v in ("zero", *change.SETS[size][6])}
        sets[size] = {"budget": change.SETS[size][5], "count": 100, "first": first, "energyRange": 0.5}
    sets["5x5"]["first"]["goal-4"] = [0] * unsolved + sets["5x5"]["first"]["goal-4"][unsolved:]
    if zero is not None:
        sets["5x5"]["first"]["zero"] = [0] * (100 - zero) + sets["5x5"]["first"]["zero"][:zero]
    return {"study": study, "run": f"run-{run:02d}", "variant": variant, "seed": seed, "status": "evaluated", "cells": cells,
            "ticks": 32, "trainingStatus": "completed", "sets": sets}


def project(small=(20, 20, 20), door=30, ln_unsolved=60, ln_zero=40, tuned=None, known=None, seen=None):
    def astro(value, k):
        five, nine, thirteen = value
        return {"5x5": {"zero": 36, "goal-4": five + k % 3}, "9x9": {"zero": 75, "goal-4": nine + k % 3, "door": door + k % 3},
                "13x13": {"zero": 150, "goal-4": thirteen + k % 3}}

    def norm(k):
        return {"5x5": {"zero": 24 + k % 3, "goal-4": 50}, "9x9": {"zero": ln_zero + k % 3, "goal-4": 200}, "13x13": {"zero": 200, "goal-4": 250}}

    out = []
    for k in range(20):
        seed = 9_530_000 + k
        out.append(entry("astro-rhythm", k, change.CANDIDATE, seed, astro(seen if seen and seed in change.SEEN_SEEDS else small, k)))
    for k in range(60):
        seed, study = (9_520_000 + 2 * k + 1, "astro-confirm-a") if k < 30 else (9_400_000 + k, "platform-t4")
        out.append(entry(study, k, change.REFERENCE, seed, norm(k), unsolved=ln_unsolved + k % 3 if ln_unsolved else 0))
    out += [entry("astro-confirm-b", k, change.TUNED, 9_600_000 + k, astro(tuned or small, k)) for k in range(45)]
    out += [entry("platform-t4", 60 + k, change.CANDIDATE, 9_100_000 + k, astro(known or small, k)) for k in range(15)]
    return out


class ProblemTests(unittest.TestCase):
    def test_seeds_are_reserved_and_new(self):
        low, high = tasks.FINAL_RESERVED_SEEDS
        mine = [s[0] for s in change.SETS.values()]
        others = {e[1] for family in heldout.FAMILIES.values() for sets in family.values() for e in sets}
        self.assertEqual(len(set(mine)), 3)
        self.assertTrue(all(low <= s <= high for s in mine) and not set(mine) & others)

    def test_old_problems_differ_from_the_target_as_stated(self):
        for name, (_, cells, low, high, _, _, variants) in change.SETS.items():
            p = change.build(name, count=3)
            size = tasks.grid_size(cells)
            for i in range(3):
                x, y = p["x"][i], p["y"][i] > 0.5
                self.assertTrue(is_perfect(x[0, :size, :size] > 0.5, cells) and is_route(y, x) and low < y.sum() <= high + 1)
                for v in variants:
                    ox, oy = (a[i] for a in p["old"][v])
                    self.assertTrue(is_perfect(ox[0, :size, :size] > 0.5, cells) and is_route(oy > 0.5, ox), (name, v))
                    if v.startswith("goal-"):
                        self.assertEqual(p["changed"][v][i], int(v.split("-")[1]))
                        self.assertTrue((ox[:2] == x[:2]).all())
                    if v == "door":
                        self.assertEqual((ox != x).sum(axis=(1, 2)).tolist(), [2, 0, 0])
                        self.assertGreaterEqual(p["changed"][v][i], 6)
                    if v == "other":
                        self.assertTrue((ox == p["x"][(i + 1) % 3]).all())
        self.assertEqual(change.fingerprint(change.build("5x5", 3)), change.fingerprint(change.build("5x5", 3)))

    def test_the_door_is_the_smallest_change_there_is(self):
        rng = np.random.default_rng(5)
        rooms = [(2 * r + 1, 2 * c + 1) for r in range(4) for c in range(4)]
        for _ in range(4):
            maze, start, goal, path = tasks.sample_maze(rng, 4, 11, 30)
            sizes = []
            walls = [(r, c) for r in range(1, 8) for c in range(1, 8) if (r + c) % 2 and not maze[r, c]]
            for shut in path[1:-1:2]:
                for wall in walls:  # the slow and obvious way
                    other = maze.copy()
                    other[shut], other[wall] = False, True
                    dist, parent = tasks.distances(other, start)
                    if (dist >= 0).sum() == other.sum():
                        sizes.append(len(set(path) ^ set(change.route(parent, goal))))
            found = change.smallest_door(maze, path, rooms)
            self.assertEqual({size for size, _, _ in found}, {min(sizes)})
            self.assertEqual(len(found), sizes.count(min(sizes)))

    def test_only_the_solution_is_a_valid_route(self):
        p, rng = change.build("5x5", 6), np.random.default_rng(1)
        for x, y in zip(p["x"], p["y"] > 0.5):
            cells = np.argwhere(x[0] > 0.5)
            for k in range(200):
                lit = y.copy()
                for r, c in cells[rng.integers(len(cells), size=1 + k % 6)]:
                    lit[r, c] = ~lit[r, c]
                self.assertEqual(is_route(lit, x), bool((lit == y).all()))


class RuleTests(unittest.TestCase):
    def words(self, entries):
        r = change.decide(entries)
        json.dumps(r)
        sooner = r["soonerQuestion"]
        return (r["verdict"], r["safety"]["verdict"], sooner.get("verdict") or [sooner[s]["verdict"] for s in change.SETS],
                r["doorQuestion"]["verdict"], r["replication"]["verdict"])

    def test_verdicts(self):
        self.assertEqual(self.words(project()), ("cost-follows-the-change", "astrocyte-safer",
                                                 ["astrocyte-sooner"] * 3, "holds", "replicates"))
        self.assertEqual(self.words(project(small=(20, 20, 60), door=90))[0::3], ("cheaper-but-grows", "not-shown"))
        self.assertEqual(self.words(project(small=(20, 50, 20), known=(20, 20, 20)))[0::4], ("not-cheaper", "replicates-in-one-arm"))
        self.assertEqual(self.words(project(small=(35, 60, 60), ln_unsolved=0))[1:3],
                         ("not-shown", ["layernorm-sooner", "layernorm-sooner", "astrocyte-sooner"]))
        self.assertEqual(self.words(project(tuned=(20, 60, 20), known=(20, 60, 20)))[4], "not-replicated")

    def test_models_already_looked_at_cannot_carry_the_verdict(self):
        r = change.decide(project(small=(20, 60, 20), seen=(20, 5, 20)))
        self.assertEqual((r["verdict"], r["primary"]["onOverZero9x9"]["n"]), ("not-cheaper", 14))
        self.assertEqual(r["safety"]["of"], [54, 14])

    def test_incomplete(self):
        entries = project()
        entries[25] = {"study": "astro-confirm-a", "run": "run-05", "status": "rejected", "error": "x"}
        self.assertEqual(self.words(entries), ("cost-follows-the-change", "incomplete", "incomplete", "holds", "replicates"))
        self.assertEqual(self.words(project()[1:]), ("incomplete", "incomplete", "incomplete", "incomplete", "replicates"))
        self.assertEqual(self.words(project()[:-1])[4], "incomplete")

    def test_unsolved_problems_cost_the_whole_budget_and_the_policy_starts_again(self):
        e = entry("s", 0, change.CANDIDATE, 1, {"5x5": {"zero": 30, "goal-4": 10}, "9x9": {}, "13x13": {}}, unsolved=50)
        self.assertEqual(change.cost(e, "5x5", "goal-4"), 0.5 * 128 + 0.5 * 10)
        self.assertEqual(change.policy(e, "5x5"), 0.5 * (32 + 30) + 0.5 * 10)
        self.assertEqual((change.solved(e, "5x5", "goal-4"), change.kept(e)), (0.5, 0.5))
        self.assertEqual(change.best(e, "5x5"), 30)
        weak = entry("s", 0, change.CANDIDATE, 1, {"5x5": {}, "9x9": {}, "13x13": {}}, zero=40)
        self.assertEqual(change.safer([e, e], [e, e, weak])["able"], [2, 2])


@unittest.skipIf(torch is None, "needs torch")
class ThinkTests(unittest.TestCase):
    def setUp(self):
        from nglattice.model import LatticeConfig, NeuroglialLattice
        torch.manual_seed(0)
        self.models = [NeuroglialLattice(LatticeConfig(channels=8, depth=2, territory=(1, 2, 2), regulator=r, cell="leaky"))
                       for r in ("astro", "layernorm")]
        p = change.build("5x5", 4)
        self.x, self.old = torch.from_numpy(p["x"]), tuple(torch.from_numpy(a) for a in p["old"]["goal-4"])

    def test_first_right_tick_and_the_state_it_starts_from(self):
        for m in self.models:
            for before in (None, (self.old[0], self.old[1].flatten(1) > 0.5)):
                segments = ([(self.old[0], 24)] if before else []) + [(self.x, 24)]
                with torch.no_grad():
                    answers = swap.trajectory(m, segments)[0][-24:] > 0
                    target = answers[6].clone()  # what the model itself says at tick 7
                    target[3] = ~target[3]  # and one answer it never gives at that tick
                    first, knew, _ = change.think(m, self.x, target, 24, before)
                right = (answers == target).all(2)
                slow = [next((t + 1 for t in range(24) if right[t, i]), 0) for i in range(4)]
                self.assertEqual(first.tolist(), slow)
                self.assertTrue(all(0 < t <= 7 for t in slow[:3]))
                self.assertEqual(knew.shape, (4,))

    def test_run_writes_what_decide_reads(self):
        root = Path(__file__).resolve().parents[1] / "runs/rhythm/fits/astro-rhythm-run-01/models"
        if not root.is_dir():
            self.skipTest("the preserved fits are not in this checkout")
        short = {k: (*v[:5], 16, v[6]) for k, v in change.SETS.items()}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(change.SETS, short):
            change.run(root, Path(tmp) / "out", count=2, device="cpu")
            (e,) = readout.load(Path(tmp) / "out")
            self.assertEqual((e["status"], e["seed"], e["cells"]), ("evaluated", 9_530_001, 5))
            for f in (change.kept, lambda v: change.policy(v, "9x9"), lambda v: change.best(v, "13x13")):
                self.assertIsInstance(f(e), float)
            self.assertIsInstance(e["sets"]["5x5"]["energyRange"], float)
            change.follows([e, e])
            change.table([e])


if __name__ == "__main__":
    unittest.main()
