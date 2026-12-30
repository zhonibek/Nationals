"""A held regulator on sudoku: does LayerNorm at work do harm there, too? No training.

    python -m nglattice.held_boards run --approved-t4 --networks <folder with cell-0, cell-1, box-0, ...> --output <dir>
    python -m nglattice.held_boards decide <dir>                                  # writes verdict.json into it

On mazes the networks with LayerNorm per 32 cells take a quiet next maze better if their LayerNorm is held at one value than if it works. That was
found after the verdict of its check. Here the same is asked of the networks of the sudoku study, with a rule fixed before the run (README, "A held
regulator on sudoku"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .tuning import describe

T4, WINDOW, HOLD = 128, 14, 256
SETS = {"boards-in": (8_500_221, 1, 8, 256), "boards-long": (8_500_222, 9, 16, 256)}  # seed, fewest rounds, most rounds, puzzles
ARMS = {"grid": 81, "box": 9, "cell": 1}  # cells that share one mean and one variance; 20 networks each, two files of ten
SIZES = (1.0, 0.5)
ABLE, MIN_ABLE = 0.25, 8
DECISION_RULE = (
    "A held regulator on sudoku (predeclared 2026-12-31, after the verdict on mazes and a look at eight pilot networks that no check uses). Trained networks only, no training: the 60 networks of the sudoku study with LayerNorm per board of 81 cells, "
    "per box of 9 and per cell, 20 each. 512 fresh puzzles, 256 that singles solve in at most 8 rounds and 256 in 9 to 16. A network runs a puzzle for 4T = 128 ticks. Then its LayerNorm is held: the mean and the variance stay at their mean over all "
    "puzzles of the set and the last 14 ticks, one value for every group of cells. The puzzle goes on for 256 held ticks, then the next puzzle of the set comes for 128 ticks, at full size or at half, with LayerNorm still held. The same puzzles from a "
    "blank state with the same held values are the reference. For comparison the same with LayerNorm at work, where the next puzzle comes after the first 128 ticks. Scores are the share of puzzles with all 81 cells right, answers averaged over the last 14 ticks, mean of the two sets. Lost share: 1 - (score after "
    "another puzzle) / (score from a blank state). A network can be tested if it solves at least a quarter of the half-size puzzles from a blank state both ways, and if it keeps at least half of its score on the first puzzle while it is held. "
    "Question 1 (primary), LayerNorm per board, half size: as-on-mazes if the lost share at work minus the lost share held, network by network, is above 0 by more than 2 s.e., the-other-way-round if it is below 0 by more than 2 s.e., unclear otherwise, "
    "cannot-tell with fewer than 8 such networks. Question 2, LayerNorm per box: the same words. "
    "Question 3, LayerNorm per cell: over the networks that solve at least half of the first puzzles, cannot-be-held if at least three quarters keep less than half of this score while they are held, can-be-held if at most one quarter does, mixed otherwise. "
    "Everything else is descriptive. No number is read before the run has ended."
)


def build(count: int | None = None, device="cpu") -> dict:
    from . import sudoku

    return {name: sudoku.make_puzzles(seed, count or n, device, low, high)[:2] for name, (seed, low, high, n) in SETS.items()}


def fingerprints(sets: dict) -> dict:
    from . import sudoku

    return {name: sudoku.fingerprint(*arrays) for name, arrays in sets.items()}


# ---------------------------------------------------------------------------------------------------------- GPU side

class Holder:
    """Networks side by side whose LayerNorm can be read and held."""

    def __init__(self, nets):
        self.nets, self.cells = nets, ARMS[nets.pool]

    def grouped(self, drive):
        return drive.unflatten(2, (81 // self.cells, self.cells))

    def read(self, drive) -> tuple:
        """(mean, variance) of every group of cells: (networks, puzzles, groups, 1, 1)."""
        groups = self.grouped(drive)
        mean = groups.mean((3, 4), keepdim=True)
        return mean, (groups - mean).pow(2).mean((3, 4), keepdim=True)

    def tick(self, h, sound, held: tuple | None = None):
        import torch
        import torch.nn.functional as F

        if held is None:
            return self.nets.tick(h, sound)
        normed = ((self.grouped(self.nets.drive(h, sound)) - held[0]) * torch.rsqrt(held[1] + 1e-5)).flatten(2, 3)
        return torch.lerp(h, F.relu(torch.addcmul(self.nets.shift, normed, self.nets.scale)), self.nets.leak)

    def play(self, h, sound, target, ticks: int, held: tuple | None = None, see=None) -> tuple:
        """(final state, share of puzzles solved by every network)"""
        import torch

        total = 0.0
        for t in range(1, ticks + 1):
            late = t > ticks - WINDOW
            if late and see is not None:
                see(self.nets.drive(h, sound))
            h = self.tick(h, sound, held)
            if late:
                total = total + self.nets.read(h).softmax(-1)
        right = (total.argmax(-1) + 1 == target).all(-1) & torch.isfinite(total).flatten(2).all(-1)
        return h, right.double().mean(1).tolist()


def one(nets, boards, solutions, ticks: int = T4, hold: int = HOLD) -> list:
    """All networks of one file on one set. A list with one record per network."""
    import torch

    with torch.no_grad():
        holder, count, seen = Holder(nets), len(nets.seeds), []
        x, y = (torch.as_tensor(v, device=nets.own.device).expand(count, -1, -1) for v in (boards, solutions))
        older, newer, target = nets.encode(x), nets.encode(x.roll(-1, 1)), y.roll(-1, 1)
        h, before = holder.play(nets.blank(x.shape[1]), older, y, ticks, see=lambda drive: seen.append(holder.read(drive)))
        held = tuple(torch.stack([s[k] for s in seen]).mean(0).mean(1, keepdim=True) for k in (0, 1))  # one value for all puzzles
        calm, stays = holder.play(h, older, y, hold, held)
        size = (calm.pow(2).mean((1, 2, 3)) / h.pow(2).mean((1, 2, 3))).sqrt().tolist()
        scores = {}
        for q in SIZES:
            for way, state, kept in (("", h, None), ("held-", calm, held)):
                for name, start in (("blank", nets.blank(x.shape[1])), ("used", state)):
                    scores[f"{way}{name}-{q:g}"] = holder.play(start, newer * q, target, ticks, kept)[1]
        finite = lambda v: v if v == v and abs(v) != float("inf") else None
        return [{"before": before[k], "stays": stays[k], "size": finite(size[k]), "scores": {n: v[k] for n, v in scores.items()}} for k in range(count)]


def files(folder: Path) -> list:
    return [(arm, Path(folder) / f"{arm}-{part}") for arm in ARMS for part in (0, 1)]


def run(folder: Path, output: Path, device=None, count: int | None = None, ticks: int = T4, hold: int = HOLD) -> dict:
    """Every file of networks. Prints progress only."""
    import torch

    from . import sudoku
    from .answers import session

    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, entries, sets = datetime.now(timezone.utc), time.monotonic(), [], build(count, device)
    for arm, place in files(folder):
        saved = torch.load(place / "model-final.pt", map_location="cpu", weights_only=True)
        c = saved["config"]
        if c["pool"] != arm:
            raise ValueError(f"{place}: another arm")
        nets = sudoku.Networks(saved["seeds"], c["channels"], c["pool"], c["input_gain"], c["leak"])
        nets.load_state_dict(saved["state_dict"])
        nets = nets.to(device).eval()
        found = {name: one(nets, *arrays, ticks, hold) for name, arrays in sets.items()}
        entries += [{"arm": arm, "file": place.name, "seed": int(s), "sets": {name: v[k] for name, v in found.items()}} for k, s in enumerate(saved["seeds"])]
        print("sudoku", len(entries), "networks", flush=True)
    result = {"part": "sudoku", "rule": DECISION_RULE, "entries": entries, "sets": fingerprints(sets), "countOverride": count, "ticks": ticks, "hold": hold, "started": started.isoformat(),
              "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    Path(output).mkdir(parents=True, exist_ok=False)
    (Path(output) / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    return result


# ------------------------------------------------------------------------------------------------------ numpy only

def mean(e: dict, key: str) -> float:
    return statistics.fmean(s["scores"][key] if key in s["scores"] else s[key] for s in e["sets"].values())


def lost(e: dict, way: str = "", size: float = 0.5) -> float:
    return 1 - mean(e, f"{way}used-{size:g}") / mean(e, f"{way}blank-{size:g}")


def testable(e: dict) -> bool:
    return min(mean(e, "blank-0.5"), mean(e, "held-blank-0.5")) >= ABLE and mean(e, "stays") >= mean(e, "before") / 2


def spread(values) -> dict | None:
    values = list(values)
    return describe(values) if len(values) > 1 else None


def paired(entries: list) -> dict:
    g = [e for e in entries if testable(e)]
    harm = spread(lost(e) - lost(e, "held-") for e in g)
    out = {"networks": len(g), "harm": harm, "work": spread(lost(e) for e in g), "held": spread(lost(e, "held-") for e in g), "moreAtWork": sum(lost(e) > lost(e, "held-") for e in g)}
    if len(g) < MIN_ABLE:
        return {"verdict": "cannot-tell", **out}
    return {"verdict": "as-on-mazes" if harm["mean"] - 2 * harm["se"] > 0 else "the-other-way-round" if harm["mean"] + 2 * harm["se"] < 0 else "unclear", **out}


def cell_part(entries: list) -> dict:
    good = [e for e in entries if mean(e, "before") >= 0.5]
    broken = sum(mean(e, "stays") < mean(e, "before") / 2 for e in good)
    return {"verdict": "cannot-be-held" if 4 * broken >= 3 * len(good) else "can-be-held" if 4 * broken <= len(good) else "mixed", "networks": len(good), "broken": broken}


def verdict(entries: list) -> dict:
    arms = {a: [e for e in entries if e["arm"] == a] for a in ARMS}
    if any(len(v) != 20 for v in arms.values()):
        return {"verdict": "incomplete", "networks": len(entries)}
    keys = [f"{way}{state}-{q:g}" for q in SIZES for way in ("", "held-") for state in ("blank", "used")]
    table = {a: {"before": spread(mean(e, "before") for e in v), "stays": spread(mean(e, "stays") for e in v), **{k: spread(mean(e, k) for e in v) for k in keys}} for a, v in arms.items()}
    first = paired(arms["grid"])
    return {**first, "box": paired(arms["box"]), "cell": cell_part(arms["cell"]), "table": table}


def decide(folder: Path) -> dict:
    found = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).rglob("measures.json"))]
    if len(found) != 1 or found[0]["rule"] != DECISION_RULE:
        raise ValueError("another rule, or not one record")
    return {"rule": DECISION_RULE, **verdict(found[0]["entries"])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", required=True)
    p.add_argument("--networks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    commands.add_parser("decide").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.networks, args.output)
        return 0
    result = decide(args.folder)
    (args.folder / "verdict.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"board": result["verdict"], "box": result.get("box", {}).get("verdict"), "cell": result.get("cell", {}).get("verdict")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
