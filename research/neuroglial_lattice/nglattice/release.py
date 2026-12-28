"""Does the last answer let go? The sudoku networks with the quietest board go on showing the last solution. Evaluation only.

    python -m nglattice.release run --approved-t4 --networks <dir with sixteenth-0 and sixteenth-1> --output <dir>
    python -m nglattice.release decide <dir>                                                  # writes release.json into it

The quiet board (nglattice.sudoku_quiet) trained 20 networks with a board one sixteenth as large. After another puzzle they solve nothing and
show the last solution, and a board four times as large at the change does not free them. But four times their board is still a quiet one.
Here it enters 16 times as large, which is the size it has in the networks that do not fail. The rule was fixed before the run (README,
"Does the last answer let go?"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, reading
from .tuning import describe

ARM, SEEDS = "sixteenth", tuple(range(9_710_000, 9_710_020))
SETS = {"release-in": (8_600_031, 1, 8, 256), "release-long": (8_600_032, 9, 16, 256)}  # seed, fewest and most rounds, puzzles
SIZES = {"four": 4.0, "sixteen": 16.0, "sixtyfour": 64.0}
CONDITIONS = ("blank", "used", *SIZES, "other", *(f"{s}_blank" for s in SIZES))
MIN_LOSS, MIN_LOSING, USABLE = 0.1, 10, 0.5
DECISION_RULE = (
    "Does the last answer let go? (predeclared 2026-12-28, after the verdict on the quiet board). The 20 sudoku networks trained with a board one "
    "sixteenth as large, nothing trained, 512 fresh puzzles, 256 of at most 8 rounds and 256 of 9 to 16. Each network runs a puzzle for 4T = 128 "
    "ticks; the board is replaced by the next puzzle with the state kept, and the network runs 4T more. For the first 16 ticks after the change "
    "the new board enters 4, 16 or 64 times as large (four, sixteen, sixtyfour), or a third puzzle enters 16 times as large and then the new one "
    "(other). The same three sizes are run from a blank state as a control. Answers are averaged over 14 ticks; scores are means over the two "
    "sets. Restored share = (score - score with the state kept) / (score from a blank state - score with the state kept), over the networks that "
    "lose at least 0.1. Primary, sixteen: not-usable if from a blank state the mean score with a board 16 times as large is below one half of the "
    "mean score without it; otherwise lets-go if the mean restored share minus 2 s.e. is above one half, holds if the mean plus 2 s.e. is below "
    "one half, unclear in between. If it lets go, the control other says why: by-the-board if its mean restored share plus 2 s.e. is below one "
    "half, by-a-jolt if its mean minus 2 s.e. is above one half, unclear in between. too-few with fewer than 10 losing networks, incomplete if a "
    "network is missing. The other sizes, and the old and the printed digits that the answers show, are descriptive."
)


# --------------------------------------------------------------------------------------------------------- GPU side

def evaluate(nets, boards, solutions, chunk: int = 128, before: int | None = None, after: int | None = None) -> dict:
    """Per condition and network: the share of new puzzles solved, of old digits in the cells where the solutions differ, of new printed digits."""
    import torch

    from . import sudoku

    before, after, count = before or sudoku.BEFORE, after or sudoku.AFTER, len(nets.seeds)
    kept: dict = {c: {"solved": [], "old": [], "printed": []} for c in CONDITIONS}

    def answer(h, sound, ticks):
        total = 0.0
        for t in range(1, ticks + 1):
            h = nets.tick(h, sound(t))
            if t > ticks - sudoku.WINDOW:
                total = total + nets.read(h).softmax(-1)
        return h, total.argmax(-1) + 1

    with torch.no_grad():
        for b in range(0, len(boards), chunk):
            s = slice(b, b + chunk)
            x, y, x_new, y_new, x_third = (v[s].expand(count, -1, -1) for v in (boards, solutions, boards.roll(-1, 0), solutions.roll(-1, 0), boards.roll(-2, 0)))
            older, newer, third = (nets.encode(v) for v in (x, x_new, x_third))
            blank, differ, given = nets.blank(x.shape[1]), y != y_new, x_new > 0
            state, _ = answer(blank, lambda t: older, before)
            louder = lambda first, size: (lambda t: first * size if t <= sudoku.LOUD_TICKS else newer)
            plays = {"blank": (blank, lambda t: newer), "used": (state, lambda t: newer), "other": (state, louder(third, 16.0)),
                     **{k: (state, louder(newer, v)) for k, v in SIZES.items()}, **{f"{k}_blank": (blank, louder(newer, v)) for k, v in SIZES.items()}}
            for name, (h, sound) in plays.items():
                got = answer(h, sound, after)[1]
                kept[name]["solved"].append((got == y_new).all(-1))
                kept[name]["old"].append(((got == y) & differ).sum(-1) / differ.sum(-1))
                kept[name]["printed"].append(((got == x_new) & given).sum(-1) / given.sum(-1))
    return {c: {k: torch.cat(v, 1).float().mean(1).tolist() for k, v in part.items()} for c, part in kept.items()}


def run(folder: Path, output: Path, device=None, count: int | None = None, **options) -> dict:
    """Test the networks of the arm. Prints progress only."""
    import torch

    from . import sudoku

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    raw = {name: sudoku.make_puzzles(seed, count or n, device, low, high) for name, (seed, low, high, n) in SETS.items()}
    output.mkdir(parents=True, exist_ok=False)
    networks = []
    for path in sorted(Path(folder).glob("*/run.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["arm"] != ARM or record["status"] != "completed" or heldout.sha256_file(path.parent / "model-final.pt") != record["files"]["model-final.pt"]:
            raise ValueError(f"{path.parent}: not a completed part of this arm, or not the recorded checkpoint")
        saved = torch.load(path.parent / "model-final.pt", map_location="cpu", weights_only=True)
        c = saved["config"]
        nets = sudoku.Networks(saved["seeds"], c["channels"], c["pool"], c["input_gain"], c["leak"])
        nets.load_state_dict(saved["state_dict"])
        nets = nets.to(device).eval()
        got = {name: evaluate(nets, *(torch.from_numpy(a).to(device).long() for a in v[:2]), **options) for name, v in raw.items()}
        for i, seed in enumerate(saved["seeds"]):
            networks.append({"seed": seed, "part": path.parent.name, "modelSha256": record["files"]["model-final.pt"],
                             "tests": {name: {c: {k: v[i] for k, v in part.items()} for c, part in r.items()} for name, r in got.items()}})
        print(path.parent.name, "tested", flush=True)
    result = {"rule": DECISION_RULE, "networks": networks, "puzzles": {name: sudoku.fingerprint(*v) for name, v in raw.items()}, "countOverride": count,
              "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1),
              "runtime": {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(), "numpy": np.__version__}}
    (output / "results.json").write_text(json.dumps(result), encoding="utf-8")
    return result


# ------------------------------------------------------------------------------------------------------ numpy only

def value(n: dict, condition: str, key: str = "solved") -> float:
    return statistics.fmean(n["tests"][s][condition][key] for s in SETS)


def restored(n: dict, condition: str) -> float:
    return (value(n, condition) - value(n, "used")) / (value(n, "blank") - value(n, "used"))


def decide(networks: list) -> dict:
    result = {"rule": DECISION_RULE, "networks": len(networks)}
    if tuple(sorted(n["seed"] for n in networks)) != SEEDS:
        return {**result, "verdict": "incomplete"}
    table = {c: {k: describe(value(n, c, k) for n in networks) for k in ("solved", "old", "printed")} for c in CONDITIONS}
    losing = [n for n in networks if value(n, "blank") - value(n, "used") >= MIN_LOSS]
    if len(losing) < MIN_LOSING:
        return {**result, "verdict": "too-few", "losing": len(losing), "table": table}
    shares = {c: describe(restored(n, c) for n in losing) for c in (*SIZES, "other")}
    usable = table["sixteen_blank"]["solved"]["mean"] >= USABLE * table["blank"]["solved"]["mean"]
    up, down = reading.above(shares["sixteen"]), reading.below(shares["sixteen"])
    verdict = "not-usable" if not usable else "lets-go" if up else "holds" if down else "unclear"
    why = None if verdict != "lets-go" else "by-the-board" if reading.below(shares["other"]) else "by-a-jolt" if reading.above(shares["other"]) else "unclear"
    return {**result, "verdict": verdict, "why": why, "losing": len(losing), "restored": shares, "table": table}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--networks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.networks, args.output)
        return 0
    result = decide(json.loads((args.folder / "results.json").read_text(encoding="utf-8"))["networks"])
    (args.folder / "release.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    quiet = lambda v: {k: quiet(w) for k, w in v.items() if k != "values"} if isinstance(v, dict) else v
    print(json.dumps(quiet({k: v for k, v in result.items() if k not in ("rule", "table")}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
