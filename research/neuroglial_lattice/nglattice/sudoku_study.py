"""The sudoku study: do the failure after a change of the problem, and what we found about its cause, exist on a second task?

    python -m nglattice.sudoku fit --approved-t4 --compile --arm cell --seeds ... --output <networks>/cell-0    # training, per arm in parts
    python -m nglattice.sudoku_study run --approved-t4 --networks <networks> --output <dir>
    python -m nglattice.sudoku_study decide <dir>                                             # writes sudoku.json into it

Five arms of 20 networks (nglattice.sudoku). The rule below was fixed after a pilot that read only the usual score, and before any network
of the study was trained (README, "The sudoku study"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, reading
from .tuning import describe, fisher_two_sided

STEPS, RATE, SEEDS = 10_000, 1e-3, tuple(range(9_710_000, 9_710_020))
ARMS, REFERENCE = ("cell", "box", "grid", "loud", "used"), "cell"
SETS = {"change-in": (8_600_011, 1, 8, 256), "change-long": (8_600_012, 9, 16, 256)}  # seed, fewest and most rounds, puzzles
ABLE, KEPT, MIN_ABLE, MIN_LOSS, MIN_LOSING, ALPHA = 0.5, 0.9, 10, 0.1, 5, 0.05
DECISION_RULE = (
    "The sudoku study (predeclared 2026-12-28, after a pilot of 8 other networks that read only the usual score). Five arms of 20 networks, "
    "trained on NVIDIA T4s on 9x9 sudokus that singles solve in at most 8 rounds: one layer of 81 cells, 128 channels, T = 32 ticks, 10,000 "
    "steps of 64 puzzles, learning rate 0.001. The same 20 seeds serve every arm, so networks of one seed start from the same weights and see "
    "the same puzzles. cell: LayerNorm per cell, the reference. box and grid: one mean and variance for the 9 cells of a box, and for all "
    "81 cells. loud: per cell, the board enters four times as large at every tick. used: per cell, each training batch starts with "
    "probability one half from the state that the batch before left. Test: 512 fresh puzzles, 256 of at most 8 rounds and 256 of 9 to 16. "
    "Each network runs a puzzle for 4T ticks; then the board is replaced by the next puzzle of the set and the network runs 4T more. Answers "
    "are averaged over 14 ticks, a puzzle is solved if all 81 cells are right, and scores are means over the two sets: blank (from a blank "
    "state), used (state kept), loud and shaken (state kept, and for 16 ticks the new board, or a third one, enters four times as large). A "
    "network is able if its blank score is at least 0.5, and it keeps if it is able and its used score is at least 0.9 of its blank score. "
    "Question 1 (primary), the failure, over the able networks of cell: fails if the mean of blank - used minus 2 s.e. is above 0.1, keeps if "
    "the mean plus 2 s.e. is below 0.1, unclear otherwise, cannot-solve if fewer than 10 are able. Question 2 (primary), for grid against "
    "cell, and in the same way for box, loud and used: cannot-solve if fewer than 10 networks of the arm are able; worse if one of two "
    "criteria favours cell; not-shown if not both favour the arm; helps if both do; repairs if both do and the mean loss of its able networks "
    "plus 2 s.e. is below 0.1. The criteria: used scores beyond 2 pooled s.e. (which ignores that the seeds are shared), and the number of "
    "networks that keep, two-sided Fisher p < 0.05. The price: blank scores by the first criterion, costs, gains or no-cost-shown. Overall: "
    "as-in-mazes if question 1 is fails and grid helps or repairs; failure-only if question 1 is fails and grid does not; no-failure if "
    "question 1 is keeps; open otherwise; incomplete if a network is missing or stopped early. Question 3, for every arm against cell beyond "
    "2 pooled s.e.: loudness (louder, quieter, not-shown) and quiet cells (more-silent, less-silent, not-shown), as in the reading and "
    "silence checks but over all cells, since every cell gets the board. Question 4, the sign: warns if over the 20 cell networks the "
    "Spearman correlation of loudness and used score is positive with p < 0.05. Question 5, over the able cell networks that lose at least "
    "0.1: heard, shaking, not-heard or unclear from the restored shares of loud and shaken, as in the reading check; too-few with fewer than "
    "5 such networks. Nothing about a change of the puzzle is computed before all 100 networks are trained. Everything else is descriptive."
)


# --------------------------------------------------------------------------------------------------------- GPU side

def run(folder: Path, output: Path, device=None, count: int | None = None, before: int | None = None, after: int | None = None) -> dict:
    """Test every trained network on the fresh puzzles. Prints progress only."""
    import torch

    from . import sudoku

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    raw = {name: sudoku.make_puzzles(seed, count or n, device, low, high) for name, (seed, low, high, n) in SETS.items()}
    puzzles = {name: {"sha256": sudoku.fingerprint(*v), "depths": np.bincount(v[2], minlength=17).tolist()} for name, v in raw.items()}
    output.mkdir(parents=True, exist_ok=False)
    parts = []
    for path in sorted(Path(folder).glob("*/run.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if heldout.sha256_file(path.parent / "model-final.pt") != record["files"]["model-final.pt"]:
            raise ValueError(f"{path.parent}: the checkpoint is not the one its run.json recorded")
        saved = torch.load(path.parent / "model-final.pt", map_location="cpu", weights_only=True)
        c = saved["config"]
        nets = sudoku.Networks(saved["seeds"], c["channels"], c["pool"], c["input_gain"], c["leak"])
        nets.load_state_dict(saved["state_dict"])
        nets = nets.to(device).eval()
        options = {k: v for k, v in (("before", before), ("after", after)) if v is not None}
        got = {name: sudoku.change(nets, *(torch.from_numpy(a).to(device).long() for a in v[:2]), **options) for name, v in raw.items()}
        np.savez_compressed(output / f"{path.parent.name}.npz", **{f"{name}_{t}": np.packbits(v, axis=1) for name, r in got.items() for t, v in r["solved"].items()})
        for i, seed in enumerate(saved["seeds"]):
            pick = lambda v: {k: pick(w) for k, w in v.items()} if isinstance(v, dict) else v[i]
            tests = {name: {**{k: pick(v) for k, v in r.items() if k != "solved"}, "scores": {t: float(v[i].mean()) for t, v in r["solved"].items()}}
                     for name, r in got.items()}
            parts.append({"arm": saved["arm"], "seed": seed, "part": path.parent.name, "finite": record["finite"][i], "status": record["status"],
                          "steps": record["steps"], "config": c, "tests": tests,
                          "usual": {s: {t: v["solved"][i] for t, v in per.items()} for s, per in record["usual"].items()}})
        print(path.parent.name, "tested", flush=True)
    result = {"rule": DECISION_RULE, "networks": parts, "puzzles": puzzles, "countOverride": count, "started": started.isoformat(),
              "seconds": round(time.monotonic() - clock, 1),
              "runtime": {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(), "numpy": np.__version__}}
    (output / "results.json").write_text(json.dumps(result), encoding="utf-8")
    return result


# ------------------------------------------------------------------------------------------------------ numpy only

def score(n: dict, treatment: str) -> float:
    return statistics.fmean(n["tests"][k]["scores"][treatment] for k in SETS)


def value(n: dict, key: str) -> float:
    return statistics.fmean(n["tests"][k][key] for k in SETS)


def loss(n: dict) -> float:
    return score(n, "blank") - score(n, "used")


def able(n: dict) -> bool:
    return score(n, "blank") >= ABLE


def keeps(n: dict) -> bool:
    return able(n) and score(n, "used") >= KEPT * score(n, "blank")


def far(reference, arm, up: str, down: str) -> dict:
    """The arm against the reference by the means criterion."""
    a, b = describe(reference), describe(arm)
    gap, pooled = b["mean"] - a["mean"], math.hypot(a["se"], b["se"])
    return {"verdict": up if gap > 2 * pooled else down if gap < -2 * pooled else "not-shown", "reference": a, "arm": b, "difference": gap, "pooledSe": pooled}


def judge(reference: list, arm: list) -> dict:
    after = far([score(n, "used") for n in reference], [score(n, "used") for n in arm], "arm", "reference")
    kept = [sum(map(keeps, reference)), sum(map(keeps, arm))]
    p = fisher_two_sided(kept[0], len(reference), kept[1], len(arm))
    counts = ("arm" if kept[1] / len(arm) > kept[0] / len(reference) else "reference") if p < ALPHA else "not-shown"
    fit = [n for n in arm if able(n)]
    losses = describe(map(loss, fit))
    sides = (after["verdict"], counts)
    if len(fit) < MIN_ABLE:
        verdict = "cannot-solve"
    elif "reference" in sides:
        verdict = "worse"
    elif sides != ("arm", "arm"):
        verdict = "not-shown"
    else:
        verdict = "repairs" if losses["mean"] + 2 * losses["se"] < MIN_LOSS else "helps"
    blank = far([score(n, "blank") for n in reference], [score(n, "blank") for n in arm], "gains", "costs")
    return {"verdict": verdict, "after": after, "keep": {"reference": kept[0], "arm": kept[1], "fisherP": p, "side": counts}, "able": len(fit), "loss": losses,
            "price": {**blank, "verdict": blank["verdict"].replace("not-shown", "no-cost-shown")},
            "loudness": far([value(n, "loudness") for n in reference], [value(n, "loudness") for n in arm], "louder", "quieter"),
            "silence": far([value(n, "quiet") for n in reference], [value(n, "quiet") for n in arm], "more-silent", "less-silent")}


def decide(networks: list) -> dict:
    arms = {name: sorted((n for n in networks if n["arm"] == name), key=lambda n: n["seed"]) for name in ARMS}
    result = {"rule": DECISION_RULE, "networks": {name: len(group) for name, group in arms.items()}}
    if any(tuple(n["seed"] for n in group) != SEEDS or any(n["status"] != "completed" or n["steps"] != STEPS for n in group) for group in arms.values()):
        return {**result, "verdict": "incomplete"}
    ref = arms[REFERENCE]
    fit = [n for n in ref if able(n)]
    losses = describe(map(loss, fit))
    failure = ("cannot-solve" if len(fit) < MIN_ABLE else "fails" if losses["mean"] - 2 * losses["se"] > MIN_LOSS
               else "keeps" if losses["mean"] + 2 * losses["se"] < MIN_LOSS else "unclear")
    others = {name: judge(ref, arms[name]) for name in ARMS if name != REFERENCE}
    sign = reading.spearman([value(n, "loudness") for n in ref], [score(n, "used") for n in ref])
    losing = [n for n in fit if loss(n) >= MIN_LOSS]
    shares = {t: describe((score(n, t) - score(n, "used")) / loss(n) for n in losing) for t in ("loud", "shaken")}
    up, down = {t: reading.above(s) for t, s in shares.items()}, {t: reading.below(s) for t, s in shares.items()}
    sound = ("too-few" if len(losing) < MIN_LOSING else "heard" if up["loud"] and down["shaken"] else "shaking" if up["loud"] and up["shaken"]
             else "not-heard" if down["loud"] else "unclear")
    word = {"fails": "as-in-mazes" if others["grid"]["verdict"] in ("helps", "repairs") else "failure-only", "keeps": "no-failure"}.get(failure, "open")
    table = {name: {"networks": len(group), "able": sum(map(able, group)), "keep": sum(map(keeps, group)),
                    **{t: describe(score(n, t) for n in group) for t in ("blank", "used", "loud", "shaken")},
                    **{k: describe(value(n, k) for n in group) for k in ("loudness", "oneDigitAdds", "quiet", "belowQuarter", "oldDigits")},
                    "new givens shown": describe(statistics.fmean(n["tests"][k]["shown"]["used"] for k in SETS) for n in group),
                    "used minus cell, same seed": describe(score(a, "used") - score(b, "used") for a, b in zip(group, ref))} for name, group in arms.items()}
    return {**result, "verdict": word, "failure": {"verdict": failure, "able": len(fit), "loss": losses}, "arms": others,
            "sign": {"verdict": "warns" if sign["r"] > 0 and sign["p"] < ALPHA else "no-warning", **sign}, "sound": {"verdict": sound, "losing": len(losing), "restored": shares},
            "table": table}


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
    else:
        result = decide(json.loads((args.folder / "results.json").read_text(encoding="utf-8"))["networks"])
        (args.folder / "sudoku.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        quiet = lambda v: {k: quiet(w) for k, w in v.items() if k != "values"} if isinstance(v, dict) else v
        print(json.dumps(quiet({k: v for k, v in result.items() if k not in ("table", "rule")}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
