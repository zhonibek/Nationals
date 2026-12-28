"""The quiet board: does the failure after a change of the puzzle appear on sudoku once the input is quiet?

    python -m nglattice.sudoku fit --approved-t4 --compile --arm quarter --seeds ... --output <networks>/quarter-0       # training, per arm in parts
    python -m nglattice.sudoku_quiet run --approved-t4 --networks <networks> --archives <dir> --output <dir>
    python -m nglattice.sudoku_quiet decide <dir>                                               # writes quiet.json into it

In the sudoku study (nglattice.sudoku_study) networks with LayerNorm per cell took the next puzzle, and their board was louder than the maze is
in the lattices that fail. This study trains the same networks with a board one quarter and one sixteenth as large. The rule was fixed before any
of these networks was trained (README, "The quiet board"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

from . import heldout, reading, sudoku_study as study
from .sudoku_study import MIN_ABLE, MIN_LOSING, MIN_LOSS, SEEDS, STEPS, able, far, loss, score, value
from .tuning import describe

REFERENCE, ARMS = "cell", ("quarter", "sixteenth")
ARCHIVES = {  # the reference networks of the sudoku study, as they left its session
    "sudoku-study-cell-0.zip": ("cell-0", "44524ab15a1b2f1caac336060493e29b8221e1ba41cb0386ae70a5989260c830"),
    "sudoku-study-cell-1.zip": ("cell-1", "357d72edf994faf238f5e8f150152e1cb9f0b6409cd2049d488f9fdc587a2224"),
}
ALPHA, PART, MIN_PART = 0.01, 10, 5
DECISION_RULE = (
    "The quiet board (predeclared 2026-12-28, after the verdict of the sudoku study). Two arms of 20 networks with LayerNorm per cell, trained as the "
    "reference of the sudoku study and with its 20 seeds, so that networks of one seed start from the same weights and see the same puzzles; the "
    "only change is that the board enters one quarter (quarter) or one sixteenth (sixteenth) as large at every tick, in training and in use. Each "
    "arm is trained in two parts of 10 networks. After its first part only the usual score is read; if fewer than 5 of the 10 networks solve at "
    "least one half of the development puzzles from a blank state after 4T ticks, the arm stops there as cannot-solve. The "
    "20 reference networks are tested again in the same session, on the test of the sudoku study. A network is able if it solves at least one half "
    "of the puzzles from a blank state. Per arm: cannot-solve if fewer than 10 networks are able; over the able ones fails if the mean of blank - "
    "used minus 2 s.e. is above 0.1, keeps if the mean plus 2 s.e. is below 0.1, unclear otherwise. The arm is quieter if its loudness is below "
    "that of the reference by more than 2 pooled s.e.; only a quieter arm says something about the cause. Verdict: quiet-fails if at least one arm "
    "is quieter and fails, quiet-keeps if both are quieter and keep, open otherwise; incomplete if a network is missing or stopped early. Second "
    "question, over the able networks of the two arms: warns if the Spearman correlation of loudness and the kept share (used / blank) is positive "
    "with p < 0.01, no-warning otherwise. Third question, for an arm that fails, over its able networks that lose at least 0.1: heard, shaking, "
    "not-heard or unclear from the restored shares of a board four times as large for 16 ticks and of a third puzzle played the same way, as in the "
    "reading check; too-few with fewer than 5. Nothing about a change of the puzzle is computed before all 40 networks are trained. Everything else "
    "is descriptive."
)


def run(networks: Path, archives: Path, output: Path, device=None, **options) -> dict:
    """Unpack the reference networks next to the new ones and test all of them. Prints progress only."""
    for name, (folder, digest) in ARCHIVES.items():
        data = (Path(archives) / name).read_bytes()
        if heldout.sha256_bytes(data) != digest:
            raise ValueError(f"{name}: not the recorded archive")
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            if any(n.startswith("/") or ".." in n.split("/") for n in bundle.namelist()):
                raise ValueError(f"{name}: unexpected paths")
            bundle.extractall(Path(networks) / folder)
    result = study.run(networks, output, device, **options)
    result["rule"] = DECISION_RULE
    (output / "results.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def usual(n: dict) -> float:
    """The development score that may be read during the study: from a blank state, after 4T ticks, easier and harder puzzles."""
    return (n["usual"]["in"]["4T"] + n["usual"]["long"]["4T"]) / 2


def stopped(group: list) -> bool:
    """An arm that ended after its first part because too few of its networks can solve the puzzles at all."""
    return tuple(n["seed"] for n in group) == SEEDS[:PART] and sum(usual(n) >= 0.5 for n in group) < MIN_PART


def one_arm(group: list, reference: list) -> dict:
    fit = [n for n in group if able(n)]
    losses = describe(map(loss, fit)) if len(fit) > 1 else None
    word = ("cannot-solve" if len(fit) < MIN_ABLE else "fails" if losses["mean"] - 2 * losses["se"] > MIN_LOSS else "keeps" if losses["mean"] + 2 * losses["se"] < MIN_LOSS
            else "unclear")
    losing = [n for n in fit if loss(n) >= MIN_LOSS]
    shares = {t: describe((score(n, t) - score(n, "used")) / loss(n) for n in losing) for t in ("loud", "shaken")} if len(losing) >= MIN_LOSING else None
    up, down = ({t: reading.above(s) for t, s in shares.items()}, {t: reading.below(s) for t, s in shares.items()}) if shares else ({}, {})
    sound = ("too-few" if not shares else "heard" if up["loud"] and down["shaken"] else "shaking" if up["loud"] and up["shaken"] else "not-heard" if down["loud"] else "unclear")
    return {"verdict": word, "able": len(fit), "loss": losses, "losing": len(losing), "sound": sound, "restored": shares,
            "loudness": far([value(n, "loudness") for n in reference], [value(n, "loudness") for n in group], "louder", "quieter"),
            "price": far([score(n, "blank") for n in reference], [score(n, "blank") for n in group], "gains", "costs"),
            "scores": {t: describe(score(n, t) for n in group) for t in ("blank", "used", "loud", "shaken")},
            **{k: describe(value(n, k) for n in group) for k in ("quiet", "oldDigits", "oneDigitAdds")}}


def decide(networks: list) -> dict:
    groups = {name: sorted((n for n in networks if n["arm"] == name), key=lambda n: n["seed"]) for name in (REFERENCE, *ARMS)}
    result = {"rule": DECISION_RULE, "networks": {name: len(g) for name, g in groups.items()}}
    whole = lambda name, g: tuple(n["seed"] for n in g) == SEEDS or (name in ARMS and stopped(g))
    if any(not whole(name, g) or any(n["status"] != "completed" or n["steps"] != STEPS for n in g) for name, g in groups.items()):
        return {**result, "verdict": "incomplete"}
    arms = {name: one_arm(groups[name], groups[REFERENCE]) for name in ARMS}
    quieter = [a["loudness"]["verdict"] == "quieter" for a in arms.values()]
    words = [a["verdict"] for a in arms.values()]
    verdict = ("quiet-fails" if any(q and w == "fails" for q, w in zip(quieter, words)) else "quiet-keeps" if all(quieter) and words == ["keeps", "keeps"] else "open")
    fit = [n for name in ARMS for n in groups[name] if able(n)]
    sign = reading.spearman([value(n, "loudness") for n in fit], [score(n, "used") / score(n, "blank") for n in fit]) if len(fit) > 2 else {"r": 0.0, "p": 1.0, "n": len(fit)}
    return {**result, "verdict": verdict, "arms": arms, "reference": one_arm(groups[REFERENCE], groups[REFERENCE]),
            "sign": {"verdict": "warns" if sign["r"] > 0 and sign["p"] < ALPHA else "no-warning", **sign}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--networks", type=Path, required=True)
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.networks, args.archives, args.output)
        return 0
    result = decide(json.loads((args.folder / "results.json").read_text(encoding="utf-8"))["networks"])
    (args.folder / "quiet.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    quiet = lambda v: {k: quiet(w) for k, w in v.items() if k != "values"} if isinstance(v, dict) else v
    print(json.dumps(quiet({k: v for k, v in result.items() if k in ("verdict", "sign", "networks")}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
