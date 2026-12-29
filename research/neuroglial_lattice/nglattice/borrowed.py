"""The borrowed architecture: does LayerNorm per cell make somebody else's maze solver miss the next maze, too?

    python -m nglattice.colab plan ...                                                      # one campaign per arm, see README
    python -m nglattice.borrowed pilot --fits <dir> --arm cell                              # the pilot's two numbers and its verdict
    python -m nglattice.borrowed measure --approved-t4 --fits <dir> --arm cell --output <dir>
    python -m nglattice.borrowed decide <folder with the outputs of both arms>              # writes borrowed.json into it

All our own networks are small lattices of one kind. The recall network of Bansal et al. (2022) has no normalization and hardly loses when the
maze changes. Here it gets one added line, a LayerNorm of the drive of its recurrent step: one mean and variance per cell as in our lattices,
or one for the whole map. The rule was fixed before any of these networks was trained (README, "The borrowed architecture"). `pilot` and
`decide` need only numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, reading, remedies, silence, tasks
from .answers import session
from .tuning import describe, fisher_two_sided

ARMS = {"cell": ("borrowed-cell", "dt-recall-w128-cell", 9_640_000), "map": ("borrowed-map", "dt-recall-w128-map", 9_650_000)}
PER_ARM, PILOT = 10, 2
TRAIN_ARGS = "--progressive 0.01 --recipe dt"  # the recipe of the four reference networks
SETS = {"borrowed-in": (8_500_161, 5, 2, 24, 256), "borrowed-long": (8_500_162, 5, 25, 48, 256)}  # seed, cells, shortest, longest, mazes
TICKS, WINDOW, LOUD, LOUD_TICKS = reading.CHANGE, reading.WINDOW, reading.LOUD, reading.LOUD_TICKS
STARTS = ("blank", "used", "loud", "shaken")
ABLE, MIN_ABLE, LIMIT, KEPT, ALPHA, ALPHA_SIGN = 0.5, 5, 0.1, 0.9, 0.05, 0.01
DECISION_RULE = (
    "The borrowed architecture (predeclared 2026-12-29, before any of its networks was trained). The recall network of Bansal et al. (2022), width 128, "
    "trained on our 5x5 mazes like our four reference networks: T = 32, 10,000 steps of 64 mazes, the optimizer of their code and their progressive loss with weight 0.01. One line is "
    "added: the drive of the recurrent step, the output of the convolution that reads the state and the maze, is normalized by LayerNorm with a learned scale and "
    "shift per channel. Two arms of 10 fresh seeds: cell, with one mean and one variance per cell; map, with one of each for the whole map. NVIDIA T4s. "
    "Test: 512 fresh 5x5 mazes (256 with paths of 2 to 24 grid steps, 256 with 25 to 48); 4T ticks on a maze, then 4T on the next one with the state "
    "kept; exact-match averaged over the last 14 ticks, mean of the two sets; the blank score starts as their network starts, from the first look at the maze. Loss: "
    "blank score minus score with the state kept, over the networks with a blank score of at least 0.5. A network keeps its score if it solves after a change at least nine tenths of its blank score. "
    "Question 1: cell fails if its mean loss minus 2 s.e. is above 0.1, keeps if the mean plus 2 s.e. is below 0.1, unclear otherwise; cannot-solve with fewer than 5 such "
    "networks. Question 2: map helps if its mean score after a change is higher than that of cell by more than 2 pooled s.e. and more of its networks keep their score "
    "(Fisher, p < 0.05); worse if either criterion favours cell; not-shown otherwise. Verdict: as-in-ours if cell fails and map helps; failure-only if cell "
    "fails and map does not help; no-failure if cell keeps; open or cannot-solve otherwise. Further questions, by the measures of the reading and the silence check: is the input of "
    "cell quieter than that of map (more than 2 pooled s.e.); is a louder maze heard where cell fails (the next maze four times as large for 16 ticks brings back more than half of the loss beyond 2 "
    "s.e., a third maze played the same way less than half); does loudness go with the score after a change over the 20 networks (rank correlation, p < 0.01). "
    "Pilot: the first two seeds of an arm run first. Read are the two numbers of the remedies' pilot, without any change of the maze: exact-match on in at T, and the mean over in and long at 4T. "
    "The arm goes on if one of the two networks has at least 0.9 in the first and 0.5 in the second, and both then count among the 10; otherwise it ends as cannot-solve. Each arm is measured in the "
    "session that trained it, which prints no result; no number about a change of the maze is read before both arms have ended. A fit that is lost with its session runs again with the same seed. Everything "
    "else is descriptive, including every comparison with the four reference networks."
)


def build(count: int | None = None) -> dict:
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2] for name, (seed, cells, low, high, n) in SETS.items()}


def fingerprints(count: int | None = None) -> dict:
    return {name: heldout.fingerprint(*arrays) for name, arrays in build(count).items()}


# ---------------------------------------------------------------------------------------------------------- GPU side

def evaluate(model, x_np, y_np, device, ticks: int = TICKS) -> dict:
    """One set of mazes: the four scores, the loudness of the maze and the share of quiet cells before any change."""
    import torch

    x, y = torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device) > 0.5
    older, newer, third, y_new = x, x.roll(-1, 0), x.roll(-2, 0), y.roll(-1, 0)
    first, width = model.recur[0], model.config.width
    centred = lambda v, dim: v - v.mean(dim, keepdim=True)
    model.eval()
    with torch.no_grad():
        cells = x.new_zeros(2, x.shape[1])
        cells[1, 0] = 1.0  # a wall and an open cell
        adds = centred(first.weight[:, width:, 1, 1] @ (cells[1] - cells[0]), 0).pow(2).mean().sqrt()  # what one opened wall adds to the drive of its cell
        h, squares, activity = model.projection(older), [], []
        for t in range(1, ticks + 1):
            if t > ticks - WINDOW:
                squares.append(centred(first(torch.cat([h, older], 1)), 1).pow(2).mean())
                activity.append(h.pow(2).mean(1).sqrt().double().cpu().numpy().ravel())
            h = model.step(h, older)
        loudness, a = float((adds / torch.stack(squares).sqrt()).mean()), np.concatenate(activity)

        def play(h, sound):
            total = 0.0
            for t in range(1, ticks + 1):
                h = model.step(h, sound(t))
                if t > ticks - WINDOW:
                    total = total + torch.sigmoid(model.head(h)[:, 0])
            finite = torch.isfinite(total).flatten(1).all(1)
            return float((((total / WINDOW > 0.5) == y_new).flatten(1).all(1) & finite).double().mean())

        scores = {"blank": play(model.projection(newer), lambda t: newer), "used": play(h, lambda t: newer),
                  "loud": play(h, lambda t: newer * LOUD if t <= LOUD_TICKS else newer), "shaken": play(h, lambda t: third * LOUD if t <= LOUD_TICKS else newer)}
    return {"scores": scores, "loudness": loudness, "wallAdds": float(adds), "quiet": float((a < silence.QUIET * np.quantile(a, silence.TOP)).mean())}


def runs_of(fits: Path, arm: str) -> list:
    return sorted(Path(fits).rglob(f"models/{ARMS[arm][0]}/run-*/run.json"))


def measure(fits: Path, arm: str, output: Path, device=None, count: int | None = None) -> dict:
    """Every network of one arm. Prints progress only."""
    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, sets, networks = datetime.now(timezone.utc), time.monotonic(), build(count), []
    for path in runs_of(fits, arm):
        model, record, digest = heldout.load_model(path.parent, device)
        if record["variant"] != ARMS[arm][1]:
            raise ValueError(f"{path}: not a network of this arm")
        networks.append({"arm": arm, "run": path.parent.name, "seed": record["seed"], "status": record["status"], "modelSha256": digest,
                         "sets": {k: evaluate(model, x, y, device) for k, (x, y) in sets.items()}})
        print(arm, len(networks), "networks measured", flush=True)
    result = {"rule": DECISION_RULE, "arm": arm, "networks": networks, "sets": fingerprints(count), "countOverride": count, "started": started.isoformat(),
              "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    Path(output).mkdir(parents=True)
    (Path(output) / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    return result


# ------------------------------------------------------------------------------------------------------ numpy only

def pilot(fits: Path, arm: str) -> dict:
    """The pilot's rule for the first two networks of an arm; no maze is changed."""
    paths = runs_of(fits, arm)
    if len(paths) != PILOT:
        raise ValueError(f"expected {PILOT} networks of the pilot, found {len(paths)}")
    held = [remedies.holds(json.loads(p.read_text(encoding="utf-8"))) for p in paths]
    return {"arm": arm, "verdict": "goes-on" if any(h["passes"] for h in held) else "cannot-solve", "networks": held}


def value(n: dict, key: str) -> float:
    return statistics.fmean(s["scores"][key] if key in STARTS else s[key] for s in n["sets"].values())


def loss(n: dict) -> float:
    return value(n, "blank") - value(n, "used")


def keeps(n: dict) -> bool:
    return value(n, "used") >= KEPT * value(n, "blank")


def further(high: list, low: list, key: str) -> dict:
    a, b = describe(value(n, key) for n in high), describe(value(n, key) for n in low)
    pooled = math.hypot(a["se"], b["se"])
    return {"high": a, "low": b, "difference": a["mean"] - b["mean"], "pooledSe": pooled, "side": "higher" if a["mean"] - b["mean"] > 2 * pooled else "lower" if b["mean"] - a["mean"] > 2 * pooled else "not-shown"}


def decide(networks: list, ended: dict | None = None) -> dict:
    """`ended` names an arm that its pilot stopped."""
    arms = {a: [n for n in networks if n["arm"] == a] for a in ARMS}
    result = {"rule": DECISION_RULE, "networks": {a: len(v) for a, v in arms.items()}, "stopped": ended or {}}
    if (ended or {}).get("cell"):
        return {**result, "verdict": "cannot-solve"}
    if len(arms["cell"]) != PER_ARM or (len(arms["map"]) != PER_ARM and not (ended or {}).get("map")):
        return {**result, "verdict": "incomplete"}
    good = {a: [n for n in v if value(n, "blank") >= ABLE] for a, v in arms.items()}
    lost = describe(map(loss, good["cell"])) if len(good["cell"]) > 1 else None
    one = "cannot-solve" if len(good["cell"]) < MIN_ABLE else "fails" if lost["mean"] - 2 * lost["se"] > LIMIT else "keeps" if lost["mean"] + 2 * lost["se"] < LIMIT else "unclear"
    two, after, counts = "not-shown", None, None
    if arms["map"]:
        after, kept = further(arms["map"], arms["cell"], "used"), {a: sum(map(keeps, v)) for a, v in arms.items()}
        p = fisher_two_sided(kept["map"], len(arms["map"]), kept["cell"], len(arms["cell"]))
        counts = {"kept": kept, "fisherP": p, "side": "not-shown" if p >= ALPHA else "higher" if kept["map"] > kept["cell"] else "lower"}
        two = "worse" if "lower" in (after["side"], counts["side"]) else "helps" if after["side"] == counts["side"] == "higher" else "not-shown"
    verdict = {"fails": "as-in-ours" if two == "helps" else "failure-only", "keeps": "no-failure", "unclear": "open"}.get(one, one)
    losing, sound = [n for n in good["cell"] if loss(n) >= LIMIT], "too-few"
    back = {t: describe((value(n, t) - value(n, "used")) / loss(n) for n in losing) for t in ("loud", "shaken")} if len(losing) > 1 else None
    if len(losing) >= MIN_ABLE:
        sound = "heard" if back["loud"]["mean"] - 2 * back["loud"]["se"] > 0.5 and back["shaken"]["mean"] < 0.5 else "not-heard" if back["loud"]["mean"] + 2 * back["loud"]["se"] < 0.5 else "unclear"
    everyone = arms["cell"] + arms["map"]
    sign = reading.spearman([value(n, "loudness") for n in everyone], [value(n, "used") for n in everyone])
    table = {a: {**{k: describe(value(n, k) for n in v) for k in (*STARTS, "loudness", "quiet", "wallAdds")}, "able": len(good[a]), "loss": describe(map(loss, good[a])) if good[a] else None, "keep": sum(map(keeps, v))} for a, v in arms.items() if v}
    return {**result, "verdict": verdict, "cell": {"verdict": one, "able": len(good["cell"]), "loss": lost}, "map": {"verdict": two, "after": after, "counts": counts},
            "loudness": further(arms["map"], arms["cell"], "loudness") if arms["map"] else None, "sound": {"verdict": sound, "networks": len(losing), "back": back},
            "sign": {"verdict": "goes-with-the-score" if sign["r"] > 0 and sign["p"] < ALPHA_SIGN else "not-shown", **sign}, "table": table}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("pilot")
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--arm", choices=tuple(ARMS), required=True)
    p = commands.add_parser("measure")
    p.add_argument("--approved-t4", action="store_true", required=True)
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--arm", choices=tuple(ARMS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("decide")
    p.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "pilot":
        print("PILOT", json.dumps(pilot(args.fits, args.arm)), flush=True)
    elif args.command == "measure":
        result = measure(args.fits, args.arm, args.output)
        print(args.arm, len(result["networks"]), "networks", result["seconds"], "s", flush=True)
    else:
        found = [json.loads(q.read_text(encoding="utf-8")) for q in sorted(args.folder.rglob("measures.json"))]
        if any(f["rule"] != DECISION_RULE or f["sets"] != fingerprints(f["countOverride"]) for f in found):
            raise SystemExit("other mazes or another rule")
        ended = {f["arm"]: f["verdict"] for q in sorted(args.folder.rglob("pilot*.json")) if (f := json.loads(q.read_text(encoding="utf-8")))["verdict"] != "goes-on"}
        result = decide([n for f in found for n in f["networks"]], ended)
        (args.folder / "borrowed.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: result[k] for k in ("verdict", "networks")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
