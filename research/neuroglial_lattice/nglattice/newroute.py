"""The route after a change: what does the published maze solver that fails show once its maze was exchanged? Evaluation only.

    python -m nglattice.newroute run --approved-t4 --output <dir>        # needs internet, as nglattice.published
    python -m nglattice.newroute decide <dir>                              # writes newroute.json into it

The check of the published networks (nglattice.published) found one maze solver that fails on the next maze, the Hierarchical Reasoning Model,
and that a louder maze frees it, as it does our lattices. Our lattices do not show the old route after a change. This check asks whether that
network does. The rule was fixed before the run (README, "The route after a change").
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, published
from .published import LOUD, STEPS

NETWORK = "hrm-maze"
READ_AT = (1, 2, 4, 8, 16)
STARTS = ("usual", "kept", "loud")
WALL, OPEN, ROUTE = 1, 2, 5  # tokens of a maze: wall, open cell, start, goal, route
DECISION_RULE = (
    "The route after a change (predeclared 2026-12-28, after the verdict on the published networks). One published network, the Hierarchical "
    "Reasoning Model for 30x30 mazes, the 256 mazes of the earlier check, nothing trained. It runs a maze for 16 steps, the maze is replaced "
    "by the next one with both states kept, and it runs 16 more. Counted are mazes whose old maze had been solved. Old cells are the open "
    "cells of the new maze that lie on the old route and not on the new one, new cells lie on the new route only, other cells are open and lie "
    "on neither. Question 1: holds-on if after 16 steps the mean share of old cells that the answer marks as route, minus 2 s.e. over mazes, "
    "is above one half; lets-go if plus 2 s.e. it is below one half; unclear otherwise. Question 2: trace if the share of old cells marked as "
    "route exceeds that of other cells by more than 2 s.e., paired by maze; no-trace otherwise. Descriptive: the share of new cells marked as "
    "route, the share of the new walls that the answer shows, earlier steps, the usual start, and the kept state with the new maze four times "
    "as large in the first step."
)


def evaluate(net, boards, solutions, chunk: int) -> dict:
    """Per maze and step: solved or not, and the shares of old, new and other cells marked as route and of new walls shown as walls."""
    import torch

    x, y = (torch.from_numpy(v).to(net.device).long() for v in (boards, solutions))
    x_new, y_new = x.roll(-1, 0), y.roll(-1, 0)
    was, now, free = y == ROUTE, y_new == ROUTE, x_new == OPEN
    masks = {"old": was & ~now & free, "new": now & ~was, "other": ~was & ~now & free, "walls": x_new == WALL}
    out: dict = {"before": [], **{f"{k}_cells": [m.sum(1).cpu()] for k, m in masks.items()}}
    front = net.prefix
    for b in range(0, len(x), chunk):
        s = slice(b, b + chunk)

        def play(name, state, first, then):
            for t in range(1, STEPS + 1):
                state = net.step(state, first if t == 1 else then)
                if name and t in READ_AT:
                    a = net.answer(state)
                    out.setdefault(f"{name}_solved_{t}", []).append((a == y_new[s]).all(1).cpu())
                    for key, mask in masks.items():
                        hit = (a == (WALL if key == "walls" else ROUTE)) & mask[s]
                        out.setdefault(f"{name}_{key}_{t}", []).append((hit.sum(1) / mask[s].sum(1).clamp(min=1)).float().cpu())
            return state

        blank, older, newer = net.blank(len(x[s])), net.embed(x[s]), net.embed(x_new[s])
        louder = torch.cat([newer[:, :front], newer[:, front:] * LOUD], 1)
        kept = play("", blank, older, older)
        out["before"].append((net.answer(kept) == y[s]).all(1).cpu())
        play("usual", blank, newer, newer)
        play("kept", kept, newer, newer)
        play("loud", kept, louder, newer)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def run(output: Path, cache: Path, device=None, count: int | None = None, chunk: int = 32) -> dict:
    import torch

    from .recursive import Recursive, Shape

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    task, repository, version, file, digest, _ = published.NETWORKS[NETWORK]
    path = published.fetch(*published.PUZZLES[task], cache)
    boards, solutions = published.puzzles(task, path, published.COUNT[task])
    boards, solutions = boards[:count], solutions[:count]
    weights = published.weights_of(published.fetch(repository, version, file, digest, cache))
    net = Recursive(weights, Shape(*published.CYCLES["hrm"]), boards.shape[1], device, torch.float16 if device.type == "cuda" else torch.float32)
    with torch.no_grad():
        result = evaluate(net, boards, solutions, chunk)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "shown.npz", **result)
    record = {"network": NETWORK, "sha256": digest, "puzzles": len(boards), "sample": heldout.fingerprint(boards, solutions), "rule": DECISION_RULE,
              "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1), "files": {"shown.npz": heldout.sha256_file(output / "shown.npz")},
              "runtime": {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(), "numpy": np.__version__}}
    (output / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(NETWORK, "evaluated", record["seconds"], "s", flush=True)
    return record


# ------------------------------------------------------------------------------------------------------ numpy only

def judge(shown: dict) -> dict:
    """The verdict from the per-maze records. A maze without cells of a kind does not count for that kind."""
    known = shown["before"].astype(bool)

    def pick(start, key, step=STEPS):
        good = known if key == "solved" else known & (shown[f"{key}_cells"] > 0)
        return shown[f"{start}_{key}_{step}"][good].astype(float)

    def summary(v) -> dict:
        return {"mean": float(v.mean()), "se": float(v.std(ddof=1) / math.sqrt(len(v))), "n": len(v)}

    old = summary(pick("kept", "old"))
    both = known & (shown["old_cells"] > 0) & (shown["other_cells"] > 0)
    more = summary((shown[f"kept_old_{STEPS}"][both] - shown[f"kept_other_{STEPS}"][both]).astype(float))
    return {"verdict": "holds-on" if old["mean"] - 2 * old["se"] > 0.5 else "lets-go" if old["mean"] + 2 * old["se"] < 0.5 else "unclear",
            "trace": "trace" if more["mean"] - 2 * more["se"] > 0 else "no-trace", "old": old, "oldMinusOther": more, "mazes": int(known.sum()),
            "course": {start: {key: {str(t): float(pick(start, key, t).mean()) for t in READ_AT} for key in ("solved", "old", "new", "other", "walls")} for start in STARTS}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("downloads"))
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.output, args.cache)
        return 0
    record = json.loads((args.folder / "record.json").read_text(encoding="utf-8"))
    if heldout.sha256_file(args.folder / "shown.npz") != record["files"]["shown.npz"]:
        raise SystemExit("the outcomes are not those of the record")
    with np.load(args.folder / "shown.npz") as arrays:
        result = {"rule": DECISION_RULE, **judge({k: arrays[k] for k in arrays.files})}
    (args.folder / "newroute.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rule"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
