"""The old answer: what do the published sudoku solvers show after the puzzle was exchanged? Evaluation only.

    python -m nglattice.oldanswer run --approved-t4 --network trm-sudoku-mlp-1 --output <dir>       # needs internet, as nglattice.published
    python -m nglattice.oldanswer decide <folder with the outputs>                                    # writes oldanswer.json into it

The check of the published networks (nglattice.published) found that all sudoku solvers fail on the next puzzle, that a louder board does not
free them, and that starting their answer state anew does, wholly or in part. This one asks whether they go on showing the solution of the old
puzzle, and whether it matters that this state holds a sensible old answer. The rule was fixed after a look at two of the networks on 22
puzzles (README, "The old answer").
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
from .published import STEPS, interval

NETWORKS = tuple(n for n, spec in published.NETWORKS.items() if spec[0] == "sudoku")
COUNT, READ_AT, SEED = 512, (1, 2, 4, 8, 16), 8_600_021  # the first half of the sample of the published check; the seed orders the cells
STARTS = ("kept", "scrambled")
MEASURES = ("old", "new", "printed")
DECISION_RULE = (
    "The old answer (predeclared 2026-12-28, after the verdict on the published networks and a look at two of them on 22 puzzles). The eight "
    "published sudoku networks, 512 sudokus of the earlier sample, nothing trained. Each network runs a puzzle for 16 steps, the puzzle is "
    "replaced by the next one, and it runs 16 more. kept: both states go on. scrambled: the cells of the answer state z_H change places at "
    "random within their puzzle, so that its numbers stay and its old answer makes no sense; the rest goes on. Counted are only puzzles whose "
    "old puzzle had been solved before the change, so that the old answer is the old solution. Question 1, per network, over the cells in which "
    "the old and the new solution differ: holds-on if after 16 steps the mean share of these cells that show the old digit, minus 2 s.e. over "
    "puzzles, is above one half; lets-go if plus 2 s.e. it is below one half; unclear otherwise. Over the networks: old-answer if at least three "
    "quarters hold on, not-old-answer if at most one quarter does, mixed otherwise. Question 2, per network: the restored share of scrambled is "
    "(solved after scrambled - solved after kept) / (solved from the usual start - solved after kept), with a 95% interval from 10,000 "
    "resamplings of the puzzles: sense-matters if the interval is above one half, any-state-holds if it is below, unclear otherwise. "
    "Descriptive: the shares at earlier steps, the share of the printed digits that the answer shows, and the usual start measured in the same way."
)


def evaluate(net, boards, solutions, chunk: int) -> dict:
    """Per puzzle and step: solved or not, and the shares of cells that show the old digit, the new one and the printed ones."""
    import torch

    x, y = (torch.from_numpy(v).to(net.device).long() for v in (boards, solutions))
    x_new, y_new = x.roll(-1, 0), y.roll(-1, 0)
    order = torch.from_numpy(np.random.default_rng(SEED).random((len(boards), x.shape[1])).argsort(1)).to(net.device)
    out: dict = {"before": []}
    for b in range(0, len(x), chunk):
        s = slice(b, b + chunk)
        differ, given = y[s] != y_new[s], x_new[s] > 1
        share = lambda hit, mask: ((hit & mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu()

        def play(name, state, sound, watch):
            for t in range(1, STEPS + 1):
                state = net.step(state, sound)
                if watch and t in READ_AT:
                    a = net.answer(state)
                    for key, value in (("solved", (a == y_new[s]).all(1).cpu()), ("old", share(a == y[s], differ)), ("new", share(a == y_new[s], differ)), ("printed", share(a == x_new[s], given))):
                        out.setdefault(f"{name}_{key}_{t}", []).append(value)
            return state

        blank, new = net.blank(len(x[s])), net.embed(x_new[s])
        high, low = play("", blank, net.embed(x[s]), False)
        out["before"].append((net.answer((high, low)) == y[s]).all(1).cpu())
        mixed = high.clone()
        mixed[:, net.prefix:] = high[:, net.prefix:].gather(1, order[s][..., None].expand(-1, -1, high.shape[-1]))
        play("usual", blank, new, True)
        play("kept", (high, low), new, True)
        play("scrambled", (mixed, low), new, True)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def run(name: str, output: Path, cache: Path, device=None, count: int = COUNT, chunk: int = 256) -> dict:
    import torch

    from .recursive import Recursive, Shape

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    task, repository, version, file, digest, _ = published.NETWORKS[name]
    path = published.fetch(*published.PUZZLES[task], cache)
    boards, solutions = published.puzzles(task, path, published.COUNT[task])
    boards, solutions = boards[:count], solutions[:count]
    weights = published.weights_of(published.fetch(repository, version, file, digest, cache))
    cycles = next(v for k, v in published.CYCLES.items() if name.startswith(k))
    net = Recursive(weights, Shape(*cycles), boards.shape[1], device, torch.float16 if device.type == "cuda" else torch.float32)
    with torch.no_grad():
        result = evaluate(net, boards, solutions, chunk)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "shown.npz", **result)
    record = {"network": name, "sha256": digest, "puzzles": len(boards), "sample": heldout.fingerprint(boards, solutions), "rule": DECISION_RULE,
              "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1), "files": {"shown.npz": heldout.sha256_file(output / "shown.npz")},
              "runtime": {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(), "numpy": np.__version__}}
    (output / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(name, "evaluated", record["seconds"], "s", flush=True)
    return record


# ------------------------------------------------------------------------------------------------------ numpy only

def judge(shown: dict) -> dict:
    """One network from its per-puzzle records."""
    known = shown["before"].astype(bool)
    pick = lambda start, key, step=STEPS: shown[f"{start}_{key}_{step}"][known].astype(float)
    old = pick("kept", "old")
    mean, se = float(old.mean()), float(old.std(ddof=1) / math.sqrt(len(old)))
    word = "holds-on" if mean - 2 * se > 0.5 else "lets-go" if mean + 2 * se < 0.5 else "unclear"
    solved = {"blank": pick("usual", "solved"), "used": pick("kept", "solved"), "scrambled": pick("scrambled", "solved")}
    back = interval(solved, "scrambled")
    sense = "sense-matters" if back["low"] > 0.5 else "any-state-holds" if back["high"] < 0.5 else "unclear"
    return {"verdict": word, "old": {"mean": mean, "se": se}, "puzzles": int(known.sum()), "scrambled": {"verdict": sense, **back},
            "solved": {k: float(v.mean()) for k, v in solved.items()},
            "course": {start: {key: {str(t): float(pick(start, key, t).mean()) for t in READ_AT} for key in ("solved", *MEASURES)} for start in ("usual", *STARTS)}}


def decide(folder: Path) -> dict:
    networks = {}
    for path in sorted(Path(folder).glob("*/record.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if heldout.sha256_file(path.parent / "shown.npz") != record["files"]["shown.npz"]:
            raise ValueError(f"{path.parent}: the outcomes are not those of the record")
        with np.load(path.parent / "shown.npz") as arrays:
            networks[record["network"]] = judge({k: arrays[k] for k in arrays.files})
    missing = sorted(set(NETWORKS) - set(networks))
    holding = sum(n["verdict"] == "holds-on" for n in networks.values())
    word = "incomplete" if missing else "old-answer" if 4 * holding >= 3 * len(NETWORKS) else "not-old-answer" if 4 * holding <= len(NETWORKS) else "mixed"
    return {"rule": DECISION_RULE, "verdict": word, "holding": holding, "missing": missing, "networks": networks}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--network", choices=sorted(NETWORKS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("downloads"))
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.network, args.output, args.cache)
    else:
        result = decide(args.folder)
        (args.folder / "oldanswer.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "rule"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
