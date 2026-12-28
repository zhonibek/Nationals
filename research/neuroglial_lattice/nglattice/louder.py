"""A louder board: do the published sudoku solvers hold on to the old answer even if the new board is much louder? Evaluation only.

    python -m nglattice.louder run --approved-t4 --network trm-sudoku-mlp-1 --output <dir>       # needs internet, as nglattice.published
    python -m nglattice.louder decide <folder with the outputs>                                    # writes louder.json into it

The check of the published networks tried one loud board: four times as large, in the first of 16 steps. It did not free six of the seven sudoku
solvers. That does not show that no input can. The rule was fixed before the runs (README, "A louder board").
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, published
from .published import STEPS, interval

NETWORKS = tuple(n for n, spec in published.NETWORKS.items() if spec[0] == "sudoku")
PRIMARY = ("hrm-sudoku", "trm-sudoku-att-3", "trm-sudoku-mlp-1", "trm-sudoku-mlp-2", "trm-sudoku-mlp-3", "trm-sudoku-mlp-4")  # a board of 4 did not free them
COUNT, LOUDER, USABLE = 256, {"long": (4.0, 4), "strong": (16.0, 1), "both": (16.0, 4)}, 0.5  # name: (size, steps)
DECISION_RULE = (
    "A louder board (predeclared 2026-12-28, after the verdicts on the published networks and on the old answer). The eight published sudoku "
    "networks, the first 256 sudokus of the earlier sample, nothing trained. Each network runs a puzzle for 16 steps, the puzzle is replaced by "
    "the next one with both states kept, and the new board enters louder at first, then 16 steps at its normal size. long: 4 times as large for 4 "
    "steps. strong: 16 times for 1 step. both: 16 times for 4 steps. The same three are run from the usual start as a control: a treatment is "
    "usable for a network if it then solves at least one half of what the network solves without it. The restored share is (solved after the "
    "treatment - solved with the state kept) / (solved from the usual start - solved with the state kept), with a 95% interval from 10,000 "
    "resamplings of the puzzles. Per network: freed if for at least one usable treatment the interval is above one half; holds if at least one "
    "treatment is usable and for every usable one the interval is below one half; unclear otherwise. Verdict over the six networks that a board of "
    "4 in one step did not free: holds-itself if at least five hold, louder-frees if at least five are freed, mixed otherwise. The other two "
    "networks and the share of printed digits that the answer shows are descriptive."
)


def evaluate(net, boards, solutions, chunk: int) -> dict:
    """Per puzzle: solved or not under every condition, and the share of the new printed digits that the answer shows."""
    import torch

    x, y = (torch.from_numpy(v).to(net.device).long() for v in (boards, solutions))
    x_new, y_new, front = x.roll(-1, 0), y.roll(-1, 0), net.prefix
    out: dict = {}
    for b in range(0, len(x), chunk):
        s = slice(b, b + chunk)
        old, new, given = net.embed(x[s]), net.embed(x_new[s]), x_new[s] > 1

        def play(name, state, size=1.0, steps=0):
            loud = torch.cat([new[:, :front], new[:, front:] * size], 1)
            for t in range(steps + STEPS):
                state = net.step(state, loud if t < steps else new)
            a = net.answer(state)
            out.setdefault(name, []).append((a == y_new[s]).all(1).cpu())
            out.setdefault(f"{name}_printed", []).append((((a == x_new[s]) & given).sum(1) / given.sum(1)).float().cpu())

        blank = kept = net.blank(len(old))
        for _ in range(STEPS):
            kept = net.step(kept, old)
        play("blank", blank)
        play("used", kept)
        for name, (size, steps) in LOUDER.items():
            play(name, kept, size, steps)
            play(f"{name}_blank", blank, size, steps)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def run(name: str, output: Path, cache: Path, device=None, count: int = COUNT, chunk: int = 256) -> dict:
    import torch

    from .recursive import Recursive, Shape

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    task, repository, version, file, digest, _ = published.NETWORKS[name]
    boards, solutions = published.puzzles(task, published.fetch(*published.PUZZLES[task], cache), published.COUNT[task])
    boards, solutions = boards[:count], solutions[:count]
    cycles = next(v for k, v in published.CYCLES.items() if name.startswith(k))
    net = Recursive(published.weights_of(published.fetch(repository, version, file, digest, cache)), Shape(*cycles), boards.shape[1], device,
                    torch.float16 if device.type == "cuda" else torch.float32)
    with torch.no_grad():
        result = evaluate(net, boards, solutions, chunk)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "solved.npz", **result)
    record = {"network": name, "sha256": digest, "puzzles": len(boards), "sample": heldout.fingerprint(boards, solutions), "rule": DECISION_RULE,
              "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1), "files": {"solved.npz": heldout.sha256_file(output / "solved.npz")},
              "runtime": {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(), "numpy": np.__version__}}
    (output / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(name, "evaluated", record["seconds"], "s", flush=True)
    return record


# ------------------------------------------------------------------------------------------------------ numpy only

def judge(got: dict) -> dict:
    mean = {k: float(v.mean()) for k, v in got.items()}
    parts = {}
    for t in LOUDER:
        usable = mean[f"{t}_blank"] >= USABLE * mean["blank"]
        parts[t] = {"usable": usable, "fromUsualStart": mean[f"{t}_blank"], "solved": mean[t], "printed": mean[f"{t}_printed"], **interval(got, t)}
    good = [p for p in parts.values() if p["usable"]]
    word = "freed" if any(p["low"] > 0.5 for p in good) else "holds" if good and all(p["high"] < 0.5 for p in good) else "unclear"
    return {"verdict": word, "blank": mean["blank"], "used": mean["used"], "treatments": parts}


def decide(folder: Path) -> dict:
    networks = {}
    for path in sorted(Path(folder).glob("*/record.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if heldout.sha256_file(path.parent / "solved.npz") != record["files"]["solved.npz"]:
            raise ValueError(f"{path.parent}: the outcomes are not those of the record")
        with np.load(path.parent / "solved.npz") as arrays:
            networks[record["network"]] = judge({k: arrays[k] for k in arrays.files})
    count = lambda word: sum(networks[n]["verdict"] == word for n in PRIMARY if n in networks)
    missing = sorted(set(NETWORKS) - set(networks))
    return {"rule": DECISION_RULE, "verdict": "incomplete" if missing else "holds-itself" if count("holds") >= 5 else "louder-frees" if count("freed") >= 5 else "mixed",
            "holds": count("holds"), "freed": count("freed"), "missing": missing, "networks": networks}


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
        return 0
    result = decide(args.folder)
    (args.folder / "louder.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rule"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
