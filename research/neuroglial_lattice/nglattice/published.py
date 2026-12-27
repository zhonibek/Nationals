"""Published solvers of 5 to 27 million weights: do they solve the next puzzle from the state that the last one left? Evaluation only.

    python -m nglattice.published run --approved-t4 --network trm-sudoku-att-1 --output <dir>     # needs internet: weights and puzzles
    python -m nglattice.published decide <folder with the outputs>                                  # writes published.json into it

Twelve checkpoints of the Hierarchical Reasoning Model (Wang et al., 2025) and the Tiny Recursive Model (Jolicoeur-Martineau, 2025),
trained by five groups of people and published with their weights, on two public puzzle sets: hard 30x30 mazes and extreme sudokus. Nothing
is trained here. The files are fetched at fixed versions and checked against the hashes below. The rule was fixed before any of these
networks was run on the graphics card, after a look at two of them on 12 sudokus and 4 mazes (README, "Published networks").
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout

HUB = "https://huggingface.co/"
# name: (task, repository, version, file, sha256, solved share that its page or paper reports)
NETWORKS = {
    "hrm-maze": ("maze", "sapientinc/HRM-checkpoint-maze-30x30-hard", "0091ad91ff3f32b3562a5ac25a9bd06ad9154b2e", "checkpoint",
                 "6a9d5e9e7112ef6e164611dfc9c6a7825a968d766d0a0a8c4b3645f6c0507abe", 0.745),
    "trm-maze-1": ("maze", "gaoxin492/TinyRecursiveModel-Maze-Hard", "df833aa7d23e926f9059422398340843a3bc8bc1", "step_9765",
                   "6765a3ad84c27807edf3d6b42c8d38c3a5041c4ed3accc063e86a78cef035c63", 0.787),
    "trm-maze-2": ("maze", "yagizdevre/trm-maze-30x30", "59e48284250d06c1f50e1600b5c7251017244ae6", "model.pt",
                   "4635dbdaca8dee63b0f1ce47f40e820a50a8c4d3effc67fcd49947ee9be64c58", 0.853),
    "trm-maze-3": ("maze", "alphaXiv/trm-model-maze", "c42a0ddd491736bf6ad9d7f31928f085f233462b", "maze_hard_step_32550",
                   "18e090309e90a49e87ac03da0fc1a60da678207744d1bdc605dc2f0b90aa8c6a", 0.837),
    "hrm-sudoku": ("sudoku", "sapientinc/HRM-checkpoint-sudoku-extreme", "fbb4eb883766c31c8e863426460ebaa0ceb1a5f2", "checkpoint",
                   "0befd4a9f33a090d46df00728160ddbd69b81bcfdb8064ccfde0c867dd3836b9", 0.55),
    "trm-sudoku-att-1": ("sudoku", "gaoxin492/TinyRecursiveModels-Sudoku-Extreme-att", "33991b882368f425916d625a9ee614a7a85efe76", "step_21700",
                         "932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3", 0.777),
    "trm-sudoku-att-2": ("sudoku", "yagizdevre/trm-sudoku-extreme-att", "56e0d4ac6d91671c60cc1314bfef6c3f620693f2", "model.pt",
                         "d67723394a7fe439f1fa498b58196399ee89cd82a794c7da9ce0a8cc3df7fa39", 0.747),
    "trm-sudoku-att-3": ("sudoku", "alphaXiv/trm-model-sudoku", "3b85a564b4396a717ff2bf31e972298075784017", "step_39060_sudoku_60k_epoch_attn_type",
                         "834e1917110b98d1e9e5af3d0e4712c068615ec97bc6968f12c6c30e43b9c01c", 0.737),
    "trm-sudoku-mlp-1": ("sudoku", "gaoxin492/TinyRecursiveModels-Sudoku-Extreme-mlp", "256f32fcbe7123e8bf8c449410773a5ad311dbc5", "step_16275",
                         "20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf", 0.848),
    "trm-sudoku-mlp-2": ("sudoku", "yagizdevre/trm-sudoku-extreme-mlp", "72cca49aa8df040871f7ba8dac166a12f5473eaf", "model.pt",
                         "f7a1f1e4f42ccbdf7eac8745898fc6a7bd3534aa08e17ea28671277f65a5fb3a", 0.874),
    "trm-sudoku-mlp-3": ("sudoku", "alphaXiv/trm-model-sudoku", "3b85a564b4396a717ff2bf31e972298075784017", "step_39060_sudoku_epoch_60k",
                         "317c5a64bac158b7edce0dcc1b977cd95376582cd2c54fb41cae5e858cba1e20", 0.794),
    "trm-sudoku-mlp-4": ("sudoku", "jgalego/trm-sudoku-extreme", "30156fa12589440ab3c89ac2de1472e49335a8aa", "model.safetensors",
                         "78194e8e076bc6b59b0c78a4e35ec119cbff30a715c41193ca6796b2004720c4", 0.868),
}
PUZZLES = {  # task: (repository of the puzzles, version, file, sha256)
    "maze": ("datasets/sapientinc/maze-30x30-hard-1k", "549754de3d67eebe57b6b22c7d226b9412d55b07", "test.csv",
             "5120d52088fb3f8036e62e90103808a79ba58847d8601f9451f40991b0903a62"),
    "sudoku": ("datasets/sapientinc/sudoku-extreme", "58942f96baeb572ca3127e2a9e9c70f330783d6b", "test.csv",
               "a2fd52aea23d331d5b4ee723c856236e838a9fb9a70e66f4e0e0cf26c338c6a8"),
}
CYCLES = {"hrm": (2, 2), "trm-maze": (3, 4), "trm-sudoku": (3, 6)}  # (updates of z_H, of z_L before each) in one supervised step
COUNT, SEED = {"maze": 256, "sudoku": 1024}, 8_600_001
SKIP_LINES = 2500  # the look drew its 12 sudokus from the first lines of the file
LOOKED_MAZES = 4
STEPS, LONGER, LOUD = 16, 32, 4.0
READ_AT = (1, 2, 4, 8, 16)
TREATMENTS = ("blank", "used", "loud", "shaken", "high", "low")
LOSES, HALF, REPRODUCED, RESAMPLES = 0.05, 0.5, 0.1, 10_000
DECISION_RULE = (
    "Published networks (predeclared 2026-12-27, after a look at two of them on 12 sudokus and 4 mazes): 12 public checkpoints, four for "
    "hard 30x30 mazes and eight for extreme sudokus, nothing trained. Per network 256 mazes or 1,024 sudokus drawn from the public test "
    "files. Each network runs a puzzle for 16 supervised steps, the number its authors use, from its usual start; then every puzzle is "
    "replaced by the next one of the set and the network runs 16 more steps. Scores are the shares of new puzzles solved in full at the "
    "last step: blank (from the usual start), used (both states are kept), loud (kept, and in the first step the board enters four times as "
    "large), shaken (kept, and in the first step a third puzzle enters four times as large, then the new one), high (only z_H starts anew), "
    "low (only z_L). A network counts if its blank score is within 0.1 of the share that its page or paper reports, otherwise it is "
    "not-reproduced. Question 1 (primary), per network, from the puzzle-by-puzzle difference blank - used: loses if the mean minus 2 s.e. is "
    "above 0.05, keeps if the mean plus 2 s.e. is below 0.05, unclear otherwise. Over all networks that count: general if at least three "
    "quarters of them lose, none if none does, some otherwise; too-few if fewer than 8 count; the same words apart for mazes and sudokus "
    "are descriptive. Question 2, per losing network: the restored share of a treatment is (its score - used) / (blank - used), with a "
    "95% interval from 10,000 resamplings of the puzzles: heard if the interval of loud is above 0.5 and that of shaken below 0.5, shaking if "
    "both are above, not-heard if that of loud is below, unclear otherwise; over the losing networks the word that more than half of them "
    "have, otherwise mixed. Question 3, per losing network, does time help: catches-up if the used score after 32 steps is less than 0.05 "
    "below the blank score after 16, still-behind otherwise. Everything else is descriptive: the scores at earlier steps, high and low, the "
    "share of new givens that the answer shows, and loudness, the root mean square of what a filled cell (or a wall) adds to the input of z_L "
    "divided by that of its whole input, in the last step before the change and in the first update from the usual start."
)


# ------------------------------------------------------------------------------------------------------------ files

def fetch(repository: str, version: str, name: str, digest: str, folder: Path) -> Path:
    """One file of a public repository at a fixed version, checked against its recorded hash."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{repository.replace('/', '--')}--{name}"
    if not path.exists():
        with urllib.request.urlopen(f"{HUB}{repository}/resolve/{version}/{name}", timeout=60) as source:
            data = source.read()
        if heldout.sha256_bytes(data) != digest:
            raise ValueError(f"{repository}/{name}: not the file whose hash is recorded")
        part = path.with_name(f"{path.name}.{os.getpid()}")  # two evaluations may fetch the same file at the same time
        part.write_bytes(data)
        os.replace(part, path)
    return path


def weights_of(path: Path) -> dict:
    """The tensors under the names of the original code."""
    import torch

    if path.suffix != ".safetensors":
        return torch.load(path, map_location="cpu", weights_only=True)
    from safetensors.torch import load_file

    names = {"embed_tokens": "embed_tokens.embedding_weight", "puzzle_emb": "puzzle_emb.weights", "y_init": "H_init", "z_init": "L_init"}
    return {names.get(k, f"L_level.{k}" if k.startswith("layers.") else k): v for k, v in load_file(path).items()}


def puzzles(task: str, path: Path, count: int) -> tuple:
    """(boards, solutions) as token numbers, drawn with a fixed seed from the public test file."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))[1:]
    if task == "maze":
        code = {c: i + 1 for i, c in enumerate("# SGo")}
        looked = set(np.random.default_rng(0).choice(len(rows), LOOKED_MAZES, replace=False).tolist())
        free = [i for i in range(len(rows)) if i not in looked]
    else:
        code = {".": 1, **{str(d): d + 1 for d in range(10)}}
        free = range(SKIP_LINES, len(rows))
    pick = np.random.default_rng(SEED).choice(len(free), count, replace=False)
    encode = lambda k: np.array([[code[c] for c in rows[free[int(i)]][k]] for i in pick], dtype=np.uint8)
    return encode(1), encode(2)


# --------------------------------------------------------------------------------------------------------- GPU side

def loudness_of(net, task: str, state: tuple, sound) -> list:
    """What a wall (or a digit) adds to the input of z_L over the whole of that input, for every update of one supervised step."""
    import torch

    table = net.embedding.float()
    step = (table[1] - table[2])[None] if task == "maze" else table[2:11] - table[1]
    size, seen = step.pow(2).mean().sqrt(), []
    net.step(state, sound, lambda total: seen.append(float(size / total.float().pow(2).mean().sqrt())))
    return seen


def evaluate(net, task: str, boards, solutions, chunk: int) -> dict:
    """{treatment: {step: solved puzzles as booleans}} and what else is recorded. The new puzzle of puzzle i is puzzle i + 1."""
    import torch

    x, y = (torch.from_numpy(v).to(net.device).long() for v in (boards, solutions))
    x_new, y_new, x_third = x.roll(-1, 0), y.roll(-1, 0), x.roll(-2, 0)
    given = (x > 1) if task == "sudoku" else (x == 1)
    solved: dict = {t: {s: [] for s in READ_AT} for t in ("old", *TREATMENTS[1:])}
    solved["used"][LONGER], shown, loud = [], {t: [] for t in ("used", "loud")}, {"running": [], "start": []}
    front = net.prefix
    for b in range(0, len(x), chunk):
        s = slice(b, b + chunk)
        sound, new, third = (net.embed(v[s]) for v in (x, x_new, x_third))
        louder = lambda v: torch.cat([v[:, :front], v[:, front:] * LOUD], 1)

        def play(state, first, then, name, target, steps=STEPS):
            for t in range(1, steps + 1):
                state = net.step(state, first if t == 1 else then)
                if t in solved[name]:
                    answer = net.answer(state)
                    solved[name][t].append((answer == target).all(1).cpu())
                    if t == STEPS and name in shown:
                        mask = given.roll(-1, 0)[s]
                        shown[name].append((((answer == x_new[s]) & mask).sum(1) / mask.sum(1).clamp(min=1)).cpu())
            return state

        blank = net.blank(len(x[s]))
        kept = play(blank, sound, sound, "old", y[s])
        play(kept, new, new, "used", y_new[s], LONGER)
        play(kept, louder(new), new, "loud", y_new[s])
        play(kept, louder(third), new, "shaken", y_new[s])
        play((blank[0], kept[1]), new, new, "high", y_new[s])
        play((kept[0], blank[1]), new, new, "low", y_new[s])
        if b == 0:
            loud = {"running": loudness_of(net, task, kept, sound), "start": loudness_of(net, task, blank, sound)[:1]}
    out = {t: {k: torch.cat(v).numpy() for k, v in per.items()} for t, per in solved.items()}
    out["blank"] = {k: np.roll(v, -1) for k, v in out.pop("old").items()}  # the new puzzles are the old ones, one place further
    return {"solved": out, "shown": {t: float(torch.cat(v).mean()) for t, v in shown.items()}, "loudness": loud}


def run(name: str, output: Path, cache: Path, device=None, count: int | None = None, chunk: int | None = None) -> dict:
    """Evaluate one network and save every puzzle's outcome. Prints progress only."""
    import torch

    from .recursive import Recursive, Shape

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    task, repository, version, file, digest, reported = NETWORKS[name]
    source, puzzle_version, puzzle_file, puzzle_digest = PUZZLES[task]
    path = fetch(source, puzzle_version, puzzle_file, puzzle_digest, cache)
    boards, solutions = puzzles(task, path, count or COUNT[task])
    checkpoint = fetch(repository, version, file, digest, cache)
    cycles = next(v for k, v in CYCLES.items() if name.startswith(k))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    weights, chunk = weights_of(checkpoint), chunk or (32 if task == "maze" else 256)
    net = Recursive(weights, Shape(*cycles), boards.shape[1], device, dtype)
    output.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        result = evaluate(net, task, boards, solutions, chunk)
        part = torch.from_numpy(boards[:8]).to(device).long()  # do half precision and full precision give the same answers?
        exact, answers = Recursive(weights, Shape(*cycles), boards.shape[1], device, torch.float32), []
        for net_ in (net, exact):
            state, sound = net_.blank(len(part)), net_.embed(part)
            for _ in range(STEPS):
                state = net_.step(state, sound)
            answers.append(net_.answer(state))
    np.savez_compressed(output / "solved.npz", **{f"{t}_{k}": v for t, per in result["solved"].items() for k, v in per.items()})
    record = {"network": name, "task": task, "repository": repository, "version": version, "file": file, "sha256": heldout.sha256_file(checkpoint),
              "reported": reported, "weights": net.used, "prefix": net.prefix, "cycles": list(cycles), "puzzles": len(boards),
              "puzzleFile": {"repository": source, "version": puzzle_version, "sha256": heldout.sha256_file(path)},
              "sample": heldout.fingerprint(boards, solutions), "shown": result["shown"], "loudness": result["loudness"],
              "sameAnswersInFullPrecision": float((answers[0] == answers[1]).float().mean()), "rule": DECISION_RULE,
              "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1),
              "runtime": {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                          "numpy": np.__version__, "dtype": str(dtype)},
              "files": {"solved.npz": heldout.sha256_file(output / "solved.npz")}}
    (output / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(name, "evaluated", record["seconds"], "s", flush=True)
    return record


# ------------------------------------------------------------------------------------------------------ numpy only

def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Mean of a - b over the puzzles, with its standard error."""
    d = a.astype(float) - b.astype(float)
    return {"mean": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))), "n": len(d)}


def interval(solved: dict, treatment: str, seed: int = 0) -> dict:
    """Restored share of a treatment with a 95% interval from resampled puzzles."""
    blank, used, treated = (solved[t].astype(float) for t in ("blank", "used", treatment))
    share = lambda b, u, t: (t - u) / (b - u)
    rng, n, values = np.random.default_rng(seed), len(blank), []
    for _ in range(RESAMPLES // 1000):
        pick = rng.integers(0, n, (1000, n))
        values.append(share(*(v[pick].mean(1) for v in (blank, used, treated))))
    low, high = np.percentile(np.concatenate(values), (2.5, 97.5))
    return {"share": float(share(blank.mean(), used.mean(), treated.mean())), "low": float(low), "high": float(high)}


def judge(record: dict, solved: dict) -> dict:
    """One network: `solved` is {treatment: {step: booleans}}."""
    last = {t: solved[t][STEPS] for t in TREATMENTS}
    scores = {t: float(v.mean()) for t, v in last.items()}
    out = {"task": record["task"], "weights": record["weights"], "reported": record["reported"], "scores": scores,
           "usedAfter32": float(solved["used"][LONGER].mean()), "earlier": {t: {str(k): float(v.mean()) for k, v in solved[t].items()} for t in TREATMENTS},
           "shown": record["shown"], "loudness": {k: float(np.mean(v)) for k, v in record["loudness"].items()}}
    if abs(scores["blank"] - record["reported"]) > REPRODUCED:
        return {**out, "verdict": "not-reproduced"}
    loss = paired(last["blank"], last["used"])
    verdict = ("loses" if loss["mean"] - 2 * loss["se"] > LOSES else "keeps" if loss["mean"] + 2 * loss["se"] < LOSES else "unclear")
    out.update(verdict=verdict, loss=loss)
    if verdict == "loses":
        shares = {t: interval(last, t) for t in TREATMENTS[2:]}
        up, down = {t: s["low"] > HALF for t, s in shares.items()}, {t: s["high"] < HALF for t, s in shares.items()}
        out["restored"] = shares
        out["sound"] = "heard" if up["loud"] and down["shaken"] else "shaking" if up["loud"] and up["shaken"] else "not-heard" if down["loud"] else "unclear"
        out["time"] = "catches-up" if scores["blank"] - out["usedAfter32"] < LOSES else "still-behind"
    return out


def overall(networks: list) -> dict:
    counted = [n for n in networks if n["verdict"] != "not-reproduced"]
    losing = [n for n in counted if n["verdict"] == "loses"]
    word = "none" if not losing else "general" if 4 * len(losing) >= 3 * len(counted) else "some"
    sounds = [n["sound"] for n in losing]
    common = next((s for s in set(sounds) if 2 * sounds.count(s) > len(sounds)), "mixed") if sounds else None
    return {"counted": len(counted), "losing": len(losing), "keeping": sum(n["verdict"] == "keeps" for n in counted), "word": word, "sound": common,
            "stillBehind": sum(n["time"] == "still-behind" for n in losing)}


def decide(folder: Path) -> dict:
    networks = {}
    for path in sorted(Path(folder).glob("*/record.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if heldout.sha256_file(path.parent / "solved.npz") != record["files"]["solved.npz"]:
            raise ValueError(f"{path.parent}: the outcomes are not those of the record")
        with np.load(path.parent / "solved.npz") as arrays:
            solved: dict = {}
            for key in arrays.files:
                treatment, step = key.rsplit("_", 1)
                solved.setdefault(treatment, {})[int(step)] = arrays[key]
        networks[record["network"]] = judge(record, solved)
    result = {"rule": DECISION_RULE, "networks": networks, "missing": sorted(set(NETWORKS) - set(networks))}
    whole = overall(list(networks.values()))
    result["verdict"] = "incomplete" if result["missing"] else "too-few" if whole["counted"] < 8 else whole["word"]
    result["all"] = whole
    result["byTask"] = {task: overall([n for n in networks.values() if n["task"] == task]) for task in PUZZLES}
    return result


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
        (args.folder / "published.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "rule"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
