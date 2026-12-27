"""The answer after a change, cell by cell: what do our lattices, and the published maze HRM, show instead of the new route? Evaluation only.

    python -m nglattice.answers lattices --approved-t4 --packets <dir> --output <dir>      # the 185 networks of the reading check
    python -m nglattice.answers hrm --approved-t4 --output <dir>                             # needs internet, as nglattice.published
    python -m nglattice.answers decide <dir lattices>                                          # writes answers.json into it

The scores of all earlier checks count a maze as solved only if every cell is right. They do not say what a wrong answer looks like. The
published HRM turned out to show nearly all of the new route and yet to solve almost no new maze (nglattice.newroute). The rule below was fixed
after that and before any of these runs (README, "The answer cell by cell"). Every answer is saved, so that it can be looked at again.
"""
from __future__ import annotations

import argparse
import io
import json
import platform
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, reading, silence
from .reading import AFTER, CHANGE, LOUD, LOUD_TICKS, WINDOW
from .tuning import describe

TREATMENTS = ("blank", "used", "loud")
MIN_LOSS, MIN_MAZES, HALF = 0.1, 50, 0.5
DECISION_RULE = (
    "The answer cell by cell (predeclared 2026-12-28, after the published maze HRM had turned out to show 0.94 of the new route and yet to "
    "solve almost no new maze). The 185 trained lattices and the 512 mazes of the reading check, nothing trained. Each network runs a maze for "
    "4T = 128 ticks, the maze is replaced by the next one of its set with the state kept, and it runs 4T more; the answer is averaged over the "
    "last 14 ticks. Open cells of the new maze are old (on the old route only), new (on the new route only) or other (on neither). Counted are "
    "mazes whose old maze the network had solved; a network needs 50 of them. A network's share of old, new or other cells is the mean over its "
    "counted mazes of the share of these cells that the answer marks as route. Primary: the LayerNorm networks trained on T4s that were not in "
    "the look of the reading check and lose at least 0.1. Question 1, the old route: lets-go if the mean share of old cells plus 2 s.e. over "
    "networks is below one half, holds-on if minus 2 s.e. it is above one half, unclear otherwise. Question 2, the new route: mostly-missing if "
    "the mean share of new cells plus 2 s.e. is below one half, mostly-shown if minus 2 s.e. it is above one half, unclear otherwise. "
    "Descriptive: the same shares from a blank state and with the new maze four times as large for 16 ticks, other cells, wrong cells per maze, "
    "and all other groups of networks."
)


# --------------------------------------------------------------------------------------------------------- GPU side

def lattice(model, x_np, device, change: int = CHANGE, after: int = AFTER) -> dict:
    """{treatment: the answers to the new mazes as (mazes, H, W) booleans}. The new maze of maze i is maze i + 1."""
    import torch

    x, depth = torch.from_numpy(x_np).to(device), model.config.depth

    def inject(maze):
        encoded = model.encode(maze).unsqueeze(2)
        return torch.cat([encoded, encoded.new_zeros(len(maze), encoded.shape[1], depth - 1, *maze.shape[-2:])], 2)

    def play(h, state, sound, ticks):
        total = 0.0
        for t in range(1, ticks + 1):
            h, state = model.tick(h, sound(t), state)
            if t > ticks - WINDOW:
                total = total + torch.sigmoid(model.readout(h[:, :, -1])[:, 0])
        return h, state, (total / WINDOW > 0.5).cpu().numpy()

    model.eval()
    with torch.no_grad():
        older, newer = inject(x), inject(x.roll(-1, 0))
        empty = torch.zeros_like(older)
        start = model.astro.init_state(empty) if model.astro is not None else None
        h, state, _ = play(empty, start, lambda t: older, change)
        return {"blank": play(empty, start, lambda t: newer, after)[2], "used": play(h, state, lambda t: newer, after)[2],
                "loud": play(h, state, lambda t: newer * LOUD if t <= LOUD_TICKS else newer, after)[2]}


def session(device) -> tuple:
    import torch

    gpu = heldout.require_t4() if device is None else str(device)
    return torch.device("cuda") if device is None else torch.device(device), {
        "gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(), "numpy": np.__version__}


def lattices(folder: Path, output: Path, device=None, count: int | None = None) -> dict:
    """Save the answers of every network of the reading check. Prints progress only."""
    device, runtime = session(device)
    started, clock, sets, networks = datetime.now(timezone.utc), time.monotonic(), reading.build(count), []
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as scratch:
        for data in silence.packets(folder).values():
            with zipfile.ZipFile(io.BytesIO(data)) as bundle:
                bundle.extractall(scratch, [n for n in bundle.namelist() if n.startswith("models/") and ".." not in n.split("/")])
        runs = sorted(p.parent for p in Path(scratch).glob("models/*/run-*/run.json"))
        for index, run_dir in enumerate(runs, 1):
            model, record, digest = heldout.load_model(run_dir, device)
            study, name = run_dir.parent.name, f"{run_dir.parent.name}--{run_dir.name}.npz"
            packed = {f"{k}_{t}": np.packbits(a.reshape(len(a), -1), axis=1) for k, (x, _) in sets.items() for t, a in lattice(model, x, device).items()}
            np.savez_compressed(output / name, **packed)
            networks.append({"study": study, "run": run_dir.name, "variant": record["variant"], "seed": record["seed"], "modelSha256": digest, "answers": name,
                             "sha256": heldout.sha256_file(output / name), "group": reading.group_of(study, record["variant"], float(record["args"].get("progressive") or 0))})
            if index % 20 == 0 or index == len(runs):
                print(f"{index}/{len(runs)}", flush=True)
    np.savez_compressed(output / "mazes.npz", **{f"{k}_{part}": v.astype(np.uint8) for k, xy in sets.items() for part, v in zip("xy", xy)})
    result = {"rule": DECISION_RULE, "networks": networks, "sets": reading.fingerprints(count), "countOverride": count, "packets": silence.PACKETS,
              "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    (output / "record.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def hrm(output: Path, cache: Path, device=None, count: int | None = None, chunk: int = 32) -> dict:
    """Save the answers of the published maze HRM, token by token, after 16 steps: the old mazes, the new ones from the usual start, after a change, and after a loud one."""
    import torch

    from . import published
    from .newroute import NETWORK
    from .recursive import Recursive, Shape

    device, runtime = session(device)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    task, repository, version, file, digest, _ = published.NETWORKS[NETWORK]
    boards, solutions = published.puzzles(task, published.fetch(*published.PUZZLES[task], cache), published.COUNT[task])
    boards, solutions = boards[:count], solutions[:count]
    net = Recursive(published.weights_of(published.fetch(repository, version, file, digest, cache)), Shape(*published.CYCLES["hrm"]), boards.shape[1], device,
                    torch.float16 if device.type == "cuda" else torch.float32)
    x, out, front = torch.from_numpy(boards).to(device).long(), {"usual": [], "kept": [], "loud": []}, net.prefix
    with torch.no_grad():
        for b in range(0, len(x), chunk):
            older, newer = net.embed(x[b:b + chunk]), net.embed(x.roll(-1, 0)[b:b + chunk])

            def play(state, first, then):
                for t in range(published.STEPS):
                    state = net.step(state, then if t else first)
                return state

            kept, louder = play(net.blank(len(older)), older, older), torch.cat([newer[:, :front], newer[:, front:] * published.LOUD], 1)
            out["usual"].append(net.answer(kept))  # of the old mazes: maze i here is the new maze of maze i - 1
            out["kept"].append(net.answer(play(kept, newer, newer)))
            out["loud"].append(net.answer(play(kept, louder, newer)))
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "answers.npz", boards=boards, solutions=solutions, **{k: torch.cat(v).to(torch.uint8).cpu().numpy() for k, v in out.items()})
    record = {"network": NETWORK, "sha256": digest, "puzzles": len(boards), "sample": heldout.fingerprint(boards, solutions), "started": started.isoformat(),
              "seconds": round(time.monotonic() - clock, 1), "runtime": runtime, "files": {"answers.npz": heldout.sha256_file(output / "answers.npz")}}
    (output / "record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(NETWORK, "evaluated", record["seconds"], "s", flush=True)
    return record


# ------------------------------------------------------------------------------------------------------ numpy only

def cells(opened_new: np.ndarray, was: np.ndarray, now: np.ndarray) -> dict:
    """The three kinds of open cells of the new maze, as (mazes, cells) booleans."""
    return {"old": opened_new & was & ~now, "new": now & ~was, "other": opened_new & ~was & ~now}


def shares(answer: np.ndarray, kinds: dict, counted: np.ndarray) -> dict:
    """Mean over the counted mazes of the share of the cells of each kind that the answer marks as route."""
    out = {}
    for name, mask in kinds.items():
        good = counted & mask.any(1)
        out[name] = float(((answer & mask).sum(1)[good] / mask.sum(1)[good]).mean()) if good.any() else float("nan")
    return out


def network(answers: dict, sets: dict) -> dict:
    """One network: scores, counted mazes and, per treatment, the shares and the wrong cells per maze, over both sets."""
    per: dict = {t: [] for t in TREATMENTS}
    counted_all = 0
    for name, (x, y) in sets.items():
        n = len(x)
        opened, route = (x[:, 0] > 0.5).reshape(n, -1), (y > 0.5).reshape(n, -1)
        got = {t: np.unpackbits(answers[f"{name}_{t}"], axis=1)[:, :route.shape[1]].astype(bool) for t in TREATMENTS}
        now = np.roll(route, -1, 0)
        solved = {t: (a == now).all(1) for t, a in got.items()}
        counted = np.roll(solved["blank"], 1)  # maze i was solved as the new maze of maze i - 1
        kinds = cells(np.roll(opened, -1, 0), route, now)
        counted_all += int(counted.sum())
        for t, a in got.items():
            per[t].append({"score": float(solved[t].mean()), "wrong": float((a != now).sum(1)[counted].mean()) if counted.any() else float("nan"), **shares(a, kinds, counted)})
    return {"counted": counted_all, **{t: {k: float(np.mean([p[k] for p in parts])) for k in parts[0]} for t, parts in per.items()}}


def word(values: dict, high: str, low: str) -> str:
    return high if values["mean"] - 2 * values["se"] > HALF else low if values["mean"] + 2 * values["se"] < HALF else "unclear"


def decide(folder: Path) -> dict:
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    sets, table = reading.build(record["countOverride"]), []
    if reading.fingerprints(record["countOverride"]) != record["sets"]:
        raise ValueError("these are not the mazes of the record")
    for n in record["networks"]:
        if heldout.sha256_file(folder / n["answers"]) != n["sha256"]:
            raise ValueError(f"{n['answers']}: not the file of the record")
        with np.load(folder / n["answers"]) as arrays:
            table.append({**{k: n[k] for k in ("study", "run", "seed", "group")}, **network({k: arrays[k] for k in arrays.files}, sets)})
    result = {"rule": DECISION_RULE, "networks": table}
    groups = {g: [n for n in table if n["group"] == g] for g in reading.GROUPS}
    if {g: len(v) for g, v in groups.items()} != reading.GROUPS:
        return {**result, "verdict": "incomplete"}
    fresh = [n for n in groups["layernorm"] if n["seed"] not in reading.LOOKED]
    losing = [n for n in fresh if n["blank"]["score"] - n["used"]["score"] >= MIN_LOSS]
    primary = [n for n in losing if n["counted"] >= MIN_MAZES]
    summary = lambda group: {t: {k: describe(n[t][k] for n in group) for k in ("score", "old", "new", "other", "wrong")} for t in TREATMENTS} if len(group) > 1 else None
    main = summary(primary)
    split = lambda group: {"losing": summary([n for n in group if n["blank"]["score"] - n["used"]["score"] >= MIN_LOSS and n["counted"] >= MIN_MAZES]),
                           "others": summary([n for n in group if n["blank"]["score"] - n["used"]["score"] < MIN_LOSS and n["counted"] >= MIN_MAZES])}
    return {**result, "verdict": {"old": word(main["used"]["old"], "holds-on", "lets-go"), "new": word(main["used"]["new"], "mostly-shown", "mostly-missing")},
            "primary": len(primary), "losing": len(losing), "fresh": len(fresh), "summary": main, "groups": {g: {"networks": len(v), **split(v)} for g, v in groups.items()}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("lattices", "hrm"):
        p = sub.add_parser(name)
        p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--packets" if name == "lattices" else "--cache", type=Path, default=Path("downloads"))
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "decide":
        result = decide(args.folder)
        (args.folder / "answers.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k in ("verdict", "primary", "losing", "fresh")}, indent=1))
        return 0
    if not args.approved_t4:
        parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
    lattices(args.packets, args.output) if args.command == "lattices" else hrm(args.output, args.cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
