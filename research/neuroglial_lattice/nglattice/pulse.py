"""A rhythm: does it protect the astrocytes from a quiet maze, and does it help LayerNorm networks? No training.

    python -m nglattice.pulse row    --approved-t4 --packets <folder with the packets> --output <dir>/row
    python -m nglattice.pulse swing  --approved-t4 --packets <folder with the packets> --output <dir>/swing
    python -m nglattice.pulse decide <dir>                                          # writes verdict.json into it

Most of the lead of the astrocyte networks after a change of maze is their shared territory: LayerNorm with the same territory has it, too.
What is left is that they take even a quiet maze. They differ from LayerNorm in one more thing: their activity swings, down and up again
about every 14 ticks. `swing` compares trained astrocyte networks that swing with others that have settled. `row` gives LayerNorm networks a
rhythm from outside: the maze gets loud for a few ticks in every cycle, always, and nobody says when it changes. The rule was fixed before
any of these runs (README, "A rhythm"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import exchange, heldout, reading, selfcheck, tasks
from .answers import session
from .tuning import describe

T4, WINDOW, BASE, PROBLEMS, STREAMS = reading.CHANGE, reading.WINDOW, selfcheck.PATIENCE["lattices"], selfcheck.PROBLEMS, 64
ROW = {"pulse-row-in": (8_500_191, 5, 2, 24, 256), "pulse-row-long": (8_500_192, 5, 25, 48, 256)}  # seed, cells, shortest, longest, mazes
QUIET = {"pulse-in": (8_500_193, 5, 2, 24, 256), "pulse-long": (8_500_194, 5, 25, 48, 256)}
ORDER = 8_500_195  # the order of the mazes in a row and the times of the changes
LOUD, LOUD_TICKS, CYCLE = 8.0, 4, 32
STEADY = 1 + (LOUD - 1) * LOUD_TICKS / CYCLE  # the same input on average
MODES = ("never", "told", "pulse", "steady")
SIZES = (1.0, 0.5)
TUNED, DAMPED, FAST = "leaky-astro-t2-244", "leaky-astro-pd", "leaky-astro-fast"
PARTS = {"row": {"layernorm": 60, "territory": 20}, "swing": {TUNED: 45, DAMPED: 15, FAST: 5, "astro": 35, "territory": 20}}
BOTH = (TUNED, DAMPED, FAST)  # the kinds of astrocyte networks among which some swing and some have settled
SETTLED = 0.1  # decades of energy over the last quarter of 4T ticks, as in the read-out check
MIN_LOSS, MIN_LOSING, HALF, HARM, ABLE, MIN_ABLE, KEEPS = 0.1, 10, 0.5, 0.05, 0.25, 8, 0.1
DECISION_RULE = (
    "A rhythm (predeclared 2026-12-31, after a look at 17 networks of earlier looks on a few old mazes). Trained networks only, no training, fresh 5x5 mazes, half with "
    "paths of 2 to 24 grid steps and half with 25 to 48. "
    "Part 1, row: 60 networks with LayerNorm per cell and 20 with LayerNorm per 32 cells. As in the self-check a network solves eight mazes in a row, 64 streams, each maze for a random "
    "time between 192 and 256 ticks, and nobody tells it when they change; an answer is averaged over at most 14 ticks and scored at the last tick of its maze. never: the state is kept. told: "
    "the state is cleared at every change. pulse: the state is kept, and the maze enters 8 times as large in the first 4 of every 32 ticks, from the first tick to the last, "
    "whatever happens. steady: the state is kept, and the maze is always 1.875 times as large, the same input on average. Scores are over mazes 2 to 8. Regained share of a mode: (its score - never) / "
    "(told - never), for networks with told - never of at least 0.1. Primary: the 54 networks per cell that were not in the look; too-few with fewer than 10 such networks. "
    "Question 1 (primary): helps if the mean regained share of pulse minus 2 s.e. is above one half, does-not-help if plus 2 s.e. it is below, unclear otherwise. "
    "Question 2, the rhythm or the size: the-rhythm if pulse regains more than steady, network by network, by more than 2 s.e.; not-shown otherwise. "
    "Question 3, the price, over all 54: costs if the first maze of the row, which starts from a blank state, is solved less often with the pulse by more than 2 s.e.; no-cost-shown otherwise. Every one of the "
    "80 networks that scores lower with the pulse than with never by more than 0.05 beyond 2 s.e. over the streams is named. "
    "Part 2, swing: 65 networks with a territorial astrocyte of three kinds, the tuned one (45), the damped one (15) and the one that follows activity at once (5); 35 original astrocytes, "
    "which all swing, and 20 with LayerNorm per 32 cells for comparison. A network runs a maze for 4T = 128 ticks, then the next one of its set for 128 more, at full size or at half; 256 and 256 mazes. It has "
    "settled if its mean energy varies by less than 0.1 decades over the last 32 of the first 128 ticks, and it swings otherwise. Lost share: 1 - (score with the state kept) / (score from a blank "
    "state), over networks that solve at least a quarter of the mazes of this size from a blank state. "
    "Question 4 (primary), half size, the 65: needs-the-swing if the settled networks lose more than the others by more than 2 pooled s.e. and at least 0.1; takes-it-without if their mean lost share plus 2 "
    "s.e. is below 0.1; unclear otherwise; cannot-tell with fewer than 8 networks in one of the two groups; control-fails if the mean lost share of the networks per 32 cells minus 2 s.e. is not above "
    "0.1, because then half the size is no test. The two primary questions are not corrected for being two. Everything else is descriptive. No number is read before both parts have ended."
)


def build(sets: dict, count: int | None = None) -> dict:
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2] for name, (seed, cells, low, high, n) in sets.items()}


def fingerprints(count: int | None = None) -> dict:
    return {name: heldout.fingerprint(*arrays) for sets in (ROW, QUIET) for name, arrays in build(sets, count).items()}


def rows(count: int | None = None, streams: int = STREAMS) -> tuple:
    """(mazes, answers) laid out as (streams, problems, ...), and the last tick of every problem."""
    x, y = (np.concatenate(v) for v in zip(*build(ROW, count).values()))
    order = np.random.default_rng(ORDER).permutation(len(x))[:streams * PROBLEMS]
    return x[order].reshape(streams, PROBLEMS, *x.shape[1:]), y[order].reshape(streams, PROBLEMS, *y.shape[1:]), selfcheck.ends(streams, BASE, ORDER)


# ---------------------------------------------------------------------------------------------------------- GPU side

def row_one(model, x: np.ndarray, y: np.ndarray, last: np.ndarray, device) -> dict:
    """The row of the self-check without any loop; what differs between the modes is how large the maze enters. Returns {mode: '0110...'} over streams, problem by problem."""
    import torch

    boards, target, depth = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device) > 0.5, model.config.depth
    model.eval()
    with torch.no_grad():
        encoded = model.encode(boards.flatten(0, 1)).unflatten(0, boards.shape[:2])
        channels, size, clock = encoded.shape[2], boards.shape[-2:], [0]
        gain = torch.ones(len(MODES), len(x), device=device)
        gain[MODES.index("steady")] = STEADY

        def blank(n):
            h = encoded.new_zeros(n, channels, depth, *size)
            return (h,) if model.astro is None else (h, model.astro.init_state(h))

        def tick(state, sound):
            gain[MODES.index("pulse")] = LOUD if clock[0] % CYCLE < LOUD_TICKS else 1.0
            clock[0] += 1
            heard = sound * gain.flatten().view(-1, 1, 1, 1)
            inject = torch.cat([heard.unsqueeze(2), heard.new_zeros(len(heard), channels, depth - 1, *size)], 2)
            h, regulator = model.tick(state[0], inject, state[1] if len(state) > 1 else None)
            return (h,) if regulator is None else (h, regulator)

        out = selfcheck.live(MODES, last, BASE, blank, tick, lambda s: torch.sigmoid(model.readout(s[0][:, :, -1])[:, 0]), lambda v: v > 0.5, boards, encoded, {},
                             lambda a, s, p: (a == target[s, p]).flatten(1).all(1), device)
    return {m: "".join("1" if r else "0" for r in out["solved"][k].flatten()) for k, m in enumerate(MODES)}


def swing_one(model, x: np.ndarray, y: np.ndarray, device, ticks: int = T4) -> dict:
    """The next maze at full size and at half, from a blank state and after another maze; and how deeply the energy swings before the change."""
    import torch

    with torch.no_grad():
        net, energy, loud = exchange.Lattice(model, x, y, device, ticks), [], []
        h, state = net.blank, net.blank_state
        for t in range(1, ticks + 1):
            if t > ticks - WINDOW:
                loud.append(net.loudness(h))
            h, state = model.tick(h, net.older, state)
            if t > ticks - ticks // 4:
                energy.append(float(h.pow(2).mean()))
        return {"scores": {f"{start}-{size:g}": net.solved(*(begin or (net.blank, net.blank_state)), size) for start, begin in (("blank", None), ("used", (h, state))) for size in SIZES},
                "swing": math.log10(max(energy) / max(min(energy), 1e-30)), "loudness": statistics.fmean(loud), "loudest": max(loud)}


def networks(folder: Path, scratch: str, part: str) -> list:
    """(group, study, run directory). The packets are those of the reading check and, for the kinds that it left out, `pulse-packet.zip`."""
    wanted, found = PARTS[part], []
    known = [g for g in wanted if g in reading.GROUPS]
    found += exchange.networks(folder, scratch, known)
    if part == "swing":
        with zipfile.ZipFile(Path(folder) / "pulse-packet.zip") as bundle:
            if any(n.startswith("/") or ".." in n.split("/") for n in bundle.namelist()):
                raise ValueError("unexpected paths in the packet")
            bundle.extractall(Path(scratch) / "more")
        for path in sorted(Path(scratch).glob("more/models/*/run-*/run.json")):
            found.append((json.loads(path.read_text(encoding="utf-8"))["variant"], path.parent.parent.name, path.parent))
    return sorted(found, key=lambda n: list(wanted).index(n[0]))


def go(part: str, folder: Path, output: Path, device=None, count: int | None = None, streams: int = STREAMS, ticks: int = T4) -> dict:
    """Every network of the part. Prints progress only."""
    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, entries = datetime.now(timezone.utc), time.monotonic(), []
    x, y, last = rows(count, streams) if part == "row" else (None, None, None)
    sets = build(QUIET, count) if part == "swing" else {}
    with tempfile.TemporaryDirectory() as scratch:
        for group, study, run_dir in networks(folder, scratch, part):
            begin = time.monotonic()
            model, record, digest = heldout.load_model(run_dir, device)
            entry = {"group": group, "study": study, "run": run_dir.name, "variant": record["variant"], "seed": record["seed"], "modelSha256": digest}
            entry |= {"row": row_one(model, x, y, last, device)} if part == "row" else {"sets": {k: swing_one(model, *v, device, ticks) for k, v in sets.items()}}
            entries.append({**entry, "seconds": round(time.monotonic() - begin, 2)})
            if len(entries) % 10 == 0:
                print(part, len(entries), "networks", flush=True)
    result = {"part": part, "rule": DECISION_RULE, "entries": entries, "sets": fingerprints(count), "countOverride": count, "streams": streams, "ticks": ticks, "started": started.isoformat(),
              "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    Path(output).mkdir(parents=True, exist_ok=False)
    (Path(output) / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    print(part, "ended,", len(entries), "networks,", round(result["seconds"] / 60, 1), "min", flush=True)
    return result


def pack(output: Path, commit: str | None, root: Path) -> dict:
    """run.json and model-final.pt of the 65 networks that are in no packet of the reading check, each checked against its record."""
    files, count = {}, dict.fromkeys(BOTH, 0)

    def add(study: str, run: str, record: bytes, weights: bytes) -> None:
        parsed = json.loads(record)
        if parsed["variant"] not in count or int(parsed["args"]["maze_cells"]) != 5:
            return
        if heldout.sha256_bytes(weights) != parsed["files"]["model-final.pt"] or f"models/{study}/{run}/run.json" in files:
            raise ValueError(f"{study}/{run}: not the recorded checkpoint, or twice")
        files[f"models/{study}/{run}/run.json"], files[f"models/{study}/{run}/model-final.pt"] = record, weights
        count[parsed["variant"]] += 1

    for folder in ("runs/tuning-stage-b", "runs/confirm/fits"):
        for path in sorted((Path(root) / folder).glob("*/models/*/run-*/run.json")):
            add(path.parent.parent.name, path.parent.name, path.read_bytes(), (path.parent / "model-final.pt").read_bytes())
    with zipfile.ZipFile(Path(root) / "runs/colab-heldout/heldout-packet.zip") as old:
        for name in sorted(old.namelist()):
            bits = name.split("/")
            if len(bits) == 4 and bits[0] == "models" and bits[3] == "run.json":
                add(bits[1], bits[2], old.read(name), old.read("/".join(bits[:3]) + "/model-final.pt"))
    if count != {kind: PARTS["swing"][kind] for kind in BOTH}:
        raise ValueError(f"unexpected networks: {count}")
    manifest = {"commit": commit, "models": count, "files": {name: heldout.sha256_bytes(data) for name, data in files.items()}}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_DEFLATED)
        bundle.writestr(zipfile.ZipInfo("packet.json"), json.dumps(manifest, indent=2), zipfile.ZIP_DEFLATED)
    return manifest


# ------------------------------------------------------------------------------------------------------ numpy only

def outcomes(e: dict, mode: str) -> np.ndarray:
    """(streams, problems) of 0 and 1."""
    return (np.frombuffer(e["row"][mode].encode(), np.uint8) - 48).reshape(-1, PROBLEMS).astype(float)


def score(e: dict, mode: str) -> float:
    return float(outcomes(e, mode)[:, 1:].mean())


def regained(e: dict, mode: str) -> float:
    return (score(e, mode) - score(e, "never")) / (score(e, "told") - score(e, "never"))


def beyond(d: dict) -> bool:
    return d["mean"] - 2 * d["se"] > 0


def harmed(e: dict) -> dict | None:
    d = (outcomes(e, "never") - outcomes(e, "pulse"))[:, 1:].mean(1)
    mean, se = float(d.mean()), float(d.std(ddof=1) / len(d) ** 0.5)
    return {"network": f"{e['group']} {e['seed']}", "worse": mean, "se": se} if mean - 2 * se > HARM else None


def row_part(entries: list) -> dict:
    groups = {g: [e for e in entries if e["group"] == g] for g in PARTS["row"]}
    if {g: len(v) for g, v in groups.items()} != PARTS["row"]:
        return {"verdict": "incomplete", "networks": len(entries)}
    fresh = [e for e in groups["layernorm"] if e["seed"] not in reading.LOOKED]
    losing = [e for e in fresh if score(e, "told") - score(e, "never") >= MIN_LOSS]
    first = {m: [float(outcomes(e, m)[:, 0].mean()) for e in fresh] for m in MODES}
    price = describe(a - b for a, b in zip(first["never"], first["pulse"]))
    out = {"fresh": len(fresh), "losing": len(losing), "price": {"verdict": "costs" if beyond(price) else "no-cost-shown", "difference": price, "first": {m: describe(v) for m, v in first.items()}},
           "harmed": [h for h in map(harmed, entries) if h],
           "table": {name: {m: describe(score(e, m) for e in v) for m in MODES} for name, v in (*groups.items(), ("losing", losing), ("not losing", [e for e in fresh if e not in losing])) if len(v) > 1}}
    if len(losing) < MIN_LOSING:
        return {"verdict": "too-few", **out}
    back = {m: describe(regained(e, m) for e in losing) for m in MODES[2:]}
    more = describe(regained(e, "pulse") - regained(e, "steady") for e in losing)
    return {"verdict": "helps" if reading.above(back["pulse"]) else "does-not-help" if reading.below(back["pulse"]) else "unclear", "rhythm": "the-rhythm" if beyond(more) else "not-shown", "regained": back, "more": more, **out}


def value(e: dict, key: str) -> float:
    return statistics.fmean(s["scores"][key] for s in e["sets"].values())


def lost(e: dict, size: float) -> float:
    return 1 - value(e, f"used-{size:g}") / value(e, f"blank-{size:g}")


def settled(e: dict) -> bool:
    return e["sets"]["pulse-in"]["swing"] < SETTLED


def swing_part(entries: list) -> dict:
    groups = {g: [e for e in entries if e["group"] == g] for g in PARTS["swing"]}
    if {g: len(v) for g, v in groups.items()} != PARTS["swing"]:
        return {"verdict": "incomplete", "networks": len(entries)}
    both = [e for g in BOTH for e in groups[g]]
    named = {"settled": [e for e in both if settled(e)], "swinging": [e for e in both if not settled(e)], "astro": groups["astro"], "territory": groups["territory"], **{f"{g} settled": [e for e in groups[g] if settled(e)] for g in BOTH},
             **{f"{g} swinging": [e for e in groups[g] if not settled(e)] for g in BOTH}}
    able = {size: {g: [e for e in v if value(e, f"blank-{size:g}") >= ABLE] for g, v in named.items()} for size in SIZES}
    table = {f"{size:g}": {g: {"networks": len(named[g]), "able": len(v), "lost": describe(lost(e, size) for e in v) if v else None, **{s: describe(value(e, f"{s}-{size:g}") for e in named[g]) if named[g] else None for s in ("blank", "used")}} for g, v in able[size].items()} for size in SIZES}
    out = {"table": table, "settled": {g: sum(settled(e) for e in v) for g, v in groups.items()}}
    a, b, c = (describe(lost(e, 0.5) for e in able[0.5][g]) if len(able[0.5][g]) > 1 else None for g in ("settled", "swinging", "territory"))
    if min(len(able[0.5]["settled"]), len(able[0.5]["swinging"])) < MIN_ABLE:
        return {"verdict": "cannot-tell", **out}
    if c is None or c["mean"] - 2 * c["se"] <= KEEPS:
        return {"verdict": "control-fails", "control": c, **out}
    more, pooled = a["mean"] - b["mean"], math.hypot(a["se"], b["se"])
    word = "needs-the-swing" if more > 2 * pooled and a["mean"] >= KEEPS else "takes-it-without" if a["mean"] + 2 * a["se"] < KEEPS else "unclear"
    return {"verdict": word, "settledLost": a, "swingingLost": b, "difference": more, "pooledSe": pooled, "control": c, **out}


def decide(folder: Path) -> dict:
    parts, known = {part: [] for part in PARTS}, {}
    for path in sorted(Path(folder).rglob("measures.json")):
        found = json.loads(path.read_text(encoding="utf-8"))
        count = found["countOverride"]
        known[count] = known.get(count) or fingerprints(count)
        if found["rule"] != DECISION_RULE or found["sets"] != known[count]:
            raise ValueError(f"{path}: other mazes or another rule")
        parts[found["part"]] += found["entries"]
    for part, entries in parts.items():
        names = [(e["study"], e["run"]) for e in entries]
        if len(set(names)) != len(names):
            raise ValueError(f"{part}: a network twice")
    return {"rule": DECISION_RULE, "row": row_part(parts["row"]), "swing": swing_part(parts["swing"])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for part in PARTS:
        p = commands.add_parser(part)
        p.add_argument("--approved-t4", action="store_true", required=True)
        p.add_argument("--packets", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("pack")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default=None)
    p.add_argument("--root", type=Path, default=Path("."))
    commands.add_parser("decide").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "pack":
        print(pack(args.output, args.commit, args.root)["models"], args.output.stat().st_size, "bytes sha256", heldout.sha256_file(args.output))
        return 0
    if args.command != "decide":
        go(args.command, args.packets, args.output)
        return 0
    result = decide(args.folder)
    (args.folder / "verdict.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"row": result["row"]["verdict"], "rhythm": result["row"].get("rhythm"), "price": result["row"].get("price", {}).get("verdict"), "swing": result["swing"]["verdict"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
