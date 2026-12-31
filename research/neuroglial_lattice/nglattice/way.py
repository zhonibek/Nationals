"""The whole way: is the next maze quiet only where it comes in, or also further up? No training.

    python -m nglattice.way run --approved-t4 --part cell --packets <folder with the reading check's packets> --output <dir>/cell
    python -m nglattice.way run --approved-t4 --part others --packets <the same folder> --larger <larger-packet.zip> --output <dir>/others
    python -m nglattice.way decide <dir>                                         # writes verdict.json into it

A louder maze frees most networks that miss the next one, but not all. The maze comes in at the bottom layer and the answer is read at the top, so
the new maze has to be heard five more times on its way. Here every signal from below is made louder, the maze and that of each layer to the
next. The rule was fixed before any of these runs (README, "The whole way"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import exchange, heldout, reading, tasks
from .answers import session
from .tuning import describe

T4, WINDOW, LOUD, LOUD_TICKS = reading.CHANGE, reading.WINDOW, 4.0, 16
SETS = {"way-in": (8_500_211, 5, 2, 24, 192), "way-long": (8_500_212, 5, 25, 48, 192)}  # seed, cells, shortest, longest, mazes
PARTS = {"cell": {"layernorm": 60}, "others": {"territory": 20, "layernorm-mi300x": 15, "larger": 5}}
# The networks of the looks, group by group: the platform check trained four networks with LayerNorm per cell on a T4 from the same seeds as four that were looked at from the other platform. They are other networks and count.
LOOKED = {"layernorm": reading.LOOKED, "territory": frozenset({9_550_002, 9_550_005, 9_550_006}), "layernorm-mi300x": frozenset({9_300_000, 9_300_003, 9_300_006, 9_300_009}), "larger": frozenset()}  # all of the last were in a look and stay a description
UNFREED = (9_520_015, 9_520_041, 9_520_045, 9_520_057)  # the four that neither clearing the two bottom layers nor a maze 4 or 8 times as large freed in the reading check
QUIETER = 0.75
# play: (how large the maze, how large the signals between the layers, for how many ticks, begins from a blank state, a third maze during these ticks)
PLAYS = {"blank": (1.0, 1.0, 0, True, False), "used": (1.0, 1.0, 0, False, False), "maze": (LOUD, 1.0, LOUD_TICKS, False, False), "way": (LOUD, LOUD, LOUD_TICKS, False, False),
         "between": (1.0, LOUD, LOUD_TICKS, False, False), "third": (LOUD, LOUD, LOUD_TICKS, False, True), "quieter-blank": (1.0, QUIETER, T4, True, False), "quieter-used": (1.0, QUIETER, T4, False, False)}
MIN_LOSS, HALF, NEARLY, WRONG, MIN_STUCK = 0.1, 0.5, 0.8, 0.25, 8
DECISION_RULE = (
    "The whole way (predeclared 2026-12-31, after looks at 21 networks on a few old mazes). Trained networks only, no training, 384 fresh 5x5 mazes, 192 with paths of 2 to 24 grid steps and 192 with 25 to 48. "
    "60 networks with LayerNorm per cell, and as further groups 20 with LayerNorm per 32 cells, 15 with LayerNorm per cell from another platform and 5 of these that were trained on 7x7 mazes. A network runs a maze for 4T = 128 ticks, "
    "then the next one of its set for 128 more. Scores are the share of mazes with every cell right, averaged over the last 14 ticks, mean of the two sets. blank: from a blank state. used: the state is kept, nothing is done. "
    "For the first 16 ticks after the change: maze, the new maze enters 4 times as large; way, every signal from below is 4 times as large, the maze and what each layer gets from the layer below it; between, only the signals between the layers; "
    "third, as way, but with a third maze in these 16 ticks. Restored share of a treatment: (its score - used) / (blank - used). The primary population are the 54 networks with LayerNorm per cell that were not in the look of the reading check and lose "
    "at least 0.1 (blank - used). "
    "Question 1 (primary), those of them to which the louder maze gives back less than half of the loss: higher-up if the mean restored share of way minus 2 s.e. is above one half, not-higher-up if plus 2 s.e. it is below, unclear otherwise, "
    "too-few with fewer than 8 such networks. "
    "Question 2, all of them: how much of the loss comes back if the whole way is louder: nearly-all if the mean restored share of way minus 2 s.e. is above 0.8, most if it is above one half, not-most otherwise. "
    "Question 3, all of them, the control: the-right-maze if the mean restored share of third plus 2 s.e. is below 0.25, any-signal if minus 2 s.e. it is above one half, unclear otherwise. "
    "Question 4, the other way round: the signals between the layers are 0.75 times as large from the change on (quieter), from a blank state and from the used one. Over all networks not in a look with LayerNorm per cell or per 32 cells that lose less than a tenth of their "
    "score from a blank state and solve at least half of the mazes from a blank state with the quieter way: a-quieter-way-costs if the mean of their lost share with the quieter way minus their usual one is above 0 by more than 2 s.e., not-shown otherwise. "
    "Descriptive: the four networks that no treatment of the reading check freed; the other groups; for every layer how much of its drive is news from below about another maze, in the usual run. No number is read before both parts have ended."
)


def build(count: int | None = None) -> dict:
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2] for name, (seed, cells, low, high, n) in SETS.items()}


def fingerprints(count: int | None = None) -> dict:
    return {name: heldout.fingerprint(*arrays) for name, arrays in build(count).items()}


# ---------------------------------------------------------------------------------------------------------- GPU side

class Way:
    """One lattice whose signals from below can be made larger or smaller."""

    def __init__(self, model):
        import torch

        self.model, weight = model, model.neighbours.weight.detach()
        self.below = torch.zeros_like(weight)
        self.below[:, :, 0] = weight[:, :, 0]  # the part of the kernel that looks at the layer below
        self.rest = weight - self.below

    def up(self, h, weight=None):
        import torch.nn.functional as F

        return F.conv3d(h, self.below if weight is None else weight, padding=1)

    def tick(self, h, sound, state, maze: float = 1.0, between: float = 1.0):
        import torch.nn.functional as F

        pre = self.model.neighbours(h) + maze * sound
        if between != 1.0:
            pre = pre + (between - 1.0) * self.up(h)
        pre, state = self.model.regulate(pre, h, state)
        lam = self.model.config.leak
        return (1.0 - lam) * h + lam * F.relu(pre), state

    def news(self, h, older, newer) -> tuple:
        """For every layer: the root mean square of what another maze would change in its drive from below, and from the layer itself and above, over that of the drive. All without the mean over channels.
        `h` holds the states of all mazes of the set; the other maze is the next one."""
        size = lambda v: (v - v.mean(1, keepdim=True)).pow(2).mean((0, 1, 3, 4)).sqrt()
        other, drive = h - h.roll(-1, 0), size(self.model.neighbours(h) + older)
        return (size(self.up(other) + older - newer) / drive).tolist(), (size(self.up(other, self.rest)) / drive).tolist()


def one(model, x, y, device, ticks: int = T4) -> dict:
    import torch

    with torch.no_grad():
        lattice, way, news, memory, loud = exchange.Lattice(model, x, y, device, ticks), Way(model), [], [], []

        def see(h):
            a, b = way.news(h, lattice.older, lattice.newer)
            news.append(a)
            memory.append(b)
            loud.append(lattice.loudness(h))

        after, third, scores = lattice.usual(see), lattice.older.roll(-2, 0), {}
        for name, (maze, between, loud_ticks, blank, wrong) in PLAYS.items():
            h, state = (lattice.blank, lattice.blank_state) if blank else after
            total, loud_ticks = 0.0, loud_ticks * ticks // T4
            for t in range(1, ticks + 1):
                strong = t <= loud_ticks
                h, state = way.tick(h, third if strong and wrong else lattice.newer, state, *((maze, between) if strong else (1.0, 1.0)))
                if t > ticks - WINDOW:
                    total = total + torch.sigmoid(model.readout(h[:, :, -1])[:, 0])
            finite = torch.isfinite(total).flatten(1).all(1)
            scores[name] = float((((total / WINDOW > 0.5) == lattice.y_new).flatten(1).all(1) & finite).double().mean())
        mean = lambda v: [statistics.fmean(c) for c in zip(*v)]
        return {"scores": scores, "news": mean(news), "memory": mean(memory), "loudness": statistics.fmean(loud)}


def larger(packet: Path, scratch: str) -> list:
    """The networks with LayerNorm per cell that were trained on 7x7 mazes."""
    with zipfile.ZipFile(packet) as bundle:
        if any(n.startswith("/") or ".." in n.split("/") for n in bundle.namelist()):
            raise ValueError("unexpected paths in the packet")
        bundle.extractall(Path(scratch) / "larger")
    return [("larger", p.parent.parent.name, p.parent) for p in sorted((Path(scratch) / "larger").glob("models/*/run-*/run.json")) if json.loads(p.read_text(encoding="utf-8"))["variant"] == "leaky-layernorm"]


def go(part: str, folder: Path, output: Path, packet: Path | None = None, device=None, count: int | None = None, ticks: int = T4, limit: int | None = None) -> dict:
    """Every network of the part. Prints progress only."""
    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, entries, sets = datetime.now(timezone.utc), time.monotonic(), [], build(count)
    with tempfile.TemporaryDirectory() as scratch:
        todo = sorted(exchange.networks(folder, scratch, PARTS[part]), key=lambda n: list(PARTS[part]).index(n[0]))
        todo += larger(packet, scratch) if "larger" in PARTS[part] else []
        for group, study, run_dir in todo[:limit]:
            begin = time.monotonic()
            model, record, digest = heldout.load_model(run_dir, device)
            entry = {"group": group, "study": study, "run": run_dir.name, "variant": record["variant"], "seed": record["seed"], "modelSha256": digest}
            entry["sets"] = {k: one(model, x, y, device, ticks) for k, (x, y) in sets.items()}
            entries.append({**entry, "seconds": round(time.monotonic() - begin, 2)})
            if len(entries) % 10 == 0:
                print(part, len(entries), "networks", flush=True)
    result = {"part": part, "rule": DECISION_RULE, "entries": entries, "sets": fingerprints(count), "countOverride": count, "ticks": ticks, "started": started.isoformat(),
              "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    Path(output).mkdir(parents=True, exist_ok=False)
    (Path(output) / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    print(part, "ended,", len(entries), "networks,", round(result["seconds"] / 60, 1), "min", flush=True)
    return result


# ------------------------------------------------------------------------------------------------------ numpy only

def score(e: dict, play: str) -> float:
    return statistics.fmean(s["scores"][play] for s in e["sets"].values())


def loses(e: dict) -> bool:
    return score(e, "blank") - score(e, "used") >= MIN_LOSS


def back(e: dict, play: str) -> float:
    """The part of the loss that a treatment gives back."""
    return (score(e, play) - score(e, "used")) / (score(e, "blank") - score(e, "used"))


def lost(e: dict, way: str = "") -> float:
    return 1 - score(e, f"{way}used") / score(e, f"{way}blank")


def spread(values) -> dict | None:
    values = list(values)
    return describe(values) if len(values) > 1 else None


def around(d: dict, high: float, words: tuple, low: float | None = None) -> str:
    """words[0] if the mean is above `high` by more than 2 s.e., words[1] if it is below `low` (or `high`), words[2] otherwise."""
    return words[0] if d["mean"] - 2 * d["se"] > high else words[1] if d["mean"] + 2 * d["se"] < (high if low is None else low) else words[2]


def row(entries: list) -> dict:
    """Descriptive: one group."""
    losing = [e for e in entries if loses(e)]
    layers = range(len(next(iter(entries[0]["sets"].values()))["news"])) if entries else ()
    profile = lambda key: [spread(statistics.fmean(s[key][z] for s in e["sets"].values()) for e in entries) for z in layers]
    return {"networks": len(entries), "losing": len(losing), "scores": {p: spread(score(e, p) for e in entries) for p in PLAYS}, "back": {p: spread(back(e, p) for e in losing) for p in ("maze", "way", "between", "third")},
            "freed": {p: sum(back(e, p) > HALF for e in losing) for p in ("maze", "way", "between")}, "news": profile("news"), "memory": profile("memory"), "loudness": spread(statistics.fmean(s["loudness"] for s in e["sets"].values()) for e in entries)}


def verdict(entries: list) -> dict:
    counts, wanted = {}, {**PARTS["cell"], **PARTS["others"]}
    for e in entries:
        counts[e["group"]] = counts.get(e["group"], 0) + 1
    if counts != wanted:
        return {"verdict": "incomplete", "networks": counts}
    fresh = {g: [e for e in entries if e["group"] == g and e["seed"] not in LOOKED[g]] for g in wanted}
    losing = [e for e in fresh["layernorm"] if loses(e)]
    stuck = [e for e in losing if back(e, "maze") < HALF]
    first, whole, wrong = (spread(v) for v in ((back(e, "way") for e in stuck), (back(e, "way") for e in losing), (back(e, "third") for e in losing)))
    out = {"verdict": "too-few" if len(stuck) < MIN_STUCK else around(first, HALF, ("higher-up", "not-higher-up", "unclear")), "stuck": len(stuck), "losing": len(losing), "back": first, "freed": sum(back(e, "way") > HALF for e in stuck),
           "whole": {"verdict": "too-few", "back": whole} if len(losing) < MIN_STUCK else {"verdict": "nearly-all" if whole["mean"] - 2 * whole["se"] > NEARLY else "most" if whole["mean"] - 2 * whole["se"] > HALF else "not-most", "back": whole, "freed": sum(back(e, "way") > HALF for e in losing)},
           "control": {"verdict": "too-few", "back": wrong} if len(losing) < MIN_STUCK else {"verdict": around(wrong, HALF, ("any-signal", "the-right-maze", "unclear"), WRONG), "back": wrong}}
    cope = [e for g in ("layernorm", "territory") for e in fresh[g] if score(e, "blank") > 0 and lost(e) < 0.1 and score(e, "quieter-blank") >= HALF]
    more = spread(lost(e, "quieter-") - lost(e) for e in cope)
    out["quieter"] = {"verdict": "too-few", "more": more, "networks": len(cope)} if len(cope) < MIN_STUCK else {"verdict": "a-quieter-way-costs" if more["mean"] - 2 * more["se"] > 0 else "not-shown", "more": more, "networks": len(cope)}
    named = {e["seed"]: e for e in entries if e["group"] == "layernorm"}
    out["unfreed"] = {str(s): {"loses": loses(named[s]), **{p: round(score(named[s], p), 4) for p in PLAYS}} for s in UNFREED}
    return {**out, "table": {g: row(v) for g, v in fresh.items()}}


def decide(folder: Path) -> dict:
    entries, known = [], {}
    for path in sorted(Path(folder).rglob("measures.json")):
        found = json.loads(path.read_text(encoding="utf-8"))
        if found["rule"] != DECISION_RULE:
            raise ValueError(f"{path}: another rule")
        count = found["countOverride"]
        known[count] = known.get(count) or fingerprints(count)
        if found["sets"] != known[count]:
            raise ValueError(f"{path}: other mazes")
        entries += found["entries"]
    names = [(e["group"], e["study"], e["run"]) for e in entries]
    if len(set(names)) != len(names):
        raise ValueError("a network twice")
    return {"rule": DECISION_RULE, **verdict(entries)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", required=True)
    p.add_argument("--part", choices=sorted(PARTS), required=True)
    p.add_argument("--packets", type=Path, required=True)
    p.add_argument("--larger", type=Path)
    p.add_argument("--output", type=Path, required=True)
    commands.add_parser("decide").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        go(args.part, args.packets, args.output, args.larger)
        return 0
    result = decide(args.folder)
    (args.folder / "verdict.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"way": result["verdict"], **{k: result.get(k, {}).get("verdict") for k in ("whole", "control", "quieter")}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
