"""The exchange: one link of the argument at a time is swapped between networks that miss the next maze and networks that take it. No training.

    python -m nglattice.exchange measure --approved-t4 --packets <folder with the reading check's packets> --half 0 --output <dir>
    python -m nglattice.exchange sizes --approved-t4 --packets <folder> --larger <packet of the larger mazes> --half 0 --output <dir>
    python -m nglattice.exchange profiles --approved-t4 --packets <folder> --measures <dir> <dir> --output <dir>
    python -m nglattice.exchange decide <folder with all outputs>                                    # writes exchange.json into it

Earlier checks made the maze louder in networks that fail. They did not make it quieter in networks that succeed, did not touch the quiet
cells, and did not say why networks trained on larger mazes lose less. Here three things are exchanged between trained networks: how active
their cells are, how loud the maze is, and how large it is. The rule was fixed before any of these runs (README, "The exchange"). `decide`
needs only numpy.
"""
from __future__ import annotations

import argparse
import io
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

from . import heldout, reading, silence, tasks
from .answers import session
from .tuning import describe

T4, WINDOW, BOTTOM, READ = reading.CHANGE, reading.WINDOW, reading.BOTTOM, reading.AFTER  # 4T ticks before and after a change on 5x5 mazes
SMALL = {"exchange-in": (8_500_151, 5, 2, 24, 256), "exchange-long": (8_500_152, 5, 25, 48, 256)}  # seed, cells, shortest, longest, mazes
LARGE = {"exchange-large-in": (8_500_153, 7, 2, 24, 128), "exchange-large-long": (8_500_154, 7, 25, 48, 128)}
LARGE_TICKS = 256  # 4T of the networks trained on 7x7 mazes
SIZES = (0.25, 0.5, 1.0, 2.0)  # of the new maze, from the change to the end
KINDS = {"layernorm": 60, "territory": 20, "astro": 35, "onecell": 20}
PAIRS = {"layernorm": ("layernorm", "territory"), "astrocyte": ("onecell", "astro")}  # one cell per normalization, 32 cells
TRAINED_SMALL, TRAINED_LARGE, FAR = "layernorm-mi300x", "leaky-layernorm", 15
POINTS, QUIET, TOP = 1001, silence.QUIET, silence.TOP
ABLE, MIN_ABLE, ENOUGH, HALF, ALPHA, DRAWS = 0.5, 10, 0.1, 0.5, 0.01, 10_000
DECISION_RULE = (
    "The exchange (predeclared 2026-12-29, before any of its runs). Trained networks only, no training. 512 fresh 5x5 mazes (256 with paths of 2 to 24 "
    "grid steps, 256 with 25 to 48) and 256 fresh 7x7 mazes (128 and 128 with the same path lengths). Scores are exact-match averaged over the last 14 "
    "ticks, mean of the two sets; a network runs a maze for 4T ticks, then the next one for 4T more, 128 ticks on 5x5 mazes and 256 on 7x7 ones. Loss: the "
    "score from a blank state minus the score with the state kept. "
    "Part 1, the quiet cells. The 60 LayerNorm networks per cell and the 20 per 32 cells trained on NVIDIA T4s. The activity of a cell is the root mean "
    "square of its channels; the profile of a network is the distribution of the activity over the cells of its two bottom layers in the last 14 ticks, "
    "divided by its 95th percentile; the profile of a kind is the mean of the quantile functions of its networks. In the state before each of these ticks every cell "
    "of the two bottom layers keeps its direction and its rank and gets the activity that the profile of the other kind has at this rank (times its own 95th percentile; a cell without any activity stays as it is). Read is the loudness of the reading "
    "check with this state, weights untouched. silence-counts if the per-cell networks get louder and the networks per 32 cells quieter, each by "
    "more than 2 s.e. (paired); one-way if only one of the two holds; not-shown if neither. Share: the mean of the two shifts over the gap between the kinds, "
    "with a 95% interval from 10,000 resamplings of the networks; most if it lies above one half, part if below, open otherwise. Control: the profile of "
    "the own kind. The astrocytes that see one cell and the original ones are the second pair. "
    "Part 2, the loudness. From the change on the new maze enters at one quarter, one half, once or twice its size, after the old one and from a blank state. At one half the maze is "
    "as quiet for the networks per 32 cells (0.30) as it is for those per cell (0.32). Primary, the 20 networks per 32 cells, and in the same way the 35 original "
    "astrocytes: D is the loss at one half minus the loss at full size, over the networks that solve at least half of the mazes from a blank state at both sizes. "
    "misses-when-quiet if the mean of D is at least 0.1 and more than 2 s.e. above zero; takes-it-anyway if the mean plus 2 s.e. is below 0.1; unclear otherwise; cannot-tell with fewer than 10 such networks. "
    "Share: with a the rise of the loss in the networks per 32 cells at one half and b its fall in the networks per cell at twice the size, (a + b) / 2 "
    "over the gap between the two kinds at full size, interval as above; mostly-loudness if it lies above one half, mostly-something-else if below, both otherwise. "
    "Part 3, the size of the maze. LayerNorm per cell, 15 networks trained on 5x5 mazes and 5 trained on 7x7 mazes on the same platform (MI300X), each on both kinds of maze. "
    "Over the networks that solve at least half of the mazes in question from a blank state: do the 15 lose more on 7x7 mazes than the 5 (more than 2 "
    "pooled s.e.), and do the 15 lose less on 7x7 mazes than on 5x5 ones (paired, more than 2 s.e.)? the-training if only the first, the-maze if only the "
    "second, both or unclear otherwise; cannot-tell with fewer than 8 of the 15 or 4 of the 5. Second question: over the 75 LayerNorm networks per cell trained on 5x5 mazes, loudness on 7x7 "
    "mazes goes-with-the-score if its rank correlation with the share of the score that is kept there is positive with p < 0.01. "
    "Everything else is descriptive. No number is read before all parts have ended."
)


def build(sets: dict, count: int | None = None) -> dict:
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2] for name, (seed, cells, low, high, n) in sets.items()}


def fingerprints(count: int | None = None) -> dict:
    return {name: heldout.fingerprint(*arrays) for sets in (SMALL, LARGE) for name, arrays in build(sets, count).items()}


# ---------------------------------------------------------------------------------------------------------- GPU side

class Lattice:
    """One trained lattice on one set of mazes: the usual run, the profile and the plays after the change."""

    def __init__(self, model, x_np, y_np, device, ticks: int):
        import torch

        self.torch, self.model, self.ticks = torch, model.eval(), ticks
        x, self.y_new = torch.from_numpy(x_np).to(device), (torch.from_numpy(y_np).to(device) > 0.5).roll(-1, 0)
        self.older, self.newer = self.inject(x), self.inject(x.roll(-1, 0))
        self.blank = torch.zeros_like(self.older)
        self.blank_state = model.astro.init_state(self.blank) if model.astro is not None else None
        cells = x.new_zeros(2, x.shape[1], 1, 1)
        cells[1, 0] = 1.0  # a wall and an open cell
        wall, opened = model.heard(model.encode(cells).unsqueeze(2)).flatten(1)
        self.step = self.centred(opened - wall, 0).pow(2).mean().sqrt()  # what one opened wall adds

    def inject(self, maze):
        encoded = self.model.encode(maze).unsqueeze(2)
        return self.torch.cat([encoded, encoded.new_zeros(len(maze), encoded.shape[1], self.model.config.depth - 1, *maze.shape[-2:])], 2)

    @staticmethod
    def centred(v, dim):
        return v - v.mean(dim, keepdim=True)

    def loudness(self, h):
        """The reading check's, for the tick that starts from the state h."""
        recurrent, heard = self.model.drive(h, self.older)
        return float(self.step / self.centred((recurrent + heard)[:, :, 0], 1).pow(2).mean().sqrt())

    def usual(self, see=None):
        """4T ticks from a blank state; `see` gets the state before each of the last 14 ticks. Returns the final state."""
        h, state = self.blank, self.blank_state
        for t in range(1, self.ticks + 1):
            if see is not None and t > self.ticks - WINDOW:
                see(h)
            h, state = self.model.tick(h, self.older, state)
        return h, state

    def solved(self, h, state, size: float) -> float:
        """The share of new mazes solved after 4T more ticks with the maze at this size."""
        torch, sound, total = self.torch, self.newer * size, 0.0
        for t in range(1, self.ticks + 1):
            h, state = self.model.tick(h, sound, state)
            if t > self.ticks - WINDOW:
                total = total + torch.sigmoid(self.model.readout(h[:, :, -1])[:, 0])
        finite = torch.isfinite(total).flatten(1).all(1)
        return float((((total / WINDOW > 0.5) == self.y_new).flatten(1).all(1) & finite).double().mean())


def activity(h):
    """(mazes, 2, H, W): the root mean square over the channels of every cell of the two bottom layers."""
    return h[:, :, :BOTTOM].pow(2).mean(1).sqrt()


def profile_of(values: np.ndarray) -> tuple:
    """(95th percentile, quantile function of the activity divided by it at POINTS ranks)."""
    top = float(np.quantile(values, TOP))
    return top, np.quantile(values, np.linspace(0.0, 1.0, POINTS)) / top


def reshaped(h, top: float, profile):
    """The state with the activity of every cell of the two bottom layers set to top * profile(rank); direction and rank stay. A dead cell stays dead."""
    import torch

    a = activity(h)
    order = torch.empty_like(a.flatten()).scatter_(0, a.flatten().argsort(), torch.linspace(0.0, 1.0, a.numel(), device=h.device, dtype=a.dtype))
    place = order * (POINTS - 1)
    low = place.floor().long().clamp(max=POINTS - 2)
    curve = torch.as_tensor(profile, dtype=a.dtype, device=h.device)
    wanted = top * (curve[low] + (place - low) * (curve[low + 1] - curve[low])).view_as(a)
    factor = torch.where(a > 1e-6 * top, wanted / a.clamp_min(1e-12), torch.ones_like(a))
    new = h.clone()
    new[:, :, :BOTTOM] = h[:, :, :BOTTOM] * factor[:, None]
    return new


def measure_one(model, x, y, device, group: str, ticks: int = T4) -> dict:
    import torch

    with torch.no_grad():
        net, seen, loud = Lattice(model, x, y, device, ticks), [], []

        def see(h):
            seen.append(activity(h).double().cpu().numpy().ravel())
            loud.append(net.loudness(h))

        h, state = net.usual(see)
        top, profile = profile_of(np.concatenate(seen))
        out = {"loudness": statistics.fmean(loud), "top": top, "profile": profile.tolist(), "quiet": float((np.concatenate(seen) < QUIET * top).mean())}
        if group != "onecell":  # these have mostly lost their answer by 4T (the reverse change)
            out["scores"] = {f"{start}-{size:g}": net.solved(*(begin if start == "used" else (net.blank, net.blank_state)), size)
                             for start, begin in (("blank", None), ("used", (h, state))) for size in SIZES}
    return out


def profiles_one(model, x, y, device, own, other, ticks: int = T4, top: float | None = None) -> dict:
    """Loudness with the activity of the cells as it is, with the profile of the own kind and with that of the other kind."""
    import torch

    with torch.no_grad():
        net, states = Lattice(model, x, y, device, ticks), []
        net.usual(states.append)
        top = top or profile_of(np.concatenate([activity(h).double().cpu().numpy().ravel() for h in states]))[0]
        out = {}
        for name, profile in (("asIs", None), ("own", own), ("other", other)):
            changed = states if profile is None else [reshaped(h, top, profile) for h in states]
            quiet = statistics.fmean(float((activity(h) < QUIET * top).double().mean()) for h in changed)
            out[name] = {"loudness": statistics.fmean(map(net.loudness, changed)), "quiet": quiet}
    return out


def networks(folder: Path, scratch: str, groups) -> list:
    """(group, study, run directory) of the reading check's networks that belong to one of the groups."""
    for data in silence.packets(folder).values():
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            bundle.extractall(scratch, [n for n in bundle.namelist() if n.startswith("models/") and ".." not in n.split("/")])
    found = []
    for run_dir in sorted(p.parent for p in Path(scratch).glob("models/*/run-*/run.json")):
        record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        group = reading.group_of(run_dir.parent.name, record["variant"], float(record["args"].get("progressive") or 0))
        if group in groups:
            found.append((group, run_dir.parent.name, run_dir))
    return found


def save(output: Path, part: str, entries: list, clock: float, started, runtime: dict, count) -> dict:
    result = {"part": part, "rule": DECISION_RULE, "entries": entries, "sets": fingerprints(count), "countOverride": count, "started": started.isoformat(),
              "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    Path(output).mkdir(parents=True, exist_ok=False)
    (Path(output) / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def go(part: str, folder: Path, output: Path, half: int | None = None, larger: Path | None = None, measures=(), device=None, count: int | None = None,
       limit: int | None = None) -> dict:
    """Run one part over its networks; `half` takes every second one, for two graphics cards. Prints progress only."""
    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, entries = datetime.now(timezone.utc), time.monotonic(), []
    small, large = build(SMALL, count), build(LARGE, count) if part == "sizes" else {}
    with tempfile.TemporaryDirectory() as scratch:
        if part == "sizes":
            todo = networks(folder, scratch, ("layernorm", TRAINED_SMALL))
            with zipfile.ZipFile(larger) as bundle:
                if any(n.startswith("/") or ".." in n.split("/") for n in bundle.namelist()):
                    raise ValueError("unexpected paths in the packet")
                bundle.extractall(Path(scratch) / "larger")
            todo += [("larger", p.parent.parent.name, p.parent) for p in sorted(Path(scratch).glob("larger/models/*/run-*/run.json"))
                     if json.loads(p.read_text(encoding="utf-8"))["variant"] == TRAINED_LARGE]
        else:
            todo = networks(folder, scratch, KINDS)
        curves = kind_profiles(measures, small) if part == "profiles" else {}
        for index, (group, study, run_dir) in enumerate(todo[:limit]):
            if half is not None and index % 2 != half:
                continue
            begin = time.monotonic()
            model, record, digest = heldout.load_model(run_dir, device)
            entry = {"group": group, "study": study, "run": run_dir.name, "variant": record["variant"], "seed": record["seed"], "modelSha256": digest}
            if part == "measure":
                entry["sets"] = {k: measure_one(model, x, y, device, group) for k, (x, y) in small.items()}
            elif part == "profiles":
                other = next(b if group == a else a for a, b in PAIRS.values() if group in (a, b))
                entry["sets"] = {k: profiles_one(model, x, y, device, curves[group][k], curves[other][k]) for k, (x, y) in small.items()}
            else:
                entry["boards"] = {}
                for board, sets, ticks in (("5x5", small, T4), ("7x7", large, LARGE_TICKS)):
                    if board == "7x7" or group != "layernorm":  # the 60 on 5x5 mazes are in the first part
                        entry["boards"][board] = {k: size_one(model, x, y, device, ticks) for k, (x, y) in sets.items()}
            entry["seconds"] = round(time.monotonic() - begin, 2)
            entries.append(entry)
            if len(entries) % 10 == 0:
                print(part, len(entries), "networks", flush=True)
    return save(output, part, entries, clock, started, runtime, count)


def size_one(model, x, y, device, ticks: int) -> dict:
    """Blank and kept state on one kind of maze, and the loudness there."""
    import torch

    with torch.no_grad():
        net, loud = Lattice(model, x, y, device, ticks), []
        h, state = net.usual(lambda s: loud.append(net.loudness(s)))
        return {"loudness": statistics.fmean(loud), "scores": {"blank-1": net.solved(net.blank, net.blank_state, 1.0), "used-1": net.solved(h, state, 1.0)}}


def kind_profiles(measures, sets: dict) -> dict:
    """{kind: {set: mean quantile function of its networks}}, from the outputs of the first part."""
    entries = [e for folder in measures for e in json.loads((Path(folder) / "measures.json").read_text(encoding="utf-8"))["entries"]]
    return {kind: {k: np.mean([e["sets"][k]["profile"] for e in entries if e["group"] == kind], axis=0) for k in sets} for kind in {e["group"] for e in entries}}


# ------------------------------------------------------------------------------------------------------ numpy only

def score(e: dict, start: str, size: float = 1.0, board: str | None = None) -> float:
    return statistics.fmean(s["scores"][f"{start}-{size:g}"] for s in (e["boards"][board] if board else e["sets"]).values())


def loss(e: dict, size: float = 1.0, board: str | None = None) -> float:
    return score(e, "blank", size, board) - score(e, "used", size, board)


def able(entries: list, sizes=(1.0,), board: str | None = None) -> list:
    return [e for e in entries if all(score(e, "blank", s, board) >= ABLE for s in sizes)]


def beyond(values) -> dict:
    d = describe(values)
    return {**d, "beyond": d["mean"] - 2 * d["se"] > 0}


def share_of(up: list, down: list, high: list, low: list, seed: int = 0) -> dict:
    """((mean up + mean down) / 2) / (mean high - mean low) with a 95% interval; `up` belongs to the networks of `low`, `down` to those of `high`."""
    up, down, high, low = (np.asarray(v, dtype=float) for v in (up, down, high, low))
    rng, ratio = np.random.default_rng(seed), lambda i, j: (up[i].mean(-1) + down[j].mean(-1)) / 2 / (high[j].mean(-1) - low[i].mean(-1))
    draws = ratio(rng.integers(0, len(up), (DRAWS, len(up))), rng.integers(0, len(down), (DRAWS, len(down))))
    a, b = (float(v) for v in np.quantile(draws, (0.025, 0.975)))
    return {"share": float(ratio(np.arange(len(up)), np.arange(len(down)))), "low": a, "high": b}


def word_of_share(s: dict, above: str, below: str, between: str) -> str:
    return above if s["low"] > HALF else below if s["high"] < HALF else between


def cells_part(entries: list) -> dict:
    out = {}
    value = lambda e, how, key="loudness": statistics.fmean(s[how][key] for s in e["sets"].values())
    for pair, (single, pool) in PAIRS.items():
        a, b = ([e for e in entries if e["group"] == g] for g in (single, pool))
        if (len(a), len(b)) != (KINDS[single], KINDS[pool]):
            out[pair] = {"verdict": "incomplete"}
            continue
        louder, quieter = beyond(value(e, "other") - value(e, "asIs") for e in a), beyond(value(e, "asIs") - value(e, "other") for e in b)
        share = share_of([value(e, "other") - value(e, "asIs") for e in a], [value(e, "asIs") - value(e, "other") for e in b], [value(e, "asIs") for e in b], [value(e, "asIs") for e in a])
        out[pair] = {"verdict": "silence-counts" if louder["beyond"] and quieter["beyond"] else "one-way" if louder["beyond"] or quieter["beyond"] else "not-shown",
                     "louder": louder, "quieter": quieter, "share": {**share, "verdict": word_of_share(share, "most", "part", "open")},
                     "table": {g: {how: {key: describe(value(e, how, key) for e in group) for key in ("loudness", "quiet")} for how in ("asIs", "own", "other")} for g, group in ((single, a), (pool, b))}}
    return out


def loudness_part(entries: list) -> dict:
    groups = {g: [e for e in entries if e["group"] == g] for g in ("layernorm", "territory", "astro")}
    if any(len(v) != KINDS[g] for g, v in groups.items()):
        return {"verdict": "incomplete"}
    out = {}
    for g in ("territory", "astro"):
        good = able(groups[g], (0.5, 1.0))
        d = beyond(loss(e, 0.5) - loss(e) for e in good) if len(good) > 1 else None
        word = "cannot-tell" if len(good) < MIN_ABLE else "misses-when-quiet" if d["beyond"] and d["mean"] >= ENOUGH else "takes-it-anyway" if d["mean"] + 2 * d["se"] < ENOUGH else "unclear"
        out[g] = {"verdict": word, "able": len(good), "difference": d}
    single, pool = able(groups["layernorm"], (1.0, 2.0)), able(groups["territory"], (0.5, 1.0))
    share = share_of([loss(e) - loss(e, 2.0) for e in single], [loss(e, 0.5) - loss(e) for e in pool], [-loss(e) for e in pool], [-loss(e) for e in single]) if min(len(single), len(pool)) >= MIN_ABLE else None
    return {"verdict": out["territory"]["verdict"], **out, "share": None if share is None else {**share, "verdict": word_of_share(share, "mostly-loudness", "mostly-something-else", "both"), "networks": [len(single), len(pool)]},
            "table": {g: {f"{size:g}": {"able": len(able(v, (size,))), "loss": describe(loss(e, size) for e in able(v, (size,))), **{s: describe(score(e, s, size) for e in v) for s in ("blank", "used")}} for size in SIZES} for g, v in groups.items()},
            "loudness": {g: describe(statistics.fmean(s["loudness"] for s in e["sets"].values()) for e in v) for g, v in groups.items()}}


def size_part(entries: list) -> dict:
    small, large, t4 = ([e for e in entries if e["group"] == g] for g in (TRAINED_SMALL, "larger", "layernorm"))
    if (len(small), len(large), len(t4)) != (FAR, 5, KINDS["layernorm"]):
        return {"verdict": "incomplete", "networks": [len(small), len(large), len(t4)]}
    both, a, b = [e for e in able(small, board="5x5") if e in able(small, board="7x7")], able(small, board="7x7"), able(large, board="7x7")
    loud = lambda e, board: statistics.fmean(s["loudness"] for s in e["boards"][board].values())
    table = {name: {board: {"able": len(able(g, board=board)), "blank": describe(score(e, "blank", board=board) for e in g), "used": describe(score(e, "used", board=board) for e in g),
                            "loss": describe(loss(e, board=board) for e in able(g, board=board)), "loudness": describe(loud(e, board) for e in g)}
                    for board in ("5x5", "7x7") if all(board in e["boards"] for e in g)} for name, g in (("trained on 5x5", small), ("trained on 7x7", large), ("trained on 5x5, T4", t4))}
    out = {"able": [len(both), len(a), len(b)], "table": table}
    if len(both) < 8 or len(b) < 4:
        return {"verdict": "cannot-tell", **out}
    x, y = describe(loss(e, board="7x7") for e in a), describe(loss(e, board="7x7") for e in b)
    training = {"small": x, "large": y, "difference": x["mean"] - y["mean"], "pooledSe": math.hypot(x["se"], y["se"])}
    training["beyond"] = training["difference"] > 2 * training["pooledSe"]
    maze = beyond(loss(e, board="5x5") - loss(e, board="7x7") for e in both)
    everyone = able(t4 + small, board="7x7")
    sign = reading.spearman([loud(e, "7x7") for e in everyone], [score(e, "used", board="7x7") / score(e, "blank", board="7x7") for e in everyone])
    word = {(True, False): "the-training", (False, True): "the-maze", (True, True): "both", (False, False): "unclear"}[training["beyond"], maze["beyond"]]
    return {"verdict": word, "training": training, "maze": maze, **out, "sign": {"verdict": "goes-with-the-score" if sign["r"] > 0 and sign["p"] < ALPHA else "not-shown", **sign}}


def decide(folder: Path) -> dict:
    parts: dict = {"measure": [], "profiles": [], "sizes": []}
    for path in sorted(Path(folder).rglob("measures.json")):
        found = json.loads(path.read_text(encoding="utf-8"))
        if found["sets"] != fingerprints(found["countOverride"]) or found["rule"] != DECISION_RULE:
            raise ValueError(f"{path}: other mazes or another rule")
        parts[found["part"]] += found["entries"]
    for name, entries in parts.items():
        names = [(e["study"], e["run"]) for e in entries]
        if len(set(names)) != len(names):
            raise ValueError(f"{name}: a network twice")
    return {"rule": DECISION_RULE, "cells": cells_part(parts["profiles"]), "loudness": loudness_part(parts["measure"]), "size": size_part(parts["sizes"])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for part in ("measure", "sizes", "profiles"):
        p = commands.add_parser(part)
        p.add_argument("--approved-t4", action="store_true", required=True)
        p.add_argument("--packets", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--half", type=int, choices=(0, 1), default=None)
        if part == "sizes":
            p.add_argument("--larger", type=Path, required=True)
        if part == "profiles":
            p.add_argument("--measures", type=Path, nargs="+", required=True)
    p = commands.add_parser("decide")
    p.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "decide":
        result = decide(args.folder)
        (args.folder / "exchange.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v["verdict"] if "verdict" in v else {p: q["verdict"] for p, q in v.items()} for k, v in result.items() if k != "rule"}, indent=1))
        return 0
    result = go(args.command, args.packets, args.output, args.half, getattr(args, "larger", None), getattr(args, "measures", ()))
    print(args.command, len(result["entries"]), "networks", result["seconds"], "s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
