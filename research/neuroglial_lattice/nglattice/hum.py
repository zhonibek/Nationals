"""The hum: is it a signal that all cells share that keeps the next maze out, or the old maze? No training.

    python -m nglattice.hum run --approved-t4 --part layernorm --packets <folder with the reading check's packets> --output <dir>/layernorm
    python -m nglattice.hum run --approved-t4 --part others --packets <folder with the reading check's packets> --output <dir>/others
    python -m nglattice.hum decide <dir>                                      # writes verdict.json into it

Where the maze comes in, the signals of neighbouring cells add up well if every cell is normalized on its own; this is the largest part
of the reason why the input is quiet. A look at six networks says why they add up: a good part of the activity is the same in all cells
and in all mazes, a hum. Here the hum and the traces of the old maze are taken apart when the maze changes. The rule was fixed before any
of these runs (README, "The hum"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import exchange, heldout, notice, reading, tasks
from .answers import session
from .tuning import describe

T4, WINDOW, BOTTOM, READ_AT = reading.CHANGE, reading.WINDOW, reading.BOTTOM, reading.READ_AT
SETS = {"hum-in": (8_500_181, 5, 2, 24, 256), "hum-long": (8_500_182, 5, 25, 48, 256)}  # seed, cells, shortest, longest, mazes
DRAW = 8_500_183  # which cell gets whose direction (descriptive)
GROUPS = {"layernorm": 60, "territory": 20, "astro": 35}
PARTS = {"layernorm": ("layernorm",), "others": ("territory", "astro")}  # one after the other on one graphics card
PLAYS = ("blank", "used", "cleared", "hum", "traces", "dimmed")
WATCH = (0, 1, 2, 4, 8, 16, 32, 64)  # ticks after the change; what is read is the loudness of the new maze in the next tick
MIN_LOSS, MIN_FREED, HALF, ALPHA, DRAWS = 0.1, 10, 0.5, 0.01, 10_000
STRONG = 0.54  # half way between the two kinds of networks of the look (0.38 to 0.47, and 0.60 to 0.65)
DECISION_RULE = (
    "The hum (predeclared 2026-12-30, after a look at the six LayerNorm networks that every check since the reading check leaves out, on a few old mazes). "
    "Trained networks only, no training: 60 with LayerNorm per cell, 20 with LayerNorm per 32 cells, 35 original astrocytes. 512 fresh 5x5 mazes, 256 with "
    "paths of 2 to 24 grid steps and 256 with 25 to 48. A network runs a maze for 4T = 128 ticks, then the next one of its set for 128 more. Scores are the share of "
    "mazes with every cell right, averaged over the last 14 ticks, mean of the two sets. The hum of a layer is its mean state over all cells and all mazes of a set at this tick: "
    "it is the same everywhere and knows nothing of any single maze. What is left of the state are the traces of the old maze. At the change the two bottom layers, where "
    "the maze comes in, are treated once: used, nothing is done; cleared, set to zero; hum, every cell gets the hum of its layer, the traces are gone; traces, the hum is "
    "subtracted, the traces stay; dimmed, hum and traces both stay but are made smaller by one factor, so that the new maze is as loud in the next tick as with the hum alone. "
    "blank: the new maze from a blank state. Restored share of a treatment: (its score - used) / (blank - used), over the networks with blank - used of at least 0.1. "
    "Primary: of the 54 networks per cell that were not in the look those that lose at least 0.1 and that clearing frees, that is, gives back more than half of the loss; in the others the reason is not in these "
    "two layers. too-few with fewer than 10 such networks. "
    "Question 1, the traces alone: they-suffice to keep the next maze out if the mean restored share of traces plus 2 s.e. is below one half, they-do-not if minus 2 s.e. it is above, unclear otherwise. "
    "Question 2, the hum alone: it-suffices if the mean restored share of hum plus 2 s.e. is below one half; if minus 2 s.e. it is above, it-does-not, or louder-is-enough if that of dimmed is above one half in the same way; unclear otherwise. "
    "Question 3 (primary), two kinds of networks: how much of the drive is hum is measured in the usual run, in the last 14 ticks before the change: the mean square of the part of the recurrent "
    "signal of the bottom layer that is the same in all cells and mazes, divided by the mean square of the whole drive, both without their mean over channels. tells-them-apart if its rank "
    "correlation with the restored share of hum is negative with p < 0.01 (100,000 permutations) over the same networks, does-not-tell otherwise. "
    "Question 4, the gap in loudness between the 54 networks per cell and the 20 per 32 cells: in each of the last 14 ticks before the change the hum is subtracted "
    "from the two bottom layers and the loudness of the reading check is read. Share of the hum: 1 - (gap of the mean log loudness without the hum) / (gap with it), with a 95% interval from 10,000 resamplings "
    "of the networks; most if it lies above one half, part if below, open otherwise. "
    "Descriptive: how many of these networks the limit 0.54, fixed after the look, sorts right (hum above it: less than half comes back with the hum alone); the correlation of the hum with the cost of the empty field "
    "in the check of the pause; loudness when the cells of a layer exchange their directions; loudness and changed walls after the change; the two other groups. No number is read before both parts of the run have ended."
)


def build(count: int | None = None) -> dict:
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2] for name, (seed, cells, low, high, n) in SETS.items()}


def fingerprints(count: int | None = None) -> dict:
    return {name: heldout.fingerprint(*arrays) for name, arrays in build(count).items()}


def draws(name: str, mazes: int, cells: int) -> np.ndarray:
    """Random numbers for `exchanged`, the same for every network: (ticks, mazes, layers, cells of a layer)."""
    return np.random.default_rng([DRAW, list(SETS).index(name)]).random((WINDOW, mazes, BOTTOM, cells), dtype=np.float32)


# ---------------------------------------------------------------------------------------------------------- GPU side

def hum_of(h):
    """(1, channels, 2, 1, 1): the mean state of each of the two bottom layers over all cells and mazes."""
    return h[:, :, :BOTTOM].mean((0, 3, 4), keepdim=True)


def entrance(h, low):
    """The state h with the two bottom layers replaced by `low`."""
    new = h.clone()
    new[:, :, :BOTTOM] = low
    return new


def exchanged(h, keys):
    """In the two bottom layers every cell keeps its activity and takes the direction of another cell of its layer in the same maze. A cell without any activity stays out."""
    import torch

    low = h[:, :, :BOTTOM].flatten(3)  # (mazes, channels, 2, cells)
    size = low.norm(dim=1)
    live = size > 1e-6 * size.max()
    places = torch.arange(size.shape[-1], device=h.device).expand_as(size)
    to, giver = (places + (~live) * size.shape[-1]).argsort(-1), (keys + (~live) * 2.0).argsort(-1)  # the live cells in order, and in random order; the others last
    source = torch.empty_like(to).scatter_(-1, to, giver)
    turned = (low / size.clamp_min(1e-30)[:, None]).gather(-1, source[:, None].expand_as(low)) * size[:, None]
    return entrance(h, torch.where(live[:, None], turned, low).unflatten(3, h.shape[3:]))


class Ear:
    """What the cells of the bottom layer of one lattice hear in the next tick."""

    def __init__(self, model, channels: int, device):
        import torch

        self.model = model
        cells = torch.zeros(2, channels, 1, 1, device=device)
        cells[1, 0] = 1.0  # a wall and an open cell
        wall, opened = model.heard(model.encode(cells).unsqueeze(2)).flatten(1)
        self.step = self.centred(opened - wall, 0).pow(2).mean().sqrt()  # what one opened wall adds, as in the reading check

    @staticmethod
    def centred(v, dim: int = 1):
        return v - v.mean(dim, keepdim=True)

    def signals(self, h, sound) -> tuple:
        """(recurrent signal, input) of the bottom layer, without their mean over channels."""
        recurrent, heard = self.model.drive(h, sound)
        return self.centred(recurrent[:, :, 0]), self.centred(heard[:, :, 0])

    def loudness(self, h, sound) -> float:
        return float(self.step / sum(self.signals(h, sound)).pow(2).mean().sqrt())

    def parts(self, h, sound) -> dict:
        """What the drive is made of, as shares of its mean square: the hum, what differs from cell to cell, the input. They need not sum to 1, because they may go together."""
        recurrent, heard = self.signals(h, sound)
        hum, whole = recurrent.mean((0, 2, 3), keepdim=True), (recurrent + heard).pow(2).mean()
        return {"hum": float(hum.pow(2).mean() / whole), "differs": float((recurrent - hum).pow(2).mean() / whole), "input": float(heard.pow(2).mean() / whole)}

    def dimmed(self, h, sound, like) -> tuple:
        """(h with the two bottom layers made smaller by one factor, the factor): in the next tick the input is as loud as with the state `like`."""
        fixed = sum(self.signals(h * 0, sound)).double()
        moving, wanted = sum(self.signals(h, sound)).double() - fixed, sum(self.signals(like, sound)).double().pow(2).mean()
        a, b, c = moving.pow(2).mean(), (moving * fixed).mean(), fixed.pow(2).mean() - wanted
        factor = float(((-b + (b * b - a * c).clamp_min(0).sqrt()) / a.clamp_min(1e-30)).clamp(0.0, 1.0))
        return entrance(h, h[:, :, :BOTTOM] * factor), factor


def one(model, x_np, y_np, device, keys, ticks: int = T4) -> dict:
    import torch

    with torch.no_grad():
        p, ear = notice.Player(model, device, ticks), Ear(model, x_np.shape[1], device)
        first, y, keys = p.sound(x_np), p.answers(y_np).roll(-1, 0), torch.as_tensor(keys, device=device)
        new, opened = first.roll(-1, 0), torch.as_tensor(x_np[:, 0] > 0.5, device=device)
        now, loud, parts = p.blank(first), {"asIs": [], "withoutHum": [], "exchanged": []}, []
        for t in range(1, ticks + 1):
            if t > ticks - WINDOW:
                h = now[0]
                for name, state in (("asIs", h), ("withoutHum", entrance(h, h[:, :, :BOTTOM] - hum_of(h))), ("exchanged", exchanged(h, keys[t - ticks + WINDOW - 1]))):
                    loud[name].append(ear.loudness(state, first))
                parts.append(ear.parts(h, first))
            now = model.tick(now[0], first, now[1])
        h, state = now
        low, hum = h[:, :, :BOTTOM], hum_of(h)
        only_hum = entrance(h, hum.expand_as(low))
        less, factor = ear.dimmed(h, new, only_hum)
        begins = {"blank": p.blank(first), "used": now, "cleared": (entrance(h, 0.0), state), "hum": (only_hum, state), "traces": (entrance(h, low - hum), state), "dimmed": (less, state)}
        view = lambda s: s[:, :, :BOTTOM].flatten(1, 2).permute(0, 2, 3, 1)
        middle = [view(h)[mask].mean(0) for mask in (opened, ~opened)]
        opened_new = opened.roll(-1, 0)
        changed, solved, course, read = opened != opened_new, {}, {}, {}
        for name in PLAYS:
            now, total, course[name] = begins[name], 0.0, {}
            for t in range(ticks + 1):  # the state after t ticks with the new maze
                if t in WATCH:
                    course[name][str(t)] = ear.loudness(now[0], new)
                if t == READ_AT * ticks // T4:
                    says_open = (view(now[0]) - middle[0]).pow(2).sum(-1) < (view(now[0]) - middle[1]).pow(2).sum(-1)
                    read[name] = float((says_open == opened_new)[changed].double().mean())
                if t > ticks - WINDOW:
                    total = total + torch.sigmoid(model.readout(now[0][:, :, -1])[:, 0])
                if t < ticks:
                    now = model.tick(now[0], new, now[1])
            right = ((total / WINDOW > 0.5) == y).flatten(1).all(1) & torch.isfinite(total).flatten(1).all(1)
            solved[name] = "".join("1" if r else "0" for r in right.tolist())
    return {"solved": solved, "loudness": {k: statistics.fmean(v) for k, v in loud.items()}, "parts": {k: statistics.fmean(d[k] for d in parts) for k in parts[0]}, "course": course, "readIn": read, "dimmedTo": factor}


def go(part: str, folder: Path, output: Path, device=None, count: int | None = None, ticks: int = T4) -> dict:
    """Every network of the part's groups. Prints progress only."""
    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, entries, sets = datetime.now(timezone.utc), time.monotonic(), [], build(count)
    keys = {name: draws(name, len(x), x.shape[-1] * x.shape[-2]) for name, (x, _) in sets.items()}
    with tempfile.TemporaryDirectory() as scratch:
        for group, study, run_dir in exchange.networks(folder, scratch, PARTS[part]):
            begin = time.monotonic()
            model, record, digest = heldout.load_model(run_dir, device)
            entry = {"group": group, "study": study, "run": run_dir.name, "variant": record["variant"], "seed": record["seed"], "modelSha256": digest}
            entry["sets"] = {k: one(model, x, y, device, keys[k], ticks) for k, (x, y) in sets.items()}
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
    return statistics.fmean(notice.share(s["solved"][play]) for s in e["sets"].values())


def loss(e: dict) -> float:
    return score(e, "blank") - score(e, "used")


def back(e: dict, play: str) -> float:
    return (score(e, play) - score(e, "used")) / loss(e)


def mean_of(e: dict, *path) -> float:
    def get(s):
        for key in path:
            s = s[key]
        return s
    return statistics.fmean(get(s) for s in e["sets"].values())


def share_of_gap(single: list, pool: list, seed: int = 0) -> dict:
    """1 - (gap of the mean log loudness without the hum) / (gap with it), with a 95% interval over networks."""
    table = [np.array([[math.log(mean_of(e, "loudness", k)) for e in group] for k in ("asIs", "withoutHum")]) for group in (single, pool)]
    ratio = lambda i, j: 1 - (table[1][1][j].mean(-1) - table[0][1][i].mean(-1)) / (table[1][0][j].mean(-1) - table[0][0][i].mean(-1))
    rng = np.random.default_rng(seed)
    many = ratio(rng.integers(0, len(single), (DRAWS, len(single))), rng.integers(0, len(pool), (DRAWS, len(pool))))
    low, high = (float(v) for v in np.quantile(many, (0.025, 0.975)))
    return {"share": float(ratio(np.arange(len(single)), np.arange(len(pool)))), "low": low, "high": high, "verdict": "most" if low > HALF else "part" if high < HALF else "open"}


def decide(folder: Path, pause: Path | None = None) -> dict:
    entries, known = [], {}
    for path in sorted(Path(folder).rglob("measures.json")):
        found = json.loads(path.read_text(encoding="utf-8"))
        count = found["countOverride"]
        known[count] = known.get(count) or fingerprints(count)
        if found["rule"] != DECISION_RULE or found["sets"] != known[count]:
            raise ValueError(f"{path}: other mazes or another rule")
        entries += found["entries"]
    names = [(e["study"], e["run"]) for e in entries]
    if len(set(names)) != len(names):
        raise ValueError("a network twice")
    return {"rule": DECISION_RULE, **words(entries, pause)}


def words(entries: list, pause: Path | None = None) -> dict:
    groups = {g: [e for e in entries if e["group"] == g] for g in GROUPS}
    if {g: len(v) for g, v in groups.items()} != GROUPS:
        return {"verdict": "incomplete", "networks": len(entries)}
    fresh = [e for e in groups["layernorm"] if e["seed"] not in reading.LOOKED]
    losing = [e for e in fresh if loss(e) >= MIN_LOSS]
    freed = [e for e in losing if back(e, "cleared") > HALF]
    table = {g: {"networks": len(v), "losing": sum(loss(e) >= MIN_LOSS for e in v), **{p: describe(score(e, p) for e in v) for p in PLAYS}, "loudness": {k: describe(mean_of(e, "loudness", k) for e in v) for k in ("asIs", "withoutHum", "exchanged")},
                 "parts": {k: describe(mean_of(e, "parts", k) for e in v) for k in ("hum", "differs", "input")}, "readIn": {p: describe(mean_of(e, "readIn", p) for e in v) for p in PLAYS},
                 "course": {p: {str(t): statistics.fmean(mean_of(e, "course", p, str(t)) for e in v) for t in WATCH} for p in PLAYS}} for g, v in groups.items()}
    out = {"fresh": len(fresh), "losing": len(losing), "freed": len(freed), "gap": share_of_gap(fresh, groups["territory"]), "table": table}
    if len(freed) < MIN_FREED:
        return {"verdict": "too-few", **out}
    shares = {p: describe(back(e, p) for e in freed) for p in PLAYS[2:]}
    up, down = {p: reading.above(d) for p, d in shares.items()}, {p: reading.below(d) for p, d in shares.items()}
    hum = [mean_of(e, "parts", "hum") for e in freed]
    alone = [back(e, "hum") for e in freed]
    kinds = reading.spearman(hum, alone)
    sorted_right = [(h > STRONG) == (b < HALF) for h, b in zip(hum, alone)]
    out |= {"verdict": "tells-them-apart" if kinds["r"] < 0 and kinds["p"] < ALPHA else "does-not-tell", "kinds": kinds,
            "traces": "they-suffice" if down["traces"] else "they-do-not" if up["traces"] else "unclear",
            "hum": "it-suffices" if down["hum"] else "unclear" if not up["hum"] else "louder-is-enough" if up["dimmed"] else "it-does-not",
            "restored": shares, "limit": {"right": sum(sorted_right), "of": len(sorted_right), "strong": sum(h > STRONG for h in hum), "blocked": sum(b < HALF for b in alone)},
            "loudnessAndHumAlone": reading.spearman([mean_of(e, "loudness", "asIs") for e in freed], alone), "restoredOverAll": {p: describe(back(e, p) for e in losing) for p in PLAYS[2:]}}
    if pause:  # descriptive: the same networks in the check of the pause, on other mazes
        before = {(e["study"], e["run"]): e for e in json.loads(Path(pause).read_text(encoding="utf-8"))["entries"]}
        pairs = [(mean_of(e, "parts", "hum"), (s(q, "blank") - s(q, "empty")) / (s(q, "blank") - s(q, "used"))) for s in (notice.score,) for e in fresh for q in (before[e["study"], e["run"]],) if s(q, "blank") - s(q, "used") >= MIN_LOSS]
        out["emptyField"] = reading.spearman(*zip(*pairs))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", required=True)
    p.add_argument("--part", choices=sorted(PARTS), required=True)
    p.add_argument("--packets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("decide")
    p.add_argument("folder", type=Path)
    p.add_argument("--pause", type=Path, help="measures.json of the check of the pause, for one descriptive number")
    args = parser.parse_args(argv)
    if args.command == "run":
        go(args.part, args.packets, args.output)
        return 0
    result = decide(args.folder, args.pause)
    (args.folder / "verdict.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("verdict", "traces", "hum") if k in result} | {"gap": result.get("gap", {}).get("verdict")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
