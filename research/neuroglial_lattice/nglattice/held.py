"""A held regulator: do the astrocytes protect their networks by what they do, or is it in the networks? No training.

    python -m nglattice.held run --approved-t4 --part pool --packets <folder with the reading check's packets> --output <dir>/pool
    python -m nglattice.held run --approved-t4 --part cell --packets <folder with the reading check's packets> --output <dir>/cell
    python -m nglattice.held decide <dir>                                        # writes verdict.json into it

Networks with the original astrocytes take even a quiet next maze, networks with LayerNorm over the same territory do not. The activity of the
first swings, and their gain can answer to a change. Here every regulator is held: the gain of the astrocytes, or the mean and the variance of
LayerNorm, stays at its mean over all mazes and the last cycle. The weights are the same, the swing dies down, and nothing can answer any
more. The rule was fixed before any of these runs (README, "A held regulator"). `decide` needs only numpy.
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

from . import exchange, heldout, reading, tasks
from .answers import session
from .tuning import describe

T4, WINDOW, TAIL, HOLD = reading.CHANGE, reading.WINDOW, 32, 256  # HOLD: held ticks with the first maze before the change
SETS = {"held-in": (8_500_201, 5, 2, 24, 256), "held-long": (8_500_202, 5, 25, 48, 256)}  # seed, cells, shortest, longest, mazes
PARTS = {"pool": {"astro": 35, "territory": 20, "astro-mi300x": 15}, "cell": {"layernorm": 60}}
SIZES = (1.0, 0.5)
LOOKED = reading.LOOKED | {9_530_001, 9_530_004, 9_530_005, 9_530_006, 9_530_007, 9_530_010, 9_550_002, 9_550_005, 9_550_006}
ABLE, MIN_ABLE, KEEPS, CALM = 0.25, 10, 0.1, 0.5
DECISION_RULE = (
    "A held regulator (predeclared 2026-12-31, after looks at 14 networks of earlier looks on a few old mazes). Trained networks only, no training, 512 fresh 5x5 mazes, 256 with paths of 2 to 24 grid "
    "steps and 256 with 25 to 48. Part pool: 35 networks with the original astrocyte, 20 with LayerNorm per 32 cells, the same territory, and 15 with the original astrocyte trained on another platform. A network runs "
    "a maze for 4T = 128 ticks. Then its regulator is held: the gain of the astrocytes, or the mean and the variance of LayerNorm, stays at its mean over all mazes of the set and the last 14 ticks, one value for "
    "every territory (and channel), the same for all mazes. The first maze goes on for 256 held ticks, so that the swing can die down. Then the next maze of the set comes for 128 ticks, "
    "at full size or at half, with the regulator still held. The same mazes from a blank state with the same held values are the reference. For comparison the same without holding. Scores are the share of "
    "mazes with every cell right, averaged over the last 14 ticks, mean of the two sets. Lost share: 1 - (score after the first maze) / (score from a blank state), over networks that solve at least a quarter "
    "of the mazes of this size from a blank state. Networks of the looks do not count, which leaves 29 with the original astrocyte and 17 with LayerNorm per 32 cells. "
    "Question 1 (primary), half size, the original astrocytes held: takes-it-held if the mean lost share plus 2 s.e. is below 0.1, loses-it if minus 2 s.e. it is above 0.1, unclear otherwise, cannot-tell with fewer than 10 such "
    "networks; control-fails if the networks with LayerNorm per 32 cells, not held, do not lose more than 0.1 beyond 2 s.e. "
    "Question 2, the swing: the same words over those of them whose energy varies by less than 0.5 decades over the last 32 held ticks before the change. "
    "Question 3, both kinds held and half size: in-the-network if LayerNorm per 32 cells loses more than the original astrocytes by more than 2 pooled s.e., not-shown otherwise, cannot-tell with fewer than 8 networks of one kind. "
    "Part cell, question 4: 60 networks with LayerNorm per cell run the first maze and are then held for 128 ticks with the same maze. Over the 54 not in the look that solve at least half of the mazes before: "
    "cannot-be-held if at least three quarters of them keep less than half of this score, can-be-held if at most one quarter does, mixed otherwise. "
    "Everything else is descriptive. No number is read before both parts have ended."
)


def build(count: int | None = None) -> dict:
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2] for name, (seed, cells, low, high, n) in SETS.items()}


def fingerprints(count: int | None = None) -> dict:
    return {name: heldout.fingerprint(*arrays) for name, arrays in build(count).items()}


# ---------------------------------------------------------------------------------------------------------- GPU side

class Holder:
    """A lattice whose regulator can be read and held."""

    def __init__(self, model):
        self.model, self.norm, self.astro = model, model.norm, model.astro

    def read(self, pre, state) -> tuple:
        """What the regulator did in a tick with the drive `pre` and the astrocyte state after it: the log gain, or the mean and the variance."""
        import torch.nn.functional as F

        if self.astro is not None:
            return (self.astro.gain(state, pre.shape[2:]).clamp_min(1e-12).log(),)
        if not hasattr(self.norm, "territory"):
            return pre.mean(1, keepdim=True), pre.var(1, keepdim=True, unbiased=False)
        pool = lambda v: F.interpolate(F.avg_pool3d(v.mean(1, keepdim=True), self.norm.territory, self.norm.territory), size=pre.shape[2:], mode="nearest")
        mean = pool(pre)
        return mean, pool((pre - mean).pow(2))

    def mean(self, seen: list) -> tuple:
        """One value for all mazes: the mean over the mazes and the ticks in `seen`."""
        import torch

        values = tuple(torch.stack([v[k] for v in seen]).mean((0, 1))[None] for k in range(len(seen[0])))
        return (values[0].exp(),) if self.astro is not None else values

    def tick(self, h, sound, held: tuple):
        import torch
        import torch.nn.functional as F

        pre, lam = self.model.neighbours(h) + sound, self.model.config.leak
        out = pre * held[0] if self.astro is not None else (pre - held[0]) * torch.rsqrt(held[1] + self.norm.eps) * self.norm.weight + self.norm.bias
        return (1.0 - lam) * h + lam * F.relu(out)


def play(lattice, holder, h, state, sound, target, ticks: int, held: tuple | None = None) -> tuple:
    """(final state, share of mazes solved at the end, swing over the last 32 ticks in decades of energy)."""
    import torch

    total, energy, model = 0.0, [], lattice.model
    for t in range(1, ticks + 1):
        if held is None:
            h, state = model.tick(h, sound, state)
        else:
            h = holder.tick(h, sound, held)
        if t > ticks - TAIL:
            energy.append(float(h.pow(2).mean()))
        if t > ticks - WINDOW:
            total = total + torch.sigmoid(model.readout(h[:, :, -1])[:, 0])
    finite = torch.isfinite(total).flatten(1).all(1)
    solved = float((((total / WINDOW > 0.5) == target).flatten(1).all(1) & finite).double().mean())
    good = all(math.isfinite(e) and e > 0 for e in energy)
    return h, solved, math.log10(max(energy) / min(energy)) if good else None


def one(model, x, y, device, part: str, ticks: int = T4, hold: int = HOLD) -> dict:
    import torch

    with torch.no_grad():
        lattice, holder, seen, energy = exchange.Lattice(model, x, y, device, ticks), Holder(model), [], []
        old = torch.from_numpy(y).to(device) > 0.5
        h, state, total = lattice.blank, lattice.blank_state, 0.0
        for t in range(1, ticks + 1):
            pre = model.neighbours(h) + lattice.older
            h, state = model.tick(h, lattice.older, state)
            if t > ticks - TAIL:
                energy.append(float(h.pow(2).mean()))
            if t > ticks - WINDOW:
                seen.append(holder.read(pre, state))
                total = total + torch.sigmoid(model.readout(h[:, :, -1])[:, 0])
        held = holder.mean(seen)
        out = {"before": float(((total / WINDOW > 0.5) == old).flatten(1).all(1).double().mean()), "swing": math.log10(max(energy) / max(min(energy), 1e-30))}
        if part == "cell":
            _, out["stays"], out["heldSwing"] = play(lattice, holder, h, state, lattice.older, old, ticks, held)
            return out
        calm, out["stays"], out["heldSwing"] = play(lattice, holder, h, state, lattice.older, old, hold, held)
        blank, new = lattice.blank, lattice.y_new
        out["scores"] = {}
        for size in SIZES:
            sound = lattice.newer * size
            out["scores"] |= {f"blank-{size:g}": play(lattice, holder, blank, lattice.blank_state, sound, new, ticks)[1], f"used-{size:g}": play(lattice, holder, h, state, sound, new, ticks)[1],
                              f"held-blank-{size:g}": play(lattice, holder, blank, None, sound, new, ticks, held)[1], f"held-used-{size:g}": play(lattice, holder, calm, None, sound, new, ticks, held)[1]}
        return out


def go(part: str, folder: Path, output: Path, device=None, count: int | None = None, ticks: int = T4, hold: int = HOLD) -> dict:
    """Every network of the part. Prints progress only."""
    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, entries, sets = datetime.now(timezone.utc), time.monotonic(), [], build(count)
    with tempfile.TemporaryDirectory() as scratch:
        for group, study, run_dir in sorted(exchange.networks(folder, scratch, PARTS[part]), key=lambda n: list(PARTS[part]).index(n[0])):
            begin = time.monotonic()
            model, record, digest = heldout.load_model(run_dir, device)
            entry = {"group": group, "study": study, "run": run_dir.name, "variant": record["variant"], "seed": record["seed"], "modelSha256": digest}
            entry["sets"] = {k: one(model, x, y, device, part, ticks, hold) for k, (x, y) in sets.items()}
            entries.append({**entry, "seconds": round(time.monotonic() - begin, 2)})
            if len(entries) % 10 == 0:
                print(part, len(entries), "networks", flush=True)
    result = {"part": part, "rule": DECISION_RULE, "entries": entries, "sets": fingerprints(count), "countOverride": count, "ticks": ticks, "hold": hold, "started": started.isoformat(),
              "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    Path(output).mkdir(parents=True, exist_ok=False)
    (Path(output) / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    print(part, "ended,", len(entries), "networks,", round(result["seconds"] / 60, 1), "min", flush=True)
    return result


# ------------------------------------------------------------------------------------------------------ numpy only

def value(e: dict, key: str) -> float:
    return statistics.fmean(s["scores"][key] for s in e["sets"].values())


def lost(e: dict, size: float = 0.5, held: bool = True) -> float:
    way = "held-" if held else ""
    return 1 - value(e, f"{way}used-{size:g}") / value(e, f"{way}blank-{size:g}")


def able(entries: list, size: float = 0.5, held: bool = True) -> list:
    return [e for e in entries if value(e, f"{'held-' if held else ''}blank-{size:g}") >= ABLE]


def calm(e: dict) -> bool:
    return all(s["heldSwing"] is not None and s["heldSwing"] < CALM for s in e["sets"].values())


def word(entries: list) -> dict:
    d = describe(map(lost, entries)) if len(entries) > 1 else None
    if len(entries) < MIN_ABLE:
        return {"verdict": "cannot-tell", "lost": d}
    return {"verdict": "takes-it-held" if d["mean"] + 2 * d["se"] < KEEPS else "loses-it" if d["mean"] - 2 * d["se"] > KEEPS else "unclear", "lost": d}


def row(entries: list) -> dict:
    """Descriptive: one group."""
    out = {"networks": len(entries), "swing": describe(statistics.fmean(s["swing"] for s in e["sets"].values()) for e in entries), "calm": sum(map(calm, entries)),
           "before": describe(statistics.fmean(s["before"] for s in e["sets"].values()) for e in entries), "stays": describe(statistics.fmean(s["stays"] for s in e["sets"].values()) for e in entries)}
    known = [statistics.fmean(s["heldSwing"] for s in e["sets"].values()) for e in entries if all(s["heldSwing"] is not None for s in e["sets"].values())]
    out["heldSwing"] = describe(known) if len(known) > 1 else None
    for held in (False, True):
        for size in SIZES:
            g, name = able(entries, size, held), f"{'held-' if held else ''}{size:g}"
            out[name] = {"able": len(g), "lost": describe(lost(e, size, held) for e in g) if len(g) > 1 else None,
                         **{k: describe(value(e, f"{'held-' if held else ''}{k}-{size:g}") for e in entries) for k in ("blank", "used")}}
    return out


def pool_part(entries: list) -> dict:
    groups = {g: [e for e in entries if e["group"] == g] for g in PARTS["pool"]}
    if {g: len(v) for g, v in groups.items()} != PARTS["pool"]:
        return {"verdict": "incomplete", "networks": len(entries)}
    fresh = {g: [e for e in v if e["seed"] not in LOOKED] for g, v in groups.items()}
    table = {"fresh": {g: len(v) for g, v in fresh.items()}, "table": {g: row(v) for g, v in fresh.items()}}
    astro, pool = able(fresh["astro"]), able(fresh["territory"])
    first, quiet = word(astro), word([e for e in astro if calm(e)])
    usual = able(fresh["territory"], held=False)
    control = describe(lost(e, held=False) for e in usual) if len(usual) > 1 else None
    if control is None or control["mean"] - 2 * control["se"] <= KEEPS:
        first = {**first, "verdict": "control-fails"}
    out = {**first, "swing": quiet, "calmed": sum(map(calm, astro)), "able": len(astro), "control": control, "platform": word(able(fresh["astro-mi300x"])), **table}
    if min(len(astro), len(pool)) < 8:
        return {**out, "contrast": {"verdict": "cannot-tell"}}
    a, b = describe(map(lost, astro)), describe(map(lost, pool))
    more, pooled = b["mean"] - a["mean"], math.hypot(a["se"], b["se"])
    return {**out, "contrast": {"verdict": "in-the-network" if more > 2 * pooled else "not-shown", "difference": more, "pooledSe": pooled, "territory": b}}


def cell_part(entries: list) -> dict:
    if len(entries) != PARTS["cell"]["layernorm"]:
        return {"verdict": "incomplete", "networks": len(entries)}
    mean = lambda e, k: statistics.fmean(s[k] for s in e["sets"].values())
    good = [e for e in entries if e["seed"] not in LOOKED and mean(e, "before") >= 0.5]
    broken = sum(mean(e, "stays") < mean(e, "before") / 2 for e in good)
    grown = sum(any(s["heldSwing"] is None or s["heldSwing"] > 1 for s in e["sets"].values()) for e in good)
    return {"verdict": "cannot-be-held" if 4 * broken >= 3 * len(good) else "can-be-held" if 4 * broken <= len(good) else "mixed", "networks": len(good), "broken": broken, "grown": grown,
            "before": describe(mean(e, "before") for e in good), "stays": describe(mean(e, "stays") for e in good)}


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
    return {"rule": DECISION_RULE, "pool": pool_part(parts["pool"]), "cell": cell_part(parts["cell"])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", required=True)
    p.add_argument("--part", choices=sorted(PARTS), required=True)
    p.add_argument("--packets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    commands.add_parser("decide").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        go(args.part, args.packets, args.output)
        return 0
    result = decide(args.folder)
    (args.folder / "verdict.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pool = result["pool"]
    print(json.dumps({"held": pool["verdict"], "swing": pool.get("swing", {}).get("verdict"), "contrast": pool.get("contrast", {}).get("verdict"), "platform": pool.get("platform", {}).get("verdict"), "cell": result["cell"]["verdict"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
