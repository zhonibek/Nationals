"""Two ways to the next maze that need no training and no word that the problem has changed: a pause, and an input that is loud where it changes.

    python -m nglattice.notice pause  --approved-t4 --packets <folder with the reading check's packets> --output <dir>/pause
    python -m nglattice.notice change --approved-t4 --packets <folder with the reading check's packets> --output <dir>/change
    python -m nglattice.notice decide <dir>/pause                     # writes verdict.json into it; the same for <dir>/change

Clearing the bottom layers or making the whole new maze louder frees most of the networks that miss the next maze, but somebody has to
say when. A pause only needs time. An input that adapts, as the senses do, is loud by itself where something has changed. The rules were
fixed before any of these runs (README, "A pause, and an input that is loud where it changes"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import change, exchange, heldout, reading, tasks
from .answers import session
from .tuning import describe

T4, WINDOW, LOUD, LOUD_TICKS = reading.CHANGE, reading.WINDOW, reading.LOUD, reading.LOUD_TICKS
SETS = {"notice-in": (8_500_171, 5, 2, 24, 128), "notice-long": (8_500_172, 5, 25, 48, 128)}  # seed, cells, shortest, longest, mazes
MOVED, MOVED_SEED, MOVED_COUNT = "goal-2", 8_500_173, 128  # the change check's mazes whose goal was two cells away, on a fresh seed
PAUSES = (16, 32, 64, 128)  # ticks of an empty field between the two mazes; the last one is the primary
GAIN, TAU = 3.0, 16.0  # what has changed enters four times as large at first; the surplus sums to that of the loud maze (3 x 16 ticks)
LENGTH = 8  # mazes in a row
GROUPS = {"pause": ("layernorm", "territory"), "change": ("layernorm", "territory", "astro")}
SIZES = {"layernorm": 60, "territory": 20, "astro": 35}
MIN_LOSS, MIN_LOSING, HALF, HARM = 0.1, 10, 0.5, 0.05
COMMON = (
    "Trained networks only, no training. 5x5 mazes, 128 fresh ones with paths of 2 to 24 grid steps and 128 with 25 to 48. A network runs one maze for "
    "4T = 128 ticks, then the next one of its set for 128 more; its state is never cleared. Scores are the share of mazes with every cell right, averaged over the last 14 "
    "ticks, mean of the two sets. blank: the next maze from a blank state. used: the next maze right after the first. Restored share of a treatment: (its score - "
    "used) / (blank - used), over the networks with blank - used of at least 0.1. Primary: the 54 LayerNorm networks per cell trained on T4s that were not in "
    "the look of the reading check; too-few with fewer than 10 that lose at least 0.1. ")
RULES = {
    "pause": (
        "The pause (predeclared 2026-12-30, before any of its runs). " + COMMON +
        "Between the two mazes the network gets an empty field for 16, 32, 64 or 128 ticks: walls everywhere, no start and no goal. "
        "Question 1, does it forget by itself: forgets if the mean restored share after a pause of 128 ticks, as long as a whole problem, minus 2 s.e. is above "
        "one half; does-not-forget if plus 2 s.e. it is below; unclear otherwise. Question 2, what is in the way: the networks also get the empty field for "
        "128 ticks from a blank state, without any maze before, and then the maze (empty). Its share of the loss is (blank - empty) / (blank - used), over the "
        "same networks. any-activity if its mean minus 2 s.e. is above one half; the-old-maze if plus 2 s.e. it is below; unclear otherwise. Descriptive: the "
        "shorter pauses; the trace, that is the distance between the states of two different first mazes after the pause as a share of that before it, which is zero once "
        "nothing in the state tells the first mazes apart; the loudness on the empty field; the 20 networks per 32 cells."),
    "change": (
        "The loud change (predeclared 2026-12-30, before any of its runs). " + COMMON +
        "The input adapts: what enters is the maze plus 3 times its difference from a running mean of what entered before, and this mean follows with a time of "
        "16 ticks. So a maze that stays enters as it is, and the usual test is the same. When the maze changes, the change enters four times as large at first, "
        "only in the cells that have changed, and this fades. The surplus sums to that of the loud maze of the reading check, and nobody tells the input when the maze changes. wrong: the "
        "same surplus, of the same size and course, but from the first maze to a third one. Question 1: notices if the mean restored share of the adapting input minus 2 s.e. is "
        "above one half and that of wrong plus 2 s.e. below; jolt if both minus 2 s.e. are above; does-not-notice if that of the adapting input plus 2 s.e. is below; unclear otherwise. "
        "Question 2, eight mazes in a row, 128 ticks each: the restored share of the mean score on mazes 3 to 8, over the networks that lose at least 0.1 there; lasts if minus 2 "
        "s.e. it is above one half, fades if plus 2 s.e. below, unclear otherwise. Question 3, a small change, only the goal moves, by two cells, in 128 fresh mazes with "
        "paths of 25 to 48: restored share as above, over the networks that lose at least 0.1 there; small-too if minus 2 s.e. it is above one half, not-small if plus 2 s.e. below, unclear otherwise, too-few "
        "with fewer than 10 such networks. Question 4, harm: every one of the 115 networks (60 per cell, 20 per 32 cells, 35 original astrocytes) whose score on the next maze is lower with the "
        "adapting input than without it, by more than 0.05 beyond 2 s.e. over the mazes, is named. Descriptive: the loud maze of the reading check, and the two other groups."),
}


def build(count: int | None = None) -> dict:
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2] for name, (seed, cells, low, high, n) in SETS.items()}


def moved(count: int | None = None) -> dict:
    return change.build("5x5", count or MOVED_COUNT, MOVED_SEED)


def fingerprints(count: int | None = None) -> dict:
    return {**{name: heldout.fingerprint(*arrays) for name, arrays in build(count).items()}, "moved": change.fingerprint(moved(count))}


# ---------------------------------------------------------------------------------------------------------- GPU side

class Adapting:
    """What enters is `now` plus GAIN times its difference from a running mean. A maze that stays enters as it is."""

    def __init__(self, first, gain: float = GAIN, tau: float = TAU):
        self.mean, self.gain, self.tau = first, gain, tau

    def __call__(self, now):
        out = now + self.gain * (now - self.mean)
        self.mean = self.mean + (now - self.mean) / self.tau
        return out


class Player:
    """Runs one lattice and says which mazes it solves."""

    def __init__(self, model, device, ticks: int = T4):
        import torch

        self.torch, self.model, self.device, self.ticks = torch, model.eval(), device, ticks

    def sound(self, x_np):
        x = self.torch.as_tensor(x_np, dtype=self.torch.float32, device=self.device)
        encoded = self.model.encode(x).unsqueeze(2)
        return self.torch.cat([encoded, encoded.new_zeros(len(x), encoded.shape[1], self.model.config.depth - 1, *x.shape[-2:])], 2)

    def blank(self, sound):
        h = self.torch.zeros_like(sound)
        return h, self.model.astro.init_state(h) if self.model.astro is not None else None

    def run(self, begin: tuple, heard, y=None, ticks: int | None = None):
        """(state, solved) after `ticks` ticks; heard(t) enters at tick t = 1, 2, ... With `y` the answers are read over the last 14 ticks, as '0110...'."""
        (h, state), ticks, total = begin, self.ticks if ticks is None else ticks, 0.0
        for t in range(1, ticks + 1):
            h, state = self.model.tick(h, heard(t), state)
            if y is not None and t > ticks - WINDOW:
                total = total + self.torch.sigmoid(self.model.readout(h[:, :, -1])[:, 0])
        if y is None:
            return (h, state), None
        right = ((total / WINDOW > 0.5) == y).flatten(1).all(1) & self.torch.isfinite(total).flatten(1).all(1)
        return (h, state), "".join("1" if r else "0" for r in right.tolist())

    def answers(self, y_np):
        return self.torch.as_tensor(y_np, device=self.device) > 0.5


def apart(h) -> float:
    """Mean distance between the states of neighbouring mazes of the set."""
    return float((h - h.roll(-1, 0)).flatten(1).norm(dim=1).mean())


def pause_one(model, x_np, y_np, device, ticks: int = T4, pauses=PAUSES) -> dict:
    import torch

    with torch.no_grad():
        p = Player(model, device, ticks)
        first, y = p.sound(x_np), p.answers(y_np).roll(-1, 0)
        then, empty = first.roll(-1, 0), p.sound(np.zeros_like(x_np))
        solved = {"blank": p.run(p.blank(first), lambda t: then, y)[1]}
        now, _ = p.run(p.blank(first), lambda t: first)
        solved["used"], before, trace, done = p.run(now, lambda t: then, y)[1], apart(now[0]), {}, 0
        for length in pauses:
            now, _ = p.run(now, lambda t: empty, ticks=length - done)
            done, trace[str(length)] = length, apart(now[0]) / max(before, 1e-12)
            solved[f"pause-{length}"] = p.run(now, lambda t: then, y)[1]
        still, squares = p.blank(first), []
        for t in range(1, ticks + 1):  # nothing but the empty field, from a blank state
            if t > ticks - WINDOW:
                squares.append(exchange.Lattice.centred(sum(model.drive(still[0], empty))[:, :, 0], 1).pow(2).mean())
            still = model.tick(still[0], empty, still[1])
        solved["empty"] = p.run(still, lambda t: then, y)[1]
        lattice = exchange.Lattice(model, x_np[:2], y_np[:2], device, ticks)
        return {"solved": solved, "trace": trace, "loudnessEmpty": float((lattice.step / torch.stack(squares).sqrt()).mean())}


def change_one(model, x_np, y_np, device, whole: bool, ticks: int = T4, length: int = LENGTH) -> dict:
    """`whole`: also the controls and the eight mazes in a row."""
    import torch

    with torch.no_grad():
        p = Player(model, device, ticks)
        first, y = p.sound(x_np), p.answers(y_np)
        at = lambda place: first.roll(-place, 0)
        solved = {"blank": p.run(p.blank(first), lambda t: at(1), y.roll(-1, 0))[1]}
        start, _ = p.run(p.blank(first), lambda t: first)
        for name, adapting in (("plain", None), ("adapting", Adapting(first))):
            now = start
            for place in range(1, length if whole else 2):
                here = at(place)
                now, solved[f"{name}-{place + 1}"] = p.run(now, (lambda t: here) if adapting is None else (lambda t: adapting(here)), y.roll(-place, 0))
        if whole:
            fade, new, false = 1.0 - 1.0 / TAU, at(1), at(2) - first
            solved["wrong"] = p.run(start, lambda t: new + GAIN * fade ** (t - 1) * false, y.roll(-1, 0))[1]
            solved["loud"] = p.run(start, lambda t: new * LOUD if t <= LOUD_TICKS else new, y.roll(-1, 0))[1]
        return {"solved": solved}


def moved_one(model, problems: dict, device, ticks: int = T4) -> dict:
    import torch

    with torch.no_grad():
        p = Player(model, device, ticks)
        old, new, y = p.sound(problems["old"][MOVED][0]), p.sound(problems["x"]), p.answers(problems["y"])
        start, _ = p.run(p.blank(old), lambda t: old)
        adapting = Adapting(old)
        return {"solved": {"blank": p.run(p.blank(new), lambda t: new, y)[1], "plain-2": p.run(start, lambda t: new, y)[1], "adapting-2": p.run(start, lambda t: adapting(new), y)[1]}}


def go(part: str, folder: Path, output: Path, device=None, count: int | None = None, limit: int | None = None, ticks: int = T4) -> dict:
    """Every network of the part's groups. Prints progress only."""
    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, entries, sets = datetime.now(timezone.utc), time.monotonic(), [], build(count)
    problems = moved(count) if part == "change" else None
    with tempfile.TemporaryDirectory() as scratch:
        todo = exchange.networks(folder, scratch, GROUPS[part])
        for group, study, run_dir in sorted(todo, key=lambda n: GROUPS[part].index(n[0]))[:limit]:
            begin = time.monotonic()
            model, record, digest = heldout.load_model(run_dir, device)
            entry = {"group": group, "study": study, "run": run_dir.name, "variant": record["variant"], "seed": record["seed"], "modelSha256": digest}
            if part == "pause":
                entry["sets"] = {k: pause_one(model, x, y, device, ticks, tuple(q * ticks // T4 for q in PAUSES)) for k, (x, y) in sets.items()}
            else:
                entry["sets"] = {k: change_one(model, x, y, device, group == "layernorm", ticks) for k, (x, y) in sets.items()}
                entry["moved"] = moved_one(model, problems, device, ticks)
            entries.append({**entry, "seconds": round(time.monotonic() - begin, 2)})
            if len(entries) % 10 == 0:
                print(part, len(entries), "networks,", round((time.monotonic() - clock) / 60, 1), "min", flush=True)
    result = {"part": part, "rule": RULES[part], "entries": entries, "sets": fingerprints(count), "countOverride": count, "ticks": ticks, "started": started.isoformat(),
              "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    Path(output).mkdir(parents=True, exist_ok=False)
    (Path(output) / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    print(part, "ended,", len(entries), "networks,", round(result["seconds"] / 60, 1), "min", flush=True)
    return result


# ------------------------------------------------------------------------------------------------------ numpy only

def share(solved: str) -> float:
    return solved.count("1") / len(solved)


def score(e: dict, treatment: str) -> float:
    return statistics.fmean(share(s["solved"][treatment]) for s in e["sets"].values())


def late(e: dict, kind: str) -> float:
    """Mean score on mazes 3 to 8 of the row."""
    return statistics.fmean(score(e, f"{kind}-{place}") for place in range(3, LENGTH + 1))


def restored(entries: list, treated, used, blank) -> dict | None:
    """Mean restored share over the networks that lose at least 0.1."""
    return describe((treated(e) - used(e)) / (blank(e) - used(e)) for e in entries if blank(e) - used(e) >= MIN_LOSS)


def word(d: dict | None, above: str, below: str) -> str:
    if d is None or d["n"] < MIN_LOSING:
        return "too-few"
    return above if d["mean"] - 2 * d["se"] > HALF else below if d["mean"] + 2 * d["se"] < HALF else "unclear"


def harmed(e: dict) -> dict | None:
    """Named if the next maze is solved less often with the adapting input, by more than 0.05 beyond 2 s.e. over the mazes."""
    d = np.concatenate([np.array([int(a) - int(b) for a, b in zip(s["solved"]["plain-2"], s["solved"]["adapting-2"])], dtype=float) for s in e["sets"].values()])
    mean, se = float(d.mean()), float(d.std(ddof=1) / len(d) ** 0.5)
    return {"network": f"{e['group']} {e['seed']}", "worse": mean, "se": se} if mean - 2 * se > HARM else None


def complete(entries: list, part: str) -> bool:
    return all(sum(e["group"] == g for e in entries) == SIZES[g] for g in GROUPS[part])


def pause_part(entries: list) -> dict:
    if not complete(entries, "pause"):
        return {"verdict": "incomplete", "networks": len(entries)}
    fresh = [e for e in entries if e["group"] == "layernorm" and e["seed"] not in reading.LOOKED]
    of = lambda t: (lambda e: score(e, t))
    after = {str(p): restored(fresh, of(f"pause-{p}"), of("used"), of("blank")) for p in PAUSES}
    alone = describe((score(e, "blank") - score(e, "empty")) / (score(e, "blank") - score(e, "used")) for e in fresh if score(e, "blank") - score(e, "used") >= MIN_LOSS)
    forgets, way = word(after[str(PAUSES[-1])], "forgets", "does-not-forget"), word(alone, "any-activity", "the-old-maze")
    groups = {g: [e for e in entries if e["group"] == g] for g in GROUPS["pause"]}
    return {"verdict": forgets, "way": way, "fresh": len(fresh), "losing": 0 if alone is None else alone["n"], "restored": after, "alone": alone,
            "table": {g: {t: describe(score(e, t) for e in v) for t in ("blank", "used", *(f"pause-{p}" for p in PAUSES), "empty")} for g, v in groups.items()},
            "trace": {g: {str(p): describe(statistics.fmean(s["trace"][str(p)] for s in e["sets"].values()) for e in v) for p in PAUSES} for g, v in groups.items()},
            "loudnessEmpty": {g: describe(statistics.fmean(s["loudnessEmpty"] for s in e["sets"].values()) for e in v) for g, v in groups.items()}}


def change_part(entries: list) -> dict:
    if not complete(entries, "change"):
        return {"verdict": "incomplete", "networks": len(entries)}
    fresh = [e for e in entries if e["group"] == "layernorm" and e["seed"] not in reading.LOOKED]
    of, small = (lambda t: (lambda e: score(e, t))), (lambda t: (lambda e: share(e["moved"]["solved"][t])))
    back = {t: restored(fresh, of(t), of("plain-2"), of("blank")) for t in ("adapting-2", "wrong", "loud")}
    row = restored(fresh, lambda e: late(e, "adapting"), lambda e: late(e, "plain"), of("blank"))
    goal = restored(fresh, small("adapting-2"), small("plain-2"), small("blank"))
    new, false = back["adapting-2"], back["wrong"]
    if new is None or new["n"] < MIN_LOSING:
        verdict = "too-few"
    elif new["mean"] - 2 * new["se"] > HALF:
        verdict = "notices" if false["mean"] + 2 * false["se"] < HALF else "jolt" if false["mean"] - 2 * false["se"] > HALF else "unclear"
    else:
        verdict = "does-not-notice" if new["mean"] + 2 * new["se"] < HALF else "unclear"
    groups = {g: [e for e in entries if e["group"] == g] for g in GROUPS["change"]}
    return {"verdict": verdict, "row": word(row, "lasts", "fades"), "small": word(goal, "small-too", "not-small"), "harmed": [h for h in map(harmed, entries) if h],
            "fresh": len(fresh), "restored": {**back, "row": row, "small": goal},
            "table": {g: {t: describe(score(e, t) for e in v) for t in ("blank", "plain-2", "adapting-2")} for g, v in groups.items()},
            "places": {kind: {str(p): describe(score(e, f"{kind}-{p}") for e in groups["layernorm"]) for p in range(2, LENGTH + 1)} for kind in ("plain", "adapting")},
            "moved": {g: {t: describe(share(e["moved"]["solved"][t]) for e in v) for t in ("blank", "plain-2", "adapting-2")} for g, v in groups.items()}}


def decide(folder: Path) -> dict:
    found = json.loads((Path(folder) / "measures.json").read_text(encoding="utf-8"))
    if found["rule"] != RULES[found["part"]] or found["sets"] != fingerprints(found["countOverride"]):
        raise ValueError(f"{folder}: other mazes or another rule")
    names = [(e["study"], e["run"]) for e in found["entries"]]
    if len(set(names)) != len(names):
        raise ValueError("a network twice")
    return {"part": found["part"], "rule": found["rule"], **(pause_part if found["part"] == "pause" else change_part)(found["entries"])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for part in RULES:
        p = commands.add_parser(part)
        p.add_argument("--approved-t4", action="store_true", required=True)
        p.add_argument("--packets", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    commands.add_parser("decide").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command != "decide":
        go(args.command, args.packets, args.output)
        return 0
    result = decide(args.folder)
    (args.folder / "verdict.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("part", "verdict", "way", "row", "small") if k in result}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
