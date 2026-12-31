"""Listening time: for how long does a trained network need its input? No training.

    python -m nglattice.listening run --approved-t4 --part seen|new --packets <folder with the packets> --output <dir>/seen
    python -m nglattice.listening boards --approved-t4 --networks <folder with cell-0, quarter-0, ...> --output <dir>/boards
    python -m nglattice.listening decide <dir>                                    # writes verdict.json into it

Training reads the answer after T = 32 ticks. A network can use the maze all that time, or read it once and answer from memory. Here the maze is
taken away after k ticks, and a dull input, the mean over all mazes, enters in its place. The listening time is the number of ticks of the maze
after which half of what the network solves with the whole maze is solved. The rule was fixed before any of these runs (README, "Listening
time"). `decide` needs only numpy.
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

from . import exchange, heldout, pulse, reading, tasks
from .answers import session
from .tuning import describe

T, T4, WINDOW = 32, reading.CHANGE, reading.WINDOW
TICKS = (1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28)  # after so many ticks the maze is taken away
NEVER = 30.0  # the listening time of a network that still needs the maze after 28 ticks
MAZES = {"listen-short": (8_500_231, 5, 2, 24, 256)}  # seed, cells, shortest, longest, mazes: the paths of the training mazes
AFTER = {"listen-in": (8_500_232, 5, 2, 24, 128), "listen-long": (8_500_233, 5, 25, 48, 128)}  # what another maze before it costs
BOARDS = {"listen-boards": (8_500_234, 1, 8, 256)}  # seed, fewest rounds, most rounds, puzzles
BOARDS_AFTER = {"listen-boards-in": (8_500_235, 1, 8, 128), "listen-boards-long": (8_500_236, 9, 16, 128)}
OTHER = (pulse.TUNED, pulse.DAMPED, pulse.FAST)
PARTS = {"seen": {"layernorm": 60, "territory": 20, "astro": 35},  # the look has measured these, on 20 old mazes
         "new": {"layernorm-mi300x": 15, "progressive": 20, "astro-mi300x": 15, "onecell": 20, pulse.TUNED: 45, pulse.DAMPED: 15, pulse.FAST: 5}}
FULL, HALF = ("layernorm-mi300x", "progressive"), (*OTHER, "astro-mi300x")  # primary: what a next maze of full size costs, or of half size where the full one costs nothing
ARMS = ("cell", "quarter", "sixteenth")  # the board as large as usual, a quarter, a sixteenth
ABLE, TESTABLE, ALPHA, DRAWS, PERMUTATIONS = 0.5, 0.25, 0.01, 10_000, 100_000
DECISION_RULE = (
    "Listening time (predeclared 2026-12-31, after a look at 115 networks of three kinds on 20 old mazes). Trained networks only, no training. From a blank state a network gets a maze for k ticks and then a dull input, the mean input over all mazes of the set; "
    "k is 1, 2, 3, 4 or any even number up to 28. The answer is read at tick 32, where training read it. Listening time: the smallest number of ticks after which the share of solved mazes reaches half of what the network solves with the maze at every tick, on a straight line between the measured ticks; "
    "30 if it does not by tick 28. Networks that solve less than half of the mazes at tick 32 with the whole maze are left out. 256 fresh 5x5 mazes with paths of 2 to 24 grid steps. Lost share, as in the check of the rhythm, on 128 and 128 further mazes: 1 - (score after 4T ticks of another maze) / (score from a blank state), for "
    "networks that solve at least a quarter of these mazes from a blank state. "
    "Question 1 (primary), networks that the look has not measured: does a network that listens longer lose less? Four groups: 15 networks with LayerNorm per cell from another platform and 20 trained with the progressive loss, next maze at full size; the 65 networks with three other kinds of territorial astrocytes and 15 "
    "original ones from the other platform, next maze at half size. goes-with-it if the mean of the rank correlations between listening time and lost share within the four groups, weighted with the number of networks, is negative with p < 0.001 (100,000 permutations within the groups), does-not-go-with-it otherwise. "
    "Question 2, why astrocytes listen: of the 65 networks some swing and some have settled (their energy varies by less than 0.1 decades over the last 32 of 128 ticks). the-swing-keeps-them-listening if those that swing listen longer with p < 0.01 in a rank test, not-shown otherwise. "
    "Question 3, the lead of the astrocytes on a quiet maze: 35 original astrocytes and 20 networks with LayerNorm per 32 cells, which the look has measured, on fresh mazes. In a straight line for the lost share at half size with the kind of network and the listening time: explains-the-lead if the 95% interval of the kind (10,000 "
    "resamplings of networks) contains 0 and its size is less than a third of that without the listening time; part if only the second holds; does-not-explain-it otherwise; no-lead if without the listening time the kind makes no difference beyond its 95% interval. "
    "Question 4, sudoku: 20 networks each with LayerNorm per cell trained with the usual board, a quarter and a sixteenth of it; the board is taken away in the same way, 256 fresh puzzles that singles solve in at most 8 rounds. quieter-is-shorter if the networks with a sixteenth listen for a shorter time than those with the usual board with "
    "p < 0.01 in a rank test, not-shown otherwise. "
    "Everything else is descriptive. No number is read before all three parts have ended."
)


def build(sets: dict, count: int | None = None) -> dict:
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2] for name, (seed, cells, low, high, n) in sets.items()}


def puzzles(sets: dict, count: int | None = None, device="cpu") -> dict:
    from . import sudoku

    return {name: sudoku.make_puzzles(seed, count or n, device, low, high)[:2] for name, (seed, low, high, n) in sets.items()}


def fingerprints(count: int | None = None) -> dict:
    return {name: heldout.fingerprint(*arrays) for sets in (MAZES, AFTER) for name, arrays in build(sets, count).items()}


# ---------------------------------------------------------------------------------------------------------- GPU side

def listen(step, answer, begin, whole, dull, ticks: int = T, at=TICKS) -> dict:
    """{"whole": share solved with the input at every tick, "dull": [share solved if the input is taken away after each of `at` ticks]}. step(state, input) -> state; answer(state) -> share or list of shares."""
    kept, state = {}, begin
    for t in range(1, ticks + 1):
        state = step(state, whole)
        if t in at:
            kept[t] = state
    out = {"whole": answer(state), "dull": []}
    for k in at:
        state = kept.pop(k)
        for _ in range(ticks - k):
            state = step(state, dull)
        out["dull"].append(answer(state))
    return out


def listen_mazes(model, x_np, y_np, device, ticks: int = T, at=TICKS) -> dict:
    import torch

    with torch.no_grad():
        lattice = exchange.Lattice(model, x_np, y_np, device, T4)
        target, sound = torch.from_numpy(y_np).to(device) > 0.5, lattice.older
        dull = sound.mean(0, keepdim=True).expand_as(sound)

        def answer(state):
            logits = model.readout(state[0][:, :, -1])[:, 0]
            return float((((logits > 0) == target).flatten(1).all(1) & torch.isfinite(logits).flatten(1).all(1)).double().mean())

        return listen(lambda s, u: model.tick(s[0], u, s[1]), answer, (lattice.blank, lattice.blank_state), sound, dull, ticks, at)


def networks(folder: Path, scratch: str, part: str) -> list:
    """(group, study, run directory), from the packets of the reading check and of the rhythm."""
    wanted = PARTS[part]
    found = exchange.networks(folder, scratch, [g for g in wanted if g in reading.GROUPS])
    if part == "new":
        with zipfile.ZipFile(Path(folder) / "pulse-packet.zip") as bundle:
            if any(n.startswith("/") or ".." in n.split("/") for n in bundle.namelist()):
                raise ValueError("unexpected paths in the packet")
            bundle.extractall(Path(scratch) / "more")
        found += [(json.loads(p.read_text(encoding="utf-8"))["variant"], p.parent.parent.name, p.parent) for p in sorted(Path(scratch).glob("more/models/*/run-*/run.json"))]
    return sorted(found, key=lambda n: list(wanted).index(n[0]))


def go(part: str, folder: Path, output: Path, device=None, count: int | None = None, ticks: int = T4) -> dict:
    """Every network of the part. Prints progress only."""
    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, entries = datetime.now(timezone.utc), time.monotonic(), []
    short, after = build(MAZES, count)["listen-short"], build(AFTER, count)
    with tempfile.TemporaryDirectory() as scratch:
        for group, study, run_dir in networks(folder, scratch, part):
            begin = time.monotonic()
            model, record, digest = heldout.load_model(run_dir, device)
            entry = {"group": group, "study": study, "run": run_dir.name, "variant": record["variant"], "seed": record["seed"], "modelSha256": digest}
            entry |= {"listen": listen_mazes(model, *short, device), "sets": {k: pulse.swing_one(model, *v, device, ticks) for k, v in after.items()}}
            entries.append({**entry, "seconds": round(time.monotonic() - begin, 2)})
            if len(entries) % 10 == 0:
                print(part, len(entries), "networks", flush=True)
    return save(output, part, entries, fingerprints(count), clock, started, runtime, count, ticks)


def save(output: Path, part: str, entries: list, sets: dict, clock: float, started, runtime: dict, count, ticks: int) -> dict:
    result = {"part": part, "rule": DECISION_RULE, "entries": entries, "sets": sets, "countOverride": count, "ticks": ticks, "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    Path(output).mkdir(parents=True, exist_ok=False)
    (Path(output) / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def boards(folder: Path, output: Path, device=None, count: int | None = None, ticks: int = T4) -> dict:
    """The sudoku networks, ten side by side in every file. Prints progress only."""
    import torch

    from . import sudoku

    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, entries = datetime.now(timezone.utc), time.monotonic(), []
    short, after = puzzles(BOARDS, count, device)["listen-boards"], puzzles(BOARDS_AFTER, count, device)
    for arm in ARMS:
        for half in (0, 1):
            saved = torch.load(Path(folder) / f"{arm}-{half}" / "model-final.pt", map_location="cpu", weights_only=True)
            c = saved["config"]
            nets = sudoku.Networks(saved["seeds"], c["channels"], c["pool"], c["input_gain"], c["leak"])
            nets.load_state_dict(saved["state_dict"])
            nets = nets.to(device).eval()
            with torch.no_grad():
                x, y = (torch.as_tensor(v, device=device).expand(len(nets.seeds), -1, -1) for v in short)
                sound = nets.encode(x)
                found = listen(nets.tick, lambda h: (nets.read(h).argmax(-1) + 1 == y).all(-1).double().mean(1).tolist(), nets.blank(x.shape[1]), sound, sound.mean(1, keepdim=True).expand_as(sound))
                sets = {}
                for name, arrays in after.items():
                    solved = sudoku.change(nets, *(torch.as_tensor(v, device=device) for v in arrays), before=ticks, after=ticks)["solved"]
                    sets[name] = {"blank": solved["blank"].mean(1).tolist(), "used": solved["used"].mean(1).tolist()}
            for k, seed in enumerate(saved["seeds"]):
                entries.append({"arm": arm, "seed": int(seed), "listen": {"whole": found["whole"][k], "dull": [v[k] for v in found["dull"]]}, "sets": {n: {"scores": {"blank-1": s["blank"][k], "used-1": s["used"][k]}} for n, s in sets.items()}})
            print("sudoku", len(entries), "networks", flush=True)
    return save(output, "boards", entries, {name: sudoku.fingerprint(*v) for name, v in {"listen-boards": short, **after}.items()}, clock, started, runtime, count, ticks)


# ------------------------------------------------------------------------------------------------------ numpy only

def listening_time(e: dict) -> float:
    half, before = e["listen"]["whole"] / 2, (0, 0.0)
    for k, v in zip(TICKS, e["listen"]["dull"]):
        if v >= half:
            return before[0] + (k - before[0]) * max(half - before[1], 0.0) / max(v - before[1], 1e-9)
        before = (k, v)
    return NEVER


def able(e: dict) -> bool:
    return e["listen"]["whole"] >= ABLE


def score(e: dict, key: str) -> float:
    return statistics.fmean(s["scores"][key] for s in e["sets"].values())


def lost(e: dict, size: str) -> float:
    return 1 - score(e, f"used-{size}") / score(e, f"blank-{size}")


def testable(e: dict, size: str) -> bool:
    return able(e) and score(e, f"blank-{size}") >= TESTABLE


def ranks(values) -> np.ndarray:
    v = np.asarray(values, float)
    return np.array([(np.sum(v < x) + np.sum(v <= x) - 1) / 2 for x in v])


def standard(values) -> np.ndarray | None:
    r = ranks(values)
    return None if r.std() == 0 else (r - r.mean()) / r.std()


def within(groups: list, permutations: int | None = None) -> dict:
    """Mean of the rank correlations within the groups, weighted with their sizes. groups: [(name, x, y), ...]"""
    permutations = permutations or PERMUTATIONS
    use = [(name, standard(x), standard(y)) for name, x, y in groups]
    use = [(name, a, b) for name, a, b in use if a is not None and b is not None and len(a) > 3]
    total = sum(len(a) for _, a, _ in use)
    if not total:
        return {"r": None, "p": 1.0, "networks": 0, "groups": {}}
    r = sum(float(a @ b) for _, a, b in use) / total
    rng, drawn = np.random.default_rng(0), np.zeros(permutations)
    for _, a, b in use:
        order = np.argsort(rng.random((permutations, len(a))), axis=1)
        drawn += (a[order] @ b) / total
    return {"r": r, "p": float((1 + np.sum(np.abs(drawn) >= abs(r) - 1e-12)) / (permutations + 1)), "networks": total, "groups": {name: {"r": float(a @ b) / len(a), "networks": len(a)} for name, a, b in use}}


def rank_test(high, low) -> dict:
    """Does the first group have the larger ranks? Two-sided permutation p of the difference of the mean ranks."""
    r, n = ranks([*high, *low]), len(high)
    gap = float(r[:n].mean() - r[n:].mean())
    rng = np.random.default_rng(0)
    order = np.argsort(rng.random((PERMUTATIONS, len(r))), axis=1)
    drawn = r[order]
    gaps = drawn[:, :n].mean(1) - drawn[:, n:].mean(1)
    return {"gap": gap, "p": float((1 + np.sum(np.abs(gaps) >= abs(gap) - 1e-12)) / (PERMUTATIONS + 1))}


def line(columns: list, y: list) -> list:
    """[(coefficient, low, high), ...] of a straight line, without the constant; 95% intervals from resampled networks."""
    x, y, rng = np.column_stack([np.ones(len(y)), *columns]).astype(float), np.asarray(y, float), np.random.default_rng(0)
    fit = lambda i: np.linalg.lstsq(x[i], y[i], rcond=None)[0]
    many = np.array([fit(rng.integers(0, len(y), len(y))) for _ in range(DRAWS)])
    low, high = np.quantile(many, (0.025, 0.975), axis=0)
    return [(float(c), float(a), float(b)) for c, a, b in zip(fit(np.arange(len(y)))[1:], low[1:], high[1:])]


def spread(values) -> dict | None:
    values = list(values)
    return describe(values) if len(values) > 1 else None


def row(entries: list) -> dict:
    g = [e for e in entries if able(e)]
    out = {"networks": len(entries), "able": len(g), "listening": spread(map(listening_time, g)), "median": statistics.median(map(listening_time, g)) if g else None, "fromMemory": sum(listening_time(e) <= 12 for e in g)}
    for size in ("1", "0.5"):
        if g and f"blank-{size}" in next(iter(g[0]["sets"].values()))["scores"]:
            t = [e for e in g if testable(e, size)]
            out[size] = {"testable": len(t), "lost": spread(lost(e, size) for e in t), **({"r": within([("", [listening_time(e) for e in t], [lost(e, size) for e in t])], 1)["r"]} if len(t) > 3 else {})}
    return out


def settled(e: dict) -> bool:
    return e["sets"]["listen-in"]["swing"] < pulse.SETTLED


def verdict(entries: list, sudoku: list) -> dict:
    wanted = {**PARTS["seen"], **PARTS["new"]}
    groups = {g: [e for e in entries if e["group"] == g] for g in wanted}
    arms = {a: [e for e in sudoku if e["arm"] == a] for a in ARMS}
    if {g: len(v) for g, v in groups.items()} != wanted or any(len(v) != 20 for v in arms.values()):
        return {"verdict": "incomplete", "networks": {**{g: len(v) for g, v in groups.items()}, **{a: len(v) for a, v in arms.items()}}}
    primary = []
    for name, members, size in (("layernorm-mi300x", groups["layernorm-mi300x"], "1"), ("progressive", groups["progressive"], "1"), ("other", [e for g in OTHER for e in groups[g]], "0.5"), ("astro-mi300x", groups["astro-mi300x"], "0.5")):
        t = [e for e in members if testable(e, size)]
        primary.append((name, [listening_time(e) for e in t], [lost(e, size) for e in t]))
    first = within(primary)
    others = [e for g in OTHER for e in groups[g] if able(e)]
    calm, swinging = [listening_time(e) for e in others if settled(e)], [listening_time(e) for e in others if not settled(e)]
    swing = rank_test(swinging, calm) if min(len(calm), len(swinging)) > 3 else {"gap": None, "p": 1.0}
    both = [e for g in ("astro", "territory") for e in groups[g] if testable(e, "0.5")]
    kind, time_, y = [float(e["group"] == "astro") for e in both], [listening_time(e) for e in both], [lost(e, "0.5") for e in both]
    alone, together = line([kind], y), line([kind, time_], y)
    small = abs(together[0][0]) < abs(alone[0][0]) / 3
    lead = "no-lead" if alone[0][1] <= 0 <= alone[0][2] else "explains-the-lead" if small and together[0][1] <= 0 <= together[0][2] else "part" if small else "does-not-explain-it"
    a, b = ([listening_time(e) for e in arms[x] if able(e)] for x in ("cell", "sixteenth"))
    quiet = rank_test(a, b) if min(len(a), len(b)) > 3 else {"gap": None, "p": 1.0}
    return {"verdict": "goes-with-it" if first["r"] is not None and first["r"] < 0 and first["p"] < 0.001 else "does-not-go-with-it", **first,
            "swing": {"verdict": "the-swing-keeps-them-listening" if swing["gap"] is not None and swing["gap"] > 0 and swing["p"] < ALPHA else "not-shown", **swing, "swinging": spread(swinging), "settled": spread(calm)},
            "lead": {"verdict": lead, "networks": len(both), "kindAlone": alone[0], "kindWithTime": together[0], "perTick": together[1]},
            "sudoku": {"verdict": "quieter-is-shorter" if quiet["gap"] is not None and quiet["gap"] > 0 and quiet["p"] < ALPHA else "not-shown", **quiet}, "table": {**{g: row(v) for g, v in groups.items()}, **{f"sudoku-{a}": row(v) for a, v in arms.items()}}}


def decide(folder: Path) -> dict:
    entries, sudoku, known = [], [], {}
    for path in sorted(Path(folder).rglob("measures.json")):
        found = json.loads(path.read_text(encoding="utf-8"))
        if found["rule"] != DECISION_RULE:
            raise ValueError(f"{path}: another rule")
        if found["part"] == "boards":
            sudoku += found["entries"]
            continue
        count = found["countOverride"]
        known[count] = known.get(count) or fingerprints(count)
        if found["sets"] != known[count]:
            raise ValueError(f"{path}: other mazes")
        entries += found["entries"]
    names = [(e["group"], e["study"], e["run"]) for e in entries] + [(e["arm"], e["seed"]) for e in sudoku]
    if len(set(names)) != len(names):
        raise ValueError("a network twice")
    return {"rule": DECISION_RULE, **verdict(entries, sudoku)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p, q = commands.add_parser("run"), commands.add_parser("boards")
    p.add_argument("--part", choices=sorted(PARTS), required=True)
    p.add_argument("--packets", type=Path, required=True)
    q.add_argument("--networks", type=Path, required=True)
    for c in (p, q):
        c.add_argument("--approved-t4", action="store_true", required=True)
        c.add_argument("--output", type=Path, required=True)
    commands.add_parser("decide").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        go(args.part, args.packets, args.output)
        return 0
    if args.command == "boards":
        boards(args.networks, args.output)
        return 0
    result = decide(args.folder)
    (args.folder / "verdict.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"listening": result["verdict"], **{k: result.get(k, {}).get("verdict") for k in ("swing", "lead", "sudoku")}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
