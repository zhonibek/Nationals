"""The change check: after a change, does the cost of the new answer follow the change or the problem? Evaluation only.

    python -m nglattice.change pack --part main|rest --output packet.zip --commit <hash>
    python -m nglattice.change run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.change decide <main dir> <rest dir>                        # writes change.json into the first

Every target problem is solved several times: from a zero state, and from the state the network is left in after an older
problem that differs from the target by a known number of answer cells. The target is the same each time, so only the
starting point differs. The cost is the number of ticks until the answer is a valid route. A perfect maze has one simple
route from start to goal, so a valid route is the solution, and a user can check it without knowing the solution.
The rule below was fixed before any of these evaluations and after an exploratory look at 12 of the models (README,
"Change check"). `pack` and `decide` need only numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, readout, rhythm, swap, tasks
from .confirm import criterion_means
from .tuning import describe

FAMILY = "change-2026-12-24"
TICKS = 32  # T of the 5x5 recipe
# name: (seed, cells, shortest path, longest path, problems, ticks before and at most after the change, old problems)
SETS = {
    "5x5": (8_500_101, 5, 25, 48, 128, 128, ("goal-0", "goal-2", "goal-4", "goal-8", "goal-16", "door", "other")),
    "9x9": (8_500_102, 9, 49, 96, 64, 256, ("goal-2", "goal-4", "goal-8", "goal-16", "goal-32", "door", "other")),
    "13x13": (8_500_103, 13, 97, 144, 48, 256, ("goal-4", "goal-32")),
}
SMALL = "goal-4"  # the goal was two rooms away
PATIENCE = TICKS  # the policy goes on for this many ticks and then starts again from zero
HALF, FLAT = 0.5, 1.5
CANDIDATE, REFERENCE, TUNED, SEEN_SEEDS = swap.CANDIDATE, swap.REFERENCE, swap.TUNED, swap.SEEN_SEEDS
DECISION_RULE = (
    "Change check (predeclared 2026-12-24): trained models only, no training, fresh problems (family "
    "change-2026-12-24). A target problem is a maze, a start and a goal; paths of 25-48 cells in 5x5 mazes, 49-96 in "
    "9x9, 97-144 in 13x13. Each target is solved from a zero state and from the state left by an older problem that ran "
    "for 128 (5x5) or 256 ticks. Older problems: goal-d, the goal of the same maze was another room d cells away along "
    "the maze, so d cells of the answer change; door, one passage of the target's path was closed and another was open, "
    "chosen for the smallest change of the answer; other, the next maze of the set. Cost = ticks after the change until "
    "the answer, read at one tick, is the valid route; a problem not solved within 128 or 256 ticks costs that many. "
    "Per model, costs are means over the problems. Models looked at before (12) are left out of questions 1 to 4. "
    "Question 1 (primary), the 14 fresh original astrocytes: cheaper if cost(goal-4)/cost(zero) in 9x9 mazes, mean plus "
    "2 s.e., is below 0.5; flat if cost(goal-4) in 13x13 mazes over cost(goal-4) in 5x5 mazes, mean plus 2 s.e., is "
    "below 1.5. cost-follows-the-change if both, cheaper-but-grows if only cheaper, not-cheaper otherwise. Question 2, "
    "who can go on safely: kept = 1 - (share solved from zero - share solved after goal-4) in 5x5 mazes, for models that "
    "solve at least half from zero; the 14 astrocytes against the 54 LayerNorm models, two criteria: means (2 pooled "
    "s.e.) and counts (models at 0.9 or more, two-sided Fisher p < 0.05). astrocyte-safer if both favour it, "
    "astrocyte-safer-on-means-only or -on-counts-only if one does and the other says neither, layernorm-safer if either "
    "favours LayerNorm, not-shown otherwise. Question 3, who answers the changed problem sooner, for each maze size: "
    "each model uses the cheaper of two ways after goal-4, starting from zero, or going on for 32 ticks and starting "
    "from zero if there is no valid route by then; means criterion: astrocyte-sooner, layernorm-sooner, not-shown. "
    "Question 4, another kind of change: holds if cost(door)/cost(zero) of the 14 astrocytes in 9x9 mazes, mean plus 2 "
    "s.e., is below 1; not-shown otherwise. Question 5, replication: question 1 on the 45 tuned astrocytes and on the 15 "
    "earlier original ones: replicates, replicates-in-one-arm or not-replicated, by how many get "
    "cost-follows-the-change. incomplete if a model of a question's arms was not evaluated. Everything else is "
    "descriptive, including the models trained on 7x7 mazes."
)


# ------------------------------------------------------------------------------------------------------- problems

def route(parent: dict, goal: tuple) -> list:
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def smallest_door(open_cells: np.ndarray, path: list, rooms: list) -> list:
    """Every (maze, change) of least change: one passage of the path closed, one wall opened, still a perfect maze.

    Closing the passage between rooms u and v splits the maze in two. A wall between room a of u's part and room b of
    v's part joins it again, and the answer then changes by d(a, u) + d(b, v) + 2 cells."""
    best, found = math.inf, []
    for u, shut, v in zip(path[:-2:2], path[1:-1:2], path[2::2]):
        split = open_cells.copy()
        split[shut] = False
        near, _ = tasks.distances(split, u)
        far, _ = tasks.distances(split, v)
        for a in rooms:
            if near[a] < 0:
                continue
            for dr, dc in tasks.STEPS:
                b, wall = (a[0] + 2 * dr, a[1] + 2 * dc), (a[0] + dr, a[1] + dc)
                if wall == shut or not (0 < b[0] < far.shape[0] and 0 < b[1] < far.shape[1]) or far[b] < 0:
                    continue
                size = int(near[a] + far[b]) + 2
                if size < best:
                    best, found = size, []
                if size == best:
                    found.append((shut, wall))
    return [(best, shut, wall) for shut, wall in found]


def build(name: str, count: int | None = None, seed: int | None = None) -> dict:
    """{"x", "y", "size", "old": {variant: (x, y)}, "changed": {variant: cells of the answer that change}}."""
    own_seed, cells, low, high, wanted, budget, variants = SETS[name]
    rng, size = np.random.default_rng(own_seed if seed is None else seed), tasks.padded_size(cells)
    rooms = [(2 * r + 1, 2 * c + 1) for r in range(cells) for c in range(cells)]
    moves = [int(v.split("-")[1]) for v in variants if v.startswith("goal-")]
    new, old = [], {v: [] for v in variants}
    while len(new) < (count or wanted):
        maze, start, goal, path = tasks.sample_maze(rng, cells, low, high)
        from_start, parent = tasks.distances(maze, start)
        from_goal, _ = tasks.distances(maze, goal)
        choices = {d: [r for r in rooms if from_goal[r] == d and from_start[r] >= 2] for d in moves}
        if not all(choices.values()):
            continue
        new.append(tasks.encode(maze, start, goal, path, size))
        for d in moves:
            earlier = choices[d][int(rng.integers(len(choices[d])))]
            old[f"goal-{d}"].append(tasks.encode(maze, start, earlier, route(parent, earlier), size))
        if "door" in variants:
            doors = smallest_door(maze, path, rooms)
            _, shut, wall = doors[int(rng.integers(len(doors)))]
            before = maze.copy()
            before[shut], before[wall] = False, True
            old["door"].append(tasks.encode(before, start, goal, route(tasks.distances(before, start)[1], goal), size))
    if "other" in variants:
        old["other"] = new[1:] + new[:1]
    stack = lambda pairs: tuple(np.stack(a) for a in zip(*pairs))
    x, y = stack(new)
    old = {v: stack(pairs) for v, pairs in old.items()}
    return {"x": x, "y": y, "budget": budget, "old": old,
            "changed": {v: (ys != y).sum((1, 2)).astype(int).tolist() for v, (_, ys) in old.items()}}


def fingerprint(problems: dict) -> str:
    digest = hashlib.sha256()
    for a in (problems["x"], problems["y"], *(b for v in sorted(problems["old"]) for b in problems["old"][v])):
        digest.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return digest.hexdigest()


# ------------------------------------------------------------------------------------------------------- GPU side

def think(model, x, y, budget: int, before=None):
    """First tick (from 1) with the right answer, 0 if there is none. `before`: an older problem (x, y) that runs first.

    Also returns whether the older answer was right in the last 14 ticks, and the energy over its last quarter."""
    import torch

    config = model.config
    batch, _, height, width = x.shape

    def inject(problem):
        encoded = model.encode(problem).unsqueeze(2)
        return torch.cat([encoded, encoded.new_zeros(batch, config.channels, config.depth - 1, height, width)], 2)

    def right(h, target):
        return ((model.readout(h[:, :, -1])[:, 0].flatten(1) > 0) == target).all(1)

    drive = inject(x)
    h = torch.zeros_like(drive)
    state = model.astro.init_state(h) if model.astro is not None else None
    knew, energy = torch.zeros(batch, dtype=torch.bool, device=x.device), []
    if before is not None:
        older = inject(before[0])
        for t in range(budget):
            h, state = model.tick(h, older, state)
            if t >= budget - readout.WINDOW:
                knew |= right(h, before[1])
            if t >= budget - budget // 4:
                energy.append(h.pow(2).mean(dim=(1, 2, 3, 4)))
    first = torch.zeros(batch, dtype=torch.long, device=x.device)
    for t in range(1, budget + 1):
        h, state = model.tick(h, drive, state)
        first = torch.where((first == 0) & right(h, y), t, first)
        if t % 8 == 0 and bool((first > 0).all()):
            break
    return first, knew, torch.stack(energy) if energy else None


def evaluate(model, problems: dict, chunk: int, device) -> dict:
    import torch

    put = lambda a: torch.from_numpy(a).to(device)
    count, budget = len(problems["x"]), problems["budget"]
    x, y = put(problems["x"]), put(problems["y"]).flatten(1) > 0.5
    out = {"budget": budget, "count": count, "changed": problems["changed"], "first": {}, "knew": {}}
    model.eval()
    with torch.no_grad():
        for name, older in [("zero", None), *problems["old"].items()]:
            older = None if older is None else (put(older[0]), put(older[1]).flatten(1) > 0.5)
            first, knew, energy = [], [], []
            for b in range(0, count, chunk):
                s = slice(b, b + chunk)
                f, k, e = think(model, x[s], y[s], budget, None if older is None else (older[0][s], older[1][s]))
                first += f.tolist()
                knew += k.int().tolist()
                energy.append(e)
            out["first"][name] = first
            if older is not None:
                out["knew"][name] = knew
            if name == "goal-0":
                tail = torch.cat(energy, 1).double().mean(1).tolist()
                good = all(math.isfinite(v) and v > 0 for v in tail)
                out["energyRange"] = math.log10(max(tail) / min(tail)) if good else None
    return out


def run(models_root: Path, output: Path, chunk: int = 128, count: int | None = None, device=None) -> dict:
    """Evaluate every packed model. Prints progress only; the numbers are first read by `decide`."""
    import torch

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    output.mkdir(parents=True, exist_ok=False)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    runtime = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
               "numpy": np.__version__, "platform": platform.platform()}
    print(json.dumps({"runtime": runtime}), flush=True)
    sets, statuses = {name: build(name, count) for name in SETS}, []
    runs = sorted(p.parent for p in Path(models_root).glob("*/run-*/run.json"))
    for index, run_dir in enumerate(runs, 1):
        study, name, begin = run_dir.parent.name, run_dir.name, time.monotonic()
        entry = {"study": study, "run": name}
        try:
            model, record, digest = heldout.load_model(run_dir, device)
            entry.update(variant=record["variant"], seed=record["seed"], modelSha256=digest, status="evaluated",
                         trainingStatus=record["status"], cells=int(record["args"]["maze_cells"]),
                         ticks=int(record["args"]["ticks"]), sets={k: evaluate(model, v, chunk, device) for k, v in sets.items()})
        except ValueError as error:
            entry.update(status="rejected", error=str(error))
        entry["seconds"] = round(time.monotonic() - begin, 2)
        target = output / "models" / study
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{name}.json").write_text(json.dumps(entry), encoding="utf-8")
        statuses.append({k: entry.get(k) for k in ("study", "run", "variant", "seed", "status", "seconds")})
        print(f"[{index}/{len(runs)}] {study}/{name} {entry['status']} {entry['seconds']}s", flush=True)
    manifest = {"started": started.isoformat(), "finished": datetime.now(timezone.utc).isoformat(),
                "seconds": round(time.monotonic() - clock, 2), "runtime": runtime, "rule": DECISION_RULE,
                "family": FAMILY, "countOverride": count, "sets": {k: fingerprint(v) for k, v in sets.items()}, "runs": statuses}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------------------------------------------ numpy only

def ticks_to_answer(entry: dict, size: str, variant: str) -> list:
    part = entry["sets"][size]
    return [f or part["budget"] for f in part["first"][variant]]


def cost(entry: dict, size: str, variant: str) -> float:
    return statistics.fmean(ticks_to_answer(entry, size, variant))


def solved(entry: dict, size: str, variant: str) -> float:
    return statistics.fmean(f > 0 for f in entry["sets"][size]["first"][variant])


def kept(entry: dict) -> float:
    return 1.0 - (solved(entry, "5x5", "zero") - solved(entry, "5x5", SMALL))


def policy(entry: dict, size: str, variant: str = SMALL) -> float:
    """Go on for PATIENCE ticks; without a valid route by then, start again from zero."""
    return statistics.fmean(f if 0 < f <= PATIENCE else PATIENCE + z
                            for f, z in zip(entry["sets"][size]["first"][variant], ticks_to_answer(entry, size, "zero")))


def best(entry: dict, size: str) -> float:
    return min(cost(entry, size, "zero"), policy(entry, size))


def below(values, bar: float) -> tuple:
    d = describe(values)
    return d, d["mean"] + 2 * d["se"] < bar


def follows(arm: list) -> dict:
    """Question 1 for one arm."""
    ratio, cheaper = below([cost(e, "9x9", SMALL) / cost(e, "9x9", "zero") for e in arm], HALF)
    growth, flat = below([cost(e, "13x13", SMALL) / cost(e, "5x5", SMALL) for e in arm], FLAT)
    return {"verdict": ("cost-follows-the-change" if flat else "cheaper-but-grows") if cheaper else "not-cheaper",
            "onOverZero9x9": ratio, "small13over5": growth,
            "zero13over5": describe(cost(e, "13x13", "zero") / cost(e, "5x5", "zero") for e in arm)}


def safer(ref: list, astro: list) -> dict:
    able = [[e for e in arm if solved(e, "5x5", "zero") >= 0.5] for arm in (ref, astro)]
    result = rhythm.compare(*([kept(e) for e in arm] for arm in able))
    word = rhythm.combine(result["means"], result["counts"]).replace("better", "safer").replace("not-confirmed", "not-shown")
    return {**result, "able": [len(a) for a in able], "of": [len(ref), len(astro)], "verdict": word}


def sooner(ref: list, astro: list, size: str) -> dict:
    a, b = describe(best(e, size) for e in ref), describe(best(e, size) for e in astro)
    pooled = math.hypot(a["se"], b["se"])
    side = criterion_means(b["mean"] - a["mean"], pooled)  # fewer ticks is better
    return {"layernorm": a, "astrocyte": b, "pooledSe": pooled,
            "verdict": {"astrocyte": "astrocyte-sooner", "layernorm": "layernorm-sooner", "neither": "not-shown"}[side]}


def table(entries: list) -> dict:
    """Descriptive: every arm of every study."""
    out, label = {}, lambda e: f"{e['cells']}x{e['cells']}/{e['study'].split('-r1')[0]}/{e['variant']}"
    for key in sorted({label(e) for e in entries}):
        arm = [e for e in entries if label(e) == key]
        out[key] = {size: {v: {"ticks": describe(cost(e, size, v) for e in arm), "solved": describe(solved(e, size, v) for e in arm)}
                           for v in ("zero", *SETS[size][6])} for size in SETS}
        out[key]["policy"] = {size: describe(policy(e, size) for e in arm) for size in SETS}
        out[key]["oscillating"] = sum((e["sets"]["5x5"]["energyRange"] or 0) >= readout.SETTLED for e in arm)
    return out


def decide(entries: list) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    five = [e for e in good if e["cells"] == 5]
    fresh, ref = [e for e in five if rhythm.belongs(e)], [e for e in five if e["variant"] == REFERENCE]
    tuned = [e for e in five if e["variant"] == TUNED]
    known = [e for e in five if e["variant"] == CANDIDATE and e not in fresh]
    result = {"rule": DECISION_RULE, "evaluated": len(good),
              "notEvaluated": [f"{e['study']}/{e['run']}" for e in entries if e not in good],
              "arms": {"fresh": len(fresh), "layernorm": len(ref), "tuned": len(tuned), "known": len(known)}}
    new_ref, new = ([e for e in arm if e["seed"] not in SEEN_SEEDS] for arm in (ref, fresh))
    whole = len(fresh) == swap.FRESH_ASTRO
    if whole:
        first, (door, holds) = follows(new), below([cost(e, "9x9", "door") / cost(e, "9x9", "zero") for e in new], 1.0)
        result.update(verdict=first["verdict"], primary=first,
                      doorQuestion={"verdict": "holds" if holds else "not-shown", "onOverZero9x9": door})
    else:
        result.update(verdict="incomplete", doorQuestion={"verdict": "incomplete"})
    if whole and len(ref) == swap.LAYERNORM_MODELS:
        result.update(safety=safer(new_ref, new), soonerQuestion={size: sooner(new_ref, new, size) for size in SETS})
    else:
        result.update(safety={"verdict": "incomplete"}, soonerQuestion={"verdict": "incomplete"})
    if len(tuned) == swap.REST[TUNED] and len(known) == swap.REST[CANDIDATE]:
        again = {"tuned": follows(tuned), "known": follows(known)}
        word = ("not-replicated", "replicates-in-one-arm", "replicates")[
            sum(a["verdict"] == "cost-follows-the-change" for a in again.values())]
        result["replication"] = {"verdict": word, **again}
    else:
        result["replication"] = {"verdict": "incomplete"}
    if ref:
        result["layernormUnderQuestion1"] = follows(ref)
    result["table"] = table(good)
    return result


def pack(part: str, output: Path, commit: str | None, root: Path, models: Path) -> dict:
    """This code and the models of the swap check's packet of the same part, each file checked against its manifest."""
    source = Path(__file__).resolve().parent
    files = {f"nglattice/{p.name}": p.read_bytes() for p in sorted(source.glob("*")) if p.suffix in (".py", ".json")}
    with zipfile.ZipFile(models) as old:
        listed = json.loads(old.read("packet.json"))
        if listed["part"] != part:
            raise ValueError(f"{models} holds the part {listed['part']}")
        for name in sorted(n for n in listed["files"] if n.startswith("models/")):
            data = old.read(name)
            if heldout.sha256_bytes(data) != listed["files"][name]:
                raise ValueError(f"{name} differs from the packet's manifest")
            files[name] = data
    for name in [n for n in files if n.endswith("/run.json")]:
        if heldout.sha256_bytes(files[name.replace("run.json", "model-final.pt")]) != json.loads(files[name])["files"]["model-final.pt"]:
            raise ValueError(f"{name}: the checkpoint is not the one its run.json recorded")
    manifest = {"commit": commit, "part": part, "models": listed["models"], "created": datetime.now(timezone.utc).isoformat(),
                "sets": {name: fingerprint(build(name)) for name in SETS},
                "files": {name: heldout.sha256_bytes(data) for name, data in files.items()}}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
        bundle.writestr("packet.json", json.dumps(manifest, indent=2))
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--part", choices=("main", "rest"), required=True)
    p.add_argument("--models", type=Path, required=True, help="the swap check's packet of this part")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default=None)
    p.add_argument("--root", type=Path, default=Path("."))
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    sub.add_parser("decide").add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "pack":
        manifest = pack(args.part, args.output, args.commit, args.root, args.models)
        print(args.output, manifest["models"], args.output.stat().st_size, "bytes sha256", heldout.sha256_file(args.output))
    elif args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.models, args.output)
    else:
        result = decide([e for folder in args.folders for e in readout.load(folder)])
        (args.folders[0] / "change.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k not in ("table", "rule")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
