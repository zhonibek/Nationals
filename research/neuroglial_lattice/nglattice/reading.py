"""The reading check: do LayerNorm networks miss the next maze because it is never read in? Evaluation only.

    python -m nglattice.reading pack --part layernorm|others --output packet.zip --commit <hash>
    python -m nglattice.reading run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.reading decide <dir layernorm> <dir others>            # writes reading.json into the first

Most LayerNorm networks solve a maze from a blank state and miss it when the state is left over from another maze. A look at 13
networks (README, "Why the next maze is missed") suggested why: the walls of the new maze do not get into the two bottom layers,
where the input arrives, because the activity that is already there is several times larger. This module tests that on networks
the look had left out. The rule below was fixed before any of them was run in this way. Only `run` needs PyTorch.
"""
from __future__ import annotations

import argparse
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

from . import heldout, readout, tasks
from .tuning import describe

CHANGE, AFTER, WINDOW = 128, 128, 14  # ticks on the older maze (4T), ticks after the change (4T), read-out window
BOTTOM, LOUD, LOUD_TICKS, READ_AT = 2, 4.0, 16, 64
SETS = {"read-in": (8_500_121, 5, 2, 24, 256), "read-long": (8_500_122, 5, 25, 48, 256)}  # seed, cells, shortest, longest, mazes
TREATMENTS = ("blank", "used", "bottom", "upper", "loud", "shaken", "loud2", "loud8")
LAYERNORM, TERRITORY, ASTRO, ONECELL = "leaky-layernorm", "leaky-layernorm-territory", "leaky-astro", "leaky-astro-onecell"
T4_LAYERNORM = ("runs/tuning-stage-b", "runs/platform-t4", "runs/confirm/fits")
MI300X = ("pilot", "damping")
GROUPS = {"layernorm": 60, "progressive": 20, "layernorm-mi300x": 15, "territory": 20, "astro": 35, "onecell": 20, "astro-mi300x": 15}
PARTS = {"layernorm": ("layernorm", "progressive", "layernorm-mi300x"), "others": ("territory", "astro", "onecell", "astro-mi300x")}
# The LayerNorm networks of the look; they are also the LayerNorm networks of the look of 2026-12-24.
LOOKED = frozenset(9_520_000 + k for k in (1, 3, 7, 9, 11, 13))
MIN_LOSS, HALF, PERMUTATIONS, ALPHA, ALPHA_SMALL = 0.1, 0.5, 100_000, 0.01, 0.05
DECISION_RULE = (
    "The reading check (predeclared 2026-12-27, after a look at 13 trained networks and, for loudness only, at the 20 networks of "
    "the progressive arm). Trained networks only, no training, 512 fresh 5x5 mazes (read-in, read-long, 256 each). Each network "
    "runs a maze for 4T = 128 ticks; then every maze is replaced by the next one of its set and the network runs 4T more ticks. "
    "Scores are exact-match on the new mazes at the end, averaged over 14 ticks, mean of the two sets: blank (from a blank "
    "state), used (the state is kept), bottom (the two bottom layers of the kept state are set to zero), upper (the four upper "
    "layers are set to zero instead), loud (state kept, the input is multiplied by 4 for the first 16 ticks after the change), "
    "shaken (state kept, for these 16 ticks the input is a third maze, multiplied by 4, then the new maze). The restored share of a "
    "treatment is (its score - used) / (blank - used), over networks with blank - used of at least 0.1. Loudness is measured "
    "before the change, in the last 14 of the 4T ticks: the root mean square over channels of what one opened wall adds to the "
    "drive of a bottom cell, divided by the root mean square of the whole drive of the bottom cells, both without their mean over "
    "channels, where the drive is the recurrent signal plus the input before any normalization or gain. Primary: the 54 LayerNorm "
    "networks trained on T4s that the look had left out. Question 1, the place: bottom if the mean restored share of bottom minus 2 "
    "s.e. is above 0.5 and that of upper plus 2 s.e. is below 0.5; upper if the reverse holds; everywhere if both minus 2 s.e. are "
    "above 0.5; unclear otherwise. Question 2, the loud input: heard if the mean restored share of loud minus 2 s.e. is above 0.5 "
    "and that of shaken plus 2 s.e. is below 0.5; shaking if both minus 2 s.e. are above 0.5; not-heard if that of loud plus 2 "
    "s.e. is below 0.5; unclear otherwise. Question 3, the warning sign: warns if the Spearman correlation between loudness and the "
    "used score over the 54 networks is positive with p < 0.01 (two-sided, 100,000 permutations); no-warning otherwise. Verdict: "
    "not-read-in if the three answers are bottom, heard and warns; partly if one or two of them are; no if none is; too-few if "
    "fewer than 10 of the 54 networks have a loss of at least 0.1; incomplete if a network is missing. Question 4, the pool: "
    "pool-sets-it if loudness is higher in the 20 LayerNorm networks with one mean and variance per territory than in the 60 with "
    "one per cell, and higher in the 35 original astrocyte networks than in the 20 whose units see one cell, each by more than 2 "
    "pooled s.e.; not-shown otherwise. Question 5, another platform: question 3 for the 15 LayerNorm networks trained on the MI300X, "
    "with p < 0.05. Everything else is descriptive: loud inputs of 2 and 8, the share of changed walls that the two bottom layers show "
    "with their new status 64 ticks after the change, and every other group."
)


# --------------------------------------------------------------------------------------------------------- networks

def group_of(study: str, variant: str, progressive: float = 0.0) -> str | None:
    """The group of a network, or None if it belongs to none."""
    base = study.split("-r")[0]
    if variant == LAYERNORM:
        if study in MI300X:
            return "layernorm-mi300x"
        return "progressive" if base == "cause-progressive" and progressive else None if study.startswith("cause-") or progressive else "layernorm"
    if variant == ASTRO:
        return "astro-mi300x" if study in MI300X else "astro" if study in ("astro-rhythm", "platform-t4") else None
    return {TERRITORY: "territory" if base == "cause-territory" else None, ONECELL: "onecell" if base == "onecell" else None}.get(variant)


def build(count: int | None = None) -> dict:
    """{name: (x, y)}; deterministic in the seed."""
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2]
            for name, (seed, cells, low, high, n) in SETS.items()}


def fingerprints(count: int | None = None) -> dict:
    return {name: heldout.fingerprint(*arrays) for name, arrays in build(count).items()}


def candidates(root: Path):
    """(study, run, run.json bytes, model bytes) of every trained 5x5 network that may belong to a group."""
    folders = (*T4_LAYERNORM, "runs/rhythm/fits", "runs/cause/fits", "runs/onecell/fits")
    for folder in folders:
        for path in sorted((Path(root) / folder).glob("*/models/*/run-*/run.json")):
            yield path.parent.parent.name, path.parent.name, path.read_bytes(), (path.parent / "model-final.pt").read_bytes()
    with zipfile.ZipFile(Path(root) / "runs/colab-heldout/heldout-packet.zip") as old:
        for name in sorted(old.namelist()):
            parts = name.split("/")
            if len(parts) == 4 and parts[0] == "models" and parts[1] in MI300X and parts[3] == "run.json":
                yield parts[1], parts[2], old.read(name), old.read(f"models/{parts[1]}/{parts[2]}/model-final.pt")


def pack(part: str, output: Path, commit: str | None, root: Path) -> dict:
    """This code and run.json/model-final.pt of the part's networks, each checked against its record."""
    source = Path(__file__).resolve().parent
    files = {f"nglattice/{p.name}": p.read_bytes() for p in sorted(source.glob("*")) if p.suffix in (".py", ".json")}
    found = dict.fromkeys(PARTS[part], 0)
    for study, run_name, record, weights in candidates(root):
        parsed = json.loads(record)
        group = group_of(study, parsed["variant"], float(parsed["args"].get("progressive") or 0))
        if group not in found:
            continue
        if int(parsed["args"]["maze_cells"]) != 5:
            raise ValueError(f"{study}/{run_name}: not a 5x5 network")
        if heldout.sha256_bytes(weights) != parsed["files"]["model-final.pt"]:
            raise ValueError(f"{study}/{run_name}: the checkpoint is not the one its run.json recorded")
        base = f"models/{study}/{run_name}"
        if f"{base}/run.json" in files:
            raise ValueError(f"{base} twice")
        files[f"{base}/run.json"], files[f"{base}/model-final.pt"] = record, weights
        found[group] += 1
    if found != {group: GROUPS[group] for group in PARTS[part]}:
        raise ValueError(f"unexpected networks: {found}")
    manifest = {"commit": commit, "part": part, "models": found, "created": datetime.now(timezone.utc).isoformat(),
                "sets": fingerprints(), "files": {name: heldout.sha256_bytes(data) for name, data in files.items()}}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
        bundle.writestr("packet.json", json.dumps(manifest, indent=2))
    return manifest


# --------------------------------------------------------------------------------------------------------- GPU side

def evaluate(model, x_np, y_np, device, change: int = CHANGE, after: int = AFTER) -> dict:
    """One set of mazes, all at once. The new maze of maze i is maze i + 1, the third one is maze i + 2."""
    import torch

    x, y = torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device) > 0.5
    x_new, y_new = x.roll(-1, 0), y.roll(-1, 0)
    opened, opened_new = x[:, 0] > 0.5, x_new[:, 0] > 0.5
    changed, depth = opened != opened_new, model.config.depth

    def inject(maze):
        encoded = model.encode(maze).unsqueeze(2)
        return torch.cat([encoded, encoded.new_zeros(len(maze), encoded.shape[1], depth - 1, *maze.shape[-2:])], 2)

    centred = lambda v, dim: v - v.mean(dim, keepdim=True)
    layer = torch.arange(depth, device=device)[None, None, :, None, None]
    bottom_layers = lambda h: h[:, :, :BOTTOM].flatten(1, 2).permute(0, 2, 3, 1)  # (mazes, H, W, features)
    model.eval()
    with torch.no_grad():
        older, newer, third = inject(x), inject(x_new), inject(x.roll(-2, 0))
        blank = torch.zeros_like(older)
        blank_state = model.astro.init_state(blank) if model.astro is not None else None
        h, state, squares = blank, blank_state, []
        for t in range(1, change + 1):
            if t > change - WINDOW:
                recurrent, heard = model.drive(h, older)
                squares.append(centred((recurrent + heard)[:, :, 0], 1).pow(2).mean())
            h, state = model.tick(h, older, state)
        cells = x.new_zeros(2, x.shape[1], 1, 1)
        cells[1, 0] = 1.0  # a wall and an open cell
        wall, opened_cell = model.heard(model.encode(cells).unsqueeze(2)).flatten(1)
        step = centred(opened_cell - wall, 0).pow(2).mean().sqrt()  # what one opened wall adds
        loudness = float((step / torch.stack(squares).sqrt()).mean())
        old_view = bottom_layers(h)
        middle = [old_view[mask].mean(0) for mask in (opened, ~opened)]

        def play(h, state, sound, watch: bool = False):
            """The share of new mazes solved at the end; `sound` gives the input of tick 1, 2, ..."""
            total, read = 0.0, None
            for t in range(1, after + 1):
                h, state = model.tick(h, sound(t), state)
                if t > after - WINDOW:
                    total = total + torch.sigmoid(model.readout(h[:, :, -1])[:, 0])
                if watch and t == READ_AT:
                    view = bottom_layers(h)
                    says_open = (view - middle[0]).pow(2).sum(-1) < (view - middle[1]).pow(2).sum(-1)
                    read = float((says_open == opened_new)[changed].double().mean())
            finite = torch.isfinite(total).flatten(1).all(1)
            solved = ((total / WINDOW > 0.5) == y_new).flatten(1).all(1) & finite
            return float(solved.double().mean()), read

        louder = lambda f: (lambda t: newer * f if t <= LOUD_TICKS else newer)
        plain = lambda t: newer
        used, read_in = play(h, state, plain, watch=True)
        scores = {"blank": play(blank, blank_state, plain)[0], "used": used,
                  "bottom": play(h * (layer >= BOTTOM), state, plain)[0], "upper": play(h * (layer < BOTTOM), state, plain)[0],
                  "loud": play(h, state, louder(LOUD))[0],
                  "shaken": play(h, state, lambda t: third * LOUD if t <= LOUD_TICKS else newer)[0],
                  "loud2": play(h, state, louder(2.0))[0], "loud8": play(h, state, louder(8.0))[0]}
    return {"scores": scores, "loudness": loudness, "readIn": read_in, "changedWalls": int(changed.sum())}


def run(models_root: Path, output: Path, count: int | None = None, device=None) -> dict:
    """Evaluate every packed network. Prints progress only; the numbers are first read by `decide`."""
    import torch

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    output.mkdir(parents=True, exist_ok=False)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    runtime = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
               "numpy": np.__version__, "platform": platform.platform()}
    print(json.dumps({"runtime": runtime}), flush=True)
    sets, statuses = build(count), []
    runs = sorted(p.parent for p in Path(models_root).glob("*/run-*/run.json"))
    for index, run_dir in enumerate(runs, 1):
        study, name, begin = run_dir.parent.name, run_dir.name, time.monotonic()
        entry = {"study": study, "run": name}
        try:
            model, record, digest = heldout.load_model(run_dir, device)
            group = group_of(study, record["variant"], float(record["args"].get("progressive") or 0))
            entry.update(variant=record["variant"], seed=record["seed"], group=group, status="evaluated", modelSha256=digest,
                         trainingStatus=record["status"], cells=5, ticks=32,
                         reading={k: evaluate(model, x, y, device) for k, (x, y) in sets.items()})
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
                "countOverride": count, "sets": fingerprints(count), "runs": statuses}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------------------------------------------ numpy only

def score(entry: dict, treatment: str) -> float:
    return statistics.fmean(entry["reading"][k]["scores"][treatment] for k in SETS)


def loudness(entry: dict) -> float:
    return statistics.fmean(entry["reading"][k]["loudness"] for k in SETS)


def loss(entry: dict) -> float:
    return score(entry, "blank") - score(entry, "used")


def restored(entries: list, treatment: str) -> dict | None:
    """Mean restored share over the networks that lose at least 0.1."""
    return describe((score(e, treatment) - score(e, "used")) / loss(e) for e in entries if loss(e) >= MIN_LOSS)


def ranks(values) -> np.ndarray:
    """Average ranks, ties shared."""
    v = np.asarray(values, dtype=float)
    order, out = np.argsort(v, kind="stable"), np.empty(len(v))
    out[order] = np.arange(len(v), dtype=float)
    for value in np.unique(v):
        out[v == value] = out[v == value].mean()
    return out


def spearman(a, b, permutations: int = PERMUTATIONS, seed: int = 0) -> dict:
    """Rank correlation with a two-sided permutation p."""
    x, y = ranks(a), ranks(b)
    x, y = x - x.mean(), y - y.mean()
    size = math.sqrt(float(x @ x) * float(y @ y))
    if not size:
        return {"r": 0.0, "p": 1.0, "n": len(x)}
    r, rng, hits = float(x @ y) / size, np.random.default_rng(seed), 0
    for start in range(0, permutations, 10_000):
        order = np.argsort(rng.random((min(10_000, permutations - start), len(x))), axis=1)
        hits += int((np.abs(y[order] @ x) / size >= abs(r) - 1e-12).sum())
    return {"r": r, "p": (1 + hits) / (1 + permutations), "n": len(x)}


def above(d: dict | None) -> bool:
    return d is not None and d["n"] > 1 and d["mean"] - 2 * d["se"] > HALF


def below(d: dict | None) -> bool:
    return d is not None and d["n"] > 1 and d["mean"] + 2 * d["se"] < HALF


def further(high: list, low: list) -> dict:
    a, b = describe(map(loudness, high)), describe(map(loudness, low))
    pooled = math.hypot(a["se"], b["se"])
    return {"higher": a, "lower": b, "difference": a["mean"] - b["mean"], "pooledSe": pooled, "beyond": a["mean"] - b["mean"] > 2 * pooled}


def row(entries: list) -> dict:
    """Descriptive: one group."""
    out = {"networks": len(entries), **{t: describe(score(e, t) for e in entries) for t in TREATMENTS}, "loudness": describe(map(loudness, entries)),
           "read in": describe(statistics.fmean(e["reading"][k]["readIn"] for k in SETS) for e in entries),
           "restored": {t: restored(entries, t) for t in TREATMENTS[2:]}, "losing": sum(loss(e) >= MIN_LOSS for e in entries)}
    if len(entries) > 4:
        used = [score(e, "used") for e in entries]
        out["loudness with used"] = spearman([loudness(e) for e in entries], used)
        out["blank with used"] = spearman([score(e, "blank") for e in entries], used)
        out["read in with used"] = spearman([statistics.fmean(e["reading"][k]["readIn"] for k in SETS) for e in entries], used)
    return out


def decide(entries: list) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    groups = {name: [e for e in good if e["group"] == name] for name in GROUPS}
    result = {"rule": DECISION_RULE, "evaluated": len(good), "notEvaluated": [f"{e['study']}/{e['run']}" for e in entries if e not in good],
              "networks": {name: len(group) for name, group in groups.items()}}
    if result["networks"] != GROUPS:
        return {**result, "verdict": "incomplete"}
    fresh = [e for e in groups["layernorm"] if e["seed"] not in LOOKED]
    shares = {t: restored(fresh, t) for t in TREATMENTS[2:]}
    up, down = {t: above(s) for t, s in shares.items()}, {t: below(s) for t, s in shares.items()}
    place = ("bottom" if up["bottom"] and down["upper"] else "upper" if up["upper"] and down["bottom"]
             else "everywhere" if up["bottom"] and up["upper"] else "unclear")
    sound = ("heard" if up["loud"] and down["shaken"] else "shaking" if up["loud"] and up["shaken"] else "not-heard" if down["loud"] else "unclear")
    used = [score(e, "used") for e in fresh]
    sign, usual = spearman([loudness(e) for e in fresh], used), spearman([score(e, "blank") for e in fresh], used)
    warns = "warns" if sign["r"] > 0 and sign["p"] < ALPHA else "no-warning"
    right = (place == "bottom") + (sound == "heard") + (warns == "warns")
    losing = sum(loss(e) >= MIN_LOSS for e in fresh)
    pool = {"territory over cell": further(groups["territory"], groups["layernorm"]), "astrocyte over one cell": further(groups["astro"], groups["onecell"])}
    other = groups["layernorm-mi300x"]
    second = spearman([loudness(e) for e in other], [score(e, "used") for e in other])
    return {**result, "fresh": len(fresh), "losing": losing, "verdict": "too-few" if losing < 10 else ("no", "partly", "partly", "not-read-in")[right],
            "place": {"verdict": place}, "sound": {"verdict": sound}, "restored": shares,
            "warning": {"verdict": warns, "loudness": sign, "usualScore": usual},
            "pool": {"verdict": "pool-sets-it" if all(v["beyond"] for v in pool.values()) else "not-shown", **pool},
            "secondPlatform": {"verdict": "warns" if second["r"] > 0 and second["p"] < ALPHA_SMALL else "no-warning", "loudness": second},
            "table": {name: row(group) for name, group in groups.items()}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--part", choices=sorted(PARTS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default=None)
    p.add_argument("--root", type=Path, default=Path("."))
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("decide")
    p.add_argument("folders", type=Path, nargs=2)
    args = parser.parse_args(argv)
    if args.command == "pack":
        manifest = pack(args.part, args.output, args.commit, args.root)
        print(args.output, manifest["models"], args.output.stat().st_size, "bytes sha256", heldout.sha256_file(args.output))
    elif args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.models, args.output)
    else:
        result = decide([e for folder in args.folders for e in readout.load(folder)])
        (args.folders[0] / "reading.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        quiet = lambda v: {k: quiet(w) for k, w in v.items() if k != "values"} if isinstance(v, dict) else v
        print(json.dumps(quiet({k: v for k, v in result.items() if k not in ("table", "rule")}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
