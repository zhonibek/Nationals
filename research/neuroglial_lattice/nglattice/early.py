"""The early change: can an astrocyte that sees one cell leave a maze whose answer it is just showing? Evaluation only.

    python -m nglattice.early pack --part astrocytes|layernorms --output packet.zip --commit <hash>
    python -m nglattice.early run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.early decide <dir astrocytes> <dir layernorms> --earlier <results with older records> ...

The reverse change ended as cannot-solve: its networks had lost their answer before the maze was replaced at 4T. Here the maze
is replaced at T, where all of them answer, and a new maze counts as solved if its answer shows at any tick, so that no
network has to hold it. The rule below was fixed after the numbers of the reverse change were known (README, "The early
change"). Only `run` needs PyTorch.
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

from . import cause, change, heldout, onecell, readout, rhythm, tasks
from .tuning import describe

T, AFTER = 32, 128  # the recipe's T; ticks after the change (4T)
BEFORE = (0, 8, 16, 32, 64, 128)  # ticks on the older maze; the rule reads 0 (a blank start) and T
SETS = {"early-in": (8_500_111, 5, 2, 24, 256), "early-long": (8_500_112, 5, 25, 48, 256)}  # seed, cells, shortest, longest, mazes
GROUPS = {"arm": 20, "reference": 35, "layernorm": 60, "territory": 20}
PARTS = {"astrocytes": ("arm", "reference"), "layernorms": ("layernorm", "territory")}
FOLDERS = {"astrocytes": (onecell.FITS, *onecell.REFERENCE_FOLDERS), "layernorms": (cause.FITS, *rhythm.REFERENCE_FOLDERS)}
ABLE, MIN_ABLE, LIMIT = 0.5, 10, 0.1
DECISION_RULE = (
    "The early change (predeclared 2026-12-27, after the reverse change had ended as cannot-solve and its numbers had been "
    "read). Trained networks only, no training, 512 fresh 5x5 mazes (early-in, early-long, 256 each). Each network runs a "
    "maze for T = 32 ticks; then every maze is replaced by the next one of its set, the state is kept, and the network runs "
    "4T more ticks. A new maze is solved if the output, read at one tick, is its answer at any of these 4T ticks. After "
    "score = mean share solved over the two sets; blank score = the same from a blank state; loss = blank minus after score, "
    "over networks with a blank score of at least 0.5. Question 1 (primary): the 20 astrocyte networks that see one cell "
    "against the 35 original ones trained on T4s. Criteria on the after score: means beyond 2 pooled s.e., and networks at "
    "0.9 or more, two-sided Fisher p < 0.05. loses if both favour the original and the mean loss is larger by more than 2 "
    "pooled s.e.; weaker if both favour the original without that larger loss; keeps if neither favours the original and "
    "the mean loss plus 2 s.e. is below 0.1; unclear otherwise; cannot-solve if fewer than 10 of the 20 have a blank score "
    "of at least 0.5; incomplete if a network is missing. Control: the same comparison with the 60 LayerNorm networks in "
    "place of the 20 must say loses, as they do after a change at 4T; if it does not, the measure misses a known failure "
    "and the verdict is control-fails. Question 2: the 20 LayerNorm networks with one mean and variance per territory "
    "against the 60 LayerNorm networks on the after score: helps if both criteria favour the territory, worse if either "
    "favours LayerNorm, not-shown otherwise. Everything else is descriptive: changes after 8, 16, 64 and 128 ticks, the "
    "course of the old and the new answer, and the share solved within T."
)


# --------------------------------------------------------------------------------------------------------- networks

def group_of(study: str, variant: str) -> str | None:
    """'arm', 'reference', 'layernorm', 'territory' or None for a network that belongs to none of them."""
    if variant == cause.REFERENCE:
        return None if study.startswith("cause-") else "layernorm"
    if cause.arm_of(study, variant) == "territory":
        return "territory"
    return onecell.group_of(study, variant)


def build(count: int | None = None) -> dict:
    """{name: (x, y)}; deterministic in the seed."""
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2]
            for name, (seed, cells, low, high, n) in SETS.items()}


def fingerprints(count: int | None = None) -> dict:
    return {name: heldout.fingerprint(*arrays) for name, arrays in build(count).items()}


def pack(part: str, output: Path, commit: str | None, root: Path) -> dict:
    """This code and run.json/model-final.pt of the part's networks, each checked against its record."""
    source = Path(__file__).resolve().parent
    files = {f"nglattice/{p.name}": p.read_bytes() for p in sorted(source.glob("*")) if p.suffix in (".py", ".json")}
    found = dict.fromkeys(PARTS[part], 0)
    for folder in FOLDERS[part]:
        for path in sorted((Path(root) / folder).glob("*/models/*/run-*/run.json")):
            record, weights = path.read_bytes(), (path.parent / "model-final.pt").read_bytes()
            parsed, study = json.loads(record), path.parent.parent.name
            group = group_of(study, parsed["variant"])
            if group not in found:
                continue  # these folders also hold the other arms of their studies
            if float(parsed["args"].get("progressive") or 0) or int(parsed["args"]["maze_cells"]) != 5:
                raise ValueError(f"{path}: not trained with the plain 5x5 recipe")
            if heldout.sha256_bytes(weights) != parsed["files"]["model-final.pt"]:
                raise ValueError(f"{path}: the checkpoint is not the one its run.json recorded")
            base = f"models/{study}/{path.parent.name}"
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

def evaluate(model, x_np, y_np, chunk: int, device, before=BEFORE, after: int = AFTER) -> dict:
    """{ticks before the change: {first, new, old, knew}}. The new maze of maze i is maze i + 1, for a blank start too."""
    import torch

    x, y = torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device).flatten(1) > 0.5
    x_new, y_new, config, count = x.roll(-1, 0), y.roll(-1, 0), model.config, len(x)
    out = {b: {"first": [], "knew": [], "new": 0, "old": 0} for b in before}

    def inject(maze):
        encoded = model.encode(maze).unsqueeze(2)
        return torch.cat([encoded, encoded.new_zeros(len(maze), config.channels, config.depth - 1, *maze.shape[-2:])], 2)

    model.eval()
    with torch.no_grad():
        for start in range(0, count, chunk):
            s = slice(start, start + chunk)
            older, newer = inject(x[s]), inject(x_new[s])
            shows = lambda h: (model.readout(h[:, :, -1])[:, 0].flatten(1) > 0)
            h = torch.zeros_like(older)
            state = model.astro.init_state(h) if model.astro is not None else None
            kept = {0: (h, state)}
            for t in range(1, max(before) + 1):
                h, state = model.tick(h, older, state)
                if t in before:
                    kept[t] = h, state
            for b in before:
                h, state = kept[b]
                out[b]["knew"] += ((shows(h) == y[s]).all(1) if b else torch.zeros(len(older))).int().tolist()
                first, new, old = torch.zeros(len(older), dtype=torch.long, device=x.device), [], []
                for t in range(1, after + 1):
                    h, state = model.tick(h, newer, state)
                    answer = shows(h) & torch.isfinite(h[:, :, -1]).flatten(1).all(1)[:, None]
                    right = (answer == y_new[s]).all(1)
                    first = torch.where((first == 0) & right, t, first)
                    new.append(right.sum())
                    old.append((answer == y[s]).all(1).sum())
                out[b]["first"] += first.tolist()
                out[b]["new"], out[b]["old"] = out[b]["new"] + torch.stack(new), out[b]["old"] + torch.stack(old)
    return {str(b): {"first": r["first"], "knew": r["knew"], "new": (r["new"].double() / count).tolist(),
                     "old": (r["old"].double() / count).tolist()} for b, r in out.items()}


def run(models_root: Path, output: Path, chunk: int = 128, count: int | None = None, device=None) -> dict:
    """Evaluate every packed network. Prints progress only; the numbers are first read by `decide`."""
    import torch

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    output.mkdir(parents=True, exist_ok=False)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    runtime = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
               "numpy": np.__version__, "platform": platform.platform()}
    print(json.dumps({"runtime": runtime}), flush=True)
    sets, known, statuses = build(count), {**change.build("5x5", count), "old": {}}, []
    runs = sorted(p.parent for p in Path(models_root).glob("*/run-*/run.json"))
    for index, run_dir in enumerate(runs, 1):
        study, name, begin = run_dir.parent.name, run_dir.name, time.monotonic()
        entry = {"study": study, "run": name}
        try:
            model, record, digest = heldout.load_model(run_dir, device)
            if [int(record["args"][k]) for k in ("maze_cells", "train_max_len", "ticks")] != [5, 24, T]:
                raise ValueError("another recipe")
            entry.update(variant=record["variant"], seed=record["seed"], status="evaluated", modelSha256=digest,
                         trainingStatus=record["status"], cells=5, ticks=T,
                         early={k: evaluate(model, x, y, chunk, device) for k, (x, y) in sets.items()},
                         zero=change.evaluate(model, known, chunk, device)["first"]["zero"])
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

def solved(entry: dict, before: int, within: int = AFTER) -> float:
    """Share of new mazes whose answer shows at some tick up to `within` after the change, mean of the two sets."""
    return statistics.fmean(sum(0 < t <= within for t in entry["early"][k][str(before)]["first"]) / len(entry["early"][k][str(before)]["first"])
                            for k in SETS)


def after_score(entry: dict) -> float:
    return solved(entry, T)


def blank_score(entry: dict) -> float:
    return solved(entry, 0)


def compare(reference: list, arm: list, measure) -> dict:
    side = {"layernorm": "reference", "astrocyte": "arm", "neither": "neither"}  # rhythm.compare names its two arms so
    r = rhythm.compare([measure(e) for e in reference], [measure(e) for e in arm])
    return {"reference": r["arms"][rhythm.REFERENCE], "arm": r["arms"][rhythm.CANDIDATE], "armMinusReference": r["astrocyteMinusLayernorm"],
            "pooledSe": r["pooledSe"], "ratio": r["ratio"], "fisherP": r["fisherP"], "means": side[r["means"]], "counts": side[r["counts"]],
            "atLeast09": {"reference": r["atLeast09"][rhythm.REFERENCE], "arm": r["atLeast09"][rhythm.CANDIDATE]}}


def judge(reference: list, arm: list) -> dict:
    """Does the arm lose the ability to leave the older maze, compared with the reference?"""
    after, blank = compare(reference, arm, after_score), compare(reference, arm, blank_score)
    losses = {name: describe(blank_score(e) - after_score(e) for e in group if blank_score(e) >= ABLE)
              for name, group in (("reference", reference), ("arm", arm))}
    out = {"after": after, "blank": blank, "loss": losses}
    if losses["reference"] is None or losses["arm"] is None or losses["arm"]["n"] < MIN_ABLE:
        return {"verdict": "cannot-solve", **out}
    a, b, sides = losses["reference"], losses["arm"], (after["means"], after["counts"])
    pooled = math.hypot(a["se"], b["se"])
    out["largerLoss"] = {"difference": b["mean"] - a["mean"], "pooledSe": pooled, "beyond": b["mean"] - a["mean"] > 2 * pooled}
    if sides == ("reference", "reference"):
        verdict = "loses" if out["largerLoss"]["beyond"] else "weaker"
    else:
        verdict = "keeps" if "reference" not in sides and b["mean"] + 2 * b["se"] < LIMIT else "unclear"
    return {"verdict": verdict, **out}


def direction(comparison: dict) -> str:
    """Question 2, as in the study of the cause without its bar for repairs."""
    sides = comparison["means"], comparison["counts"]
    return "worse" if "reference" in sides else "helps" if sides == ("arm", "arm") else "not-shown"


def repeated(entries: list, earlier: list) -> dict:
    """The change check's blank starts, again: how many networks answer at exactly the same ticks as in their older record."""
    before = {(e["study"], e["run"]): e["change"]["sets"]["5x5"]["first"]["zero"] for e in earlier if "change" in e and "5x5" in e["change"]["sets"]}
    known = [e for e in entries if (e["study"], e["run"]) in before]
    return {"networks": len(known), "identical": sum(e["zero"] == before[e["study"], e["run"]] for e in known)}


def row(group: list) -> dict:
    """Descriptive: every time of the change, and what the output shows after it."""
    at = lambda e, b, key, t: statistics.fmean(e["early"][k][str(b)][key][t - 1] for k in SETS)
    return {str(b): {"solved": describe(solved(e, b) for e in group), "within T": describe(solved(e, b, T) for e in group),
                     "old answer right when the maze changes": describe(statistics.fmean(statistics.fmean(e["early"][k][str(b)]["knew"]) for k in SETS) for e in group),
                     "old answer 4T later": describe(at(e, b, "old", AFTER) for e in group),
                     "new answer 4T later": describe(at(e, b, "new", AFTER) for e in group)} for b in BEFORE}


def decide(entries: list, earlier: list = ()) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    groups = {name: [e for e in good if group_of(e["study"], e["variant"]) == name] for name in GROUPS}
    result = {"rule": DECISION_RULE, "evaluated": len(good), "notEvaluated": [f"{e['study']}/{e['run']}" for e in entries if e not in good],
              "networks": {name: len(group) for name, group in groups.items()}, "repeated": repeated(good, list(earlier))}
    if result["networks"] != GROUPS:
        return {**result, "verdict": "incomplete"}
    first, control = judge(groups["reference"], groups["arm"]), judge(groups["reference"], groups["layernorm"])
    second = compare(groups["layernorm"], groups["territory"], after_score)
    return {**result, "verdict": first["verdict"] if control["verdict"] == "loses" else "control-fails", "primary": first, "control": control,
            "territory": {"verdict": direction(second), "after": second, "blank": compare(groups["layernorm"], groups["territory"], blank_score)},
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
    p.add_argument("--earlier", type=Path, nargs="+", required=True, help="result folders with the change check's records of the same networks")
    args = parser.parse_args(argv)
    if args.command == "pack":
        manifest = pack(args.part, args.output, args.commit, args.root)
        print(args.output, manifest["models"], args.output.stat().st_size, "bytes sha256", heldout.sha256_file(args.output))
    elif args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.models, args.output)
    else:
        load = lambda folders: [e for folder in folders for e in readout.load(folder)]
        result = decide(load(args.folders), load(args.earlier))
        (args.folders[0] / "early.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        quiet = lambda v: {k: quiet(w) for k, w in v.items() if k != "values"} if isinstance(v, dict) else v
        print(json.dumps(quiet({k: v for k, v in result.items() if k not in ("table", "rule")}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
