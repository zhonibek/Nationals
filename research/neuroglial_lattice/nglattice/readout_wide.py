"""The wider read-out check: models whose answer was never read averaged. Evaluation only.

    python -m nglattice.readout_wide pack --output packet.zip --commit <hash>
    python -m nglattice.readout_wide run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.readout_wide decide <dir>                                  # writes wide.json

The read-out check (nglattice.readout, 2026-12-23) covers 5x5 mazes and two regulators. This check reads every remaining
trained model of the project the same way: the pilot, the 7x7 replication, the progressive-loss runs and the Deep
Thinking reference network. The measure, the 14-tick window and the limit for "settled" are those of nglattice.readout.
The rule below was fixed before any of these evaluations (README, "Wider read-out check"). `pack` and `decide` need only
numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, readout
from .confirm import criterion_means
from .tuning import describe

FAMILY = "readout-wide-2026-12-24"
RECIPES = ((5, 24, 32), (7, 48, 64))  # maze cells, longest training path, T
LATTICES = {"pilot": 30, "progressive": 15, "h1-7x7": 30}  # models per study
REFERENCE_NET, REFERENCE_MODELS = "dt-recall", 9
CANDIDATE, REFERENCE = "leaky-astro", "leaky-layernorm"
DECISION_RULE = (
    "Wider read-out check (predeclared 2026-12-24): the 75 lattice models of the pilot, the progressive-loss runs and "
    "the 7x7 replication and the 9 Deep Thinking reference networks, evaluated without training on the fresh family "
    "readout-wide-2026-12-24, with the measure of the read-out check: extrapolation = mean exact-match over same-in@4T, "
    "same-long@2T and same-long@4T, read at the single tick and averaged over the 14 ticks up to it. gain = averaged "
    "minus single tick, per model. Question 1, the rhythm: over all 75 lattice models, split at an energy range of 0.1 "
    "decades over the last quarter of the ticks (settled below it, oscillating otherwise, so a drifting model counts as "
    "oscillating). holds if the oscillating models' mean gain exceeds 2 "
    "s.e. and exceeds the settled models' mean gain by more than 2 pooled s.e.; fails otherwise. Question 2, another "
    "maze size: the 5 leaky-astro models of the 7x7 replication. recovers if their mean gain exceeds 2 s.e., hurts if "
    "it is below -2 s.e., no-gain otherwise. Question 3, another architecture: the 4 Deep Thinking networks of width "
    "128, same criterion. incomplete for a question if any of its models was not evaluated. Everything else is "
    "descriptive, including every gap to LayerNorm: five seeds per arm are too few for a verdict on a gap."
)


def study_of(name: str) -> str:
    return REFERENCE_NET if name.startswith(REFERENCE_NET) else name


def run(models_root: Path, output: Path, chunk: int = 128, count_override: int | None = None, device=None) -> dict:
    """Evaluate every packed model. Prints progress only; the numbers are first read by `decide`."""
    import torch

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    output.mkdir(parents=True, exist_ok=False)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    runtime = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
               "numpy": np.__version__, "platform": platform.platform()}
    print(json.dumps({"runtime": runtime}), flush=True)
    sets = {(cells, longest): heldout.build_sets(cells, longest, count_override=count_override, family=FAMILY)
            for cells, longest, _ in RECIPES}
    statuses = []
    runs = sorted(p.parent for p in Path(models_root).glob("*/run-*/run.json"))
    for index, run_dir in enumerate(runs, 1):
        study, name = run_dir.parent.name, run_dir.name
        entry, arrays, begin = {"study": study, "run": name}, {}, time.monotonic()
        try:
            model, record, digest = heldout.load_model(run_dir, device)
            args = record["args"]
            cells, longest, ticks = (int(args[k]) for k in ("maze_cells", "train_max_len", "ticks"))
            if (cells, longest, ticks) not in RECIPES:
                raise ValueError(f"unknown recipe {(cells, longest, ticks)}")
            result = {}
            for key, (x, y, factors) in sets[cells, longest].items():
                result[key], arrays[f"solved_{key}"], _ = readout.evaluate_ticks(
                    model, x, y, ticks, ticks * max(factors), chunk, device)
            entry.update(variant=record["variant"], seed=record["seed"], status="evaluated", modelSha256=digest,
                         trainingStatus=record["status"], cells=cells, ticks=ticks, sets=result)
        except ValueError as error:
            entry.update(status="rejected", error=str(error))
        entry["seconds"] = round(time.monotonic() - begin, 2)
        target = output / "models" / study
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{name}.json").write_text(json.dumps(entry), encoding="utf-8")
        if arrays:
            np.savez_compressed(target / f"{name}.npz", **arrays)
        statuses.append({k: entry.get(k) for k in ("study", "run", "variant", "seed", "status", "seconds")})
        print(f"[{index}/{len(runs)}] {study}/{name} {entry['status']} {entry['seconds']}s", flush=True)
    manifest = {"started": started.isoformat(), "finished": datetime.now(timezone.utc).isoformat(),
                "seconds": round(time.monotonic() - clock, 2), "runtime": runtime, "rule": DECISION_RULE,
                "family": FAMILY, "countOverride": count_override,
                "sets": {f"{c}x{c}/L{n}": {k: heldout.fingerprint(*v[:2]) for k, v in group.items()}
                         for (c, n), group in sets.items()}, "runs": statuses}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------------------------------------------ numpy only

def recovery(gain: dict) -> str:
    return "recovers" if gain["mean"] > 2 * gain["se"] else "hurts" if gain["mean"] < -2 * gain["se"] else "no-gain"


def rhythm(entries: list) -> dict:
    """Question 1: does averaging help where the activity oscillates, and only there?"""
    groups = {"settled": [], "oscillating": []}
    for e in entries:
        groups["settled" if readout.energy_range(e) < readout.SETTLED else "oscillating"].append(e)
    gain = {k: readout.gains(g) for k, g in groups.items()}
    out = {"gain": gain, "models": {k: [f"{e['study']}/{e['run']}" for e in g] for k, g in groups.items()}}
    if any(g is None or g["n"] < 2 for g in gain.values()):
        return {**out, "verdict": "one-group-only"}
    more = gain["oscillating"]["mean"] - gain["settled"]["mean"]
    pooled = math.hypot(gain["oscillating"]["se"], gain["settled"]["se"])
    holds = recovery(gain["oscillating"]) == "recovers" and more > 2 * pooled
    return {**out, "difference": more, "pooledSe": pooled, "verdict": "holds" if holds else "fails"}


def arm_table(entries: list) -> dict:
    """Descriptive: every arm of every study, read both ways, and its gap to that study's LayerNorm arm."""
    out = {}
    for study in sorted({study_of(e["study"]) for e in entries}):
        group = [e for e in entries if study_of(e["study"]) == study]
        for variant in sorted({e["variant"] for e in group}):
            arm = [e for e in group if e["variant"] == variant]
            row = {"single": describe(readout.extrapolation(e) for e in arm), "gain": readout.gains(arm),
                   **{f"averaged{w}": describe(readout.extrapolation(e, "averaged", w) for e in arm)
                      for w in readout.WINDOWS},
                   "oscillating": sum(readout.energy_range(e) >= readout.SETTLED for e in arm)}
            ref = [e for e in group if e["variant"] == REFERENCE]
            if ref and variant != REFERENCE:
                for how in ("single", "averaged"):
                    a, b = (describe(readout.extrapolation(e, how) for e in g) for g in (ref, arm))
                    gap, pooled = a["mean"] - b["mean"], math.hypot(a["se"], b["se"])
                    row[f"layernormMinusArm, {how}"] = {"gap": gap, "pooledSe": pooled, "means": criterion_means(gap, pooled)}
            out[f"{study}/{variant}"] = row
    return out


def decide(entries: list) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    lattices = [e for e in good if e["study"] in LATTICES]
    seven = [e for e in lattices if e["study"] == "h1-7x7" and e["variant"] == CANDIDATE]
    nets = [e for e in good if study_of(e["study"]) == REFERENCE_NET]
    wide = [e for e in nets if e["variant"] == "dt-recall-w128"]
    complete = all(sum(e["study"] == s for e in lattices) == n for s, n in LATTICES.items())
    result = {"rule": DECISION_RULE, "evaluated": len(good),
              "notEvaluated": [f"{e['study']}/{e['run']}" for e in entries if e not in good]}
    for name, group, size in (("sevenBySeven", seven, 5), ("deepThinking", wide, 4)):
        gain = readout.gains(group)
        result[name] = {"verdict": recovery(gain) if len(group) == size else "incomplete", "gain": gain}
    result["rhythm"] = rhythm(lattices) if complete else {"verdict": "incomplete"}
    result["arms"] = arm_table(good)
    return result


def pack(output: Path, commit: str | None, root: Path) -> dict:
    """This code and run.json/model-final.pt of each model, each checked against its run.json hash."""
    source = Path(__file__).resolve().parent
    files = {f"nglattice/{p.name}": p.read_bytes() for p in sorted(source.glob("*")) if p.suffix in (".py", ".json")}
    found = {}
    with zipfile.ZipFile(root / "runs/colab-heldout/heldout-packet.zip") as old:
        for name in sorted(old.namelist()):
            part = name.split("/")
            if part[0] == "models" and part[-1] == "run.json" and part[1] in LATTICES:
                found["/".join(part[1:3])] = old.read(name), old.read("/".join(part[:3]) + "/model-final.pt")
    for path in sorted((root / "runs/dt-reference").glob("*/models/*/run-*/run.json")):
        found[f"{path.parent.parent.name}/{path.parent.name}"] = path.read_bytes(), (path.parent / "model-final.pt").read_bytes()
    count: dict[str, int] = {}
    for base, (record, weights) in found.items():
        if heldout.sha256_bytes(weights) != json.loads(record)["files"]["model-final.pt"]:
            raise ValueError(f"{base}: the checkpoint is not the one its run.json recorded")
        files[f"models/{base}/run.json"], files[f"models/{base}/model-final.pt"] = record, weights
        study = study_of(base.split("/")[0])
        count[study] = count.get(study, 0) + 1
    if count != {**LATTICES, REFERENCE_NET: REFERENCE_MODELS}:
        raise ValueError(f"unexpected models: {count}")
    manifest = {"commit": commit, "models": count, "created": datetime.now(timezone.utc).isoformat(),
                "sets": {k: {n: v["sha256"] for n, v in group.items()} for k, group in heldout.describe_sets(FAMILY).items()},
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
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default=None)
    p.add_argument("--root", type=Path, default=Path("."))
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    sub.add_parser("decide").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "pack":
        manifest = pack(args.output, args.commit, args.root)
        print(args.output, manifest["models"], args.output.stat().st_size, "bytes sha256", heldout.sha256_file(args.output))
    elif args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.models, args.output)
    else:
        result = decide(readout.load(args.folder))
        (args.folder / "wide.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "arms"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
