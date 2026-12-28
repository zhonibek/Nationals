"""The floor: may a cell stay quiet although it is normalized on its own, and does the network then take the next maze?

    python -m nglattice.colab plan ...                                                  # the campaign, see README
    python -m nglattice.floor pilot --approved-t4 --fits <dir> --constant 1             # the pilot's three numbers and its verdict
    python -m nglattice.floor pack --part arm|reference --output packet.zip --commit <hash>
    python -m nglattice.floor run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.floor decide <dir arm> <dir reference> --earlier <swap check's main results>

LayerNorm divides the drive of a cell by its own standard deviation, so a cell with a weak drive is turned up until it is as loud as the
others. Here a constant stands next to the variance: (d - mean) / sqrt(variance + c^2). A strong drive is normalized as before, a weak one
stays weak. The pool is one cell as before, and nothing else changes. The rule was fixed before any of these networks was trained
(README, "The floor"). `pack` and `decide` need only numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from . import cause, heldout, reading, readout, remedies, silence, swap, swap_wide
from .tuning import describe

PER_ARM, PILOT, REFERENCE = cause.PER_ARM, cause.PILOT_PER_ARM, cause.REFERENCE
CONSTANTS = {1: ("floor", "leaky-layernorm-floor", 9_610_000), 2: ("floor2", "leaky-layernorm-floor2", 9_620_000), 4: ("floor4", "leaky-layernorm-floor4", 9_630_000)}
ENOUGH_QUIET = 0.5  # the pilot's bar for the share of quiet cells; LayerNorm per cell has 0.41, per 32 cells 0.64
FITS = "runs/floor/fits"
DECISION_RULE = (
    "The floor (predeclared 2026-12-28, before any of its networks was trained). One arm of 20 fresh seeds trained on NVIDIA T4s with the "
    "pilot's recipe (5x5 mazes, T = 32, 10,000 steps): LayerNorm per cell with one change, a constant c next to the variance of the drive, "
    "(d - mean) / sqrt(variance + c^2) with c = 1, in training and in use. Reference: the 60 LayerNorm networks trained on T4s, evaluated "
    "again in one session with the arm. Mazes, measures and criteria are those of the study of the cause (swap score, own score, loss, two "
    "criteria), of the reading check (loudness) and of the silence check (share of quiet cells, measured in the usual run). Three steps, "
    "each against the reference: quieter-cells if the arm's mean share of quiet cells is higher by more than 2 pooled s.e.; louder-input if "
    "its mean loudness is higher by more than 2 pooled s.e.; helps or repairs by the study of the cause. Verdict: incomplete if a network is "
    "missing; cannot-solve if fewer than 10 of the 20 networks have an own score of at least 0.5; no-test if the first step fails, because "
    "training then kept every cell busy; otherwise by the other two steps: chain-holds if the arm helps or repairs and its input is louder; "
    "silence-without-loudness if it helps or repairs and its input is not louder; holds-in-part if of the two criteria of the third step only "
    "the one on the means is met; breaks-at-reading if that one is not met either and the input is louder; breaks-at-loudness if it is not "
    "met and the input is not louder. (Amended on 2026-12-28 before any fit: the first version called every arm without a louder input "
    "breaks-at-loudness, also one that helps.) The price is judged on the own score: costs, gains or no-cost-shown. Pilot: the first two seeds run first. Read are the two numbers of the remedies' pilot (exact-match on in at T; "
    "mean exact-match over in and long at 4T) and the share of quiet cells in the usual run. The arm goes on if one of the two networks has "
    "at least 0.9 in the first and 0.5 in the second and the mean share of quiet cells of the two is above 0.5; both then count among the "
    "20. If only the share of quiet cells is too low, the pilot is repeated with c = 2 and then with c = 4, on seeds of their own; the "
    "first constant that passes is used for the whole arm. If no network keeps the task, or no constant passes, the study ends as "
    "does-not-hold or no-test. Nothing about a change of the maze is computed before all 20 networks are trained. Everything else is "
    "descriptive, including every comparison with LayerNorm per 32 cells."
)


def constant_of(study: str, variant: str) -> int | None:
    return next((c for c, (s, v, _) in CONSTANTS.items() if study.split("-r")[0] == s and v == variant), None)


def pilot_verdict(records: list, quiet: list) -> dict:
    """The rule of the pilot for its two networks: do they hold the task, and do their cells stay quiet?"""
    held = [remedies.holds(r) for r in records]
    share = statistics.fmean(quiet)
    word = "does-not-hold" if not any(h["passes"] for h in held) else "goes-on" if share > ENOUGH_QUIET else "too-busy"
    return {"verdict": word, "networks": [{**h, "quiet": q} for h, q in zip(held, quiet)], "quiet": share}


def pilot(fits: Path, constant: int, device=None, count: int | None = None) -> dict:
    """Reads the usual run only: no maze is changed."""
    import torch

    if device is None:
        heldout.require_t4()
    device, study = torch.device("cuda") if device is None else torch.device(device), CONSTANTS[constant][0]
    paths = sorted(Path(fits).rglob(f"models/{study}/run-*/run.json"))
    if len(paths) != PILOT:
        raise ValueError(f"expected {PILOT} networks of the pilot, found {len(paths)}")
    records, quiet, sets = [], [], reading.build(count)
    for path in paths:
        model, record, _ = heldout.load_model(path.parent, device)
        if constant_of(study, record["variant"]) != constant:
            raise ValueError(f"{path}: not a network of this pilot")
        records.append(record)
        quiet.append(statistics.fmean(silence.measure(model, x, device)["quiet"] for x, _ in sets.values()))
    return {"constant": constant, **pilot_verdict(records, quiet)}


def step(reference: list, arm: list, value) -> dict:
    a, b = describe(map(value, reference)), describe(map(value, arm))
    pooled, gap = math.hypot(a["se"], b["se"]), b["mean"] - a["mean"]
    return {"reference": a, "arm": b, "difference": gap, "pooledSe": pooled, "side": "higher" if gap > 2 * pooled else "lower" if gap < -2 * pooled else "not-shown"}


def decide(entries: list, earlier: list = ()) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    arms = {c: [e for e in good if constant_of(e["study"], e["variant"]) == c] for c in CONSTANTS}
    constant, arm = max(arms.items(), key=lambda item: len(item[1]))
    ref = [e for e in remedies.references(good) if constant_of(e["study"], e["variant"]) is None]
    result = {"rule": DECISION_RULE, "constant": constant, "evaluated": len(good), "notEvaluated": [f"{e['study']}/{e['run']}" for e in entries if e not in good]}
    judged = cause.judge(ref, arm)
    if judged["verdict"] in ("incomplete", "cannot-solve"):
        return {**result, "verdict": judged["verdict"], "score": judged}
    quiet = step(ref, arm, lambda e: silence.value(e, "quiet"))
    loud = step(ref, arm, reading.loudness)
    helps, better, louder = judged["verdict"] in ("helps", "repairs"), judged["afterTheChange"]["means"] == "arm", loud["side"] == "higher"
    verdict = ("no-test" if quiet["side"] != "higher" else ("chain-holds" if louder else "silence-without-loudness") if helps else "holds-in-part" if better
               else "breaks-at-reading" if louder else "breaks-at-loudness")
    return {**result, "verdict": verdict, "steps": {"quieter-cells": quiet["side"] == "higher", "louder-input": loud["side"] == "higher", "next-maze": judged["verdict"]},
            "quiet": quiet, "loudness": loud, "score": judged, "price": judged["price"], "wallAdds": step(ref, arm, lambda e: silence.value(e, "wallAdds")),
            "loudnessWithSwapScore": reading.spearman([reading.loudness(e) for e in arm], [swap.swap_score(e) for e in arm]),
            "repeated": cause.repeated(ref, list(earlier)), "table": swap_wide.table(good)}


def pack(part: str, output: Path, commit: str | None, root: Path) -> dict:
    """This code and run.json/model-final.pt of the arm or of the reference, each checked against its record."""
    if part == "reference":
        return remedies.pack("reference", output, commit, root)
    source = Path(__file__).resolve().parent
    files = {f"nglattice/{p.name}": p.read_bytes() for p in sorted(source.glob("*")) if p.suffix in (".py", ".json")}
    found: dict[int, int] = {}
    for path in sorted((Path(root) / FITS).glob("*/models/*/run-*/run.json")):
        record, weights = path.read_bytes(), (path.parent / "model-final.pt").read_bytes()
        parsed, study = json.loads(record), path.parent.parent.name
        constant = constant_of(study, parsed["variant"])
        if constant is None or parsed["status"] != "completed" or heldout.sha256_bytes(weights) != parsed["files"]["model-final.pt"]:
            raise ValueError(f"{path}: not a completed network of this study, or not the recorded checkpoint")
        base = f"models/{study}/{path.parent.name}"
        files[f"{base}/run.json"], files[f"{base}/model-final.pt"] = record, weights
        found[constant] = found.get(constant, 0) + 1
    if PER_ARM not in found.values():
        raise ValueError(f"unexpected networks: {found}")
    manifest = {"commit": commit, "part": part, "models": found, "created": datetime.now(timezone.utc).isoformat(),
                "sets": {**swap_wide.fingerprints(), **reading.fingerprints()}, "files": {name: heldout.sha256_bytes(data) for name, data in files.items()}}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
        bundle.writestr("packet.json", json.dumps(manifest, indent=2))
    return manifest


def run(models_root: Path, output: Path, count: int | None = None, device=None) -> dict:
    """The measures of the study of the cause, of the reading check and of the silence check for every network. Prints progress only."""
    import torch

    manifest = swap_wide.run(models_root, output, count=count, device=device)
    device, clock, sets = torch.device("cuda") if device is None else torch.device(device), time.monotonic(), reading.build(count)
    paths = sorted(output.glob("models/*/run-*.json"))
    for index, path in enumerate(paths, 1):
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry["status"] == "evaluated":
            model, _, _ = heldout.load_model(Path(models_root) / path.parent.name / path.stem, device)
            entry["reading"] = {k: reading.evaluate(model, x, y, device) for k, (x, y) in sets.items()}
            entry["silence"] = {k: silence.measure(model, x, device) for k, (x, _) in sets.items()}
            path.write_text(json.dumps(entry), encoding="utf-8")
        print(f"[reading and silence {index}/{len(paths)}] {path.parent.name}/{path.stem} {entry['status']}", flush=True)
    manifest = {**manifest, "rule": DECISION_RULE, "measures": "nglattice.swap_wide, nglattice.reading and nglattice.silence",
                "sets": {**manifest["sets"], **reading.fingerprints(count)}, "readingSeconds": round(time.monotonic() - clock, 2), "countOverride": count,
                "finished": datetime.now(timezone.utc).isoformat()}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--constant", type=int, choices=tuple(CONSTANTS), required=True)
    p = sub.add_parser("pack")
    p.add_argument("--part", choices=("arm", "reference"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default=None)
    p.add_argument("--root", type=Path, default=Path("."))
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("decide")
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--earlier", type=Path, required=True, help="the swap check's folder with the LayerNorm networks")
    args = parser.parse_args(argv)
    if args.command in ("pilot", "run") and not args.approved_t4:
        parser.error("--approved-t4 is required: this runs only on the approved T4")
    if args.command == "pilot":
        print("PILOT", json.dumps(pilot(args.fits, args.constant)), flush=True)
    elif args.command == "pack":
        manifest = pack(args.part, args.output, args.commit, args.root)
        print(args.output, manifest["models"], args.output.stat().st_size, "bytes sha256", heldout.sha256_file(args.output))
    elif args.command == "run":
        run(args.models, args.output)
    else:
        result = decide([e for folder in args.folders for e in readout.load(folder)], readout.load(args.earlier))
        (args.folders[0] / "floor.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        quiet = lambda v: {k: quiet(w) for k, w in v.items() if k != "values"} if isinstance(v, dict) else v
        print(json.dumps(quiet({k: v for k, v in result.items() if k not in ("table", "rule")}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
