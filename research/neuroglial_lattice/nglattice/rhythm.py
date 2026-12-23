"""The rhythm study: does the published astrocyte beat LayerNorm once the answer is averaged over a cycle?

    python -m nglattice.rhythm pack --output packet.zip --commit <hash>            # evaluation packet, after the fits
    python -m nglattice.rhythm run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.rhythm decide <dir>                                        # writes rhythm.json
    python -m nglattice.rhythm bar                                                 # what the counts criterion needs

The read-out check (2026-12-23) was run to test the tuned astrocyte. In its descriptive part the published, untuned
astrocyte (`leaky-astro`) read 0.973 on averaged extrapolation with all 15 seeds at 0.9 or more, against 0.897 and 43 of
60 for the LayerNorm models trained on T4s. Those seeds were known and the comparison was one of several, so this study
trains the published astrocyte on fresh seeds and reads it on fresh mazes. The rule below was fixed before any of its
fits (README, "Rhythm study"). `pack`, `decide` and `bar` need only numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from . import heldout, readout
from .confirm import THRESHOLD, criterion_counts, criterion_means, mann_whitney
from .tuning import describe, fisher_two_sided

FAMILY = "rhythm-2026-12-23"
CANDIDATE, REFERENCE = "leaky-astro", "leaky-layernorm"
STUDY = "astro-rhythm"
REPLACEMENT_STUDY = re.compile(r"^astro-rhythm-r\d+$")
PLANNED_SEEDS, REPLACEMENT_SEEDS = (9_530_000, 9_530_019), (9_530_100, 9_530_199)
MIN_SEEDS = 15
REFERENCE_MODELS = 60  # every LayerNorm model trained on a T4: confirmation 30, stage B 15, platform check 15
REFERENCE_FOLDERS = ("runs/confirm/fits", "runs/tuning-stage-b", "runs/platform-t4")
DECISION_RULE = (
    "Rhythm study (predeclared 2026-12-23): the published astrocyte leaky-astro on 20 fresh seeds (9,530,000-9,530,019), "
    "trained as the naive arms of the pilot (5x5 mazes, T = 32, 10,000 steps, no progressive loss) on NVIDIA T4s, "
    "against all 60 leaky-layernorm models already trained on T4s with the same recipe. Every model is evaluated on the "
    "fresh family rhythm-2026-12-23 with the averaged read-out of the read-out check: at tick t, the mean output "
    "probability over the 14 ticks t-13..t, threshold 0.5. Question 1 (primary): per model, extrapolation = mean "
    "exact-match over same-in@4T, same-long@2T and same-long@4T. Means criterion: 'astrocyte' if its mean exceeds "
    "LayerNorm's by more than 2 pooled s.e., 'layernorm' if it is below by more than 2, 'neither' otherwise. Counts "
    "criterion: models at 0.9 or more, two-sided Fisher p < 0.05, for the arm with the larger share. Verdict: "
    "astrocyte-better if both say 'astrocyte'; astrocyte-better-on-means-only or -on-counts-only if one does and the "
    "other says 'neither'; layernorm-better if either says 'layernorm'; not-confirmed if both say 'neither'; incomplete "
    "with fewer than 15 preserved astrocyte seeds or any LayerNorm model not evaluated. Question 2 (secondary): the "
    "means criterion on larger@4T (9x9 mazes), averaged read-out: astrocyte-better-on-larger, layernorm-better-on-larger "
    "or not-confirmed-on-larger. Everything else is descriptive, including every single-tick number."
)


def larger(entry: dict, tick: int = 4) -> float:
    return entry["sets"]["larger"]["averaged"][str(readout.WINDOW)][tick * entry["ticks"] - 1]


def belongs(entry: dict) -> bool:
    """A completed fit of this study with a planned or replacement seed."""
    seed, study = entry.get("seed") or 0, entry.get("study") or ""
    planned = study == STUDY and PLANNED_SEEDS[0] <= seed <= PLANNED_SEEDS[1]
    replaced = bool(REPLACEMENT_STUDY.match(study)) and REPLACEMENT_SEEDS[0] <= seed <= REPLACEMENT_SEEDS[1]
    return entry.get("variant") == CANDIDATE and entry.get("trainingStatus") == "completed" and (planned or replaced)


def counts_side(n_ref: int, ref: int, n_astro: int, astro: int) -> tuple:
    """(criterion, p). The arms differ in size, so the direction comes from the shares, not from the raw counts."""
    p = fisher_two_sided(n_ref, ref, n_astro, astro)
    return criterion_counts(n_ref / ref, n_astro / astro, p), p


def combine(means: str, counts: str) -> str:
    if "layernorm" in (means, counts):
        return "layernorm-better"
    if means == counts == "astrocyte":
        return "astrocyte-better"
    if means == "astrocyte":
        return "astrocyte-better-on-means-only"
    if counts == "astrocyte":
        return "astrocyte-better-on-counts-only"
    return "not-confirmed"


def compare(ref: list, astro: list) -> dict:
    a, b = describe(ref), describe(astro)
    gap, pooled = b["mean"] - a["mean"], math.hypot(a["se"], b["se"])
    good = {REFERENCE: sum(v >= THRESHOLD for v in ref), CANDIDATE: sum(v >= THRESHOLD for v in astro)}
    counts, p = counts_side(good[REFERENCE], len(ref), good[CANDIDATE], len(astro))
    return {"arms": {REFERENCE: a, CANDIDATE: b}, "astrocyteMinusLayernorm": gap, "pooledSe": pooled,
            "ratio": gap / pooled if pooled else math.copysign(math.inf, gap), "atLeast09": good, "fisherP": p,
            "means": criterion_means(-gap, pooled), "counts": counts, "mannWhitney": mann_whitney(astro, ref)}


def decide(entries: list) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    astro = [e for e in good if belongs(e)]
    ref = [e for e in good if e.get("variant") == REFERENCE]
    stray = [f"{e['study']}/{e['run']}" for e in entries if e not in astro and e not in ref]
    result = {"rule": DECISION_RULE, "evaluated": {REFERENCE: len(ref), CANDIDATE: len(astro)}, "notCounted": stray}
    if len({e["seed"] for e in astro}) != len(astro):
        raise ValueError("a seed of the study appears twice")
    if len(astro) < MIN_SEEDS or len(ref) != REFERENCE_MODELS:
        result["verdict"] = "incomplete"
        return result
    primary = compare([readout.extrapolation(e, "averaged") for e in ref],
                      [readout.extrapolation(e, "averaged") for e in astro])
    second = compare([larger(e) for e in ref], [larger(e) for e in astro])
    result.update(verdict=combine(primary["means"], primary["counts"]), primary=primary,
                  largerVerdict={"astrocyte": "astrocyte-better-on-larger", "layernorm": "layernorm-better-on-larger",
                                 "neither": "not-confirmed-on-larger"}[second["means"]], larger=second,
                  report=readout.report(ref + astro, CANDIDATE),
                  byLayernormStudy={s: describe(readout.extrapolation(e, "averaged") for e in ref if e["study"].startswith(s))
                                    for s in ("astro-confirm", "astro-tuning-b", "platform-t4")})
    return result


def pack(output: Path, commit: str | None, root: Path) -> dict:
    """The evaluation packet: this code, the study's preserved fits and the 60 LayerNorm models, hashes checked."""
    source = Path(__file__).resolve().parent
    files = {f"nglattice/{p.name}": p.read_bytes() for p in sorted(source.glob("*")) if p.suffix in (".py", ".json")}
    count = {CANDIDATE: 0, REFERENCE: 0}
    for folder in ("runs/rhythm/fits", *REFERENCE_FOLDERS):
        for path in sorted((root / folder).glob("*/models/*/run-*/run.json")):
            record, weights = json.loads(path.read_bytes()), (path.parent / "model-final.pt").read_bytes()
            wanted = CANDIDATE if folder == "runs/rhythm/fits" else REFERENCE
            if record["variant"] != wanted:
                continue
            base = f"models/{path.parent.parent.name}/{path.parent.name}"
            if heldout.sha256_bytes(weights) != record["files"]["model-final.pt"]:
                raise ValueError(f"{base}: the checkpoint is not the one its run.json recorded")
            files[f"{base}/run.json"], files[f"{base}/model-final.pt"] = path.read_bytes(), weights
            count[wanted] += 1
    manifest = {"commit": commit, "models": count, "created": datetime.now(timezone.utc).isoformat(),
                "sets": {k: v["sha256"] for k, v in heldout.describe_sets(FAMILY)["5x5/L24"].items()},
                "files": {name: heldout.sha256_bytes(data) for name, data in files.items()}}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
        bundle.writestr("packet.json", json.dumps(manifest, indent=2))
    return manifest


def bar(ref_good: int = 43) -> dict:
    """For n astrocyte seeds, the fewest at 0.9 or more that pass the counts criterion if LayerNorm has ref_good of 60."""
    out = {}
    for n in range(MIN_SEEDS, 21):
        passing = [k for k in range(n + 1) if counts_side(ref_good, REFERENCE_MODELS, k, n)[0] == "astrocyte"]
        out[n] = min(passing) if passing else None
    return out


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
    sub.add_parser("bar")
    args = parser.parse_args(argv)
    if args.command == "pack":
        manifest = pack(args.output, args.commit, args.root)
        print(args.output, manifest["models"], args.output.stat().st_size, "bytes sha256",
              heldout.sha256_file(args.output))
    elif args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        readout.run(args.models, args.output, family=FAMILY, rule=DECISION_RULE)
    elif args.command == "decide":
        result = decide(readout.load(args.folder))
        (args.folder / "rhythm.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k not in ("rule", "report")}, indent=2))
    else:
        print(json.dumps(bar()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
