"""The reverse change: does an astrocyte that sees one cell still let the network leave the old maze?

    python -m nglattice.onecell may-start <cause.json>                        # the condition for training anything
    python -m nglattice.colab plan ...                                        # the campaign, see README
    python -m nglattice.cause learns <run.json> ...                           # the pilot's only question
    python -m nglattice.onecell pack --part arm|reference --output packet.zip --commit <hash>
    python -m nglattice.onecell run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.onecell decide <dir arm> <dir reference> --earlier <swap main results> <swap rest results>

The study of the cause gives LayerNorm the astrocyte's territory. This study takes the territory away from the astrocyte: 20
fresh networks whose astrocytes see one cell each, against the 35 original astrocyte networks trained on T4s, evaluated again
in the same session. The rule below was fixed before the verdict of the study of the cause was known (README, "The reverse
change"). Only `run` needs PyTorch.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from . import heldout, readout, rhythm, swap, swap_wide

PER_ARM, REFERENCE_MODELS, PILOT, MIN_ABLE = 20, 35, 2, 10
STUDY, ARM, REFERENCE, FIRST_SEED = "onecell", "leaky-astro-onecell", "leaky-astro", 9_560_000
REFERENCE_STUDIES = {"astro-rhythm": 20, "platform-t4": 15}  # the original astrocytes trained on T4s, all in the swap check
FITS, REFERENCE_FOLDERS = "runs/onecell/fits", ("runs/rhythm/fits", "runs/platform-t4")
STARTS_AFTER = ("repairs", "helps")
DECISION_RULE = (
    "The reverse change (predeclared 2026-12-26, before the verdict of the study of the cause was known). It starts only if "
    "the territory arm of that study ends as repairs or helps; otherwise nothing is trained. One arm of 20 fresh seeds "
    "trained on NVIDIA T4s with the pilot's recipe (5x5 mazes, T = 32, 10,000 steps): the original astrocyte with one unit "
    "per cell and no diffusion between units, so that a cell's regulator sees that cell alone. Reference: the 35 original "
    "astrocyte networks trained on T4s with the same recipe, evaluated again in one session with the arm; their earlier "
    "records only check that the evaluation repeats. Mazes and measures of the swap check: swap score = mean exact-match on "
    "the new mazes over same-in and same-long, 4T ticks after every maze was replaced with the state kept, averaged over 14 "
    "ticks; own score = the same without a change; loss = own minus swap score, over networks with an own score of at least "
    "0.5. The criteria on the swap score: means beyond 2 pooled s.e., and networks at 0.9 or more, two-sided Fisher p < "
    "0.05. cannot-solve if fewer than 10 of the 20 networks have an own score of at least 0.5; loses if both criteria favour "
    "the reference and the arm's mean loss exceeds the reference's by more than 2 pooled s.e.; weaker if both favour the "
    "reference without that larger loss; keeps if neither favours the reference and the arm's mean loss plus 2 s.e. is "
    "below 0.1; unclear otherwise; incomplete if a network of the arm or of the reference is missing. Second question, the "
    "price in the usual test: own scores by the means criterion: costs, gains or no-cost-shown. Pilot: the first two seeds "
    "run first and only their training accuracy is read, exact-match on the development set in at T after the last step. The "
    "arm goes on if at least one reaches 0.9; then both count among the 20. Otherwise it ends as does-not-learn. Nothing "
    "about a change of the maze is computed before all 20 are trained. Everything else is descriptive, including every "
    "comparison with LayerNorm."
)


def may_start(cause: dict) -> bool:
    """The condition: the study of the cause points at the territory."""
    return cause["arms"]["territory"]["verdict"] in STARTS_AFTER


def group_of(study: str, variant: str) -> str | None:
    """'arm', 'reference' or None for a network that belongs to neither. Replacement fits have a study name ending in -rN."""
    if variant == ARM and study.split("-r")[0] == STUDY:
        return "arm"
    return "reference" if variant == REFERENCE and study in REFERENCE_STUDIES else None


def judge(reference: list, arm: list) -> dict:
    if len(reference) != REFERENCE_MODELS or len(arm) != PER_ARM:
        return {"verdict": "incomplete", "networks": [len(reference), len(arm)]}
    side = {"layernorm": "reference", "astrocyte": "arm", "neither": "neither"}  # rhythm.compare names its two arms so

    def compare(measure):
        r = rhythm.compare([measure(e) for e in reference], [measure(e) for e in arm])
        ref, new = (r["arms"][k] for k in (rhythm.REFERENCE, rhythm.CANDIDATE))
        return {"reference": ref, "arm": new, "armMinusReference": r["astrocyteMinusLayernorm"], "pooledSe": r["pooledSe"],
                "ratio": r["ratio"], "fisherP": r["fisherP"], "means": side[r["means"]], "counts": side[r["counts"]],
                "atLeast09": {"reference": r["atLeast09"][rhythm.REFERENCE], "arm": r["atLeast09"][rhythm.CANDIDATE]}}

    after, usual = compare(swap.swap_score), compare(swap.own_score)
    kept = {"reference": swap_wide.group_verdict(reference, REFERENCE_MODELS), "arm": swap_wide.group_verdict(arm, PER_ARM)}
    sides, larger = (after["means"], after["counts"]), None
    if kept["arm"]["able"] < MIN_ABLE:
        verdict = "cannot-solve"
    else:
        a, b = kept["reference"]["loss"], kept["arm"]["loss"]
        pooled = (a["se"] ** 2 + b["se"] ** 2) ** 0.5
        larger = {"difference": b["mean"] - a["mean"], "pooledSe": pooled,
                  "beyond": b["mean"] - a["mean"] > 2 * pooled}
        if sides == ("reference", "reference"):
            verdict = "loses" if larger["beyond"] else "weaker"
        else:
            verdict = "keeps" if "reference" not in sides and kept["arm"]["verdict"] == "keeps" else "unclear"
    return {"verdict": verdict, "afterTheChange": after, "largerLoss": larger, "kept": kept, "usualTest": usual,
            "price": {"reference": "costs", "arm": "gains", "neither": "no-cost-shown"}[usual["means"]]}


def pick(entries: list, group: str) -> list:
    return [e for e in entries if e["status"] == "evaluated" and e["cells"] == 5 and group_of(e["study"], e["variant"]) == group]


def repeated(reference: list, earlier: list) -> dict:
    """How far the reference networks are from their records of the swap check: a check of the evaluation, no verdict."""
    before = {(e["study"], e["run"]): e for e in pick(earlier, "reference")}
    pairs = [(e, before[e["study"], e["run"]]) for e in reference if (e["study"], e["run"]) in before]
    return {"networks": len(pairs), **{name: max((abs(f(a) - f(b)) for a, b in pairs), default=None)
                                       for name, f in (("largestOwn", swap.own_score), ("largestSwap", swap.swap_score))}}


def decide(entries: list, earlier: list = ()) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    arm, reference = pick(good, "arm"), pick(good, "reference")
    return {"rule": DECISION_RULE, "evaluated": len(good),
            "notEvaluated": [f"{e['study']}/{e['run']}" for e in entries if e not in good], **judge(reference, arm),
            "repeated": repeated(reference, list(earlier)),
            "verdictWithEarlierRecords": judge(pick(list(earlier), "reference"), arm)["verdict"], "table": swap_wide.table(good)}


def pack(part: str, output: Path, commit: str | None, root: Path) -> dict:
    """This code and run.json/model-final.pt of the arm or of the reference, each checked against its record."""
    source = Path(__file__).resolve().parent
    files = {f"nglattice/{p.name}": p.read_bytes() for p in sorted(source.glob("*")) if p.suffix in (".py", ".json")}
    count = 0
    for folder in (FITS,) if part == "arm" else REFERENCE_FOLDERS:
        for path in sorted((Path(root) / folder).glob("*/models/*/run-*/run.json")):
            record, weights = path.read_bytes(), (path.parent / "model-final.pt").read_bytes()
            parsed, study = json.loads(record), path.parent.parent.name
            group = group_of(study, parsed["variant"])
            if part == "reference" and group is None:
                continue  # the platform check's folder also holds its LayerNorm networks
            if group != part or float(parsed["args"].get("progressive") or 0):
                raise ValueError(f"{path}: not a network of this study")
            if heldout.sha256_bytes(weights) != parsed["files"]["model-final.pt"]:
                raise ValueError(f"{path}: the checkpoint is not the one its run.json recorded")
            base = f"models/{study}/{path.parent.name}"
            if f"{base}/run.json" in files:
                raise ValueError(f"{base} twice")
            files[f"{base}/run.json"], files[f"{base}/model-final.pt"] = record, weights
            count += 1
    wanted = PER_ARM if part == "arm" else REFERENCE_MODELS
    if count != wanted:
        raise ValueError(f"unexpected networks: {count}, wanted {wanted}")
    manifest = {"commit": commit, "part": part, "models": count, "created": datetime.now(timezone.utc).isoformat(),
                "sets": swap_wide.fingerprints(), "files": {name: heldout.sha256_bytes(data) for name, data in files.items()}}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
        bundle.writestr("packet.json", json.dumps(manifest, indent=2))
    return manifest


def run(models_root: Path, output: Path, **options) -> dict:
    """The evaluation of nglattice.swap_wide, recorded under this study's rule."""
    manifest = {**swap_wide.run(models_root, output, **options), "rule": DECISION_RULE, "measures": "nglattice.swap_wide"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("may-start").add_argument("cause", type=Path)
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
    p.add_argument("folders", type=Path, nargs=2)
    p.add_argument("--earlier", type=Path, nargs="+", required=True, help="the swap check's folders with the astrocytes")
    args = parser.parse_args(argv)
    if args.command == "may-start":
        ok = may_start(json.loads(args.cause.read_text(encoding="utf-8")))
        print("the reverse change may start" if ok else "the condition is not met: nothing is trained")
        return 0 if ok else 1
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
        (args.folders[0] / "onecell.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k not in ("table", "rule")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
