"""The study of the cause: which single change lets LayerNorm networks recover when the maze changes?

    python -m nglattice.colab plan ...                                        # one campaign per arm, see README
    python -m nglattice.cause learns <run.json> ...                           # the pilot's only question
    python -m nglattice.cause pack --part arms|reference --output packet.zip --commit <hash>
    python -m nglattice.cause run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.cause decide <dir arms> <dir reference> --earlier <swap check's main results>

Two arms of 20 fresh seeds, each LayerNorm with exactly one change: the progressive loss of Bansal et al. (2022), or a mean
and variance taken over a territory of 32 cells instead of one cell. Both are compared with the 60 LayerNorm networks of
the swap check, evaluated again in the same session. The measures are those of nglattice.swap_wide. The rule below was
fixed before any of these networks was trained (README, "Study of the cause"). `learns`, `pack` and `decide` need only
numpy.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from . import heldout, readout, rhythm, swap, swap_wide

PER_ARM, REFERENCE_MODELS, PILOT_PER_ARM, MIN_ABLE = 20, 60, 2, 10
REFERENCE = "leaky-layernorm"
ARMS = {  # arm: (study, variant, weight of the progressive loss, first seed)
    "progressive": ("cause-progressive", REFERENCE, 0.01, 9_540_000),
    "territory": ("cause-territory", "leaky-layernorm-territory", 0.0, 9_550_000),
}
LEARNS = 0.9
FITS = "runs/cause/fits"
DECISION_RULE = (
    "Study of the cause (predeclared 2026-12-25): two arms of 20 fresh seeds trained on NVIDIA T4s with the pilot's recipe "
    "(5x5 mazes, T = 32, 10,000 steps), each LayerNorm with one change. progressive: the progressive loss of Bansal et al. "
    "2022 with weight 0.01. territory: one mean and one variance for all channels of a territory of 2x4x4 cells instead of "
    "one cell. Reference: the 60 LayerNorm networks trained on T4s with the same recipe, all already in the swap check, "
    "evaluated again in one session with the two arms; their earlier records only check that the evaluation repeats. "
    "Mazes and measures of the swap check: swap score = mean exact-match on the new mazes over same-in and same-long, 4T "
    "ticks after every maze was replaced with the state kept, averaged over 14 ticks; own score = the same without a "
    "change. One verdict per arm, both primary: cannot-solve if fewer than 10 of its 20 networks have an own score of at "
    "least 0.5; worse if one of the two criteria favours the reference; not-shown if not both favour the arm; helps if "
    "both do; repairs if both do and the arm also keeps, that is, the mean loss (own minus swap score) of its networks "
    "with an own score of at least 0.5, plus 2 s.e., is below 0.1. The criteria: means beyond 2 pooled s.e., and networks "
    "at 0.9 or more, two-sided Fisher p < 0.05. incomplete if a network of the arm or of the reference is missing. The "
    "thresholds are not corrected for two arms. Second question per arm, the price in the usual test: own scores by the "
    "means criterion: costs, gains or no-cost-shown. Pilot: the first two seeds of each arm run first and only their "
    "training accuracy is read, exact-match on the development set in at T after the last step. The arm goes on if at "
    "least one of the two reaches 0.9; then both count among the 20. Otherwise the arm ends there as does-not-learn, and "
    "another version of it needs a new rule and new seeds. Nothing about a change of the maze is computed before "
    "all networks of both arms are trained. Everything else is descriptive, including every comparison with the astrocyte."
)


def learns(record: dict) -> bool:
    """The pilot's question: did this network learn its training task? Reads one number and nothing else."""
    return record["status"] == "completed" and record["final"]["splits"]["in"]["exact"]["T"] >= LEARNS


def arm_of(study: str, variant: str) -> str | None:
    return next((name for name, (s, v, _, _) in ARMS.items() if study.split("-r")[0] == s and v == variant), None)


def judge(reference: list, arm: list) -> dict:
    """One arm against the reference: the verdict and what it rests on."""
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
    kept = swap_wide.group_verdict(arm, PER_ARM)
    sides = (after["means"], after["counts"])
    if kept["able"] < MIN_ABLE:
        verdict = "cannot-solve"
    elif "reference" in sides:
        verdict = "worse"
    elif sides != ("arm", "arm"):
        verdict = "not-shown"
    else:
        verdict = "repairs" if kept["verdict"] == "keeps" else "helps"
    return {"verdict": verdict, "afterTheChange": after, "kept": kept, "usualTest": usual,
            "price": {"reference": "costs", "arm": "gains", "neither": "no-cost-shown"}[usual["means"]]}


def references(entries: list) -> list:
    return [e for e in entries if e["status"] == "evaluated" and e["cells"] == 5 and e["variant"] == REFERENCE
            and arm_of(e["study"], e["variant"]) is None]


def repeated(reference: list, earlier: list) -> dict:
    """How far the reference networks are from their records of the swap check: a check of the evaluation, no verdict."""
    before = {(e["study"], e["run"]): e for e in references(earlier)}
    pairs = [(e, before[e["study"], e["run"]]) for e in reference if (e["study"], e["run"]) in before]
    return {"networks": len(pairs), **{name: max((abs(f(a) - f(b)) for a, b in pairs), default=None)
                                       for name, f in (("largestOwn", swap.own_score), ("largestSwap", swap.swap_score))}}


def decide(entries: list, earlier: list = ()) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    arms = {name: [e for e in good if arm_of(e["study"], e["variant"]) == name] for name in ARMS}
    ref, old = references(good), references(earlier)
    return {"rule": DECISION_RULE, "evaluated": len(good),
            "notEvaluated": [f"{e['study']}/{e['run']}" for e in entries if e not in good],
            "arms": {name: judge(ref, arm) for name, arm in arms.items()}, "repeated": repeated(ref, old),
            "verdictsWithEarlierRecords": {name: judge(old, arm)["verdict"] for name, arm in arms.items()},
            "table": swap_wide.table(good)}


def pack(part: str, output: Path, commit: str | None, root: Path) -> dict:
    """This code and run.json/model-final.pt of the study's networks or of the reference, each checked against its record."""
    source = Path(__file__).resolve().parent
    files = {f"nglattice/{p.name}": p.read_bytes() for p in sorted(source.glob("*")) if p.suffix in (".py", ".json")}
    count: dict[str, int] = {}
    for folder in (FITS,) if part == "arms" else rhythm.REFERENCE_FOLDERS:
        for path in sorted((Path(root) / folder).glob("*/models/*/run-*/run.json")):
            record, weights = path.read_bytes(), (path.parent / "model-final.pt").read_bytes()
            parsed, study = json.loads(record), path.parent.parent.name
            if part == "reference" and parsed["variant"] != REFERENCE:
                continue
            arm = arm_of(study, parsed["variant"]) if part == "arms" else "reference"
            if arm is None or float(parsed["args"].get("progressive") or 0) != (ARMS[arm][2] if part == "arms" else 0):
                raise ValueError(f"{path}: not a network of this study")
            if heldout.sha256_bytes(weights) != parsed["files"]["model-final.pt"]:
                raise ValueError(f"{path}: the checkpoint is not the one its run.json recorded")
            base = f"models/{study}/{path.parent.name}"
            if f"{base}/run.json" in files:
                raise ValueError(f"{base} twice")
            files[f"{base}/run.json"], files[f"{base}/model-final.pt"] = record, weights
            count[arm] = count.get(arm, 0) + 1
    wanted = PER_ARM if part == "arms" else REFERENCE_MODELS
    if not count or set(count.values()) != {wanted}:
        raise ValueError(f"unexpected networks: {count}, wanted {wanted} each")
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
    sub.add_parser("learns").add_argument("records", type=Path, nargs="+")
    p = sub.add_parser("pack")
    p.add_argument("--part", choices=("arms", "reference"), required=True)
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
    if args.command == "learns":
        for path in args.records:
            record = json.loads(path.read_text(encoding="utf-8"))
            print(record["variant"], "progressive", record["args"]["progressive"], "seed", record["seed"],
                  "learns" if learns(record) else "does not learn", f"{record['seconds'] / 60:.0f} min")
    elif args.command == "pack":
        manifest = pack(args.part, args.output, args.commit, args.root)
        print(args.output, manifest["models"], args.output.stat().st_size, "bytes sha256", heldout.sha256_file(args.output))
    elif args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.models, args.output)
    else:
        result = decide([e for folder in args.folders for e in readout.load(folder)], readout.load(args.earlier))
        (args.folders[0] / "cause.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k not in ("table", "rule")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
