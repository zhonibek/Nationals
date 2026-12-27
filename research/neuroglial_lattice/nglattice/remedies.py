"""The remedies: does LayerNorm per cell leave the old maze if its input stays loud, or if it was trained from used states?

    python -m nglattice.colab plan ...                                        # one campaign per arm, see README
    python -m nglattice.remedies holds <run.json> ...                         # the pilot's only question
    python -m nglattice.remedies pack --part arms|reference --output packet.zip --commit <hash>
    python -m nglattice.remedies run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.remedies decide <dir arms> <dir reference> --earlier <swap check's main results>

Three arms of 20 fresh seeds. All keep one mean and variance per cell. In `loud` the input is four times as large, in `split` it is
normalized apart from the recurrent signal, in `used` half of the training batches start from the state that the batch before
left. All are compared with the 60 LayerNorm networks of the study of the cause (nglattice.cause), whose rule and measures are
used again; loudness is that of the reading check (nglattice.reading). The rule below was fixed before any of these networks was
trained and before the verdict of the reading check was known (README, "The remedies"). `holds`, `pack` and `decide` need only numpy.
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

from . import cause, heldout, reading, readout, rhythm, swap, swap_wide
from .tuning import describe

PER_ARM, PILOT_PER_ARM = cause.PER_ARM, cause.PILOT_PER_ARM
REFERENCE = cause.REFERENCE
ARMS = {  # arm: (study, variant, probability of a used start in training, first seed)
    "loud": ("remedy-loud", "leaky-layernorm-loud", 0.0, 9_570_000),
    "split": ("remedy-split", "leaky-layernorm-split", 0.0, 9_580_000),
    "used": ("remedy-used", REFERENCE, 0.5, 9_600_000),
}
LEARNS, HOLDS = 0.9, 0.5
FITS = "runs/remedies/fits"
DECISION_RULE = (
    "The remedies (predeclared 2026-12-27, before the verdict of the reading check was known): three arms of 20 fresh seeds trained "
    "on NVIDIA T4s with the pilot's recipe (5x5 mazes, T = 32, 10,000 steps), each LayerNorm per cell with one change. loud: the "
    "encoded input is multiplied by 4 at every tick, in training and in use. split: the recurrent signal and the input are "
    "normalized separately, each per cell with its own learned scale and shift, and then added. used: each training batch starts "
    "with probability one half from the state that the network was left in by the batch before, without gradients into it, and "
    "otherwise from a blank state. Reference, mazes, measures and verdicts are those of the study of the cause: the 60 LayerNorm "
    "networks trained on T4s, evaluated again in one session with the arms; swap score = mean exact-match on the new mazes over "
    "same-in and same-long, 4T ticks after every maze was replaced with the state kept, averaged over 14 ticks; own score = the "
    "same without a change. One verdict per arm, all primary: cannot-solve if fewer than 10 of its 20 networks have an own "
    "score of at least 0.5; worse if one of the two criteria favours the reference; not-shown if not both favour the arm; helps if "
    "both do; repairs if both do and the mean loss (own minus swap score) of its networks with an own score of at least 0.5, "
    "plus 2 s.e., is below 0.1. The criteria: means beyond 2 pooled s.e., and networks at 0.9 or more, two-sided Fisher p < 0.05. "
    "incomplete if a network is missing. The thresholds are not corrected for three arms. Second question per arm, the price: own "
    "scores by the means criterion: costs, gains or no-cost-shown. Third question per arm, loudness (nglattice.reading, measured "
    "before any change of the maze): louder if the arm's mean exceeds the reference's by more than 2 pooled s.e., quieter if the "
    "reverse holds, not-shown otherwise. The arms loud and split are a test of the cause only if they are louder: a loud arm that is "
    "louder and helps or repairs says that a quiet input is a cause; one that is louder and does not help says that it is not "
    "enough. Pilot: the first two seeds of each arm run first and two numbers of each are read, both on the development mazes "
    "without any change: exact-match on in at T, and the mean exact-match over in and long at 4T, read at that tick. An arm goes on "
    "if at least one of its two networks has at least 0.9 in the first and at least 0.5 in the second; then both count among the 20. "
    "Otherwise it ends there as does-not-hold. Nothing about a change of the maze is computed for these networks before all networks "
    "of all arms are trained. Everything else is descriptive, including every comparison with the astrocyte and with LayerNorm over "
    "a territory."
)


def holds(record: dict) -> dict:
    """The pilot's two numbers of one network and whether it passes: does it learn the task, and does it keep the answer to 4T?"""
    splits = record["final"]["splits"]
    learnt = splits["in"]["exact"]["T"]
    kept = statistics.fmean(splits[s]["exact"]["4T"] for s in ("in", "long"))
    return {"inAtT": learnt, "inAndLongAt4T": kept, "passes": record["status"] == "completed" and learnt >= LEARNS and kept >= HOLDS}


def arm_of(study: str, variant: str) -> str | None:
    return next((name for name, (s, v, _, _) in ARMS.items() if study.split("-r")[0] == s and v == variant), None)


def compare_loudness(reference: list, arm: list) -> dict:
    a, b = describe(map(reading.loudness, reference)), describe(map(reading.loudness, arm))
    pooled, gap = math.hypot(a["se"], b["se"]), b["mean"] - a["mean"]
    return {"verdict": "louder" if gap > 2 * pooled else "quieter" if gap < -2 * pooled else "not-shown", "reference": a, "arm": b,
            "difference": gap, "pooledSe": pooled}


def references(entries: list) -> list:
    return [e for e in entries if e["status"] == "evaluated" and e["cells"] == 5 and e["variant"] == REFERENCE
            and arm_of(e["study"], e["variant"]) is None and not e["study"].startswith("cause-")]


def decide(entries: list, earlier: list = ()) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    arms = {name: [e for e in good if arm_of(e["study"], e["variant"]) == name] for name in ARMS}
    ref = references(good)
    verdicts = {}
    for name, arm in arms.items():
        verdicts[name] = cause.judge(ref, arm)
        if verdicts[name]["verdict"] != "incomplete":
            verdicts[name]["loudness"] = compare_loudness(ref, arm)
            verdicts[name]["loudnessWithSwapScore"] = reading.spearman([reading.loudness(e) for e in arm], [swap.swap_score(e) for e in arm])
    return {"rule": DECISION_RULE, "evaluated": len(good), "notEvaluated": [f"{e['study']}/{e['run']}" for e in entries if e not in good],
            "arms": verdicts, "repeated": cause.repeated(ref, list(earlier)), "table": swap_wide.table(good),
            "reading": {name: reading.row(group) for name, group in (("reference", ref), *arms.items()) if group}}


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
            wanted = ARMS[arm][2] if part == "arms" and arm else 0
            if arm is None or float(parsed["args"].get("used_start") or 0) != wanted or float(parsed["args"].get("progressive") or 0):
                raise ValueError(f"{path}: not a network of this study")
            if heldout.sha256_bytes(weights) != parsed["files"]["model-final.pt"]:
                raise ValueError(f"{path}: the checkpoint is not the one its run.json recorded")
            base = f"models/{study}/{path.parent.name}"
            if f"{base}/run.json" in files:
                raise ValueError(f"{base} twice")
            files[f"{base}/run.json"], files[f"{base}/model-final.pt"] = record, weights
            count[arm] = count.get(arm, 0) + 1
    if not count or set(count.values()) != {PER_ARM if part == "arms" else cause.REFERENCE_MODELS}:
        raise ValueError(f"unexpected networks: {count}")
    manifest = {"commit": commit, "part": part, "models": count, "created": datetime.now(timezone.utc).isoformat(),
                "sets": {**swap_wide.fingerprints(), **reading.fingerprints()},
                "files": {name: heldout.sha256_bytes(data) for name, data in files.items()}}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
        bundle.writestr("packet.json", json.dumps(manifest, indent=2))
    return manifest


def run(models_root: Path, output: Path, count: int | None = None, device=None, **options) -> dict:
    """The evaluation of nglattice.swap_wide, then the reading check's measures added to every record, under this study's rule."""
    import torch

    manifest = swap_wide.run(models_root, output, device=device, **options)
    device, clock = torch.device("cuda") if device is None else torch.device(device), time.monotonic()
    sets = reading.build(count)
    paths = sorted(output.glob("models/*/run-*.json"))
    for index, path in enumerate(paths, 1):
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry["status"] == "evaluated":
            model, _, _ = heldout.load_model(Path(models_root) / path.parent.name / path.stem, device)
            entry["reading"] = {k: reading.evaluate(model, x, y, device) for k, (x, y) in sets.items()}
            path.write_text(json.dumps(entry), encoding="utf-8")
        print(f"[reading {index}/{len(paths)}] {path.parent.name}/{path.stem} {entry['status']}", flush=True)
    manifest = {**manifest, "rule": DECISION_RULE, "measures": "nglattice.swap_wide and nglattice.reading",
                "sets": {**manifest["sets"], **reading.fingerprints(count)}, "readingSeconds": round(time.monotonic() - clock, 2),
                "readingCountOverride": count, "finished": datetime.now(timezone.utc).isoformat()}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("holds").add_argument("records", type=Path, nargs="+")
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
    if args.command == "holds":
        for path in args.records:
            record = json.loads(path.read_text(encoding="utf-8"))
            print(record["variant"], "used start", record["args"].get("used_start"), "seed", record["seed"], json.dumps(holds(record)),
                  f"{record['seconds'] / 60:.0f} min")
    elif args.command == "pack":
        manifest = pack(args.part, args.output, args.commit, args.root)
        print(args.output, manifest["models"], args.output.stat().st_size, "bytes sha256", heldout.sha256_file(args.output))
    elif args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.models, args.output)
    else:
        result = decide([e for folder in args.folders for e in readout.load(folder)], readout.load(args.earlier))
        (args.folders[0] / "remedies.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        quiet = lambda v: {k: quiet(w) for k, w in v.items() if k != "values"} if isinstance(v, dict) else v
        print(json.dumps(quiet({k: v for k, v in result.items() if k not in ("table", "rule", "reading")}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
