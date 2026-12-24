"""Held-out evaluation: every trained lattice on fresh mazes from the reserved seed range. Evaluation only.

    python -m nglattice.heldout pack --archives <dir with pilot.tar.gz ...> --output packet.zip
    python -m nglattice.heldout run --approved-colab-t4 --models <packet>/models --output <dir>
    python -m nglattice.heldout summarize <output dir>
    python -m nglattice.heldout fingerprints

`run` needs the approved NVIDIA T4 and refuses any other device. It reads <study>/run-NN/run.json and
model-final.pt as the campaigns wrote them; a checkpoint whose SHA-256 differs from the one its run.json recorded
is reported and not evaluated. Nothing is trained and no weight changes.

The sets come from FINAL_RESERVED_SEEDS, which no training run or earlier evaluation used. For each training task
there are three: mazes of the training size with paths up to the training length ("same-in") and up to twice it
("same-long"), and larger mazes ("larger") read at up to 8 times the training ticks. The decision rule below and in
README.md was fixed before this module ran on a GPU. `summarize` and `fingerprints` need only numpy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import re
import statistics
import sys
import tarfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import tasks

# (training maze cells, training max path length) -> sets: (name, seed, maze cells, min len, max len, count, factors)
HELDOUT_SETS = {
    (5, 24): (("same-in", 8_500_001, 5, 2, 24, 1024, (1, 2, 4)),
              ("same-long", 8_500_002, 5, 25, 48, 1024, (1, 2, 4)),
              ("larger", 8_500_003, 9, 2, 96, 512, (1, 2, 4, 8))),
    (7, 48): (("same-in", 8_500_011, 7, 2, 48, 1024, (1, 2, 4)),
              ("same-long", 8_500_012, 7, 49, 96, 1024, (1, 2, 4)),
              ("larger", 8_500_013, 13, 2, 192, 512, (1, 2, 4, 8))),
}
# Fresh sets for the astrocyte tuning study's confirmation (predeclared 2026-11-23): no model was evaluated on them before.
TUNING_SETS = {
    (5, 24): (("same-in", 8_500_021, 5, 2, 24, 1024, (1, 2, 4)),
              ("same-long", 8_500_022, 5, 25, 48, 1024, (1, 2, 4)),
              ("larger", 8_500_023, 9, 2, 96, 512, (1, 2, 4, 8))),
}
# Fresh sets for the confirmation at 30 seeds per arm (predeclared 2026-12-13): no model was evaluated on them before.
CONFIRM_SETS = {
    (5, 24): (("same-in", 8_500_031, 5, 2, 24, 1024, (1, 2, 4)),
              ("same-long", 8_500_032, 5, 25, 48, 1024, (1, 2, 4)),
              ("larger", 8_500_033, 9, 2, 96, 512, (1, 2, 4, 8))),
}
# Fresh sets for the read-out check (predeclared 2026-12-23): no model was evaluated on them before.
READOUT_SETS = {
    (5, 24): (("same-in", 8_500_041, 5, 2, 24, 1024, (1, 2, 4)),
              ("same-long", 8_500_042, 5, 25, 48, 1024, (1, 2, 4)),
              ("larger", 8_500_043, 9, 2, 96, 512, (1, 2, 4, 8))),
}
# Fresh sets for the rhythm study (predeclared 2026-12-23): no model was evaluated on them before.
RHYTHM_SETS = {
    (5, 24): (("same-in", 8_500_051, 5, 2, 24, 1024, (1, 2, 4)),
              ("same-long", 8_500_052, 5, 25, 48, 1024, (1, 2, 4)),
              ("larger", 8_500_053, 9, 2, 96, 512, (1, 2, 4, 8))),
}
# Fresh sets for the wider read-out check (predeclared 2026-12-24): no model was evaluated on them before.
WIDE_SETS = {
    (5, 24): (("same-in", 8_500_061, 5, 2, 24, 1024, (1, 2, 4)),
              ("same-long", 8_500_062, 5, 25, 48, 1024, (1, 2, 4)),
              ("larger", 8_500_063, 9, 2, 96, 512, (1, 2, 4, 8))),
    (7, 48): (("same-in", 8_500_071, 7, 2, 48, 1024, (1, 2, 4)),
              ("same-long", 8_500_072, 7, 49, 96, 1024, (1, 2, 4)),
              ("larger", 8_500_073, 13, 2, 192, 512, (1, 2, 4, 8))),
}
# Fresh sets for the swap check (predeclared 2026-12-24): no model was evaluated on them before.
SWAP_SETS = {
    (5, 24): (("same-in", 8_500_081, 5, 2, 24, 1024, (1, 2, 4)),
              ("same-long", 8_500_082, 5, 25, 48, 1024, (1, 2, 4)),
              ("larger", 8_500_083, 11, 2, 144, 512, (1, 2, 4, 8)),
              ("largest", 8_500_084, 13, 2, 192, 256, (1, 2, 4, 8))),
    (7, 48): (("same-in", 8_500_091, 7, 2, 48, 1024, (1, 2, 4)),
              ("same-long", 8_500_092, 7, 49, 96, 1024, (1, 2, 4))),
}
FAMILIES = {"heldout-2026-11-17": HELDOUT_SETS, "tuning-2026-11-23": TUNING_SETS, "confirm-2026-12-13": CONFIRM_SETS,
            "readout-2026-12-23": READOUT_SETS, "rhythm-2026-12-23": RHYTHM_SETS,
            "readout-wide-2026-12-24": WIDE_SETS, "swap-2026-12-24": SWAP_SETS}
DEFAULT_FAMILY = "heldout-2026-11-17"
STUDIES = ("pilot", "h1-7x7", "damping", "progressive")  # archive names written by run_pilot.sh / run_study.sh
PRIMARY_STUDIES = ("pilot", "damping")  # 5x5 mazes, T = 32, 10,000 steps, trained without the progressive loss
REFERENCE, CANDIDATE = "leaky-layernorm", "leaky-astro"
PRIMARY_SEEDS_PER_ARM = 15  # 5 from the pilot and 10 from the damping study
ENERGY_LIMIT = 1e6  # the same divergence threshold as training (model.ENERGY_LIMIT)
DECISION_RULE = (
    "Primary and only confirmatory comparison: models trained without the progressive loss in the pilot and the "
    "damping study (5x5 mazes, T = 32), leaky-layernorm against leaky-astro, 15 seeds each. Per model, held-out "
    "extrapolation = mean exact-match over same-in@4T, same-long@2T and same-long@4T on the reserved-seed mazes. "
    "Confirmed if LayerNorm's mean exceeds the astrocyte's by more than 2 pooled standard errors (across seeds); "
    "not-confirmed otherwise; incomplete if any of the 30 models is missing, fails its hash check or was not "
    "evaluated. Every other number, including all larger-maze results, is descriptive."
)
RUN_PATTERN = re.compile(r"^(?P<study>[a-z0-9-]+)/(?P<run>run-\d+)/(?P<file>run\.json|model-final\.pt)$")
SOURCE_FILES = ("__init__.py", "tasks.py", "model.py", "dtnet.py", "variants.py", "heldout.py")


def label(factor: int) -> str:
    return "T" if factor == 1 else f"{factor}T"


def all_seeds() -> list:
    return [entry[1] for family in FAMILIES.values() for sets in family.values() for entry in sets]


def build_sets(train_cells: int, train_max_len: int, count_override: int | None = None,
               family: str = DEFAULT_FAMILY) -> dict:
    """{name: (x, y, factors)} as numpy arrays; deterministic in the seed."""
    key = (int(train_cells), int(train_max_len))
    if key not in FAMILIES[family]:
        raise ValueError(f"no held-out sets for training mazes {key} in {family}")
    sets = {}
    for name, seed, cells, low, high, count, factors in FAMILIES[family][key]:
        x, y, _ = tasks.make_batch(np.random.default_rng(seed), count_override or count, cells, low, high)
        sets[name] = (x, y, factors)
    return sets


def fingerprint(x: np.ndarray, y: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(x, dtype=np.float32).tobytes())
    digest.update(np.ascontiguousarray(y, dtype=np.float32).tobytes())
    return digest.hexdigest()


def describe_sets(family: str = DEFAULT_FAMILY) -> dict:
    """Every held-out set's definition and SHA-256 of its arrays."""
    out = {}
    for (cells, max_len), entries in FAMILIES[family].items():
        sets = build_sets(cells, max_len, family=family)
        out[f"{cells}x{cells}/L{max_len}"] = {
            name: {"seed": seed, "cells": c, "minLen": low, "maxLen": high, "count": count,
                   "horizons": [label(f) for f in factors], "sha256": fingerprint(*sets[name][:2])}
            for name, seed, c, low, high, count, factors in entries}
    return out


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


# ---------------------------------------------------------------------------------------------------------- GPU side

def evaluate_sets(model, sets: dict, ticks: int, chunk: int, device) -> dict:
    """Exact-match and open-cell accuracy at every horizon of every set, energy per tick, divergence.

    The same measures as train.evaluate: a maze counts as solved only if every cell of the padded grid is classified
    correctly and the logits are finite.
    """
    import torch

    model.eval()
    result = {"diverged": False, "sets": {}}
    with torch.no_grad():
        for name, (x_np, y_np, factors) in sets.items():
            horizons = {label(f): ticks * f for f in factors}
            x_all, y_all = torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)
            exact = {key: 0 for key in horizons}
            cell_hits = {key: 0 for key in horizons}
            open_total = 0
            energy_sum = torch.zeros(max(horizons.values()), dtype=torch.float64, device=device)
            for begin in range(0, x_all.shape[0], chunk):
                xb, yb = x_all[begin:begin + chunk], y_all[begin:begin + chunk] > 0.5
                outputs, energy = model(xb, horizons.values(), record_energy=True)
                energy_sum += energy.double().sum(0)
                open_cells = xb[:, 0] > 0.5
                open_total += int(open_cells.sum())
                for key, tick in horizons.items():
                    logits = outputs[tick][:, 0]
                    finite = torch.isfinite(logits).flatten(1).all(1)
                    correct = (logits > 0) == yb
                    exact[key] += int((correct.flatten(1).all(1) & finite).sum())
                    cell_hits[key] += int((correct & open_cells & finite[:, None, None]).sum())
            count = x_all.shape[0]
            energy = (energy_sum / count).tolist()
            diverged = any(not math.isfinite(v) or v > ENERGY_LIMIT for v in energy)
            result["diverged"] = result["diverged"] or diverged
            result["sets"][name] = {
                "count": count,
                "exact": {key: exact[key] / count for key in horizons},
                "openCellAccuracy": {key: cell_hits[key] / max(open_total, 1) for key in horizons},
                "energyPerTick": [v if math.isfinite(v) else None for v in energy],
                "diverged": diverged,
            }
    return result


def load_model(run_dir: Path, device):
    """(model, run record, checkpoint SHA-256). Raises ValueError when the checkpoint is not the recorded one."""
    import torch

    from .dtnet import build_model, config_from_dict

    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    path = run_dir / "model-final.pt"
    actual = sha256_file(path)
    expected = (record.get("files") or {}).get("model-final.pt")
    if actual != expected:
        raise ValueError(f"model-final.pt SHA-256 {actual} differs from run.json's {expected}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = config_from_dict(checkpoint["config"])  # a lattice, or the Deep Thinking reference network
    if config.to_dict() != config_from_dict(record["config"]).to_dict():
        raise ValueError("the checkpoint's configuration differs from run.json's")
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model, record, actual


def find_runs(models_root: Path) -> list:
    return sorted((p.parent for p in Path(models_root).glob("*/run-*/run.json")),
                  key=lambda p: (STUDIES.index(p.parent.name) if p.parent.name in STUDIES else 99, p.name))


def require_t4() -> str:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: the held-out evaluation runs only on the approved Colab T4")
    name = torch.cuda.get_device_name(0)
    if "T4" not in name:
        raise SystemExit(f"the device is {name!r}, not the approved NVIDIA T4")
    return name


def run(models_root: Path, output: Path, chunk: int, family: str = DEFAULT_FAMILY) -> dict:
    import torch

    gpu = require_t4()
    device = torch.device("cuda")
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc)
    clock = time.monotonic()
    runtime = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
               "numpy": np.__version__, "platform": platform.platform()}
    print(json.dumps({"runtime": runtime}), flush=True)
    sets_cache = {}
    statuses = []
    runs = find_runs(models_root)
    for index, run_dir in enumerate(runs, 1):
        study, name = run_dir.parent.name, run_dir.name
        entry = {"study": study, "run": name}
        begin = time.monotonic()
        try:
            model, record, digest = load_model(run_dir, device)
            args = record["args"]
            key = (int(args["maze_cells"]), int(args["train_max_len"]))
            if key not in sets_cache:
                sets_cache[key] = build_sets(*key, family=family)
            result = evaluate_sets(model, sets_cache[key], int(args["ticks"]), chunk, device)
            entry.update(variant=record["variant"], seed=record["seed"], status="evaluated", modelSha256=digest,
                         ticks=int(args["ticks"]), trainCells=key[0], trainMaxLen=key[1],
                         trainingStatus=record["status"], result=result)
        except ValueError as error:
            entry.update(status="rejected", error=str(error))
        entry["seconds"] = round(time.monotonic() - begin, 2)
        target = output / "models" / study / f"{name}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(entry), encoding="utf-8")
        statuses.append({k: entry.get(k) for k in ("study", "run", "variant", "seed", "status", "seconds")})
        brief = ""
        if entry["status"] == "evaluated":
            s = entry["result"]["sets"]
            brief = (f"same-in@4T {s['same-in']['exact']['4T']:.3f} same-long@4T {s['same-long']['exact']['4T']:.3f} "
                     f"larger@8T {s['larger']['exact']['8T']:.3f}")
        print(f"[{index}/{len(runs)}] {study}/{name} {entry.get('variant', '')} {entry['status']} "
              f"{entry['seconds']}s {brief}", flush=True)
    manifest = {"started": started.isoformat(), "finished": datetime.now(timezone.utc).isoformat(),
                "seconds": round(time.monotonic() - clock, 2), "runtime": runtime,
                "rule": DECISION_RULE if family == DEFAULT_FAMILY else None,
                "family": family, "sets": describe_sets(family), "runs": statuses, "argv": sys.argv}
    (output / "heldout.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------------------------------------------ numpy only

def extrapolation(result: dict) -> float:
    s = result["sets"]
    return statistics.fmean((s["same-in"]["exact"]["4T"], s["same-long"]["exact"]["2T"], s["same-long"]["exact"]["4T"]))


def describe(values) -> dict | None:
    values = [float(v) for v in values]
    if not values:
        return None
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"n": len(values), "mean": statistics.fmean(values), "se": sd / math.sqrt(len(values))}


def decide(entries: list) -> dict:
    arms = {}
    for variant in (REFERENCE, CANDIDATE):
        chosen = [e for e in entries if e.get("study") in PRIMARY_STUDIES and e.get("variant") == variant]
        good = [e for e in chosen if e.get("status") == "evaluated"]
        arms[variant] = {"models": len(chosen), "evaluated": len(good),
                         "extrapolation": describe(extrapolation(e["result"]) for e in good)}
    result = {"rule": DECISION_RULE, "arms": arms}
    if any(arms[v]["evaluated"] < PRIMARY_SEEDS_PER_ARM for v in arms):
        result["verdict"] = "incomplete"
        return result
    ref, cand = arms[REFERENCE]["extrapolation"], arms[CANDIDATE]["extrapolation"]
    gap, pooled = ref["mean"] - cand["mean"], math.hypot(ref["se"], cand["se"])
    result.update(gap=gap, pooledSe=pooled, verdict="confirmed" if gap > 2 * pooled else "not-confirmed")
    return result


def load_entries(output: Path) -> list:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((output / "models").glob("*/run-*.json"))]


def fmt(value: dict | None) -> str:
    return "—" if not value else f"{value['mean']:.3f} ± {value['se']:.3f}"


def summarize(output: Path) -> dict:
    entries = load_entries(output)
    decision = decide(entries)
    groups = {}
    for e in entries:
        if e.get("status") == "evaluated":
            groups.setdefault((e["study"], e["variant"]), []).append(e)
    table = []
    for (study, variant), group in sorted(groups.items(), key=lambda kv: (STUDIES.index(kv[0][0])
                                                                       if kv[0][0] in STUDIES else 99, kv[0][1])):
        sets = lambda name, key: describe(e["result"]["sets"][name]["exact"][key] for e in group)
        table.append({"study": study, "variant": variant, "models": len(group),
                      "sameInT": sets("same-in", "T"), "extrapolation": describe(extrapolation(e["result"]) for e in group),
                      "larger": {key: sets("larger", key) for key in ("T", "2T", "4T", "8T")},
                      "largerDiverged": sum(e["result"]["sets"]["larger"]["diverged"] for e in group),
                      "anyDiverged": sum(e["result"]["diverged"] for e in group)})
    rejected = [{"study": e["study"], "run": e["run"], "error": e.get("error")} for e in entries
                if e.get("status") != "evaluated"]
    summary = {"decision": decision, "table": table, "rejected": rejected, "models": len(entries)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "heldout-runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = ["study", "run", "variant", "seed", "status", "extrapolation"]
        cells = [(n, k) for n, ks in (("same-in", ("T", "2T", "4T")), ("same-long", ("T", "2T", "4T")),
                                      ("larger", ("T", "2T", "4T", "8T"))) for k in ks]
        writer.writerow(header + [f"{n}@{k}" for n, k in cells] + ["largerDiverged"])
        for e in entries:
            if e.get("status") != "evaluated":
                writer.writerow([e["study"], e["run"], e.get("variant"), e.get("seed"), e["status"]])
                continue
            s = e["result"]["sets"]
            writer.writerow([e["study"], e["run"], e["variant"], e["seed"], e["status"], extrapolation(e["result"])]
                            + [s[n]["exact"][k] for n, k in cells] + [s["larger"]["diverged"]])
    lines = ["# Held-out evaluation", "", f"{len(entries)} models; {len(rejected)} rejected. "
             f"Primary verdict: **{decision['verdict']}**.", ""]
    if "gap" in decision:
        lines += [f"LayerNorm − astrocyte held-out extrapolation (pilot + damping, naive training): "
                  f"{decision['gap']:+.3f}, pooled s.e. {decision['pooledSe']:.3f} "
                  f"({decision['gap'] / decision['pooledSe']:.2f} s.e.).", ""]
    lines += ["| study | variant | models | same-in@T | extrapolation | larger@T | larger@2T | larger@4T | larger@8T | "
              "larger diverged |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in table:
        lines.append(f"| {row['study']} | {row['variant']} | {row['models']} | {fmt(row['sameInT'])} | "
                     f"{fmt(row['extrapolation'])} | " + " | ".join(fmt(row["larger"][k]) for k in ("T", "2T", "4T", "8T"))
                     + f" | {row['largerDiverged']} |")
    lines += ["", "Rule: " + DECISION_RULE, "", "Per model: `heldout-runs.csv`; sets and runtime: `heldout.json`."]
    (output / "heldout.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def pack(archives: Path, output: Path, commit: str | None) -> dict:
    """A zip with the evaluation code and every run.json/model-final.pt taken from the campaign archives.

    Only regular members named <study>/run-NN/run.json or model-final.pt are read; nothing is extracted to disk.
    """
    source = Path(__file__).resolve().parent
    files = {}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in SOURCE_FILES:
            data = (source / name).read_bytes()
            bundle.writestr(f"nglattice/{name}", data)
            files[f"nglattice/{name}"] = sha256_bytes(data)
        for study in STUDIES:
            with tarfile.open(Path(archives) / f"{study}.tar.gz", "r:gz") as tar:
                for member in tar.getmembers():
                    match = RUN_PATTERN.match(member.name)
                    if not member.isfile() or not match or match["study"] != study:
                        continue
                    data = tar.extractfile(member).read()
                    path = f"models/{member.name}"
                    bundle.writestr(path, data)
                    files[path] = sha256_bytes(data)
        manifest = {"commit": commit, "created": datetime.now(timezone.utc).isoformat(), "files": files,
                    "sets": {key: {name: entry["sha256"] for name, entry in value.items()}
                             for key, value in describe_sets().items()}}
        bundle.writestr("packet.json", json.dumps(manifest, indent=2))
    return manifest


def verify_packet(root: Path) -> int:
    manifest = json.loads((root / "packet.json").read_text(encoding="utf-8"))
    bad = [path for path, digest in manifest["files"].items() if sha256_file(root / path) != digest]
    extra = [str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*")
             if p.is_file() and p.suffix in (".pt", ".json") and str(p.relative_to(root)).replace("\\", "/")
             not in manifest["files"] and p.name != "packet.json" and "__pycache__" not in p.parts]
    print(json.dumps({"files": len(manifest["files"]), "mismatched": bad, "unlisted": extra}))
    return 0 if not bad and not extra else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--approved-colab-t4", "--approved-t4", dest="approved_colab_t4", action="store_true",
                   help="confirm the approved T4 (Colab or Kaggle); required")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--sets", choices=sorted(FAMILIES), default=DEFAULT_FAMILY, help="which family of held-out sets")
    sub.add_parser("summarize").add_argument("output", type=Path)
    sub.add_parser("fingerprints")
    sub.add_parser("verify").add_argument("root", type=Path)
    p = sub.add_parser("pack")
    p.add_argument("--archives", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default=None)
    args = parser.parse_args(argv)
    if args.command == "run":
        if not args.approved_colab_t4:
            parser.error("--approved-colab-t4 is required: the held-out evaluation runs only on the approved T4")
        run(args.models, args.output, args.chunk, args.sets)
        summary = summarize(args.output)
        print(json.dumps(summary["decision"], indent=2))
    elif args.command == "summarize":
        print(json.dumps(summarize(args.output)["decision"], indent=2))
    elif args.command == "fingerprints":
        print(json.dumps(describe_sets(), indent=2))
    elif args.command == "verify":
        return verify_packet(args.root)
    else:
        manifest = pack(args.archives, args.output, args.commit)
        print(f"{args.output}: {len(manifest['files'])} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
