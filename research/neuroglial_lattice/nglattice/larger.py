"""Larger mazes: lattices trained on 7x7 mazes lose less when the maze changes. Is their input louder? Evaluation only.

    python -m nglattice.larger pack --output packet.zip [--root .]                      # the 25 lattices, checked against their records
    python -m nglattice.larger run --approved-t4 --packet packet.zip --output <dir>
    python -m nglattice.larger decide <dir> --small <the reading check's folder with the LayerNorm networks>     # writes larger.json

The reading check found on 5x5 mazes that a network misses the next maze when its input is quiet next to its own activity. The five
LayerNorm networks that were trained on 7x7 mazes lose much less. If the cause is right, their input is louder. The rule was fixed
before the loudness of any 7x7 network was measured (README, "Larger mazes"). Only `run` needs PyTorch.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import statistics
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, reading, tasks
from .answers import session
from .tuning import describe

STUDY, CELLS, TICKS, CHANGE = "h1-7x7", 7, 64, 256  # CHANGE = 4T, before and after the change
SETS = {"larger-in": (8_500_131, CELLS, 2, 48, 256), "larger-long": (8_500_132, CELLS, 49, 96, 256)}  # seed, cells, shortest, longest, mazes
KINDS = ("leaky-none", "leaky-layernorm", "leaky-astro", "leaky-astro-nodiff", "leaky-astro-fast")
PER_KIND, SMALL, ABLE, MIN_LOSS, ALPHA = 5, 15, 0.5, 0.1, 0.01
PACKET = "runs/colab-heldout/heldout-packet.zip"
DECISION_RULE = (
    "Larger mazes (predeclared 2026-12-28, before the loudness of any network trained on 7x7 mazes was measured). Trained networks only: the 25 "
    "lattices trained on 7x7 mazes with T = 64, five each without a regulator, with LayerNorm per cell, with the original astrocyte, with the "
    "astrocyte without diffusion and with the astrocyte with tau = 1. 512 fresh 7x7 mazes (larger-in with paths of 2 to 48 grid steps as in "
    "training, larger-long with 49 to 96; 256 each). Every measure is that of the reading check: a maze for 4T = 256 ticks, then the next maze of "
    "the set with the state kept for 4T more; scores averaged over the last 14 ticks and over the two sets; loudness in the last 14 ticks before the "
    "change; a loud input lasts 16 ticks. The five LayerNorm networks are compared with the 15 LayerNorm networks that were trained on 5x5 mazes "
    "on the same platform, in the records of the reading check. Loss = blank - used. Question 1 (primary): nothing-to-explain if the mean loss of "
    "the five is not lower than that of the 15 by more than 2 pooled s.e.; otherwise fits if their mean loudness is higher by more than 2 pooled "
    "s.e., and does-not-fit if it is not. Question 2: over the networks of all five kinds that solve at least one half of the mazes from a blank "
    "state, warns if the Spearman correlation of loudness and the kept share (used / blank) is positive with p < 0.01 (two-sided, 100,000 "
    "permutations), no-warning otherwise. incomplete if a network is missing. Everything else is descriptive, among it what clearing layers and a "
    "louder maze bring back in the networks that lose at least 0.1."
)


def build(count: int | None = None) -> dict:
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2] for name, (seed, cells, low, high, n) in SETS.items()}


def fingerprints(count: int | None = None) -> dict:
    return {name: heldout.fingerprint(*arrays) for name, arrays in build(count).items()}


def pack(output: Path, root: Path) -> dict:
    """run.json and model-final.pt of the 25 lattices, from the packet of the held-out evaluation."""
    found, files = dict.fromkeys(KINDS, 0), {}
    with zipfile.ZipFile(Path(root) / PACKET) as old:
        for name in sorted(n for n in old.namelist() if n.startswith(f"models/{STUDY}/") and n.endswith("/run.json")):
            record, weights = old.read(name), old.read(name.replace("run.json", "model-final.pt"))
            parsed = json.loads(record)
            if parsed["variant"] not in found:
                continue
            if int(parsed["args"]["maze_cells"]) != CELLS or int(parsed["args"]["ticks"]) != TICKS or heldout.sha256_bytes(weights) != parsed["files"]["model-final.pt"]:
                raise ValueError(f"{name}: not a network of this study, or not the recorded checkpoint")
            files[name], files[name.replace("run.json", "model-final.pt")] = record, weights
            found[parsed["variant"]] += 1
    if set(found.values()) != {PER_KIND}:
        raise ValueError(f"unexpected networks: {found}")
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    return found


def run(packet: Path, output: Path, device=None, count: int | None = None, change: int = CHANGE) -> dict:
    """The measures of the reading check for every network. Prints progress only."""
    device, runtime = session(device)
    started, clock, sets, networks = datetime.now(timezone.utc), time.monotonic(), build(count), []
    output.mkdir(parents=True, exist_ok=False)
    data = Path(packet).read_bytes()
    with tempfile.TemporaryDirectory() as scratch:
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            if any(n.startswith("/") or ".." in n.split("/") for n in bundle.namelist()):
                raise ValueError("unexpected paths in the packet")
            bundle.extractall(scratch)
        for run_dir in sorted(p.parent for p in Path(scratch).glob(f"models/{STUDY}/run-*/run.json")):
            begin = time.monotonic()
            model, record, digest = heldout.load_model(run_dir, device)
            networks.append({"run": run_dir.name, "variant": record["variant"], "seed": record["seed"], "modelSha256": digest, "trainingStatus": record["status"],
                             "reading": {k: reading.evaluate(model, x, y, device, change, change) for k, (x, y) in sets.items()},
                             "seconds": round(time.monotonic() - begin, 2)})
            print(f"[{len(networks)}] {run_dir.name} measured {networks[-1]['seconds']} s", flush=True)
    result = {"rule": DECISION_RULE, "networks": networks, "sets": fingerprints(count), "countOverride": count, "packetSha256": heldout.sha256_bytes(data),
              "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    (output / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    return result


# ------------------------------------------------------------------------------------------------------ numpy only

def score(n: dict, treatment: str) -> float:
    return statistics.fmean(s["scores"][treatment] for s in n["reading"].values())


def loudness(n: dict) -> float:
    return statistics.fmean(s["loudness"] for s in n["reading"].values())


def loss(n: dict) -> float:
    return score(n, "blank") - score(n, "used")


def gap(low: list, high: list) -> dict:
    """mean of `high` minus mean of `low`, in pooled standard errors."""
    a, b = describe(low), describe(high)
    se = math.hypot(a["se"], b["se"])
    return {"small": a, "larger": b, "difference": b["mean"] - a["mean"], "pooledSe": se, "beyond": abs(b["mean"] - a["mean"]) > 2 * se}


def decide(networks: list, small: list) -> dict:
    kinds = {k: [n for n in networks if n["variant"] == k] for k in KINDS}
    small = [e for e in small if e.get("group") == "layernorm-mi300x"]
    result = {"rule": DECISION_RULE, "networks": {k: len(v) for k, v in kinds.items()}, "small": len(small)}
    if any(len(v) != PER_KIND for v in kinds.values()) or len(small) != SMALL:
        return {**result, "verdict": "incomplete"}
    five = kinds["leaky-layernorm"]
    losses, loud = gap([loss(e) for e in small], [loss(n) for n in five]), gap([loudness(e) for e in small], [loudness(n) for n in five])
    verdict = ("nothing-to-explain" if not (losses["beyond"] and losses["difference"] < 0) else "fits" if loud["beyond"] and loud["difference"] > 0 else "does-not-fit")
    able = [n for n in networks if n["variant"] in KINDS and score(n, "blank") >= ABLE]
    sign = reading.spearman([loudness(n) for n in able], [score(n, "used") / score(n, "blank") for n in able])
    losing = {f"{n['variant']} {n['seed']}": {"loss": loss(n), "loudness": loudness(n), **{t: (score(n, t) - score(n, "used")) / loss(n) for t in reading.TREATMENTS[2:]}}
              for n in networks if loss(n) >= MIN_LOSS}
    table = {k: {"loudness": describe(map(loudness, v)), "loss": describe(map(loss, v)), "scores": {t: describe(score(n, t) for n in v) for t in reading.TREATMENTS}} for k, v in kinds.items()}
    return {**result, "verdict": verdict, "loss": losses, "loudness": loud, "sign": {"verdict": "warns" if sign["r"] > 0 and sign["p"] < ALPHA else "no-warning", **sign, "able": len(able)},
            "restored": losing, "table": table}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("."))
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    p.add_argument("--small", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "pack":
        found = pack(args.output, args.root)
        print(args.output, found, args.output.stat().st_size, "bytes sha256", heldout.sha256_file(args.output))
    elif args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.packet, args.output)
    else:
        small = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.small.glob("models/*/run-*.json"))]
        result = decide(json.loads((args.folder / "measures.json").read_text(encoding="utf-8"))["networks"], small)
        (args.folder / "larger.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        quiet = lambda v: {k: quiet(w) for k, w in v.items() if k != "values"} if isinstance(v, dict) else v
        print(json.dumps(quiet({k: v for k, v in result.items() if k not in ("rule", "table")}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
