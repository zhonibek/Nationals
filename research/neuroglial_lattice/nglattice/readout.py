"""Read-out check: is the astrocyte's lost extrapolation an effect of reading the answer at one tick? Evaluation only.

    python -m nglattice.readout pack --part main|replication --output packet.zip --commit <hash>
    python -m nglattice.readout run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.readout decide <dir with the main results> [--replication <dir>]     # writes readout.json
    python -m nglattice.readout fingerprints

Every earlier evaluation read the answer at a single tick. On 2026-12-23 an exploratory look at 20 of the
confirmation's models (64 development mazes) found that the tuned astrocyte's activity oscillates and that many of its
models solve a maze at some ticks of the cycle and not at others. This check reads every model at every tick and also
averages the output probability over the 14 ticks up to the read-out tick, on fresh mazes. The rule below was fixed
before any of these evaluations (README, "Read-out check"). `decide`, `pack` and `fingerprints` need only numpy.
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

from . import heldout
from .confirm import THRESHOLD, criterion_counts, criterion_means, verdict
from .tuning import describe, fisher_two_sided

FAMILY = "readout-2026-12-23"
SELECTED, REFERENCE = "leaky-astro-t2-244", "leaky-layernorm"
WINDOW = 14  # the oscillation period the paper already stated ("about 14 ticks"); not tuned
WINDOWS = (7, 14, 21, 28)
SEEDS_PER_ARM = 30
ENERGY_MAZES = 128  # per-maze energy traces are kept for this many same-long mazes
SETTLED = 0.1  # log10 range of the mean energy over the last quarter of the ticks; below it a model has settled
# The 20 confirmation models read tick by tick on development mazes before this rule was written.
SEEN_SEEDS = frozenset(9_520_000 + k for k in (0, 1, 3, 4, 6, 7, 9, 12, 16, 18, 20, 24, 26, 28, 32, 38, 42, 44, 48, 56))
DECISION_RULE = (
    "Read-out check (predeclared 2026-12-23): the 60 models of the confirmation (30 leaky-astro-t2-244, 30 "
    "leaky-layernorm), evaluated without training on the fresh family readout-2026-12-23. Averaged read-out at tick t: "
    "a cell belongs to the path if the mean of its output probability over the 14 ticks t-13..t is above 0.5. Per "
    "model, extrapolation = mean exact-match over same-in@4T, same-long@2T and same-long@4T, once read at the single "
    "tick and once averaged. Question 1, does the gap survive averaging: on averaged extrapolation, the confirmation's "
    "two criteria: means (gap = LayerNorm - astrocyte beyond 2 pooled s.e.) and counts (models >= 0.9, two-sided Fisher "
    "p < 0.05). Verdict: gap-holds if both say 'layernorm'; gap-holds-on-means-only or gap-holds-on-counts-only if one "
    "does and the other says 'neither'; gap-not-shown if both say 'neither'; reversed if either says 'astrocyte'; "
    "incomplete if any of the 60 models was not evaluated. Question 2, does averaging recover the astrocyte's answer: "
    "per astrocyte model, gain = averaged minus single-tick extrapolation. Verdict: recovers if the mean gain exceeds 2 "
    "s.e. both over all 30 models and over the 14 that were not read tick by tick before this rule; recovers-only-overall "
    "if only over all 30; hurts if it is below -2 s.e. over all 30; no-gain otherwise. Everything else is descriptive."
)
VERDICT_NAMES = {"confirmed": "gap-holds", "confirmed-on-means-only": "gap-holds-on-means-only",
                 "confirmed-on-counts-only": "gap-holds-on-counts-only", "not-confirmed": "gap-not-shown",
                 "reversed": "reversed"}


# ---------------------------------------------------------------------------------------------------------- GPU side

def evaluate_ticks(model, x_np, y_np, ticks: int, last: int, chunk: int, device, energy_mazes: int = 0) -> dict:
    """Exact-match at every tick 1..last, read at that tick and averaged over each window that ends there.

    A maze counts as solved only if every cell of the padded grid is right and the logits used are finite, as in
    heldout.evaluate_sets. "confident" reads each maze at the tick of the last 14 whose probabilities are farthest
    from 0.5 on average; it needs no label.
    """
    import torch

    x_all, y_all = torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)
    count = x_all.shape[0]
    single = torch.zeros(last, dtype=torch.long, device=device)
    averaged = {w: torch.zeros(last, dtype=torch.long, device=device) for w in WINDOWS}
    confident = torch.zeros(last, dtype=torch.long, device=device)
    energy_sum = torch.zeros(last, dtype=torch.float64, device=device)
    bits, traces = [], []
    model.eval()
    with torch.no_grad():
        for begin in range(0, count, chunk):
            xb, yb = x_all[begin:begin + chunk], y_all[begin:begin + chunk] > 0.5
            outputs, energy = model(xb, range(1, last + 1), record_energy=True)
            energy_sum += energy.double().sum(0)
            if begin < energy_mazes:
                traces.append(energy[:energy_mazes - begin].float().cpu().numpy())
            logits = torch.stack([outputs[t][:, 0] for t in range(1, last + 1)]).flatten(2)  # ticks, mazes, cells
            del outputs
            target = yb.flatten(1)
            finite = torch.isfinite(logits).all(2)
            solved = ((logits > 0) == target).all(2) & finite
            single += solved.sum(1)
            bits.append(solved.cpu().numpy())
            prob = torch.sigmoid(logits.double())
            prob[~finite] = math.nan  # a window with a non-finite logit is unsolved
            for w in WINDOWS:
                if w > last:
                    continue
                mean = prob.unfold(0, w, 1).mean(-1)  # row k is the window of ticks k+1..k+w
                good = ((mean > 0.5) == target).all(2) & torch.isfinite(mean).all(2)
                averaged[w][w - 1:] += good.sum(1)
            if last >= WINDOW:
                sure = torch.nan_to_num((prob - 0.5).abs().mean(2), nan=-1.0).unfold(0, WINDOW, 1).argmax(-1)
                start = torch.arange(sure.shape[0], device=device)[:, None]
                confident[WINDOW - 1:] += solved.gather(0, sure + start).sum(1)
    energy = (energy_sum / count).tolist()
    solved = np.concatenate(bits, 1)
    return {
        "count": count, "ticks": ticks, "last": last,
        "single": (single.double() / count).tolist(),
        "averaged": {str(w): [None] * min(w - 1, last) + (averaged[w][w - 1:].double() / count).tolist()
                     for w in WINDOWS},
        "confident": [None] * min(WINDOW - 1, last) + (confident[WINDOW - 1:].double() / count).tolist(),
        "solvedAtSomeTickFromT": float(solved[ticks - 1:].any(0).mean()),
        "flipsPerMazeAfterT": float((solved[ticks:] != solved[ticks - 1:-1]).sum(0).mean()) if last > ticks else 0.0,
        "energyPerTick": [v if math.isfinite(v) else None for v in energy],
        "diverged": any(not math.isfinite(v) or v > heldout.ENERGY_LIMIT for v in energy),
    }, np.packbits(solved, axis=1), (np.concatenate(traces).astype(np.float32) if traces else None)


def run(models_root: Path, output: Path, chunk: int = 128, count_override: int | None = None, device=None,
        family: str = FAMILY, rule: str = DECISION_RULE) -> dict:
    """Evaluate every packed model. Prints progress only; the numbers are first read by `decide`."""
    import torch

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    output.mkdir(parents=True, exist_ok=False)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    runtime = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
               "numpy": np.__version__, "platform": platform.platform()}
    print(json.dumps({"runtime": runtime}), flush=True)
    sets = heldout.build_sets(5, 24, count_override=count_override, family=family)
    statuses = []
    runs = sorted(p.parent for p in Path(models_root).glob("*/run-*/run.json"))
    for index, run_dir in enumerate(runs, 1):
        study, name = run_dir.parent.name, run_dir.name
        entry, arrays, begin = {"study": study, "run": name}, {}, time.monotonic()
        try:
            model, record, digest = heldout.load_model(run_dir, device)
            args = record["args"]
            ticks = int(args["ticks"])
            if (int(args["maze_cells"]), int(args["train_max_len"]), ticks) != (5, 24, 32):
                raise ValueError("not a 5x5, T = 32 model")
            result = {}
            for key, (x, y, factors) in sets.items():
                result[key], arrays[f"solved_{key}"], energy = evaluate_ticks(
                    model, x, y, ticks, ticks * max(factors), chunk, device,
                    ENERGY_MAZES if key == "same-long" else 0)
                if energy is not None:
                    arrays[f"energy_{key}"] = energy
            entry.update(variant=record["variant"], seed=record["seed"], status="evaluated", modelSha256=digest,
                         trainingStatus=record["status"], ticks=ticks, sets=result)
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
                "seconds": round(time.monotonic() - clock, 2), "runtime": runtime, "rule": rule,
                "family": family, "countOverride": count_override,
                "sets": {k: heldout.fingerprint(*v[:2]) for k, v in sets.items()}, "runs": statuses}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------------------------------------------ numpy only

def extrapolation(entry: dict, reader: str = "single", window: int = WINDOW) -> float:
    """Mean exact-match over same-in@4T, same-long@2T and same-long@4T with one way of reading the answer."""
    t, sets = entry["ticks"], entry["sets"]

    def at(name, tick):
        source = sets[name]["averaged"][str(window)] if reader == "averaged" else sets[name][reader]
        return source[tick - 1]

    return statistics.fmean((at("same-in", 4 * t), at("same-long", 2 * t), at("same-long", 4 * t)))


def energy_range(entry: dict) -> float:
    """log10(max/min) of the mean same-in energy over the last quarter of the ticks."""
    trace = entry["sets"]["same-in"]["energyPerTick"]
    tail = trace[-(len(trace) // 4):]
    if any(v is None or v <= 0 for v in tail):
        return math.inf
    return math.log10(max(tail) / min(tail))


def compare(entries: list, candidate: str, reader: str, window: int = WINDOW) -> dict:
    values = {v: [extrapolation(e, reader, window) for e in entries if e["variant"] == v] for v in (REFERENCE, candidate)}
    arms = {v: describe(x) for v, x in values.items()}
    out = {"arms": arms}
    if any(a is None or a["n"] < 2 for a in arms.values()):
        return out
    gap = arms[REFERENCE]["mean"] - arms[candidate]["mean"]
    pooled = math.hypot(arms[REFERENCE]["se"], arms[candidate]["se"])
    good = {v: sum(x >= THRESHOLD for x in values[v]) for v in values}
    p = fisher_two_sided(good[REFERENCE], len(values[REFERENCE]), good[candidate], len(values[candidate]))
    means, counts = criterion_means(gap, pooled), criterion_counts(good[REFERENCE], good[candidate], p)
    out.update(gap=gap, pooledSe=pooled, ratio=gap / pooled if pooled else math.inf, atLeast09=good, fisherP=p,
               means=means, counts=counts, verdict=VERDICT_NAMES[verdict(means, counts)])
    return out


def gains(entries: list) -> dict | None:
    return describe(extrapolation(e, "averaged") - extrapolation(e) for e in entries)


def recovery(every: dict | None, unseen: dict | None) -> str:
    up = lambda g: g is not None and g["mean"] > 2 * g["se"]
    if every is not None and every["mean"] < -2 * every["se"]:
        return "hurts"
    if up(every):
        return "recovers" if up(unseen) else "recovers-only-overall"
    return "no-gain"


def report(entries: list, candidate: str) -> dict:
    """The descriptive numbers of one study: every read-out, and the arms split into settled and oscillating models."""
    readers = {"single tick": ("single", WINDOW), **{f"averaged {w}": ("averaged", w) for w in WINDOWS},
               "most confident of 14": ("confident", WINDOW)}
    out = {name: compare(entries, candidate, *how) for name, how in readers.items()}
    split = {}
    for variant in (REFERENCE, candidate):
        for state in ("settled", "oscillating"):
            group = [e for e in entries if e["variant"] == variant and (energy_range(e) < SETTLED) == (state == "settled")]
            if group:
                split[f"{variant} {state}"] = {
                    "single tick": describe(extrapolation(e) for e in group),
                    "averaged 14": describe(extrapolation(e, "averaged") for e in group),
                    "solvedAtSomeTickFromT, same-long": describe(e["sets"]["same-long"]["solvedAtSomeTickFromT"]
                                                                  for e in group),
                    "flipsPerMazeAfterT, same-long": describe(e["sets"]["same-long"]["flipsPerMazeAfterT"]
                                                               for e in group)}
    larger = {v: {how: {f"{k}T": describe((e["sets"]["larger"]["averaged"][str(WINDOW)] if how == "averaged 14"
                                           else e["sets"]["larger"]["single"])[k * e["ticks"] - 1]
                                          for e in entries if e["variant"] == v) for k in (1, 2, 4, 8)}
                  for how in ("single tick", "averaged 14")} for v in (REFERENCE, candidate)}
    return {"readouts": out, "bySettling": split, "larger": larger,
            "diverged": sum(any(s["diverged"] for s in e["sets"].values()) for e in entries)}


def load(folder: Path) -> list:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("models/*/run-*.json"))]


def decide(entries: list, replication: list | None = None) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    result = {"rule": DECISION_RULE, "notEvaluated": [f"{e['study']}/{e['run']}" for e in entries if e not in good]}
    astro = [e for e in good if e["variant"] == SELECTED]
    counts = {v: sum(e["variant"] == v for e in good) for v in (REFERENCE, SELECTED)}
    if any(n != SEEDS_PER_ARM for n in counts.values()) or len(good) != 2 * SEEDS_PER_ARM:
        result.update(verdict="incomplete", evaluated=counts)
        return result
    single, averaged = compare(good, SELECTED, "single"), compare(good, SELECTED, "averaged")
    unseen = [e for e in good if e["seed"] not in SEEN_SEEDS]
    every, fresh = gains(astro), gains([e for e in astro if e in unseen])
    result.update(gapVerdict=averaged["verdict"], recoveryVerdict=recovery(every, fresh), averaged=averaged, single=single,
                  gain={"all": every, "unseen": fresh, "layernorm": gains([e for e in good if e["variant"] == REFERENCE])},
                  shareOfGapClosed=1 - averaged["gap"] / single["gap"] if single["gap"] else None,
                  unseenModels=compare(unseen, SELECTED, "averaged"), report=report(good, SELECTED))
    if replication:
        ok = [e for e in replication if e["status"] == "evaluated"]
        result["replication"] = {"notEvaluated": len(replication) - len(ok)}
        for name, study, candidate in (("stage B", "astro-tuning-b", SELECTED), ("published astrocyte, T4", "platform-t4", "leaky-astro"),
                                       ("damped astrocyte, MI300X", "damping", "leaky-astro-pd")):
            group = [e for e in ok if e["study"] == study]
            if group:
                result["replication"][name] = {"gain": gains([e for e in group if e["variant"] == candidate]),
                                               **report(group, candidate)}
    return result


def pack(part: str, output: Path, commit: str | None, root: Path) -> dict:
    """A zip with this code and run.json/model-final.pt of each model, each checked against its run.json hash."""
    source = Path(__file__).resolve().parent
    folders = {"main": ["runs/confirm/fits"], "replication": ["runs/tuning-stage-b", "runs/platform-t4"]}[part]
    files = {f"nglattice/{p.name}": p.read_bytes() for p in sorted(source.glob("*")) if p.suffix in (".py", ".json")}
    models = 0
    found = {}
    for folder in folders:
        for path in sorted((root / folder).glob("*/models/*/run-*/run.json")):
            found[f"{path.parent.parent.name}/{path.parent.name}"] = (path.read_bytes(),
                                                                      (path.parent / "model-final.pt").read_bytes())
    if part == "replication":  # the MI300X damping study's three arms, from the first held-out packet
        with zipfile.ZipFile(root / "runs/colab-heldout/heldout-packet.zip") as old:
            for name in sorted(old.namelist()):
                if name.startswith("models/damping/") and name.endswith("/run.json"):
                    base = name[len("models/"):-len("/run.json")]
                    found[base] = (old.read(name), old.read(f"models/{base}/model-final.pt"))
    for base, (record, weights) in found.items():
        if heldout.sha256_bytes(weights) != json.loads(record)["files"]["model-final.pt"]:
            raise ValueError(f"{base}: the checkpoint is not the one its run.json recorded")
        files[f"models/{base}/run.json"], files[f"models/{base}/model-final.pt"] = record, weights
        models += 1
    manifest = {"commit": commit, "part": part, "models": models, "created": datetime.now(timezone.utc).isoformat(),
                "sets": {k: v["sha256"] for k, v in heldout.describe_sets(FAMILY)["5x5/L24"].items()},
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
    p.add_argument("--part", choices=("main", "replication"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default=None)
    p.add_argument("--root", type=Path, default=Path("."))
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    p.add_argument("--replication", type=Path, default=None)
    sub.add_parser("fingerprints")
    args = parser.parse_args(argv)
    if args.command == "pack":
        manifest = pack(args.part, args.output, args.commit, args.root)
        print(args.output, manifest["models"], "models", args.output.stat().st_size, "bytes sha256",
              heldout.sha256_file(args.output))
    elif args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.models, args.output)
    elif args.command == "decide":
        result = decide(load(args.folder), load(args.replication) if args.replication else None)
        (args.folder / "readout.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k not in ("rule", "report", "replication")}, indent=2))
    else:
        print(json.dumps(heldout.describe_sets(FAMILY), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
