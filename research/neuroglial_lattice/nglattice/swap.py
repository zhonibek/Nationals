"""The swap check: can a network leave its answer when the maze changes under it? Evaluation only.

    python -m nglattice.swap pack --part main|rest --output packet.zip --commit <hash>
    python -m nglattice.swap run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.swap decide <main dir> <rest dir>                          # writes swap.json into the first

Each model runs a maze for 4T ticks. Then the input is replaced by another maze of the same set while the state is kept,
and the model runs on. The same run gives the model's ordinary score, because the mazes after the swap are the mazes of
the set in another order. The rule below was fixed before any of these evaluations and after an exploratory look at 12 of
the models (README, "Swap check"). `pack` and `decide` need only numpy.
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

from . import heldout, readout, rhythm
from .confirm import criterion_means
from .tuning import describe

FAMILY = "swap-2026-12-24"
WINDOW = readout.WINDOW
CANDIDATE, REFERENCE, TUNED = "leaky-astro", "leaky-layernorm", "leaky-astro-t2-244"
BEFORE = 4  # the swap comes after 4T ticks
AFTER = {"same-in": 4, "same-long": 8}  # ticks after the swap, in T; the rule reads both at 4T
SWAPPED = ("same-in", "same-long")
FRESH_ASTRO, LAYERNORM_MODELS, TUNED_CONFIRM = 20, 60, 30
REST = {TUNED: 45, CANDIDATE: 15}  # 5x5 models of the second packet: stage B and the confirmation; the platform check
SEVEN = ("leaky-none", CANDIDATE, REFERENCE)  # five 7x7 models each, descriptive
# Swapped in the exploratory look of 2026-12-24, before this rule was written.
SEEN_SEEDS = frozenset(9_530_000 + k for k in (1, 4, 5, 6, 7, 10)) | frozenset(9_520_000 + k for k in (1, 3, 7, 9, 11, 13))
ABLE = 0.5  # question 2 compares only models that solve at least half of the mazes without a swap
MIN_GROUP = 5
DECISION_RULE = (
    "Swap check (predeclared 2026-12-24): trained models only, no training, fresh family swap-2026-12-24, averaged "
    "read-out of the read-out check (mean output probability over the 14 ticks up to t, threshold 0.5). Each model runs "
    "a set for 4T ticks; then every maze is replaced by the next maze of the set, the state is kept, and the model runs "
    "on. Swap score = mean exact-match on the new mazes over same-in and same-long, 4T ticks after the swap. Own score = "
    "the same mean at 4T without a swap. Question 1 (primary): the fresh original astrocytes of the rhythm study against "
    "the LayerNorm models trained on T4s with the same recipe, only those not swapped in the exploratory look (14 and "
    "54). Swap score, two criteria: means (beyond 2 pooled s.e.) and counts (models at 0.9 or more, two-sided Fisher p < "
    "0.05, direction from the shares). astrocyte-recovers if both favour the astrocyte; astrocyte-recovers-on-means-only "
    "or -on-counts-only if one does and the other says neither; layernorm-recovers if either favours LayerNorm; "
    "not-shown if both say neither; incomplete if any of the 80 models was not evaluated. Question 2, is it the rhythm: "
    "loss = own score minus swap score, over the 80 astrocyte models trained on 5x5 mazes on T4s (35 original, 45 "
    "tuned) with an own score of at least 0.5, split into settled and oscillating as in the read-out check (0.1 decades "
    "over the last quarter of the 4T ticks before the swap). rhythm-frees if the settled models lose more by over 2 "
    "pooled s.e.; settled-frees if less by over 2; not-shown otherwise; too-few with fewer than 5 models in a group. "
    "Question 3, larger mazes: per model, mean exact-match over 11x11 and 13x13 mazes at 8T; the 20 fresh astrocytes "
    "against the 60 LayerNorm models by the means criterion: astrocyte-transfers-better, layernorm-transfers-better or "
    "not-shown. Question 4, reading at the energy peak: each maze read at the single tick of highest mean energy among "
    "the last 14; extrapolation as in the read-out check, minus the declared single tick. recovers if this gain exceeds "
    "2 s.e. both in the 30 tuned astrocytes of the confirmation and in the 20 fresh original ones; recovers-in-one-arm; "
    "no-gain otherwise. Everything else is descriptive, including every 7x7 model and the look's 12 models."
)


# ---------------------------------------------------------------------------------------------------------- GPU side

def trajectory(model, segments):
    """Run the lattice through [(input, ticks), ...] without resetting its state: (logits, energy), ticks first."""
    import torch

    config, h, state, logits, energy = model.config, None, None, [], []
    for x, ticks in segments:
        batch, _, height, width = x.shape
        encoded = model.encode(x).unsqueeze(2)
        inject = torch.cat([encoded, encoded.new_zeros(batch, config.channels, config.depth - 1, height, width)], 2)
        if h is None:
            h = torch.zeros_like(inject)
            state = model.astro.init_state(h) if model.astro is not None else None
        for _ in range(ticks):
            h, state = model.tick(h, inject, state)
            logits.append(model.readout(h[:, :, -1])[:, 0].flatten(1))
            energy.append(h.pow(2).mean(dim=(1, 2, 3, 4)))
    return torch.stack(logits), torch.stack(energy)


def score(logits, energy, target) -> tuple:
    """Solved mazes at every tick (ticks, mazes), read at that tick, averaged and at the energy peak of the window."""
    import torch

    finite = torch.isfinite(logits).all(2)
    single = ((logits > 0) == target).all(2) & finite
    prob = torch.sigmoid(logits.double())
    prob[~finite] = math.nan
    averaged, peak = torch.zeros_like(single), torch.zeros_like(single)
    mean = prob.unfold(0, WINDOW, 1).mean(-1)
    averaged[WINDOW - 1:] = ((mean > 0.5) == target).all(2) & torch.isfinite(mean).all(2)
    loud = torch.nan_to_num(energy, nan=-1.0, posinf=-1.0).unfold(0, WINDOW, 1).argmax(-1)
    start = torch.arange(loud.shape[0], device=loud.device)[:, None]
    peak[WINDOW - 1:] = single.gather(0, loud + start)
    return single, averaged, peak


def evaluate(model, x_np, y_np, ticks: int, chunk: int, device, after: int = 0) -> tuple:
    """(scratch, swapped or None, arrays). With `after`, the input is swapped after `ticks` and runs `after` more."""
    import torch

    x_all, y_all = torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device).flatten(1) > 0.5
    count, tally, energies, bits = x_all.shape[0], {}, [], []
    x_new, y_new = x_all.roll(-1, 0), y_all.roll(-1, 0)
    model.eval()
    with torch.no_grad():
        for b in range(0, count, chunk):
            s = slice(b, b + chunk)
            segments = [(x_all[s], ticks)] + ([(x_new[s], after)] if after else [])
            logits, energy = trajectory(model, segments)
            energies.append(energy.cpu())
            blocks = [("scratch", slice(0, ticks), y_all[s])]
            if after:
                blocks += [("new", slice(ticks, None), y_new[s]), ("old", slice(ticks, None), y_all[s])]
            for name, part, target in blocks:
                for how, solved in zip(("single", "averaged", "peak"), score(logits[part], energy[part], target)):
                    tally[name, how] = tally.get((name, how), 0) + solved.sum(1)
                    if (name, how) == ("new", "averaged"):
                        bits.append(solved.cpu().numpy())
    energy = torch.cat(energies, 1).double()
    curve = energy.mean(1).tolist()

    def rows(name):
        out = {how: (tally[name, how].double() / count).tolist() for how in ("single", "averaged", "peak")}
        for how in ("averaged", "peak"):
            out[how][:WINDOW - 1] = [None] * (WINDOW - 1)
        return out

    scratch = rows("scratch")
    scratch["averaged"] = {str(WINDOW): scratch["averaged"]}  # the layout of nglattice.readout
    scratch.update(count=count, ticks=ticks, energyPerTick=[v if math.isfinite(v) else None for v in curve[:ticks]],
                   diverged=any(not math.isfinite(v) or v > heldout.ENERGY_LIMIT for v in curve))
    if not after:
        return scratch, None, {}
    swapped = {**rows("new"), "after": after, "oldAnswer": rows("old")["averaged"],
               "energyPerTick": [v if math.isfinite(v) else None for v in curve[ticks:]]}
    return scratch, swapped, {"new": np.packbits(np.concatenate(bits, 1), axis=1)}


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
    sets = {key: heldout.build_sets(*key, count_override=count_override, family=FAMILY) for key in heldout.FAMILIES[FAMILY]}
    statuses = []
    runs = sorted(p.parent for p in Path(models_root).glob("*/run-*/run.json"))
    for index, run_dir in enumerate(runs, 1):
        study, name = run_dir.parent.name, run_dir.name
        entry, arrays, begin = {"study": study, "run": name}, {}, time.monotonic()
        try:
            model, record, digest = heldout.load_model(run_dir, device)
            args = record["args"]
            cells, longest, ticks = (int(args[k]) for k in ("maze_cells", "train_max_len", "ticks"))
            if (cells, longest, ticks) not in ((5, 24, 32), (7, 48, 64)):
                raise ValueError(f"unknown recipe {(cells, longest, ticks)}")
            result, swapped = {}, {}
            for key, (x, y, factors) in sets[cells, longest].items():
                after = AFTER.get(key, 0) * ticks if cells == 5 else 4 * ticks
                result[key], swap, arrays_here = evaluate(model, x, y, max(factors) * ticks, chunk, device, after)
                if swap:
                    swapped[key] = swap
                    arrays.update({f"{k}_{key}": v for k, v in arrays_here.items()})
            entry.update(variant=record["variant"], seed=record["seed"], status="evaluated", modelSha256=digest,
                         trainingStatus=record["status"], cells=cells, ticks=ticks, sets=result, swap=swapped)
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

def own_score(entry: dict) -> float:
    return statistics.fmean(entry["sets"][k]["averaged"][str(WINDOW)][BEFORE * entry["ticks"] - 1] for k in SWAPPED)


def swap_score(entry: dict, factor: int = 4, how: str = "averaged") -> float:
    return statistics.fmean(entry["swap"][k][how][factor * entry["ticks"] - 1] for k in SWAPPED)


def loss(entry: dict) -> float:
    return own_score(entry) - swap_score(entry)


def big_score(entry: dict) -> float:
    return statistics.fmean(entry["sets"][k]["averaged"][str(WINDOW)][8 * entry["ticks"] - 1] for k in ("larger", "largest"))


def peak_gain(entry: dict) -> float:
    return readout.extrapolation(entry, "peak") - readout.extrapolation(entry)


def name_first(comparison: dict) -> str:
    """The primary verdict from the two criteria."""
    word = rhythm.combine(comparison["means"], comparison["counts"])
    return {"astrocyte-better": "astrocyte-recovers", "astrocyte-better-on-means-only": "astrocyte-recovers-on-means-only",
            "astrocyte-better-on-counts-only": "astrocyte-recovers-on-counts-only",
            "layernorm-better": "layernorm-recovers", "not-confirmed": "not-shown"}[word]


def split_loss(entries: list) -> dict:
    able = [e for e in entries if own_score(e) >= ABLE]
    groups = {"settled": [e for e in able if readout.energy_range(e) < readout.SETTLED]}
    groups["oscillating"] = [e for e in able if e not in groups["settled"]]
    out = {"loss": {k: describe(map(loss, g)) for k, g in groups.items()}, "able": len(able), "of": len(entries)}
    if any(len(g) < MIN_GROUP for g in groups.values()):
        return {**out, "verdict": "too-few"}
    a, b = out["loss"]["settled"], out["loss"]["oscillating"]
    more, pooled = a["mean"] - b["mean"], math.hypot(a["se"], b["se"])
    side = {"layernorm": "rhythm-frees", "astrocyte": "settled-frees", "neither": "not-shown"}[criterion_means(more, pooled)]
    return {**out, "settledMinusOscillating": more, "pooledSe": pooled, "verdict": side}


def table(entries: list) -> dict:
    """Descriptive: every arm of every study."""
    out = {}
    for key in sorted({(e["cells"], e["study"].split("-r1")[0], e["variant"]) for e in entries}):
        arm = [e for e in entries if (e["cells"], e["study"].split("-r1")[0], e["variant"]) == key]
        row = {"own": describe(map(own_score, arm)), "swap": describe(map(swap_score, arm)), "loss": describe(map(loss, arm)),
               "swap at the energy peak": describe(swap_score(e, 4, "peak") for e in arm),
               "old answer kept": describe(statistics.fmean(e["swap"][k]["oldAnswer"][4 * e["ticks"] - 1] for k in SWAPPED)
                                           for e in arm),
               "same-long after the swap": {f"{k}T": describe(e["swap"]["same-long"]["averaged"][k * e["ticks"] - 1] for e in arm)
                                            for k in ((1, 2, 4, 8) if key[0] == 5 else (1, 2, 4))},
               "oscillating": sum(readout.energy_range(e) >= readout.SETTLED for e in arm)}
        if key[0] == 5:
            row["larger"] = {f"{name}@{k}T": describe(e["sets"][name]["averaged"][str(WINDOW)][k * 32 - 1] for e in arm)
                             for name in ("larger", "largest") for k in (2, 4, 8)}
            row["extrapolation"] = {how: describe(readout.extrapolation(e, how) for e in arm)
                                    for how in ("single", "averaged", "peak")}
        out[f"{key[0]}x{key[0]}/{key[1]}/{key[2]}"] = row
    return out


def decide(entries: list) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    five = [e for e in good if e["cells"] == 5]
    fresh, ref = [e for e in five if rhythm.belongs(e)], [e for e in five if e["variant"] == REFERENCE]
    tuned = [e for e in five if e["variant"] == TUNED]
    known = [e for e in five if e["variant"] == CANDIDATE and e not in fresh]
    confirm = [e for e in tuned if e["study"].startswith("astro-confirm")]
    result = {"rule": DECISION_RULE, "evaluated": len(good),
              "notEvaluated": [f"{e['study']}/{e['run']}" for e in entries if e not in good],
              "arms": {"fresh": len(fresh), "layernorm": len(ref), "tuned": len(tuned), "known": len(known)}}
    if len(fresh) == FRESH_ASTRO and len(ref) == LAYERNORM_MODELS:
        new = [[e for e in arm if e["seed"] not in SEEN_SEEDS] for arm in (ref, fresh)]
        first = rhythm.compare(*([swap_score(e) for e in arm] for arm in new))
        every = rhythm.compare(*([swap_score(e) for e in arm] for arm in (ref, fresh)))
        big = rhythm.compare(*([big_score(e) for e in arm] for arm in (ref, fresh)))
        result.update(verdict=name_first(first), primary=first,
                      allModels={**every, "wouldBe": name_first(every)},
                      largerVerdict={"astrocyte": "astrocyte-transfers-better", "layernorm": "layernorm-transfers-better",
                                     "neither": "not-shown"}[big["means"]], larger=big,
                      losses={"layernorm": split_loss(ref), "original": split_loss(fresh)})
    else:
        result.update(verdict="incomplete", largerVerdict="incomplete")
    if len(fresh) == FRESH_ASTRO and len(tuned) == REST[TUNED] and len(known) == REST[CANDIDATE]:
        result["rhythmQuestion"] = split_loss(fresh + known + tuned)
    else:
        result["rhythmQuestion"] = {"verdict": "incomplete"}
    if len(fresh) == FRESH_ASTRO and len(confirm) == TUNED_CONFIRM:
        gain = {"tuned": describe(map(peak_gain, confirm)), "original": describe(map(peak_gain, fresh))}
        up = sum(g["mean"] > 2 * g["se"] for g in gain.values())
        result["peakQuestion"] = {"verdict": ("no-gain", "recovers-in-one-arm", "recovers")[up], "gain": gain}
    else:
        result["peakQuestion"] = {"verdict": "incomplete"}
    result["table"] = table(good)
    return result


def pack(part: str, output: Path, commit: str | None, root: Path) -> dict:
    """This code and run.json/model-final.pt of each model, each checked against its run.json hash."""
    source = Path(__file__).resolve().parent
    files = {f"nglattice/{p.name}": p.read_bytes() for p in sorted(source.glob("*")) if p.suffix in (".py", ".json")}
    folders = {"main": (("runs/rhythm/fits", CANDIDATE), *((f, REFERENCE) for f in rhythm.REFERENCE_FOLDERS)),
               "rest": (("runs/confirm/fits", TUNED), ("runs/tuning-stage-b", TUNED), ("runs/platform-t4", CANDIDATE))}[part]
    found, count = {}, {}
    for folder, variant in folders:
        for path in sorted((root / folder).glob("*/models/*/run-*/run.json")):
            if json.loads(path.read_bytes())["variant"] == variant:
                found[f"{path.parent.parent.name}/{path.parent.name}"] = path.read_bytes(), (path.parent / "model-final.pt").read_bytes()
    if part == "rest":
        with zipfile.ZipFile(root / "runs/colab-heldout/heldout-packet.zip") as old:
            for name in sorted(old.namelist()):
                if name.startswith("models/h1-7x7/") and name.endswith("/run.json") and json.loads(old.read(name))["variant"] in SEVEN:
                    base = name[len("models/"):-len("/run.json")]
                    found[base] = old.read(name), old.read(f"models/{base}/model-final.pt")
    for base, (record, weights) in found.items():
        parsed = json.loads(record)
        if heldout.sha256_bytes(weights) != parsed["files"]["model-final.pt"]:
            raise ValueError(f"{base}: the checkpoint is not the one its run.json recorded")
        files[f"models/{base}/run.json"], files[f"models/{base}/model-final.pt"] = record, weights
        key = f"{parsed['args']['maze_cells']}x{parsed['args']['maze_cells']} {parsed['variant']}"
        count[key] = count.get(key, 0) + 1
    wanted = {"main": {f"5x5 {CANDIDATE}": FRESH_ASTRO, f"5x5 {REFERENCE}": LAYERNORM_MODELS},
              "rest": {**{f"5x5 {v}": n for v, n in REST.items()}, **{f"7x7 {v}": 5 for v in SEVEN}}}[part]
    if count != wanted:
        raise ValueError(f"unexpected models: {count}, wanted {wanted}")
    manifest = {"commit": commit, "part": part, "models": count, "created": datetime.now(timezone.utc).isoformat(),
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
    p.add_argument("--part", choices=("main", "rest"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default=None)
    p.add_argument("--root", type=Path, default=Path("."))
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    sub.add_parser("decide").add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "pack":
        manifest = pack(args.part, args.output, args.commit, args.root)
        print(args.output, manifest["models"], args.output.stat().st_size, "bytes sha256", heldout.sha256_file(args.output))
    elif args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.models, args.output)
    else:
        result = decide([e for folder in args.folders for e in readout.load(folder)])
        (args.folders[0] / "swap.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k not in ("table", "rule")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
