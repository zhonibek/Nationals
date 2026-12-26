"""Astrocyte tuning study: choose a configuration on the development sets, then confirm it against LayerNorm on fresh
held-out mazes. The rules below were fixed on 2026-11-23, before any run of the study. Standard library only.

    python -m nglattice.tuning select <folder of unpacked stage-A fit archives>    # writes selection.json there
    python -m nglattice.tuning decide <folder of unpacked stage-B fit archives> --selected <variant>
    python -m nglattice.tuning reproduce <folder of unpacked reruns> --originals <stage-B folder> --selected <variant>

Stage A trains every candidate in TUNING_VARIANTS with 3 seeds; stage B trains the selected candidate and LayerNorm
with 15 fresh seeds each and evaluates them on the held-out family "tuning-2026-11-23", whose mazes no model has seen.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

from .colab import load_fits
from .damping import run_metrics
from .heldout import extrapolation
from .variants import TUNING_VARIANTS

CANDIDATES = tuple(TUNING_VARIANTS)
PUBLISHED = "leaky-astro-t4-244"  # the configuration of every earlier study, under its tuning name
REFERENCE = "leaky-layernorm"
MIN_SELECTION_SEEDS = 2
MIN_CONFIRMATION_SEEDS = 13
SELECTION_RULE = (
    "Stage A: for each candidate, the mean development extrapolation (in@4T, long@2T, long@4T, as in every study) over "
    "its preserved seeds. The candidate with the highest mean is selected. A candidate needs at least 2 preserved "
    "seeds to be eligible. Ties (equal when rounded to 3 decimals) go to the published configuration t4-244 if it is "
    "among them, then to the higher median, then to the first name in alphabetical order."
)
DECISION_RULE = (
    "Stage B: the selected configuration against leaky-layernorm, 15 fresh seeds each, trained as the naive arms of "
    "the pilot (5x5 mazes, T = 32, 10,000 steps, no progressive loss) and evaluated on the fresh held-out family "
    "tuning-2026-11-23. Per model, held-out extrapolation = mean exact-match over same-in@4T, same-long@2T and "
    "same-long@4T. gap = mean(LayerNorm) - mean(selected); pooled s.e. = sqrt(se1^2 + se2^2) across seeds. "
    "Verdicts: gap-remains if gap > 2 pooled s.e.; tuned-better if gap < -2 pooled s.e.; not-resolved otherwise; "
    "incomplete if either arm has fewer than 13 preserved, evaluated seeds. Reported whatever the verdict: the number "
    "of seeds with held-out extrapolation >= 0.9 in each arm and the two-sided Fisher exact test on those counts."
)


def describe(values) -> dict | None:
    values = [float(v) for v in values]
    if not values:
        return None
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"n": len(values), "mean": statistics.fmean(values), "se": sd / math.sqrt(len(values)),
            "median": statistics.median(values), "values": values}


def select(fits) -> dict:
    """fits: (fit record, run record or None, held-out entry or None) as colab.load_fits returns them."""
    arms = {}
    for _, run, _ in fits:
        if run and run.get("variant") in CANDIDATES and run.get("status") == "completed":
            arms.setdefault(run["variant"], []).append(run_metrics(run)["extrapolation"])
    table = {name: describe(arms.get(name, [])) for name in CANDIDATES}
    eligible = [name for name in CANDIDATES if table[name] and table[name]["n"] >= MIN_SELECTION_SEEDS]
    result = {"rule": SELECTION_RULE, "candidates": table, "eligible": eligible}
    if not eligible:
        result["selected"] = None
        return result
    best = max(round(table[name]["mean"], 3) for name in eligible)
    tied = sorted(name for name in eligible if round(table[name]["mean"], 3) == best)
    if PUBLISHED in tied:
        chosen = PUBLISHED
    else:
        top_median = max(table[name]["median"] for name in tied)
        chosen = sorted(name for name in tied if table[name]["median"] == top_median)[0]
    result.update(selected=chosen, tied=tied)
    return result


def fisher_two_sided(a: int, n1: int, b: int, n2: int) -> float:
    """Two-sided Fisher exact test for a of n1 against b of n2 (sum of tables no more likely than the observed one)."""
    k, n = a + b, n1 + n2
    prob = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    observed = prob(a)
    return min(1.0, sum(prob(x) for x in range(max(0, k - n2), min(k, n1) + 1) if prob(x) <= observed * (1 + 1e-9)))


def decide(fits, selected: str) -> dict:
    if selected not in CANDIDATES:
        raise ValueError(f"{selected!r} is not a tuning candidate")
    values = {REFERENCE: [], selected: []}
    for _, run, held in fits:
        if not run or run.get("variant") not in values or run.get("status") != "completed":
            continue
        if held and held.get("status") == "evaluated":
            values[run["variant"]].append(extrapolation(held["result"]))
    arms = {name: describe(v) for name, v in values.items()}
    result = {"rule": DECISION_RULE, "selected": selected, "arms": arms}
    if any(arms[name] is None or arms[name]["n"] < MIN_CONFIRMATION_SEEDS for name in arms):
        result["verdict"] = "incomplete"
        return result
    ref, cand = arms[REFERENCE], arms[selected]
    gap, pooled = ref["mean"] - cand["mean"], math.hypot(ref["se"], cand["se"])
    verdict = "gap-remains" if gap > 2 * pooled else "tuned-better" if gap < -2 * pooled else "not-resolved"
    good = {name: sum(v >= 0.9 for v in values[name]) for name in values}
    result.update(gap=gap, pooledSe=pooled, ratio=gap / pooled if pooled else math.inf, verdict=verdict,
                  seedsAtLeast09=good,
                  fisherP=fisher_two_sided(good[REFERENCE], ref["n"], good[selected], cand["n"]))
    return result


REPRO_GROUPS = {"B1": (0, 2, 4, 6, 8), "B3": (20, 22, 24, 26, 28)}  # stage B fits of the selected configuration
MIN_REPRO_SEEDS = 4
REPRO_RULE = (
    "Reproduction check (declared 2026-11-27, after the stage B verdict and before any rerun): the selected "
    "configuration's stage B fits 0, 2, 4, 6, 8 (job B1) and 20, 22, 24, 26, 28 (job B3) are trained again in one "
    "Kaggle job from the unchanged stage B packet. D = mean held-out extrapolation of the B1 reruns - mean of the B3 "
    "reruns; pooled s.e. = sqrt(se1^2 + se2^2) over those reruns. Readings: follows-seed if D > 2 pooled s.e.; "
    "does-not-follow-seed if D <= 2 pooled s.e.; incomplete if fewer than 4 reruns of either group are preserved and "
    "evaluated (then descriptive only). Reported whatever the reading: each seed's original and rerun values, how many "
    "seeds cross 0.9 or 0.5 between their two runs, and whether any rerun's final development metrics are identical to "
    "the original's. The reruns never enter the stage B verdict and a lost rerun is not replaced."
)


def _gpus(record) -> list:
    return sorted(set(re.findall(r"GPU-[0-9a-f-]+", str(record.get("identity", {}).get("nvidiaSmi", "")))))


def _checkpoint(record):
    return next((digest for path, digest in record.get("files", {}).items() if path.endswith("/model-final.pt")), None)


def first_loss_difference(a, b):
    """First logged training step at which two loss curves differ ((step, loss) lists); None if they never do."""
    for (step_a, loss_a), (step_b, loss_b) in zip(a, b):
        if step_a != step_b or loss_a != loss_b:
            return min(step_a, step_b)
    return None if len(a) == len(b) else min(len(a), len(b))


def reproduce(originals, reruns, selected: str, losses=None) -> dict:
    """originals, reruns: (fit record, run record or None, held-out entry or None) as colab.load_fits returns them.
    losses (optional): {fit index: (original curve, rerun curve)}, each a list of (step, training loss)."""
    group_of = {index: group for group, indices in REPRO_GROUPS.items() for index in indices}
    by_index = {}
    for record, run, held in originals:
        if record.get("index") in group_of:
            by_index[record["index"]] = (record, run, held)
    rows, values = [], {group: [] for group in REPRO_GROUPS}
    for record, run, held in sorted(reruns, key=lambda fit: fit[0].get("index", -1)):
        index = record.get("index")
        if index not in group_of:
            raise ValueError(f"fit {index} is not one of the planned reruns")
        if index not in by_index:
            raise ValueError(f"fit {index} has no original record")
        o_record, o_run, o_held = by_index[index]
        if record.get("variant") != selected or o_record.get("variant") != selected:
            raise ValueError(f"fit {index} is not the selected configuration {selected!r}")
        if record.get("seed") != o_record.get("seed"):
            raise ValueError(f"fit {index}: rerun seed {record.get('seed')} differs from the original")
        ok = bool(run) and run.get("status") == "completed" and bool(held) and held.get("status") == "evaluated"
        row = {"index": index, "seed": record["seed"], "group": group_of[index], "preserved": ok,
               "original": extrapolation(o_held["result"]), "originalGpus": _gpus(o_record), "rerunGpus": _gpus(record)}
        if ok:
            row.update(rerun=extrapolation(held["result"]),
                       developmentIdentical=run["final"] == o_run["final"],
                       heldoutIdentical=held["result"]["sets"] == o_held["result"]["sets"],
                       checkpointIdentical=_checkpoint(record) is not None and _checkpoint(record) == _checkpoint(o_record))
            row["change"] = row["rerun"] - row["original"]
            for threshold, key in ((0.9, "crosses09"), (0.5, "crosses05")):
                row[key] = (row["original"] >= threshold) != (row["rerun"] >= threshold)
            if losses and index in losses:
                row["firstLossDifferenceStep"] = first_loss_difference(*losses[index])
            values[row["group"]].append(row["rerun"])
        rows.append(row)
    groups = {group: describe(v) for group, v in values.items()}
    originals_d = {group: describe([extrapolation(by_index[i][2]["result"]) for i in indices
                                    if i in by_index and by_index[i][2]]) for group, indices in REPRO_GROUPS.items()}
    kept = [row for row in rows if row["preserved"]]
    result = {"rule": REPRO_RULE, "selected": selected, "rows": rows, "reruns": groups,
              "originals": originals_d, "originalD": originals_d["B1"]["mean"] - originals_d["B3"]["mean"]
              if originals_d["B1"] and originals_d["B3"] else None,
              "crossings09": sum(row["crosses09"] for row in kept), "crossings05": sum(row["crosses05"] for row in kept),
              "developmentIdentical": sum(row["developmentIdentical"] for row in kept),
              "heldoutIdentical": sum(row["heldoutIdentical"] for row in kept),
              "checkpointIdentical": sum(row["checkpointIdentical"] for row in kept), "preserved": len(kept),
              "planned": sum(len(indices) for indices in REPRO_GROUPS.values())}
    if any(groups[group] is None or groups[group]["n"] < MIN_REPRO_SEEDS for group in REPRO_GROUPS):
        result["reading"] = "incomplete"
        return result
    d = groups["B1"]["mean"] - groups["B3"]["mean"]
    pooled = math.hypot(groups["B1"]["se"], groups["B3"]["se"])
    result.update(D=d, pooledSe=pooled, ratio=d / pooled if pooled else math.copysign(math.inf, d),
                  reading="follows-seed" if d > 2 * pooled else "does-not-follow-seed")
    return result


def load_losses(folder: Path) -> dict:
    """{fit index: [(step, training loss), ...]} from every unpacked fit's metrics.jsonl."""
    out = {}
    for fit_json in sorted(Path(folder).glob("*/fit.json")):
        record = json.loads(fit_json.read_text(encoding="utf-8"))
        curve = []
        for path in fit_json.parent.glob("models/*/run-*/metrics.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line) if line.strip() else {}
                if entry.get("kind") == "train":
                    curve.append((entry["step"], entry["loss"]))
        out[record["index"]] = curve
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("select").add_argument("folder", type=Path)
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    p.add_argument("--selected", required=True)
    p = sub.add_parser("reproduce")
    p.add_argument("folder", type=Path, help="unpacked rerun fit archives")
    p.add_argument("--originals", type=Path, required=True, help="unpacked stage B fit archives")
    p.add_argument("--selected", required=True)
    args = parser.parse_args(argv)
    fits = load_fits(args.folder)
    if args.command == "select":
        result = select(fits)
        (args.folder / "selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    elif args.command == "reproduce":
        old, new = load_losses(args.originals), load_losses(args.folder)
        losses = {index: (old.get(index, []), curve) for index, curve in new.items()}
        result = reproduce(load_fits(args.originals), fits, args.selected, losses)
        (args.folder / "reproduction.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    else:
        result = decide(fits, args.selected)
        (args.folder / "decision.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rule"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
