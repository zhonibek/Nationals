"""Astrocyte tuning study: choose a configuration on the development sets, then confirm it against LayerNorm on fresh
held-out mazes. The rules below were fixed on 2026-11-23, before any run of the study. Standard library only.

    python -m nglattice.tuning select <folder of unpacked stage-A fit archives>    # writes selection.json there
    python -m nglattice.tuning decide <folder of unpacked stage-B fit archives> --selected <variant>

Stage A trains every candidate in TUNING_VARIANTS with 3 seeds; stage B trains the selected candidate and LayerNorm
with 15 fresh seeds each and evaluates them on the held-out family "tuning-2026-11-23", whose mazes no model has seen.
"""
from __future__ import annotations

import argparse
import json
import math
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
    return min(1.0, sum(prob(x) for x in range(max(0, k - n2), min(k, n1) + 1) if prob(x) <= observed + 1e-12))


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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("select").add_argument("folder", type=Path)
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    p.add_argument("--selected", required=True)
    args = parser.parse_args(argv)
    fits = load_fits(args.folder)
    if args.command == "select":
        result = select(fits)
        (args.folder / "selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    else:
        result = decide(fits, args.selected)
        (args.folder / "decision.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rule"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
