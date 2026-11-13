"""Damping study: does damping the astrocyte loop remove the activity oscillation and the extrapolation gap?

    python -m nglattice.damping summarize <campaign root>

Three arms on the pilot's task and protocol: LayerNorm (reference), the slow astrocyte (expected to ring) and the
slow astrocyte with a fast damping term. Reads each run.json, writes summary.json, damping-runs.csv and damping.md,
and applies the rule below mechanically. Pure Python.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

STUDY = "neuroglial-lattice-damping"
REFERENCE, SLOW, DAMPED = "leaky-layernorm", "leaky-astro", "leaky-astro-pd"
ARMS = (REFERENCE, SLOW, DAMPED)
FIRST_TICK = 16          # the first ticks are the start-up transient from an empty lattice
TRAINED_ACCURACY = 0.98
DECISION_RULE = (
    "Per run: extrapolation = mean exact-match over in@4T, long@2T and long@4T; energy range = log10(max/min) of "
    "the activity energy over ticks 16 to 4T on the in mazes. Arms are compared by means over seeds with pooled "
    "standard errors. P0: the damped arm reaches at least 0.98 on in@T. P1: the damped arm's energy range is below "
    "the slow arm's by more than 2 pooled s.e. P2: the damped arm's extrapolation is above the slow arm's by more "
    "than 2 pooled s.e. P3: the damped arm's extrapolation is not below LayerNorm's by more than 1 pooled s.e. "
    "Verdicts: incomplete (a run is missing or stopped before its planned steps); damped-arm-not-trained (not P0); "
    "damping-ineffective (not P1: the oscillation was not reduced, so nothing follows about its role); "
    "mechanism-not-supported (P1 without P2: the oscillation went away and accuracy did not improve); "
    "mechanism-supported-gap-remains (P1 and P2 without P3); mechanism-supported-gap-closed (P1, P2 and P3)."
)


def energy_range(energy_per_tick, first_tick: int = FIRST_TICK) -> float:
    """log10(max/min) of the per-tick energy from `first_tick` on; a missing (non-finite) value counts as 1e12."""
    values = [1e12 if v is None else min(max(float(v), 1e-12), 1e12) for v in energy_per_tick[first_tick - 1:]]
    return math.log10(max(values) / min(values))


def run_metrics(record: dict) -> dict:
    splits = record["final"]["splits"]
    cells = (splits["in"]["exact"]["4T"], splits["long"]["exact"]["2T"], splits["long"]["exact"]["4T"])
    return {"inT": splits["in"]["exact"]["T"], "extrapolation": statistics.fmean(cells),
            "energyRange": energy_range(splits["in"]["energyPerTick"])}


def describe(values) -> dict | None:
    values = [float(v) for v in values]
    if not values:
        return None
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"n": len(values), "mean": statistics.fmean(values), "se": sd / math.sqrt(len(values))}


def decide(records: list, seeds_per_arm: int) -> dict:
    finished = [r for r in records if r.get("status") in ("completed", "diverged")]
    stats = {}
    for arm in ARMS:
        rows = [run_metrics(r) for r in finished if r["variant"] == arm]
        stats[arm] = {name: describe(row[name] for row in rows) for name in ("inT", "extrapolation", "energyRange")}
        stats[arm]["runs"] = len(rows)
        stats[arm]["unfinished"] = sum(1 for r in records if r["variant"] == arm and r not in finished)
    result = {"study": STUDY, "arms": stats, "rule": DECISION_RULE, "checks": {}, "detail": {}}
    if any(stats[arm]["runs"] < seeds_per_arm for arm in ARMS):
        result["verdict"] = "incomplete"
        if any(stats[arm]["runs"] < 2 for arm in ARMS):
            return result

    def gap(a: dict, b: dict) -> tuple[float, float]:
        return a["mean"] - b["mean"], math.hypot(a["se"], b["se"])

    reduction, se1 = gap(stats[SLOW]["energyRange"], stats[DAMPED]["energyRange"])
    gain, se2 = gap(stats[DAMPED]["extrapolation"], stats[SLOW]["extrapolation"])
    versus_reference, se3 = gap(stats[DAMPED]["extrapolation"], stats[REFERENCE]["extrapolation"])
    checks = {"P0_dampedArmTrained": stats[DAMPED]["inT"]["mean"] >= TRAINED_ACCURACY,
              "P1_rangeReduced": reduction > 2 * se1,
              "P2_extrapolationImproved": gain > 2 * se2,
              "P3_notBelowLayerNorm": versus_reference >= -se3}
    result["checks"] = checks
    result["detail"] = {"energyRangeReduction": reduction, "energyRangePooledSe": se1,
                        "extrapolationGain": gain, "extrapolationGainPooledSe": se2,
                        "dampedMinusLayerNorm": versus_reference, "dampedMinusLayerNormPooledSe": se3}
    if "verdict" in result:  # incomplete: the checks are shown for information only
        return result
    if not checks["P0_dampedArmTrained"]:
        result["verdict"] = "damped-arm-not-trained"
    elif not checks["P1_rangeReduced"]:
        result["verdict"] = "damping-ineffective"
    elif not checks["P2_extrapolationImproved"]:
        result["verdict"] = "mechanism-not-supported"
    elif not checks["P3_notBelowLayerNorm"]:
        result["verdict"] = "mechanism-supported-gap-remains"
    else:
        result["verdict"] = "mechanism-supported-gap-closed"
    return result


def load_records(root: Path) -> tuple[dict, list, list]:
    campaign = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    records, absent = [], []
    for run in campaign["runs"]:
        path = root / Path(run["output"]).name / "run.json"
        if path.exists():
            records.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            absent.append(run["index"])
    return campaign, records, absent


def fmt(value: dict | None, digits: int = 3) -> str:
    return "—" if not value else f"{value['mean']:.{digits}f} ± {value['se']:.{digits}f}"


def summarize(root: Path) -> dict:
    campaign, records, absent = load_records(root)
    decision = decide(records, campaign["seedsPerVariant"])
    if campaign["study"] != STUDY:
        # The rule belongs to the damping study alone. Other studies that reuse these arms get the same table and
        # no verdict; whether every run finished is still reported.
        finished = not absent and all(decision["arms"][arm]["runs"] >= campaign["seedsPerVariant"] for arm in ARMS)
        decision.update(verdict="descriptive" if finished else "descriptive-incomplete", checks={}, detail={},
                        rule="No decision rule: this study is descriptive.")
    elif absent:
        decision["verdict"] = "incomplete"
    decision["absentRuns"] = absent
    (root / "summary.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    with (root / "damping-runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "seed", "status", "steps", "inT", "extrapolation", "energyRange", "tau0", "kappa",
                         "kappaFast"])
        for record in sorted(records, key=lambda r: (r["variant"], r["seed"])):
            m, astro = run_metrics(record), record.get("astro") or {}
            writer.writerow([record["variant"], record["seed"], record["status"], record["stepsCompleted"], m["inT"],
                             m["extrapolation"], m["energyRange"], (astro.get("tau") or [None])[0], astro.get("kappa"),
                             astro.get("kappaFast")])
    lines = [f"# {campaign['study']}", "", f"{len(records)} of {len(campaign['runs'])} runs reported. "
             f"Verdict: **{decision['verdict']}**.", "",
             "| arm | finished | unfinished | in@T | extrapolation | energy range (decades) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for arm in ARMS:
        s = decision["arms"][arm]
        lines.append(f"| {arm} | {s['runs']} | {s['unfinished']} | {fmt(s['inT'])} | {fmt(s['extrapolation'])} | "
                     f"{fmt(s['energyRange'], 2)} |")
    if decision["checks"]:
        d = decision["detail"]
        mark = lambda ok: "pass" if ok else "fail"
        c = decision["checks"]
        lines += ["", "Checks:", "",
                  f"- P0, damped arm trained (in@T ≥ {TRAINED_ACCURACY}): **{mark(c['P0_dampedArmTrained'])}**",
                  f"- P1, energy range reduced: **{mark(c['P1_rangeReduced'])}** (slow − damped = "
                  f"{d['energyRangeReduction']:.2f} decades, pooled s.e. {d['energyRangePooledSe']:.2f})",
                  f"- P2, extrapolation improved: **{mark(c['P2_extrapolationImproved'])}** (damped − slow = "
                  f"{d['extrapolationGain']:+.3f}, pooled s.e. {d['extrapolationGainPooledSe']:.3f})",
                  f"- P3, not below LayerNorm: **{mark(c['P3_notBelowLayerNorm'])}** (damped − LayerNorm = "
                  f"{d['dampedMinusLayerNorm']:+.3f}, pooled s.e. {d['dampedMinusLayerNormPooledSe']:.3f})"]
    lines += ["", "Rule: " + decision["rule"], "", "Per-run values and learned regulator parameters: `damping-runs.csv`."]
    (root / "damping.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return decision


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("summarize").add_argument("root", type=Path)
    args = parser.parse_args(argv)
    decision = summarize(args.root)
    for arm in ARMS:
        s = decision["arms"][arm]
        print(f"{arm:18s} finished {s['runs']:2d}  in@T {fmt(s['inT'])}  extrapolation {fmt(s['extrapolation'])}  "
              f"energy range {fmt(s['energyRange'], 2)}")
    print(f"verdict: {decision['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
