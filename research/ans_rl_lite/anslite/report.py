"""Tables, figures and the decision checks for adaptation results. Needs numpy only (through the fault sets).

    python -m anslite.report <runs/adapt> --split dev|final

Writes into <root>/report-<split>/: report.md, decision.json, episodes.csv, groups.csv, recovery.svg, offfault.svg.

The unit of analysis is the base policy: episodes are first averaged within each base policy, then the mean and
standard error are taken across base policies. The decision rule gives a verdict on the final split only; on the
dev split the same checks are shown as a preview and are not a verdict.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

from .faults import fault_set
from .glia import CONDITIONS
from .seeds import TASKS
from .summary import fault_kind, load

LOCALIZED = ("gain", "bias", "limb")
REQUIRED = ("glia", "global", "threshold", "frozen")
MIN_BASES, MIN_SEEDS, DRIFT_LIMIT = 3, 5, 0.01
CHECKS = ("gliaBeatsGlobalByOnePooledSe", "gliaBeatsThreshold", "nominalDriftWithin1Percent")
DECISION_RULE = (
    "Final split only, per task, with the base policy as the unit: episodes are averaged within each base policy and "
    "the mean and standard error are taken across base policies that have at least 5 episode seeds for every final "
    "fault and every required condition (glia, global, threshold, frozen); at least 3 such policies per task. Go "
    "only if on both tasks (1) on localized faults (gain, bias, limb) glia's mean recovery time is below the global "
    "gate's by more than one pooled standard error, (2) it is below the threshold rule's, and (3) on fault-free "
    "episodes glia's mean return is within 1 % of the frozen policy's. Recovery time is the number of steps after "
    "injection whose 50-step moving reward is below 90 % of the base policy's nominal reward rate; steps lost to an "
    "early ending count as below. Anything else is no-go; missing data is incomplete."
)
KIND_SETS = (("localized", LOCALIZED), ("gain", ("gain",)), ("bias", ("bias",)), ("limb", ("limb",)),
             ("uniform", ("uniform",)), ("none", ("none",)))
METRICS = {
    "recoverySteps": lambda r: r["recoverySteps"] if r.get("recoveryDefined", True) else None,
    "recovered": lambda r: float(r["recovered"]),
    "returnPostFault": lambda r: r["returnPostFault"],
    "returnTotal": lambda r: r["returnPreFault"] + r["returnPostFault"],
    "onFaultCorrection": lambda r: r["onFaultCorrection"],
    "offFaultCorrection": lambda r: r["offFaultCorrection"],
    "terminatedEarly": lambda r: float(r["terminatedEarly"]),
}
COLOURS = {"frozen": "#7f7f7f", "fixed": "#ff7f0e", "global": "#d62728", "threshold": "#9467bd", "glia": "#1f77b4",
           "glia-nocouple": "#17becf", "glia-latch": "#2ca02c"}


def mean_se(values) -> dict | None:
    values = [float(v) for v in values]
    if not values:
        return None
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    return {"n": len(values), "mean": statistics.fmean(values), "se": se}


def per_base(rows, kinds, value) -> dict:
    """{condition: {base seed: mean of value over that base's episodes with a fault kind in `kinds`}}."""
    cells = {}
    for row in rows:
        if fault_kind(row["fault"]) not in kinds:
            continue
        v = value(row)
        if v is not None:
            cells.setdefault(row["condition"], {}).setdefault(row["baseSeed"], []).append(v)
    return {c: {b: statistics.fmean(vs) for b, vs in bases.items()} for c, bases in cells.items()}


def table(rows, kinds) -> dict:
    """{condition: {metric: mean_se across base policies}} in the declared condition order."""
    result = {}
    for name, value in METRICS.items():
        for condition, bases in per_base(rows, kinds, value).items():
            result.setdefault(condition, {})[name] = mean_se(bases.values())
    return {c: result[c] for c in CONDITIONS if c in result}


def complete_bases(rows, task: str, split: str) -> tuple[list, list]:
    expected = [fault.name for fault in fault_set(task, split)]
    counts = {}
    for row in rows:
        key = (row["baseSeed"], row["condition"], row["fault"])
        counts[key] = counts.get(key, 0) + 1
    bases = sorted({base for base, _, _ in counts})
    ok = [b for b in bases if all(counts.get((b, c, f), 0) >= MIN_SEEDS for c in REQUIRED for f in expected)]
    return bases, ok


def task_checks(rows, task: str, split: str) -> dict:
    rows = [r for r in rows if r["task"] == task]
    bases, ok = complete_bases(rows, task, split)
    usable = [r for r in rows if r["baseSeed"] in set(ok)]
    recovery = per_base(usable, LOCALIZED, METRICS["recoverySteps"])
    stats = {c: mean_se(v.values()) for c, v in recovery.items()}
    checks, detail = dict.fromkeys(CHECKS), {}
    glia, gate, threshold = stats.get("glia"), stats.get("global"), stats.get("threshold")
    if glia and gate and glia["se"] is not None and gate["se"] is not None:
        margin = math.hypot(glia["se"], gate["se"])
        detail.update(globalMinusGlia=gate["mean"] - glia["mean"], pooledSe=margin,
                      basesWhereGliaFaster=sum(recovery["glia"][b] < recovery["global"][b] for b in recovery["glia"]
                                               if b in recovery["global"]))
        checks[CHECKS[0]] = gate["mean"] - glia["mean"] > margin
    if glia and threshold:
        detail["thresholdMinusGlia"] = threshold["mean"] - glia["mean"]
        checks[CHECKS[1]] = glia["mean"] < threshold["mean"]
    returns = per_base(usable, ("none",), METRICS["returnTotal"])
    common = [b for b in returns.get("glia", {}) if b in returns.get("frozen", {})]
    if common:
        r_glia = statistics.fmean(returns["glia"][b] for b in common)
        r_frozen = statistics.fmean(returns["frozen"][b] for b in common)
        if r_frozen != 0:
            detail.update(nominalReturnGlia=r_glia, nominalReturnFrozen=r_frozen,
                          nominalDrift=abs(r_glia - r_frozen) / abs(r_frozen))
            checks[CHECKS[2]] = detail["nominalDrift"] <= DRIFT_LIMIT
    return {"bases": bases, "completeBases": ok, "checks": checks, "detail": detail}


def decide(rows, split: str) -> dict:
    tasks = {task: task_checks(rows, task, split) for task in TASKS}
    complete = all(len(t["completeBases"]) >= MIN_BASES for t in tasks.values())
    passed = all(t["checks"][name] is True for t in tasks.values() for name in CHECKS)
    outcome = "incomplete" if not complete else "go" if passed else "no-go"
    result = {"split": split, "tasks": tasks, "rule": DECISION_RULE}
    if split == "final":
        result["verdict"] = outcome
    else:
        result.update(verdict="dev-preview", previewOutcome=outcome)
    return result


def fmt(value: dict | None, digits: int = 1) -> str:
    if not value:
        return "—"
    if value["se"] is None:
        return f"{value['mean']:.{digits}f}"
    return f"{value['mean']:.{digits}f} ± {value['se']:.{digits}f}"


def svg_bars(bars, *, title: str, y_label: str, width: int = 760, height: int = 280) -> str:
    """One bar per (label, mean, standard error or None, colour)."""
    head = f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' font-family='sans-serif' font-size='11'>"
    if not bars:
        return f"{head}<text x='10' y='24' font-size='13' font-weight='600'>{title}: no data</text></svg>"
    left, right, top, bottom = 64, 16, 40, 40
    plot_w, plot_h = width - left - right, height - top - bottom
    peak = max(mean + (se or 0.0) for _, mean, se, _ in bars) * 1.1 or 1.0  # headroom for the value labels
    y = lambda v: top + (1 - max(v, 0.0) / peak) * plot_h
    out = [head, f"<text x='{left}' y='20' font-size='13' font-weight='600'>{title}</text>",
           f"<text x='14' y='{top + plot_h / 2}' transform='rotate(-90 14 {top + plot_h / 2})' text-anchor='middle'>{y_label}</text>"]
    for k in range(5):
        value = peak * k / 4
        out.append(f"<line x1='{left}' y1='{y(value):.1f}' x2='{width - right}' y2='{y(value):.1f}' stroke='#eee'/>")
        out.append(f"<text x='{left - 6}' y='{y(value) + 4:.1f}' text-anchor='end' fill='#555'>{value:.3g}</text>")
    slot = plot_w / len(bars)
    for i, (label, mean, se, colour) in enumerate(bars):
        x, w = left + i * slot + slot * 0.2, slot * 0.6
        out.append(f"<rect x='{x:.1f}' y='{y(mean):.1f}' width='{w:.1f}' height='{y(0) - y(mean):.1f}' fill='{colour}'/>")
        if se:
            cx = x + w / 2
            out.append(f"<line x1='{cx:.1f}' y1='{y(mean - se):.1f}' x2='{cx:.1f}' y2='{y(mean + se):.1f}' stroke='#222' stroke-width='1.5'/>")
        out.append(f"<text x='{x + w / 2:.1f}' y='{y(mean + (se or 0)) - 5:.1f}' text-anchor='middle' fill='#222'>{mean:.3g}</text>")
        out.append(f"<text x='{x + w / 2:.1f}' y='{height - bottom + 16}' text-anchor='middle'>{label}</text>")
    out.append(f"<line x1='{left}' y1='{y(0):.1f}' x2='{width - right}' y2='{y(0):.1f}' stroke='#999'/></svg>")
    return "\n".join(out)


def stack(panels, width: int = 760, height: int = 280) -> str:
    """One valid SVG document holding the panels one under another."""
    inner = [panel.replace("<svg ", f"<svg y='{index * height}' ", 1) for index, panel in enumerate(panels)]
    return (f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height * len(panels)}'>\n"
            + "\n".join(inner) + "\n</svg>")


def write_report(root: Path, split: str) -> Path:
    rows = [row for row in load(root, split) if "condition" in row]
    out = root / f"report-{split}"
    out.mkdir(exist_ok=True)
    columns = ["task", "baseSeed", "fault", "condition", "seedIndex", "steps", "terminatedEarly", "recoverySteps",
               "recovered", "recoveryDefined", "returnPreFault", "returnPostFault", "onFaultCorrection",
               "offFaultCorrection", "onFaultEta", "offFaultEta"]
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    decision = decide(rows, split)
    (out / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    tables = {task: {name: table([r for r in rows if r["task"] == task], kinds) for name, kinds in KIND_SETS}
              for task in TASKS}
    with (out / "groups.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "faults", "condition", "metric", "basePolicies", "mean", "se"])
        for task, sets in tables.items():
            for name, conditions in sets.items():
                for condition, metrics in conditions.items():
                    for metric, value in metrics.items():
                        if value:
                            writer.writerow([task, name, condition, metric, value["n"], value["mean"], value["se"]])

    def bars(task, metric):
        return [(c, m[metric]["mean"], m[metric]["se"], COLOURS[c])
                for c, m in tables[task]["localized"].items() if m.get(metric)]
    (out / "recovery.svg").write_text(stack([svg_bars(bars(task, "recoverySteps"), y_label="steps",
        title=f"{task}: recovery time on localized faults (mean ± s.e. across base policies)") for task in TASKS]),
        encoding="utf-8")
    (out / "offfault.svg").write_text(stack([svg_bars(bars(task, "offFaultCorrection"), y_label="mean |correction|",
        title=f"{task}: correction applied to healthy actuators, localized faults") for task in TASKS]),
        encoding="utf-8")

    bases = sorted({(r["task"], r["baseSeed"]) for r in rows})
    if split == "final":
        headline = f"Verdict: **{decision['verdict']}**."
    else:
        headline = (f"Development split: descriptive only. The same checks would give "
                    f"**{decision['previewOutcome']}**, which is a preview and not a verdict.")
    lines = [f"# ANS-RL Lite adaptation — {split} split", "",
             f"{len(rows)} episodes from {len(bases)} base policies. {headline}", ""]
    for task in TASKS:
        info, sets = decision["tasks"][task], tables[task]
        lines += [f"## {task}", "",
                  f"Base policies with results: {len(info['bases'])}; complete for the checks: "
                  f"{len(info['completeBases'])} (at least {MIN_BASES} needed).", "",
                  "Localized faults (gain, bias, limb), mean ± s.e. across base policies:", "",
                  "| condition | base policies | recovery steps | recovered | post-fault return | faulty \\|u\\| | healthy \\|u\\| |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for condition, m in sets["localized"].items():
            n = m["recoverySteps"]["n"] if m.get("recoverySteps") else m["recovered"]["n"]
            lines.append(f"| {condition} | {n} | {fmt(m.get('recoverySteps'))} | {fmt(m.get('recovered'), 2)} | "
                         f"{fmt(m.get('returnPostFault'))} | {fmt(m.get('onFaultCorrection'), 3)} | "
                         f"{fmt(m.get('offFaultCorrection'), 4)} |")
        lines += ["", "Recovery steps by fault kind:", "", "| condition | gain | bias | limb | uniform |",
                  "| --- | --- | --- | --- | --- |"]
        for condition in sets["localized"] or sets["uniform"]:
            cells = " | ".join(fmt(sets[kind].get(condition, {}).get("recoverySteps"))
                               for kind in ("gain", "bias", "limb", "uniform"))
            lines.append(f"| {condition} | {cells} |")
        frozen = sets["none"].get("frozen", {}).get("returnTotal")
        lines += ["", "Fault-free episodes:", "", "| condition | return | change vs frozen | ended early |",
                  "| --- | --- | --- | --- |"]
        for condition, m in sets["none"].items():
            change = "—"
            if frozen and m.get("returnTotal") and frozen["mean"]:
                change = f"{(m['returnTotal']['mean'] - frozen['mean']) / abs(frozen['mean']) * 100:+.2f} %"
            lines.append(f"| {condition} | {fmt(m.get('returnTotal'))} | {change} | {fmt(m.get('terminatedEarly'), 2)} |")
        detail, checks = info["detail"], info["checks"]
        mark = lambda value: "not computable" if value is None else "pass" if value else "fail"
        lines += ["", "Checks (complete base policies only):", ""]
        first = (f"global − glia = {detail['globalMinusGlia']:.1f} steps against a pooled s.e. of "
                 f"{detail['pooledSe']:.1f}; glia faster in {detail['basesWhereGliaFaster']} of "
                 f"{len(info['completeBases'])} base policies") if "pooledSe" in detail else "no data"
        second = f"threshold − glia = {detail['thresholdMinusGlia']:.1f} steps" if "thresholdMinusGlia" in detail else "no data"
        third = f"drift {detail['nominalDrift'] * 100:.2f} %" if "nominalDrift" in detail else "no data"
        lines += [f"1. Glia beat the global gate by more than one pooled s.e.: **{mark(checks[CHECKS[0]])}** ({first}).",
                  f"2. Glia beat the threshold rule on recovery time: **{mark(checks[CHECKS[1]])}** ({second}).",
                  f"3. Fault-free return within 1 % of the frozen policy: **{mark(checks[CHECKS[2]])}** ({third}).", ""]
    lines += ["## Rule", "", DECISION_RULE, "",
              "Figures: `recovery.svg`, `offfault.svg`. Data: `episodes.csv`, `groups.csv`, `decision.json`."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("dev", "final"), default="dev")
    args = parser.parse_args(argv)
    print(write_report(args.root, args.split) / "report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
