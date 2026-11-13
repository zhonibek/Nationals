"""Turn a finished campaign into tables and figures. Pure Python: no PyTorch, no plotting library.

    python -m nglattice.report <campaign root> [<campaign root> ...]

Writes into <root>/report/:
  exact.csv       one row per run, split and horizon: exact-match and open-cell accuracy
  energy.csv      per variant, split and tick: median, lowest and highest mean h^2 over seeds
  training.csv    per run and logged step: training loss
  energy.svg      median activity energy per tick (log scale), one line per variant, one panel per split
  loss.svg        median training loss per step, one line per variant
  report.md       mean +/- standard error table, divergence counts, energy at T/2T/4T and the decision
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path

from .campaign import HORIZON_LABELS, SPLITS, aggregate, decide

COLOURS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#7f7f7f", "#17becf", "#8c564b")


def load_runs(root: Path) -> tuple[dict, list, list]:
    campaign = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    records, curves = [], []
    for run in campaign["runs"]:
        folder = root / Path(run["output"]).name
        path = folder / "run.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        records.append(record)
        metrics = folder / "metrics.jsonl"
        if metrics.exists():
            for line in metrics.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row.get("kind") == "train" and row.get("loss") is not None:
                    curves.append((record["variant"], record["seed"], row["step"], row["loss"]))
    return campaign, records, curves


def energy_table(records: list) -> dict:
    """{(variant, split): [(median, low, high) per tick]} over seeds; a missing value counts as infinite."""
    grouped = {}
    for record in records:
        for split, entry in record["final"]["splits"].items():
            values = [math.inf if value is None else value for value in entry["energyPerTick"]]
            grouped.setdefault((record["variant"], split), []).append(values)
    table = {}
    for key, rows in grouped.items():
        ticks = min(len(row) for row in rows)
        table[key] = [(statistics.median(row[t] for row in rows), min(row[t] for row in rows),
                       max(row[t] for row in rows)) for t in range(ticks)]
    return table


def svg_lines(series: dict, *, title: str, x_label: str, y_label: str, log_y: bool, width=760, height=320) -> str:
    """A small line chart: series = {name: [(x, y), ...]}; non-finite or non-positive (log) points break lines."""
    left, right, top, bottom = 64, 170, 36, 44
    points = [(x, y) for line in series.values() for x, y in line
              if math.isfinite(y) and (y > 0 or not log_y)]
    if not points:
        return f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='60'><text x='10' y='30'>{title}: no finite data</text></svg>"
    transform = (lambda v: math.log10(v)) if log_y else (lambda v: v)
    xs = [x for x, _ in points]
    ys = [transform(y) for _, y in points]
    x0, x1 = min(xs), max(xs) if max(xs) > min(xs) else min(xs) + 1
    y0, y1 = min(ys), max(ys) if max(ys) > min(ys) else min(ys) + 1
    sx = lambda x: left + (x - x0) / (x1 - x0) * (width - left - right)
    sy = lambda y: top + (1 - (transform(y) - y0) / (y1 - y0)) * (height - top - bottom)
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' font-family='sans-serif' font-size='11'>",
           f"<text x='{left}' y='20' font-size='13' font-weight='600'>{title}</text>",
           f"<line x1='{left}' y1='{height - bottom}' x2='{width - right}' y2='{height - bottom}' stroke='#999'/>",
           f"<line x1='{left}' y1='{top}' x2='{left}' y2='{height - bottom}' stroke='#999'/>",
           f"<text x='{(left + width - right) / 2}' y='{height - 8}' text-anchor='middle'>{x_label}</text>",
           f"<text x='14' y='{(top + height - bottom) / 2}' transform='rotate(-90 14 {(top + height - bottom) / 2})' text-anchor='middle'>{y_label}</text>"]
    for k in range(5):
        value = y0 + (y1 - y0) * k / 4
        y = top + (1 - k / 4) * (height - top - bottom)
        label = f"1e{value:.1f}" if log_y else f"{value:.3g}"
        out.append(f"<text x='{left - 6}' y='{y + 4}' text-anchor='end' fill='#555'>{label}</text>")
        out.append(f"<line x1='{left}' y1='{y}' x2='{width - right}' y2='{y}' stroke='#eee'/>")
    for k in range(5):
        value = x0 + (x1 - x0) * k / 4
        out.append(f"<text x='{sx(value)}' y='{height - bottom + 16}' text-anchor='middle' fill='#555'>{value:.0f}</text>")
    for index, (name, line) in enumerate(series.items()):
        colour = COLOURS[index % len(COLOURS)]
        segment, segments = [], []
        for x, y in line:
            if math.isfinite(y) and (y > 0 or not log_y):
                segment.append(f"{sx(x):.1f},{sy(y):.1f}")
            elif segment:
                segments.append(segment)
                segment = []
        if segment:
            segments.append(segment)
        for part in segments:
            out.append(f"<polyline fill='none' stroke='{colour}' stroke-width='1.6' points='{' '.join(part)}'/>")
        ly = top + 14 * index
        out.append(f"<line x1='{width - right + 10}' y1='{ly}' x2='{width - right + 28}' y2='{ly}' stroke='{colour}' stroke-width='2'/>")
        out.append(f"<text x='{width - right + 32}' y='{ly + 4}'>{name}</text>")
    out.append("</svg>")
    return "\n".join(out)


def write_report(root: Path) -> Path:
    campaign, records, curves = load_runs(root)
    out = root / "report"
    out.mkdir(exist_ok=True)
    with (out / "exact.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "seed", "status", "diverged", "split", "horizon", "exact", "openCellAccuracy"])
        for record in sorted(records, key=lambda r: (r["variant"], r["seed"])):
            for split, entry in record["final"]["splits"].items():
                for label in HORIZON_LABELS:
                    writer.writerow([record["variant"], record["seed"], record["status"], record["final"]["diverged"],
                                     split, label, entry["exact"][label], entry["openCellAccuracy"][label]])
    energy = energy_table(records)
    with (out / "energy.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "split", "tick", "median", "low", "high"])
        for (variant, split), rows in sorted(energy.items()):
            for tick, (median, low, high) in enumerate(rows, start=1):
                writer.writerow([variant, split, tick, median, low, high])
    with (out / "training.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "seed", "step", "loss"])
        writer.writerows(sorted(curves))

    panels = []
    for split in SPLITS:
        series = {variant: [(tick, median) for tick, (median, _, _) in enumerate(rows, start=1)]
                  for (variant, s), rows in sorted(energy.items()) if s == split}
        panels.append(svg_lines(series, title=f"Activity energy per tick, {split} mazes (median over seeds)",
                                x_label="tick", y_label="mean h² (log)", log_y=True))
    # One document with the panels stacked: two root <svg> elements in a file are not valid SVG.
    stacked = [panel.replace("<svg ", f"<svg y='{index * 320}' ", 1) for index, panel in enumerate(panels)]
    (out / "energy.svg").write_text(
        f"<svg xmlns='http://www.w3.org/2000/svg' width='760' height='{320 * len(panels)}'>\n"
        + "\n".join(stacked) + "\n</svg>", encoding="utf-8")
    by_step = {}
    for variant, _, step, loss in curves:
        by_step.setdefault(variant, {}).setdefault(step, []).append(loss)
    loss_series = {variant: [(step, statistics.median(values)) for step, values in sorted(steps.items())]
                   for variant, steps in sorted(by_step.items())}
    (out / "loss.svg").write_text(svg_lines(loss_series, title="Training loss (median over seeds)", x_label="step",
                                            y_label="BCE loss (log)", log_y=True), encoding="utf-8")

    summary = aggregate(records)
    # The H1 rule (astrocytes against LayerNorm) belongs to the pilot and its 7x7 replication only; later studies
    # carry their own rule and summary.
    h1_study = campaign["study"].startswith(("neuroglial-lattice-pilot", "neuroglial-lattice-h1"))
    decision = (decide(summary, {name: campaign["seedsPerVariant"] for name in campaign["variants"]}) if h1_study
                else {"verdict": "see this study's own summary", "note": "the H1 rule does not apply to this study"})
    keys = [f"{split}@{label}" for split in SPLITS for label in HORIZON_LABELS]
    ticks = {label: campaign_ticks(records) * factor for label, factor in (("T", 1), ("2T", 2), ("4T", 4))}
    lines = [f"# {campaign['study']}", "",
             f"{len(records)} of {len(campaign['runs'])} runs reported. Verdict: **{decision['verdict']}**.", "",
             "Exact-match accuracy, mean ± standard error over seeds:", "",
             "| variant | runs | diverged | " + " | ".join(keys) + " |",
             "| --- | --- | --- | " + " | ".join("---" for _ in keys) + " |"]
    for variant, entry in summary.items():
        cells = " | ".join(f"{entry['exact'][key]['mean']:.3f} ± {entry['exact'][key]['se']:.3f}" for key in keys)
        lines.append(f"| {variant} | {entry['runs']} | {entry['diverged']} | {cells} |")
    lines += ["", f"Median activity energy (mean h²) at ticks {ticks['T']}, {ticks['2T']} and {ticks['4T']}:", "",
              "| variant | split | T | 2T | 4T |", "| --- | --- | --- | --- | --- |"]
    for (variant, split), rows in sorted(energy.items()):
        cells = " | ".join(f"{rows[ticks[label] - 1][0]:.3g}" if ticks[label] <= len(rows) else "—"
                           for label in ("T", "2T", "4T"))
        lines.append(f"| {variant} | {split} | {cells} |")
    lines += ["", "Decision checks:", "", "```json", json.dumps(decision, indent=2), "```", "",
              "Figures: `energy.svg`, `loss.svg`. Data: `exact.csv`, `energy.csv`, `training.csv`."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def campaign_ticks(records: list) -> int:
    values = {record.get("args", {}).get("ticks", 32) for record in records}
    return values.pop() if len(values) == 1 else 32


def main(argv=None) -> int:
    roots = [Path(arg) for arg in (sys.argv[1:] if argv is None else argv)]
    if not roots:
        print(__doc__)
        return 2
    for root in roots:
        print(write_report(root) / "report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
