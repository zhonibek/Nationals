"""Aggregate adaptation episodes: per task, fault kind and condition. Pure Python.

    python -m anslite.summary <runs/adapt> --split dev

Development results are descriptive; the decision rule in ../README.md applies to the final split only.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

METRICS = ("recoverySteps", "recovered", "returnPostFault", "onFaultCorrection", "offFaultCorrection", "terminatedEarly")


def fault_kind(name: str) -> str:
    return name.split("-")[0]


def describe(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"n": len(values), "mean": statistics.mean(values), "se": sd / len(values) ** 0.5}


def aggregate(rows) -> dict:
    groups = {}
    for row in rows:
        if "condition" not in row:
            continue
        key = (row["task"], fault_kind(row["fault"]), row["condition"])
        groups.setdefault(key, []).append(row)
    result = {}
    for (task, kind, condition), items in sorted(groups.items()):
        entry = {metric: describe(item[metric] for item in items) for metric in METRICS}
        entry["episodes"] = len(items)
        entry["bases"] = len({item["baseSeed"] for item in items})
        result.setdefault(task, {}).setdefault(kind, {})[condition] = entry
    return result


def load(root: Path, split: str) -> list:
    rows = []
    for path in sorted(root.glob(f"run-*/results-{split}.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("dev", "final"), default="dev")
    args = parser.parse_args(argv)
    rows = load(args.root, args.split)
    result = {"split": args.split, "episodes": len(rows), "groups": aggregate(rows)}
    (args.root / f"summary-{args.split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for task, kinds in result["groups"].items():
        for kind, conditions in kinds.items():
            print(f"{task} {kind}")
            for condition, entry in conditions.items():
                rec, off = entry["recoverySteps"], entry["offFaultCorrection"]
                recovery = f"{rec['mean']:7.1f} ± {rec['se']:5.1f}" if rec else "  undefined   "
                print(f"  {condition:14s} n={entry['episodes']:3d} recovery {recovery}"
                      f"  recovered {entry['recovered']['mean']:.2f}  off-fault |u| {off['mean']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
