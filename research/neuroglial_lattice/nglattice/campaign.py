"""Plan and summarize the pilot. Nothing here trains or touches a GPU.

    python -m nglattice.campaign plan --output-root <dir> --hourly-rate-usd R --approved-max-cost-usd C [--write]
    python -m nglattice.campaign summarize <dir>

`plan` fixes every run's variant, seed, output folder and command before anything starts. It refuses seed overlaps
(between runs, with consumed_seeds.json, the shared evaluation seeds and the reserved final range) and a cost
estimate above the approved ceiling. `summarize` reads each run.json and applies the predeclared decision rule.
"""
from __future__ import annotations

import argparse
import json
import math
import shlex
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from .tasks import EVAL_SEEDS, FINAL_RESERVED_SEEDS
from .variants import ALL_VARIANTS, BASELINE, CANDIDATE, VARIANTS

CONSUMED_SEEDS = Path(__file__).with_name("consumed_seeds.json")
HARD_COST_CAP_USD = 39.0  # the AMD Developer Cloud free credit left on 2026-11-13 (39.51 USD); never more
EVALUATION_RESERVE_SECONDS = 900
MAX_RUNS = 64
MAX_SECONDS_PER_RUN = 12 * 3600
# 60 concurrent trainers on one MI300X failed with miopenStatusUnknownError in the 2026-11-13 smoke test; 30 ran clean.
MAX_PARALLEL = 32
HORIZON_LABELS = ("T", "2T", "4T")
SPLITS = ("in", "long")
DECISION_RULE = (
    "Go only if (1) leaky-astro diverges in no more seeds than leaky-layernorm, (2) on in@T its mean exact-match is "
    "at most 0.02 below leaky-layernorm, and (3) on at least one of in@4T, long@2T, long@4T its mean exact-match "
    "beats leaky-layernorm by more than one pooled standard error. Every run must have finished its planned steps "
    "or diverged; otherwise the verdict is incomplete."
)


def consumed_ranges(path: Path = CONSUMED_SEEDS) -> list:
    record = json.loads(path.read_text(encoding="utf-8"))
    return [(row["first"], row["last"], row["note"]) for row in record["ranges"]]


def check_seed_range(first: int, last: int, consumed=None) -> None:
    """Refuse training seeds that overlap the reserved final range, the shared evaluation seeds or a used range."""
    forbidden = [(FINAL_RESERVED_SEEDS[0], FINAL_RESERVED_SEEDS[1], "reserved for the independent final evaluation")]
    forbidden += [(seed, seed, f"shared {split} evaluation set") for split, seed in EVAL_SEEDS.items()]
    forbidden += consumed_ranges() if consumed is None else list(consumed)
    for used_first, used_last, note in forbidden:
        if first <= used_last and used_first <= last:
            raise ValueError(f"seeds {first}-{last} overlap {used_first}-{used_last} ({note})")


def plan(*, output_root: Path, seeds_per_variant: int, base_seed: int, steps: int, max_seconds: int,
         hourly_rate_usd: float, approved_max_cost_usd: float, variants=None, python: str = "python3",
         consumed=None, extra_args=(), study: str = "neuroglial-lattice-pilot-h1", parallel: int = 30,
         seed_major: bool = False) -> dict:
    variants = list(VARIANTS) if variants is None else list(variants)  # the default stays the six pilot variants
    unknown = [name for name in variants if name not in ALL_VARIANTS]
    if len(set(variants)) != len(variants):
        raise ValueError("a variant is listed twice")
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")
    runs_total = len(variants) * seeds_per_variant
    if not 1 <= seeds_per_variant or not 1 <= runs_total <= MAX_RUNS:
        raise ValueError(f"need at least one seed per variant and at most {MAX_RUNS} runs")
    if not 1 <= steps <= 1_000_000 or not 60 <= max_seconds <= MAX_SECONDS_PER_RUN:
        raise ValueError(f"steps must be 1..1000000 and max-seconds 60..{MAX_SECONDS_PER_RUN}")
    reserved_flags = {"--approved-amd-mi300x", "--variant", "--seed", "--steps", "--max-seconds", "--output"}
    if reserved_flags & {arg.split("=")[0] for arg in extra_args}:
        raise ValueError(f"extra training arguments may not set {sorted(reserved_flags)}")
    if not 0 < hourly_rate_usd <= 20 or not 0 < approved_max_cost_usd <= HARD_COST_CAP_USD:
        raise ValueError(f"hourly rate must be in (0, 20] and the approved ceiling in (0, {HARD_COST_CAP_USD:g}] USD")
    if not 1 <= parallel <= MAX_PARALLEL:
        raise ValueError(f"parallel must be 1..{MAX_PARALLEL}")
    per_run_seconds = max_seconds + EVALUATION_RESERVE_SECONDS
    waves = math.ceil(runs_total / parallel)  # at most `parallel` runs share the GPU at any time
    wall_seconds = waves * per_run_seconds
    estimated_cost = wall_seconds / 3600 * hourly_rate_usd
    if estimated_cost > approved_max_cost_usd:
        raise ValueError(f"estimated worst case {estimated_cost:.2f} USD exceeds the approved ceiling "
                         f"{approved_max_cost_usd:.2f} USD")
    first, last = base_seed, base_seed + runs_total - 1
    check_seed_range(first, last, consumed)
    # Seed-major order starts one run of every variant before the second seed of any, so a campaign cut short by
    # a deadline still has balanced arms. The default order is variant by variant, as in the pilot.
    order = ([variant for _ in range(seeds_per_variant) for variant in variants] if seed_major
             else [variant for variant in variants for _ in range(seeds_per_variant)])
    runs = []
    for index, variant in enumerate(order):
        seed = base_seed + index
        output = output_root / f"run-{index:02d}"
        command = [python, "-m", "nglattice.train", "--approved-amd-mi300x", "--variant", variant,
                   "--seed", str(seed), "--steps", str(steps), "--max-seconds", str(max_seconds),
                   "--output", str(output), *extra_args]
        runs.append({"index": index, "variant": variant, "seed": seed, "output": str(output), "command": command})
    return {
        "study": study,
        "trainArgs": list(extra_args),
        "created": datetime.now(timezone.utc).isoformat(),
        "variants": variants,
        "seedsPerVariant": seeds_per_variant,
        "seedRange": {"first": first, "last": last},
        "steps": steps,
        "maxSecondsPerRun": max_seconds,
        "parallel": parallel,
        "seedMajor": seed_major,
        "waves": waves,
        "perRunLimitSeconds": per_run_seconds,
        "wallClockLimitSeconds": wall_seconds,
        "hourlyRateUsd": hourly_rate_usd,
        "approvedMaxCostUsd": approved_max_cost_usd,
        "estimatedWorstCaseUsd": round(estimated_cost, 2),
        "evaluationSeeds": EVAL_SEEDS,
        "finalReservedSeeds": list(FINAL_RESERVED_SEEDS),
        "decisionRule": DECISION_RULE,
        "runs": runs,
    }


def run_failed(record: dict) -> bool:
    return record.get("status") == "diverged" or bool(record.get("final", {}).get("diverged"))


def describe(values: list) -> dict:
    n = len(values)
    mean = sum(values) / n if n else math.nan
    sd = statistics.stdev(values) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sd": sd, "se": sd / math.sqrt(n) if n else math.nan}


def aggregate(records: list) -> dict:
    by_variant = {}
    for record in records:
        by_variant.setdefault(record["variant"], []).append(record)
    summary = {}
    for variant, rows in sorted(by_variant.items()):
        entry = {"runs": len(rows), "diverged": sum(run_failed(row) for row in rows),
                 "unfinished": sum(row.get("status") == "time_limit" for row in rows), "exact": {}}
        for split in SPLITS:
            for label in HORIZON_LABELS:
                values = [row["final"]["splits"][split]["exact"][label] for row in rows]
                entry["exact"][f"{split}@{label}"] = describe(values)
        summary[variant] = entry
    return summary


def decide(summary: dict, expected_runs: dict | None = None) -> dict:
    expected_runs = expected_runs or {}
    missing = [name for name in (CANDIDATE, BASELINE) if name not in summary
               or summary[name]["runs"] < expected_runs.get(name, 1)]
    unfinished = [name for name, entry in summary.items() if entry["unfinished"]]
    if missing or unfinished:
        return {"verdict": "incomplete", "missing": missing, "unfinished": unfinished, "rule": DECISION_RULE}
    astro, norm = summary[CANDIDATE], summary[BASELINE]
    check1 = astro["diverged"] <= norm["diverged"]
    check2 = astro["exact"]["in@T"]["mean"] >= norm["exact"]["in@T"]["mean"] - 0.02
    wins = {}
    for key in ("in@4T", "long@2T", "long@4T"):
        a, b = astro["exact"][key], norm["exact"][key]
        margin = math.sqrt(a["se"] ** 2 + b["se"] ** 2)
        wins[key] = {"difference": a["mean"] - b["mean"], "pooledSe": margin,
                     "win": a["mean"] - b["mean"] > margin}
    check3 = any(item["win"] for item in wins.values())
    return {
        "verdict": "go" if check1 and check2 and check3 else "no-go",
        "checks": {"noMoreDivergence": check1, "inAtTWithin2Points": check2, "winSomewhere": check3},
        "wins": wins,
        "rule": DECISION_RULE,
    }


def summarize(root: Path) -> dict:
    campaign = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    records, absent = [], []
    for run in campaign["runs"]:
        path = Path(run["output"]) / "run.json"
        if not path.is_absolute() and not path.exists():
            path = root / Path(run["output"]).name / "run.json"
        if path.exists():
            records.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            absent.append(run["index"])
    expected = {name: campaign["seedsPerVariant"] for name in campaign["variants"]}
    summary = aggregate(records)
    decision = decide(summary, expected)
    if absent and decision["verdict"] != "incomplete":
        decision = {"verdict": "incomplete", "absentRuns": absent, "rule": DECISION_RULE}
    result = {"study": campaign["study"], "absentRuns": absent, "variants": summary, "decision": decision}
    (root / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def print_table(result: dict) -> None:
    keys = [f"{split}@{label}" for split in SPLITS for label in HORIZON_LABELS]
    print("variant".ljust(20) + "runs div  " + "  ".join(key.rjust(8) for key in keys))
    for variant, entry in result["variants"].items():
        cells = "  ".join(f"{entry['exact'][key]['mean']:8.3f}" for key in keys)
        print(variant.ljust(20) + f"{entry['runs']:4d} {entry['diverged']:3d}  " + cells)
    print(f"verdict: {result['decision']['verdict']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--seeds-per-variant", type=int, default=5)
    p.add_argument("--base-seed", type=int, default=9_100_000)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--max-seconds", type=int, default=3600)
    p.add_argument("--variants", nargs="+", default=None)
    p.add_argument("--hourly-rate-usd", type=float, required=True)
    p.add_argument("--approved-max-cost-usd", type=float, required=True)
    p.add_argument("--python", default="python3")
    p.add_argument("--study", default="neuroglial-lattice-pilot-h1")
    p.add_argument("--parallel", type=int, default=30, help="most runs on the GPU at once; the rest wait")
    p.add_argument("--seed-major", action="store_true", help="start one run of every variant before any second seed")
    p.add_argument("--train-args", default="", help='extra nglattice.train options, e.g. "--maze-cells 7 --ticks 64"')
    p.add_argument("--write", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("root", type=Path)
    args = parser.parse_args(argv)

    if args.command == "plan":
        try:
            result = plan(output_root=args.output_root, seeds_per_variant=args.seeds_per_variant,
                          base_seed=args.base_seed, steps=args.steps, max_seconds=args.max_seconds,
                          hourly_rate_usd=args.hourly_rate_usd, approved_max_cost_usd=args.approved_max_cost_usd,
                          variants=args.variants, python=args.python, study=args.study,
                          extra_args=shlex.split(args.train_args), parallel=args.parallel,
                          seed_major=args.seed_major)
        except ValueError as error:
            print(f"refused: {error}", file=sys.stderr)
            return 2
        print(f"{len(result['runs'])} runs, seeds {result['seedRange']['first']}-{result['seedRange']['last']}, "
              f"{result['parallel']} at a time ({result['waves']} wave(s) of at most {result['perRunLimitSeconds']} s), "
              f"wall-clock limit {result['wallClockLimitSeconds']} s, worst case "
              f"{result['estimatedWorstCaseUsd']:.2f} USD (approved {result['approvedMaxCostUsd']:.2f})")
        if args.write:
            args.output_root.mkdir(parents=True, exist_ok=False)
            (args.output_root / "campaign.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            consumed = {"first": result["seedRange"]["first"], "last": result["seedRange"]["last"],
                        "note": f"{result['study']} {args.output_root.name}"}
            (args.output_root / "seeds-consumed.json").write_text(json.dumps(consumed, indent=2), encoding="utf-8")
        return 0
    result = summarize(args.root)
    print_table(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
