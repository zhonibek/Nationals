"""Plan and summarize a base-policy campaign. Nothing here trains or touches a GPU.

    python -m anslite.plan plan --output-root <dir> --max-seconds S --hourly-rate-usd R --approved-max-cost-usd C [--write]
    python -m anslite.plan summarize <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from .seeds import FINAL_RESERVED_SEEDS, NOMINAL_EVAL_EPISODES_MAX, NOMINAL_EVAL_SEED_BASE, TASKS

CONSUMED_SEEDS = Path(__file__).with_name("consumed_seeds.json")
HARD_COST_CAP_USD = 12.0
EVALUATION_RESERVE_SECONDS = 900
MAX_PARALLEL = 16  # one MuJoCo + SB3 process per vCPU on the 20-vCPU droplet, with headroom


def consumed_ranges(path: Path = CONSUMED_SEEDS) -> list:
    return [(row["first"], row["last"], row["note"]) for row in json.loads(path.read_text(encoding="utf-8"))["ranges"]]


def plan(*, output_root: Path, tasks, seeds_per_task: int, base_seed: int, steps: int, max_seconds: int,
         hourly_rate_usd: float, approved_max_cost_usd: float, parallel: int = 10, python: str = "python3",
         consumed=None, study: str = "ans-rl-lite-base-sac", device: str = "cuda") -> dict:
    if device not in ("cuda", "cpu"):
        raise ValueError("device must be cuda or cpu")
    tasks = list(tasks)
    if not tasks or any(task not in TASKS for task in tasks):
        raise ValueError(f"tasks must be among {TASKS}")
    runs_total = len(tasks) * seeds_per_task
    if seeds_per_task < 1 or not 1 <= parallel <= MAX_PARALLEL:
        raise ValueError(f"need at least one seed per task and parallel in 1..{MAX_PARALLEL}")
    if not 1_000 <= steps <= 5_000_000 or not 60 <= max_seconds <= 8 * 3600:
        raise ValueError("steps must be 1000..5000000 and max-seconds 60..28800")
    if not 0 < hourly_rate_usd <= 20 or not 0 < approved_max_cost_usd <= HARD_COST_CAP_USD:
        raise ValueError(f"hourly rate must be in (0, 20] and the approved ceiling in (0, {HARD_COST_CAP_USD:g}] USD")
    per_run = max_seconds + EVALUATION_RESERVE_SECONDS
    waves = math.ceil(runs_total / parallel)
    wall = waves * per_run
    cost = wall / 3600 * hourly_rate_usd
    if cost > approved_max_cost_usd:
        raise ValueError(f"estimated worst case {cost:.2f} USD exceeds the approved ceiling {approved_max_cost_usd:.2f} USD")
    first, last = base_seed, base_seed + runs_total - 1
    forbidden = [(FINAL_RESERVED_SEEDS[0], FINAL_RESERVED_SEEDS[1], "reserved for the held-out final evaluation"),
                 (NOMINAL_EVAL_SEED_BASE, NOMINAL_EVAL_SEED_BASE + NOMINAL_EVAL_EPISODES_MAX - 1,
                  "shared nominal evaluation episodes")]
    forbidden += consumed_ranges() if consumed is None else list(consumed)
    for used_first, used_last, note in forbidden:
        if first <= used_last and used_first <= last:
            raise ValueError(f"seeds {first}-{last} overlap {used_first}-{used_last} ({note})")
    runs = []
    for t_index, task in enumerate(tasks):
        for s_index in range(seeds_per_task):
            index = t_index * seeds_per_task + s_index
            output = output_root / f"run-{index:02d}"
            command = [python, "-m", "anslite.base_policy", "--approved-amd-mi300x", "--env", task,
                       "--seed", str(base_seed + index), "--steps", str(steps), "--max-seconds", str(max_seconds),
                       "--device", device, "--output", str(output)]
            runs.append({"index": index, "task": task, "seed": base_seed + index, "output": str(output),
                         "command": command})
    return {"study": study, "created": datetime.now(timezone.utc).isoformat(), "tasks": tasks, "device": device,
            "seedsPerTask": seeds_per_task, "seedRange": {"first": first, "last": last}, "steps": steps,
            "maxSecondsPerRun": max_seconds, "parallel": parallel, "waves": waves, "perRunLimitSeconds": per_run,
            "wallClockLimitSeconds": wall, "hourlyRateUsd": hourly_rate_usd,
            "approvedMaxCostUsd": approved_max_cost_usd, "estimatedWorstCaseUsd": round(cost, 2), "runs": runs}


def summarize(root: Path) -> dict:
    campaign = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    by_task, absent = {}, []
    for run in campaign["runs"]:
        path = root / Path(run["output"]).name / "run.json"
        if not path.exists():
            absent.append(run["index"])
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        by_task.setdefault(record["env"], []).append(record)
    tasks = {}
    for task, records in sorted(by_task.items()):
        returns = [r["final"]["meanReturn"] for r in records if r.get("final")]
        tasks[task] = {
            "runs": len(records),
            "statuses": {s: sum(r["status"] == s for r in records) for s in sorted({r["status"] for r in records})},
            "steps": [r["stepsCompleted"] for r in records],
            "meanReturnPerSeed": returns,
            "meanReturn": statistics.mean(returns) if returns else None,
            "sdAcrossSeeds": statistics.stdev(returns) if len(returns) > 1 else None,
        }
    result = {"study": campaign["study"], "absentRuns": absent, "tasks": tasks}
    (root / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--seeds-per-task", type=int, default=5)
    p.add_argument("--base-seed", type=int, default=7_100_000)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--max-seconds", type=int, required=True)
    p.add_argument("--parallel", type=int, default=10)
    p.add_argument("--hourly-rate-usd", type=float, required=True)
    p.add_argument("--approved-max-cost-usd", type=float, required=True)
    p.add_argument("--python", default="python3")
    p.add_argument("--study", default="ans-rl-lite-base-sac")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--write", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    if args.command == "plan":
        try:
            result = plan(output_root=args.output_root, tasks=args.tasks, seeds_per_task=args.seeds_per_task,
                          base_seed=args.base_seed, steps=args.steps, max_seconds=args.max_seconds,
                          hourly_rate_usd=args.hourly_rate_usd, approved_max_cost_usd=args.approved_max_cost_usd,
                          parallel=args.parallel, python=args.python, study=args.study, device=args.device)
        except ValueError as error:
            print(f"refused: {error}", file=sys.stderr)
            return 2
        print(f"{len(result['runs'])} runs, seeds {result['seedRange']['first']}-{result['seedRange']['last']}, "
              f"{result['parallel']} at a time ({result['waves']} wave(s) of at most {result['perRunLimitSeconds']} s), "
              f"worst case {result['estimatedWorstCaseUsd']:.2f} USD (approved {result['approvedMaxCostUsd']:.2f})")
        if args.write:
            args.output_root.mkdir(parents=True, exist_ok=False)
            (args.output_root / "campaign.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0
    result = summarize(args.root)
    print(json.dumps(result["tasks"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
