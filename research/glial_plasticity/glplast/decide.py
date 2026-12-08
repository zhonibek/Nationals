"""The predeclared readings of the H3 study (README, "Decision rules"), applied to unpacked fits. Standard library only.

    python -m glplast.decide timing <folder>        # stage 0: seconds per step and the steps per task it fixes
    python -m glplast.decide calibrate <folder>     # stage 1: feasibility, the frozen fraction q and EWC lambda
    python -m glplast.decide pilot <folder>         # stage 2: the kill-test verdict

<folder> holds unpacked fit directories, each with a run.json (glplast.train) somewhere below it.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

# Stage 0 -------------------------------------------------------------------------------------------------------
STEP_CHOICES = (10_000, 5_000)      # steps per task, the first whose sequential pilot fit fits the budget
SEQUENTIAL_PHASES = 5               # task 1 once, then task 2 for four arms
FIT_BUDGET_SECONDS = 5.5 * 3600     # one sequential pilot fit must fit this on one T4
# Stage 1 -------------------------------------------------------------------------------------------------------
LEARN_BAR = 0.9                     # exact-match at T on the held-out set that counts as "learned"
FORGET_BAR = 0.5                    # fine-tuning must leave task 1 at or below this, or there is nothing to protect
FRACTIONS = (2 / 3, 1 / 2, 1 / 3)   # q, the largest first
LAMBDAS = (1e5, 1e4, 1e3, 1e2, 1e1, 1e0)  # EWC lambda, the largest first
# Stage 2 -------------------------------------------------------------------------------------------------------
MIN_SEEDS = 4                       # fewer valid seeds: incomplete
SE_BAR = 2.0


def load(folder: Path) -> list:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).rglob("run.json"))]


def mean_se(values) -> tuple:
    values = [float(v) for v in values]
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.fmean(values), sd / math.sqrt(len(values))


def fmt(spec_value: float) -> str:
    """The arm spec spelling of a number, as glplast.jobs writes it."""
    return f"{spec_value:g}" if spec_value >= 1 or spec_value == 0 else f"{spec_value:.4f}".rstrip("0")


def timing(runs: list) -> dict:
    """Seconds per training step from the timing fits; the steps per task are the first choice that fits."""
    seconds_per_step = []
    for run in runs:
        steps = run.get("stepsCompleted") or 0
        if run["mode"] == "sequential":
            steps = run["task1"]["stepsCompleted"] + sum(a.get("stepsCompleted", 0) for a in run["arms"].values())
        if steps:
            seconds_per_step.append(run["seconds"] / steps)  # includes evaluation and knock-outs: conservative
    worst = max(seconds_per_step)
    chosen = next((s for s in STEP_CHOICES if worst * SEQUENTIAL_PHASES * s <= FIT_BUDGET_SECONDS), None)
    return {"secondsPerStep": seconds_per_step, "worst": worst, "stepsPerTask": chosen,
            "reading": "stop: too slow, amend the design" if chosen is None else f"steps per task {chosen}"}


def calibrate(runs: list) -> dict:
    sequential = [r for r in runs if r["mode"] == "sequential"]
    joint = [r for r in runs if r["mode"] == "joint"]
    if len(sequential) != 1:
        raise SystemExit("calibration needs exactly one sequential fit")
    run = sequential[0]
    arms = run["arms"]
    task1 = run["task1"]["eval"]["maze"]["T"]
    out = {"seed": run["seed"], "task1AfterTask1": task1,
           "finetune": arms["finetune"]["final"]["maze"]["T"],
           "joint": [{"seed": j["seed"], "maze": j["final"]["maze"]["T"], "flood": j["final"]["flood"]["T"]}
                     for j in joint]}
    out["F1 task 1 learned"] = task1 >= LEARN_BAR
    out["F2 fine-tuning forgets"] = out["finetune"] <= FORGET_BAR
    out["F3 joint learns both (descriptive)"] = all(j["maze"] >= LEARN_BAR and j["flood"] >= LEARN_BAR
                                                    for j in out["joint"]) if joint else None
    learned = lambda spec: arms[spec]["final"]["flood"]["T"] >= LEARN_BAR
    out["flood after task 2"] = {spec: a["final"]["flood"]["T"] for spec, a in arms.items()}
    out["q"] = next((q for q in FRACTIONS if learned(f"random:{fmt(q)}")), None)
    out["lambda"] = next((lam for lam in LAMBDAS if learned(f"ewc:{fmt(lam)}")), None)
    if not out["F1 task 1 learned"]:
        out["reading"] = "F1 failed: double the steps per task once (if the budget allows), else stop"
    elif not out["F2 fine-tuning forgets"]:
        out["reading"] = "F2 failed: fine-tuning keeps task 1, there is nothing to protect; stop and redesign"
    elif out["q"] is None or out["lambda"] is None:
        out["reading"] = "no q or no lambda lets task 2 be learned; stop and redesign"
    else:
        out["reading"] = f"go: q = {fmt(out['q'])}, lambda = {fmt(out['lambda'])}"
    return out


def pilot(runs: list, q: float, lam: float) -> dict:
    specs = {"finetune": "finetune", "random": f"random:{fmt(q)}", "glia": f"glia:{fmt(q)}", "ewc": f"ewc:{fmt(lam)}"}
    rows = []
    for run in sorted((r for r in runs if r["mode"] == "sequential"), key=lambda r: r["seed"]):
        arms = run.get("arms", {})
        valid = (run["task1"]["status"] == "completed" and run["task1"]["eval"]["maze"]["T"] >= LEARN_BAR
                 and all(arms.get(s, {}).get("status") == "completed" for s in specs.values()))
        row = {"seed": run["seed"], "valid": valid, "task1": run["task1"]["eval"]["maze"]["T"]}
        if valid:
            for arm, spec in specs.items():
                row[arm] = {"retained": arms[spec]["final"]["maze"]["T"], "flood": arms[spec]["final"]["flood"]["T"]}
        rows.append(row)
    valid = [r for r in rows if r["valid"]]
    out = {"q": q, "lambda": lam, "rows": rows, "validSeeds": len(valid)}
    if len(valid) < MIN_SEEDS:
        out["verdict"] = "incomplete"
        return out

    def paired(a, b, key="retained"):
        m, se = mean_se([r[a][key] - r[b][key] for r in valid])
        return {"mean": m, "se": se, "ratio": m / se if se else (math.inf if m > 0 else -math.inf if m < 0 else 0.0)}

    out["means"] = {arm: {k: mean_se([r[arm][k] for r in valid]) for k in ("retained", "flood")} for arm in specs}
    out["P1 glia - finetune (retained)"] = paired("glia", "finetune")
    out["P2 glia - random (retained)"] = paired("glia", "random")
    out["P3 glia flood mean"] = out["means"]["glia"]["flood"][0]
    out["glia - ewc (retained, descriptive)"] = paired("glia", "ewc")
    out["glia - ewc (flood, descriptive)"] = paired("glia", "ewc", "flood")
    p1 = out["P1 glia - finetune (retained)"]["ratio"] > SE_BAR
    p2 = out["P2 glia - random (retained)"]["ratio"] > SE_BAR
    p3 = out["P3 glia flood mean"] >= LEARN_BAR
    out["checks"] = {"P1": p1, "P2": p2, "P3": p3}
    out["verdict"] = "H3 survives" if p1 and p2 and p3 else "no-go"
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("timing").add_argument("folder", type=Path)
    sub.add_parser("calibrate").add_argument("folder", type=Path)
    p = sub.add_parser("pilot")
    p.add_argument("folder", type=Path)
    p.add_argument("--q", type=float, required=True)
    p.add_argument("--lam", type=float, required=True)
    args = parser.parse_args(argv)
    runs = load(args.folder)
    result = (timing(runs) if args.command == "timing" else calibrate(runs) if args.command == "calibrate"
              else pilot(runs, args.q, args.lam))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
