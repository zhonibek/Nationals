"""Platform check: the 30 naive models of the held-out comparison retrained on the T4 with their MI300X seeds.
The rules below were fixed on 2026-12-01, before any of its runs (README, "Platform check"). Standard library only.

    python -m nglattice.platform_check plan --runs <MI300X run records> --metrics <dir or .tar.gz> ... \
        --output campaign.json
    python -m nglattice.platform_check decide <folder of unpacked rerun fits> --campaign campaign.json \
        --runs <MI300X run records> --heldout <2026-11-17 held-out results for 5x5>

--runs and --heldout take a zip (heldout-packet.zip, heldout-results-5x5.zip) or the matching supplement folder.
A seed fixes the mazes and the initial weights (both made on the CPU), so a rerun differs from its original only in
the platform; the step-1 loss and gradient norm, copied into the campaign from the MI300X logs, check that.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

STUDY = "platform-t4"
FAMILY = "heldout-2026-11-17"
SET_KEY = "5x5/L24"
ASTRO, LAYERNORM = "leaky-astro", "leaky-layernorm"
# (original study, run) of the naive arms of the held-out comparison, in the order the fits pair them.
PAIRS = ([(("pilot", f"run-{10 + k:02d}"), ("pilot", f"run-{5 + k:02d}")) for k in range(5)]
         + [(("damping", f"run-{1 + 3 * k:02d}"), ("damping", f"run-{3 * k:02d}")) for k in range(10)])
JOBS = {"P1": tuple(range(0, 10)), "P2": tuple(range(10, 20)), "P3": tuple(range(20, 30))}
STEPS, MAX_SECONDS = 10000, 10800
COMPUTE_ARGS = ("variant", "seed", "steps", "batch", "ticks", "maze_cells", "train_max_len", "channels", "depth", "lr",
                "clip", "eval_count", "eval_every", "eval_chunk")
ARG_DEFAULTS = {"progressive": 0.0, "recipe": "lattice"}  # options the pilot's code did not have yet
LOSS_TOL, GRAD_TOL = 1e-4, 1e-3
MIN_PAIRS = 12
RULE = (
    "Platform check (declared 2026-12-01, before any of its runs): the 15 leaky-astro and 15 leaky-layernorm naive "
    "seeds of the held-out comparison are retrained on Kaggle T4s with their MI300X variants, seeds and arguments, and "
    "evaluated on the 2026-11-17 held-out sets. A pair is valid if the rerun's configuration and computing arguments "
    "equal the original's, it completed 10,000 steps, its step-1 loss is within 1e-4 and its step-1 gradient norm "
    "within 1e-3 (relative) of the original's, and its held-out sets carry the 2026-11-17 SHA-256s. Per seed d = "
    "held-out extrapolation (MI300X) - (T4); per regulator Delta = mean d, paired s.e. = sd(d)/sqrt(n). Q1 per "
    "regulator: T4-lower if Delta > 2 s.e., T4-higher if Delta < -2 s.e., no-difference-detected otherwise. Q2: I = "
    "Delta(astro) - Delta(LayerNorm), s.e. = sqrt(se1^2 + se2^2): astrocyte-more-affected if I > 2 s.e., "
    "layernorm-more-affected if I < -2 s.e., not-shown otherwise. Q3 (T4 reruns only): LayerNorm mean - astrocyte mean "
    "with pooled s.e.: replicated if above 2 pooled s.e., not-replicated otherwise. A regulator with fewer than 12 "
    "valid pairs makes the readings that use it incomplete. Reported whatever the readings: per-seed values and d, "
    "mean |d| per regulator, seeds crossing 0.9 and 0.5, and Delta on development extrapolation. Lost reruns are not "
    "replaced."
)


# ------------------------------------------------------------------------------------------------------ record access

class Tree:
    """Read files by relative path from a zip or a folder; 'pilot/run-10/run.json' also finds
    'models/pilot/run-10/run.json' or 'heldout-results-5x5/models/pilot/run-10.json'-style prefixes."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if self.path.is_file():
            with zipfile.ZipFile(self.path) as bundle:
                self.files = {name: bundle.read(name) for name in bundle.namelist() if not name.endswith("/")}
        else:
            self.files = {p.relative_to(self.path).as_posix(): None for p in self.path.rglob("*") if p.is_file()}

    def read(self, rel: str) -> bytes:
        hits = [name for name in self.files if name == rel or name.endswith("/" + rel)]
        if len(hits) != 1:
            raise KeyError(f"{rel}: {len(hits)} matches in {self.path}")
        data = self.files[hits[0]]
        return data if data is not None else (self.path / hits[0]).read_bytes()

    def json(self, rel: str):
        return json.loads(self.read(rel))


def step_one(lines) -> dict | None:
    for line in lines:
        entry = json.loads(line) if line.strip() else {}
        if entry.get("kind") == "train" and entry.get("step") == 1:
            return {"loss": entry["loss"], "gradNorm": entry["gradNorm"]}
    return None


def read_metrics(sources) -> dict:
    """{(study, run): step-1 record} from folders or .tar.gz archives holding <study>/<run>/metrics.jsonl."""
    out = {}
    for source in map(Path, sources):
        if source.is_dir():
            items = [(p.relative_to(source).as_posix(), p.read_text(encoding="utf-8"))
                     for p in source.glob("*/run-*/metrics.jsonl")]
        else:
            with tarfile.open(source, "r:gz") as bundle:
                items = [(m.name, bundle.extractfile(m).read().decode("utf-8")) for m in bundle.getmembers()
                         if m.isfile() and m.name.endswith("/metrics.jsonl")]
        for name, text in items:
            parts = name.split("/")
            out[(parts[-3], parts[-2])] = step_one(text.splitlines())
    return out


# ---------------------------------------------------------------------------------------------------------- plan

def compute_args(args: dict) -> dict:
    return {**{key: args.get(key) for key in COMPUTE_ARGS}, **{k: args.get(k, v) for k, v in ARG_DEFAULTS.items()}}


def plan(runs: Tree, metrics: dict) -> dict:
    entries = []
    for k, pair in enumerate(PAIRS):
        for offset, (study, run) in enumerate(pair):
            record = runs.json(f"{study}/{run}/run.json")
            expected = ASTRO if offset == 0 else LAYERNORM
            if record["variant"] != expected or record["status"] != "completed" or record["stepsCompleted"] != STEPS:
                raise ValueError(f"{study}/{run} is not a completed {expected} run")
            if compute_args(record["args"])["progressive"]:
                raise ValueError(f"{study}/{run} used the progressive loss")
            first = metrics.get((study, run))
            if first is None:
                raise ValueError(f"no step-1 record for {study}/{run}")
            index = 2 * k + offset
            entries.append({
                "index": index, "variant": record["variant"], "seed": record["seed"], "run": f"run-{index:02d}",
                "trainArgs": ["--variant", record["variant"], "--seed", str(record["seed"]), "--steps", str(STEPS),
                              "--max-seconds", str(MAX_SECONDS)],
                "original": {"study": study, "run": run, "gpu": record["runtime"]["gpu"],
                             "torch": record["runtime"]["torch"], "step1": first, "config": record["config"],
                             "args": compute_args(record["args"])}})
    return {"study": STUDY, "device": "approved Kaggle NVIDIA T4", "created": datetime.now(timezone.utc).isoformat(),
            "reruns": True, "variants": [ASTRO, LAYERNORM], "steps": STEPS, "maxSecondsPerRun": MAX_SECONDS,
            "heldoutSets": FAMILY, "jobs": {name: list(indices) for name, indices in JOBS.items()}, "rule": RULE,
            "runs": entries}


# -------------------------------------------------------------------------------------------------------- decide

def extrapolation(result: dict) -> float:
    s = result["sets"]
    return statistics.fmean((s["same-in"]["exact"]["4T"], s["same-long"]["exact"]["2T"], s["same-long"]["exact"]["4T"]))


def dev_extrapolation(run: dict) -> float:
    s = run["final"]["splits"]
    return statistics.fmean((s["in"]["exact"]["4T"], s["long"]["exact"]["2T"], s["long"]["exact"]["4T"]))


def plain(config: dict) -> dict:
    """A configuration without switched-off options, so records written before an option existed compare equal."""
    return {key: value for key, value in config.items() if value is not False and value is not None}


def load_reruns(folder: Path) -> dict:
    """{fit index: {"record", "run", "held", "manifest", "step1"}} for every unpacked rerun fit."""
    out = {}
    for fit_json in sorted(Path(folder).glob("*/fit.json")):
        base = fit_json.parent
        record = json.loads(fit_json.read_text(encoding="utf-8"))
        find = lambda pattern: next(iter(sorted(base.glob(pattern))), None)
        run, held = find("models/*/run-*/run.json"), find("heldout/models/*/run-*.json")
        manifest, metrics = find("heldout/heldout.json"), find("models/*/run-*/metrics.jsonl")
        load = lambda p: json.loads(p.read_text(encoding="utf-8")) if p else None
        out[record["index"]] = {"record": record, "run": load(run), "held": load(held), "manifest": load(manifest),
                                "step1": step_one(metrics.read_text(encoding="utf-8").splitlines()) if metrics else None}
    return out


def describe(values) -> dict | None:
    values = [float(v) for v in values]
    if not values:
        return None
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"n": len(values), "mean": statistics.fmean(values), "se": sd / math.sqrt(len(values)), "values": values}


def reading(delta: float, se: float, high: str, low: str, none: str) -> str:
    return high if delta > 2 * se else low if delta < -2 * se else none


def validity(entry: dict, rerun: dict | None, original_sets: dict) -> list:
    """The reasons a pair is not valid (empty if it is)."""
    if rerun is None:
        return ["rerun not preserved"]
    run, held, manifest, first = rerun["run"], rerun["held"], rerun["manifest"], rerun["step1"]
    original = entry["original"]
    problems = []
    if rerun["record"].get("seed") != entry["seed"] or rerun["record"].get("variant") != entry["variant"]:
        problems.append("fit is not the planned variant and seed")
    if not run or run.get("status") != "completed" or run.get("stepsCompleted") != STEPS:
        problems.append("training did not complete 10,000 steps")
    else:
        if plain(run["config"]) != plain(original["config"]):
            problems.append("configuration differs")
        if compute_args(run["args"]) != original["args"]:
            problems.append("computing arguments differ")
    if not first or abs(first["loss"] - original["step1"]["loss"]) > LOSS_TOL * abs(original["step1"]["loss"]) \
            or abs(first["gradNorm"] - original["step1"]["gradNorm"]) > GRAD_TOL * abs(original["step1"]["gradNorm"]):
        problems.append("step-1 loss or gradient norm differs")
    if not held or held.get("status") != "evaluated":
        problems.append("not evaluated on the held-out sets")
    if not manifest or manifest.get("family") != FAMILY or \
            {k: v["sha256"] for k, v in manifest["sets"].get(SET_KEY, {}).items()} != original_sets:
        problems.append("held-out sets differ from the 2026-11-17 sets")
    return problems


def decide(campaign: dict, reruns: dict, runs: Tree, heldout: Tree) -> dict:
    original_sets = {k: v["sha256"] for k, v in heldout.json("heldout.json")["sets"][SET_KEY].items()}
    rows = []
    for entry in campaign["runs"]:
        study, run = entry["original"]["study"], entry["original"]["run"]
        mi300x_held = heldout.json(f"models/{study}/{run}.json")
        mi300x_run = runs.json(f"{study}/{run}/run.json")
        rerun = reruns.get(entry["index"])
        row = {"index": entry["index"], "variant": entry["variant"], "seed": entry["seed"], "original": f"{study}/{run}",
               "mi300x": extrapolation(mi300x_held["result"]), "mi300xDev": dev_extrapolation(mi300x_run)}
        row["problems"] = validity(entry, rerun, original_sets)
        row["valid"] = not row["problems"]
        if rerun and rerun["held"] and rerun["held"].get("status") == "evaluated":
            row["t4"] = extrapolation(rerun["held"]["result"])
            row["d"] = row["mi300x"] - row["t4"]
            row["crosses09"] = (row["mi300x"] >= 0.9) != (row["t4"] >= 0.9)
            row["crosses05"] = (row["mi300x"] >= 0.5) != (row["t4"] >= 0.5)
        if rerun and rerun["run"] and rerun["run"].get("status") == "completed":
            row["t4Dev"] = dev_extrapolation(rerun["run"])
            row["dDev"] = row["mi300xDev"] - row["t4Dev"]
        rows.append(row)
    result = {"rule": RULE, "rows": rows, "regulators": {}, "readings": {}}
    stats = {}
    for name, variant in (("astrocyte", ASTRO), ("layernorm", LAYERNORM)):
        valid = [r for r in rows if r["variant"] == variant and r["valid"]]
        d = describe([r["d"] for r in valid])
        stats[name] = d
        result["regulators"][name] = {
            "validPairs": len(valid), "planned": sum(r["variant"] == variant for r in rows),
            "delta": d, "meanAbsD": statistics.fmean(abs(r["d"]) for r in valid) if valid else None,
            "mi300x": describe([r["mi300x"] for r in valid]), "t4": describe([r["t4"] for r in valid]),
            "deltaDev": describe([r["dDev"] for r in valid]),
            "crossings09": sum(r["crosses09"] for r in valid), "crossings05": sum(r["crosses05"] for r in valid)}
        complete = len(valid) >= MIN_PAIRS
        result["readings"][f"q1-{name}"] = (reading(d["mean"], d["se"], "T4-lower", "T4-higher",
                                                    "no-difference-detected") if complete else "incomplete")
    complete = all(result["regulators"][n]["validPairs"] >= MIN_PAIRS for n in ("astrocyte", "layernorm"))
    if complete:
        a, l = stats["astrocyte"], stats["layernorm"]
        i, se = a["mean"] - l["mean"], math.hypot(a["se"], l["se"])
        result["interaction"] = {"I": i, "se": se, "ratio": i / se if se else math.copysign(math.inf, i)}
        result["readings"]["q2"] = reading(i, se, "astrocyte-more-affected", "layernorm-more-affected", "not-shown")
        ln_t4, astro_t4 = result["regulators"]["layernorm"]["t4"], result["regulators"]["astrocyte"]["t4"]
        gap, pooled = ln_t4["mean"] - astro_t4["mean"], math.hypot(ln_t4["se"], astro_t4["se"])
        result["replication"] = {"gap": gap, "pooledSe": pooled, "ratio": gap / pooled if pooled else math.inf}
        result["readings"]["q3"] = "replicated" if gap > 2 * pooled else "not-replicated"
    else:
        result["readings"]["q2"] = result["readings"]["q3"] = "incomplete"
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--runs", type=Path, required=True, help="MI300X run records (heldout-packet.zip or a folder)")
    p.add_argument("--metrics", type=Path, nargs="+", required=True,
                   help="folders or .tar.gz archives with <study>/<run>/metrics.jsonl of the MI300X runs")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path, help="unpacked rerun fit archives")
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--heldout", type=Path, required=True, help="2026-11-17 held-out results for 5x5 (zip or folder)")
    args = parser.parse_args(argv)
    if args.command == "plan":
        campaign = plan(Tree(args.runs), read_metrics(args.metrics))
        with args.output.open("x", encoding="utf-8") as handle:  # never overwrite a campaign that may have run
            json.dump(campaign, handle, indent=2)
        print(f"{args.output}: {len(campaign['runs'])} reruns")
        return 0
    campaign = json.loads(args.campaign.read_text(encoding="utf-8"))
    result = decide(campaign, load_reruns(args.folder), Tree(args.runs), Tree(args.heldout))
    (args.folder / "platform.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("rule", "rows")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
