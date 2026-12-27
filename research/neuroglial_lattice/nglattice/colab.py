"""Training campaigns on the approved Colab NVIDIA T4: one bounded fit at a time, preserved before the next.

    python -m nglattice.colab plan --study dt-recall --variants dt-recall-w128 dt-recall-w20 --seeds-per-variant 5 \
        --base-seed 9400000 --train-args "--progressive 0.01" --seed-major --output runs/colab-dt/campaign.json
    python -m nglattice.colab pack --campaign runs/colab-dt/campaign.json --output runs/colab-dt/packet.zip
    python -m nglattice.colab verify <unpacked packet>                          # in Colab, before any fit
    python -m nglattice.colab fit --approved-colab-t4 --root <unpacked packet> --index 0 --work /content/fits
    python -m nglattice.colab summarize <directory with the unpacked fit archives>

`plan` fixes every run's variant, seed and arguments before anything starts and refuses seeds that overlap
consumed_seeds.json, the shared evaluation seeds or the reserved final range. `fit` runs exactly one planned run in
the foreground: the training, then the held-out evaluation of that model, then one zip with the run directory, logs,
GPU identity and SHA-256 of every file, which the notebook downloads before the next fit starts. A fit that fails
is archived the same way. `summarize` needs only the standard library.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import statistics
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .campaign import check_seed_range
from .variants import ALL_VARIANTS

RESERVED_TRAIN_FLAGS = {"--approved-amd-mi300x", "--approved-colab-t4", "--approved-t4", "--variant", "--seed", "--steps",
                        "--max-seconds", "--output"}
MAX_RUNS = 32
PROGRESS_SECONDS = 60
SOURCE_GLOB = "*.py"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def plan(*, study: str, variants, seeds_per_variant: int, base_seed: int, steps: int, max_seconds: int,
         train_args=(), seed_major: bool = False, consumed=None, heldout_sets: str = "heldout-2026-11-17") -> dict:
    variants = list(variants)
    unknown = [name for name in variants if name not in ALL_VARIANTS]
    if unknown or len(set(variants)) != len(variants) or not variants:
        raise ValueError(f"variants must be distinct known names; unknown: {unknown}")
    runs_total = len(variants) * seeds_per_variant
    if seeds_per_variant < 1 or not 1 <= runs_total <= MAX_RUNS:
        raise ValueError(f"need at least one seed per variant and at most {MAX_RUNS} runs")
    if not 1 <= steps <= 1_000_000 or not 60 <= max_seconds <= 6 * 3600:
        raise ValueError("steps must be 1..1000000 and max-seconds 60..21600 (one Colab fit stays bounded)")
    if RESERVED_TRAIN_FLAGS & {arg.split("=")[0] for arg in train_args}:
        raise ValueError(f"extra training arguments may not set {sorted(RESERVED_TRAIN_FLAGS)}")
    from .heldout import FAMILIES  # numpy only

    if heldout_sets not in FAMILIES:
        raise ValueError(f"unknown held-out set family {heldout_sets!r}; known: {sorted(FAMILIES)}")
    first, last = base_seed, base_seed + runs_total - 1
    check_seed_range(first, last, consumed)
    order = ([v for _ in range(seeds_per_variant) for v in variants] if seed_major
             else [v for v in variants for _ in range(seeds_per_variant)])
    runs = []
    for index, variant in enumerate(order):
        args = ["--variant", variant, "--seed", str(base_seed + index), "--steps", str(steps),
                "--max-seconds", str(max_seconds), *train_args]
        runs.append({"index": index, "variant": variant, "seed": base_seed + index, "run": f"run-{index:02d}",
                     "trainArgs": args})
    return {"study": study, "device": "approved Colab NVIDIA T4", "created": datetime.now(timezone.utc).isoformat(),
            "variants": variants, "seedsPerVariant": seeds_per_variant, "seedRange": {"first": first, "last": last},
            "steps": steps, "maxSecondsPerRun": max_seconds, "trainArgs": list(train_args), "seedMajor": seed_major,
            "heldoutSets": heldout_sets, "runs": runs}


def pack(campaign_path: Path, output: Path, commit: str | None) -> dict:
    """A zip with the nglattice sources and the campaign; packet.json lists the SHA-256 of every file."""
    source = Path(__file__).resolve().parent
    files = {}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(source.glob(SOURCE_GLOB)):
            data = path.read_bytes()
            bundle.writestr(f"nglattice/{path.name}", data)
            files[f"nglattice/{path.name}"] = sha256_bytes(data)
        data = Path(campaign_path).read_bytes()
        bundle.writestr("campaign.json", data)
        files["campaign.json"] = sha256_bytes(data)
        manifest = {"commit": commit, "created": datetime.now(timezone.utc).isoformat(), "files": files}
        bundle.writestr("packet.json", json.dumps(manifest, indent=2))
    return manifest


def verify(root: Path) -> int:
    manifest = json.loads((Path(root) / "packet.json").read_text(encoding="utf-8"))
    bad = [path for path, digest in manifest["files"].items() if sha256_file(Path(root) / path) != digest]
    print(json.dumps({"files": len(manifest["files"]), "mismatched": bad, "commit": manifest.get("commit")}))
    return 0 if not bad else 1


def gpu_identity() -> dict:
    """nvidia-smi and torch's own view of the device; recorded with every fit."""
    out = {}
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,uuid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60)
        out["nvidiaSmi"] = smi.stdout.strip() or smi.stderr.strip()
    except (OSError, subprocess.SubprocessError) as error:
        out["nvidiaSmi"] = f"unavailable: {error}"
    import torch

    env = __import__("os").environ
    out["platform"] = ("kaggle" if "KAGGLE_KERNEL_RUN_TYPE" in env else "colab" if "COLAB_RELEASE_TAG" in env
                       else "other")
    out.update(cuda=torch.cuda.is_available(), torch=torch.__version__, cudaVersion=torch.version.cuda,
               device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    return out


def fit(root: Path, index: int, work: Path) -> Path:
    """Train planned run `index`, evaluate it on the held-out sets, archive everything; returns the archive path."""
    from .train import require_t4

    root, work = Path(root).resolve(), Path(work).resolve()
    if verify(root):
        raise SystemExit("the packet does not match packet.json; refusing to train")
    gpu = require_t4()
    campaign = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    entry = campaign["runs"][index]
    if entry["index"] != index:
        raise SystemExit("campaign.json is out of order")
    fit_dir = work / f"{campaign['study']}-{entry['run']}"
    fit_dir.mkdir(parents=True, exist_ok=False)  # a fit never runs twice into the same place
    run_rel = Path("models") / campaign["study"] / entry["run"]
    record = {"study": campaign["study"], "index": index, "variant": entry["variant"], "seed": entry["seed"],
              "started": datetime.now(timezone.utc).isoformat(), "gpu": gpu, "identity": gpu_identity()}
    env = {**__import__("os").environ, "PYTHONPATH": str(root)}
    steps = (("train", [sys.executable, "-m", "nglattice.train", "--approved-t4", *entry["trainArgs"],
                        "--output", str(run_rel)]),
             ("heldout", [sys.executable, "-m", "nglattice.heldout", "run", "--approved-t4",
                          "--models", "models", "--output", "heldout",
                          "--sets", campaign.get("heldoutSets", "heldout-2026-11-17")]))
    for name, command in steps:
        begin = time.monotonic()
        with (fit_dir / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write("$ " + shlex.join(command) + "\n")
            log.flush()
            proc = subprocess.Popen(command, cwd=fit_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
            shown = time.monotonic()
            while proc.poll() is None:  # progress for whoever watches the cell: the last training record
                time.sleep(1.0)
                metrics = fit_dir / run_rel / "metrics.jsonl"
                if name == "train" and metrics.exists() and time.monotonic() - shown >= PROGRESS_SECONDS:
                    shown = time.monotonic()
                    lines = metrics.read_text(encoding="utf-8").splitlines()
                    last = json.loads(lines[-1]) if lines else {}
                    print(f"  {name} {round(time.monotonic() - begin)} s: step {last.get('step')} "
                          f"{last.get('kind')} loss {last.get('loss')}", flush=True)
            code = proc.returncode
        record[name] = {"command": command, "exitCode": code, "seconds": round(time.monotonic() - begin, 1)}
        print(f"{name}: exit {code} after {record[name]['seconds']} s", flush=True)
        if code != 0:
            break
    record["finished"] = datetime.now(timezone.utc).isoformat()
    run_json = fit_dir / run_rel / "run.json"
    if run_json.exists():
        run = json.loads(run_json.read_text(encoding="utf-8"))
        record["trainingStatus"] = run["status"]
        record["final"] = {s: v["exact"] for s, v in run["final"]["splits"].items()}
    record["files"] = {str(p.relative_to(fit_dir)).replace("\\", "/"): sha256_file(p)
                       for p in sorted(fit_dir.rglob("*")) if p.is_file()}
    (fit_dir / "fit.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    archive = work / f"{fit_dir.name}.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for p in sorted(fit_dir.rglob("*")):
            if p.is_file():
                bundle.write(p, f"{fit_dir.name}/{p.relative_to(fit_dir)}".replace("\\", "/"))
    print(json.dumps({"archive": archive.name, "sha256": sha256_file(archive), "bytes": archive.stat().st_size,
                      "train": record.get("train", {}).get("exitCode"), "heldout": record.get("heldout", {}).get("exitCode"),
                      "status": record.get("trainingStatus"), "final": record.get("final")}), flush=True)
    return archive


def batch(root: Path, indices, work: Path, gpus: int, poll: float = 30.0, launch=None, per_gpu: int = 1) -> list:
    """Run several planned fits, at most `per_gpu` per GPU at a time, each exactly as `fit` runs it.

    Each fit is its own process that sees one GPU (CUDA_VISIBLE_DEVICES), so a fit on GPU 1 is the same computation as
    a fit alone. Console output goes to <work>/console-NN.log; <work>/batch.json is rewritten after every fit.
    """
    import os

    root, work = Path(root).resolve(), Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)

    def default_launch(index: int, gpu: int):
        log = (work / f"console-{index:02d}.log").open("w", encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str(root), "CUDA_VISIBLE_DEVICES": str(gpu)}
        return subprocess.Popen([sys.executable, "-u", "-m", "nglattice.colab", "fit", "--approved-t4", "--root",
                                 str(root), "--index", str(index), "--work", str(work)],
                                cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)

    launch = launch or default_launch
    pending, running, done = list(indices), {}, []
    clock = time.monotonic()
    while pending or running:
        for place in range(gpus * per_gpu):
            gpu = place % gpus
            if pending and place not in running:
                index = pending.pop(0)
                running[place] = (index, launch(index, gpu), time.monotonic())
                print(f"[{round(time.monotonic() - clock)} s] fit {index} started on GPU {gpu}", flush=True)
        time.sleep(poll)
        for place, (index, proc, begin) in list(running.items()):
            code, gpu = proc.poll(), place % gpus
            if code is None:
                continue
            del running[place]
            done.append({"index": index, "gpu": gpu, "exitCode": code, "seconds": round(time.monotonic() - begin, 1)})
            print(f"[{round(time.monotonic() - clock)} s] fit {index} on GPU {gpu} ended with exit {code}", flush=True)
            (work / "batch.json").write_text(json.dumps({"done": done, "pending": pending}, indent=2), encoding="utf-8")
    return done


# ------------------------------------------------------------------------------------------------- local, stdlib only

def load_fits(folder: Path) -> list:
    """Every unpacked fit: (fit.json, run.json or None, held-out entry or None)."""
    out = []
    for fit_json in sorted(Path(folder).glob("*/fit.json")):
        base = fit_json.parent
        record = json.loads(fit_json.read_text(encoding="utf-8"))
        runs = list(base.glob("models/*/run-*/run.json"))
        held = list(base.glob("heldout/models/*/run-*.json"))
        out.append((record, json.loads(runs[0].read_text(encoding="utf-8")) if runs else None,
                    json.loads(held[0].read_text(encoding="utf-8")) if held else None))
    return out


def describe(values) -> dict | None:
    values = [float(v) for v in values]
    if not values:
        return None
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"n": len(values), "mean": statistics.fmean(values), "se": sd / len(values) ** 0.5}


def summarize(folder: Path) -> dict:
    from .damping import run_metrics
    from .heldout import extrapolation

    arms = {}
    for record, run, held in load_fits(folder):
        arm = arms.setdefault(record["variant"], {"fits": 0, "completed": 0, "rows": []})
        arm["fits"] += 1
        if not run or run["status"] != "completed":
            continue
        arm["completed"] += 1
        row = {"seed": run["seed"], "parameters": run["parameters"], "seconds": run["seconds"], **run_metrics(run)}
        if held and held.get("status") == "evaluated":
            sets = held["result"]["sets"]
            row.update(heldoutInT=sets["same-in"]["exact"]["T"], heldoutExtrapolation=extrapolation(held["result"]),
                       larger={k: sets["larger"]["exact"][k] for k in ("T", "2T", "4T", "8T")},
                       largerDiverged=sets["larger"]["diverged"], anyDiverged=held["result"]["diverged"])
        arm["rows"].append(row)
    for arm in arms.values():
        rows = arm["rows"]
        arm["summary"] = {key: describe(r[key] for r in rows if key in r)
                          for key in ("inT", "extrapolation", "energyRange", "heldoutInT", "heldoutExtrapolation")}
        arm["summary"]["larger"] = {k: describe(r["larger"][k] for r in rows if "larger" in r)
                                    for k in ("T", "2T", "4T", "8T")}
        arm["summary"]["largerDiverged"] = sum(bool(r.get("largerDiverged")) for r in rows)
    return arms


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--study", required=True)
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--seeds-per-variant", type=int, required=True)
    p.add_argument("--base-seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--max-seconds", type=int, default=3 * 3600)
    p.add_argument("--train-args", default="")
    p.add_argument("--seed-major", action="store_true")
    p.add_argument("--heldout-sets", default="heldout-2026-11-17", help="held-out set family each fit is evaluated on")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("pack")
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default=None)
    sub.add_parser("verify").add_argument("root", type=Path)
    p = sub.add_parser("fit")
    p.add_argument("--approved-colab-t4", "--approved-t4", dest="approved_colab_t4", action="store_true",
                   help="confirm the approved T4 (Colab or Kaggle); required")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--work", type=Path, required=True)
    p = sub.add_parser("batch", help="several planned fits, at most one per GPU at a time")
    p.add_argument("--approved-t4", dest="approved_colab_t4", action="store_true",
                   help="confirm the approved T4 (Colab or Kaggle); required")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--indices", type=int, nargs="+", required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--per-gpu", type=int, default=1, help="fits on one GPU at the same time")
    sub.add_parser("summarize").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "batch":
        if not args.approved_colab_t4:
            parser.error("--approved-t4 is required: fits run only on the approved T4")
        from .train import require_t4

        require_t4()  # the parent checks the GPU too, before any fit starts
        done = batch(args.root, args.indices, args.work, args.gpus, per_gpu=args.per_gpu)
        print(json.dumps(done, indent=2))
        return 0 if all(d["exitCode"] == 0 for d in done) else 1
    if args.command == "plan":
        try:
            result = plan(study=args.study, variants=args.variants, seeds_per_variant=args.seeds_per_variant,
                          base_seed=args.base_seed, steps=args.steps, max_seconds=args.max_seconds,
                          train_args=shlex.split(args.train_args), seed_major=args.seed_major,
                          heldout_sets=args.heldout_sets)
        except ValueError as error:
            print(f"refused: {error}", file=sys.stderr)
            return 2
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print(f"{len(result['runs'])} runs, seeds {result['seedRange']['first']}-{result['seedRange']['last']}")
    elif args.command == "pack":
        manifest = pack(args.campaign, args.output, args.commit)
        print(f"{args.output}: {len(manifest['files'])} files, sha256 {sha256_file(args.output)}")
    elif args.command == "verify":
        return verify(args.root)
    elif args.command == "fit":
        if not args.approved_colab_t4:
            parser.error("--approved-t4 is required: fits run only on the approved T4")
        fit(args.root, args.index, args.work)
    else:
        print(json.dumps(summarize(args.folder), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
