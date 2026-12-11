"""Fits on the approved T4 (Kaggle or Colab): plan, pack, verify, then one bounded fit at a time per GPU.

    python -m glplast.jobs plan --study h3-timing --output runs/h3-timing/campaign.json \
        --fit "sequential 9700000 --steps-per-task 200 --arms finetune random:0.5 glia:0.5 ewc:100" \
        --fit "joint 9700001 --steps-per-task 200"
    python -m glplast.jobs pack --campaign runs/h3-timing/campaign.json --output runs/h3-timing/packet-h3-timing.zip
    python -m glplast.jobs verify <unpacked packet>
    python -m glplast.jobs batch --approved-t4 --root <unpacked packet> --indices 0 1 --work <dir> --gpus 2

`plan` fixes every fit's mode, seed and arguments before anything starts and refuses seeds that overlap the ledgers
(this project's consumed_seeds.json and the first paper's), the evaluation seeds, or each other. `fit` runs one
planned fit in the foreground, then writes one zip with the fit directory, its log, the GPU identity and the
SHA-256 of every file. A fit that fails is archived the same way.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from . import tasks

HERE = Path(__file__).resolve().parent
LEDGERS = (HERE / "consumed_seeds.json", HERE.parents[1] / "neuroglial_lattice" / "nglattice" / "consumed_seeds.json")
RESERVED_FLAGS = {"--approved-t4", "--mode", "--seed", "--output"}
PROGRESS_SECONDS = 120
MAX_FITS = 16


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def consumed_ranges(ledgers=LEDGERS) -> list:
    ranges = []
    for ledger in ledgers:
        if Path(ledger).exists():
            data = json.loads(Path(ledger).read_text(encoding="utf-8"))
            ranges += [(r["first"], r["last"], f"{Path(ledger).parent.name}: {r['note']}") for r in data["ranges"]]
    return ranges


def check_seed(seed: int, consumed) -> None:
    if seed in tasks.EVAL_SEEDS.values():
        raise ValueError(f"seed {seed} is an evaluation seed")
    for first, last, note in consumed:
        if first <= seed <= last:
            raise ValueError(f"seed {seed} was already used ({note})")


def parse_fit(text: str, index: int) -> dict:
    words = shlex.split(text)
    if len(words) < 2 or words[0] not in ("sequential", "joint"):
        raise ValueError(f"a fit is 'sequential|joint <seed> [train arguments]', not {text!r}")
    mode, seed, extra = words[0], int(words[1]), []
    for word in words[2:]:  # "--task1-from=PATH" is spelt as two words, so its value can be replaced when packed
        extra += word.split("=", 1) if word.startswith("--task1-from=") else [word]
    if RESERVED_FLAGS & {w.split("=")[0] for w in extra}:
        raise ValueError(f"train arguments may not set {sorted(RESERVED_FLAGS)}")
    from .train import build_parser, check_args  # torch is needed here, but plan runs where the code is tested

    parser = build_parser()
    try:
        args = parser.parse_args(["--mode", mode, "--seed", str(seed), "--output", "x", *extra])
        check_args(parser, args)
    except SystemExit:
        raise ValueError(f"fit {index} ({text!r}) has invalid train arguments (see the message above)") from None
    entry = {"index": index, "mode": mode, "seed": seed, "fit": f"fit-{index:02d}",
             "trainArgs": ["--mode", mode, "--seed", str(seed), *extra]}
    if args.task1_from is not None:
        entry["task1Source"] = str(args.task1_from)
    return entry


def plan(study: str, fits, consumed=None) -> dict:
    """Fresh fits need unused, distinct seeds. A continuation fit (--task1-from, amendment 3) instead reuses the seed
    of the recorded fit whose task-1 model it loads; the model file goes into the packet under task1/ by its hash."""
    fits = [parse_fit(text, i) for i, text in enumerate(fits)]
    if not 1 <= len(fits) <= MAX_FITS:
        raise ValueError(f"plan 1..{MAX_FITS} fits")
    consumed = consumed_ranges() if consumed is None else consumed
    fresh = [f["seed"] for f in fits if "task1Source" not in f]
    if len(set(fresh)) != len(fresh):
        raise ValueError("two fits share a seed")
    for seed in fresh:
        check_seed(seed, consumed)
    task1_files = {}
    for f in fits:
        if "task1Source" not in f:
            continue
        if f["seed"] in fresh:
            raise ValueError(f"fit {f['index']} continues seed {f['seed']}, which another fit here trains afresh")
        if not any(first <= f["seed"] <= last for first, last, _ in consumed):
            raise ValueError(f"fit {f['index']} continues seed {f['seed']}, but no recorded fit used that seed")
        source = Path(f["task1Source"])
        digest = sha256_file(source)
        packed = f"task1/{f['seed']}-{digest[:16]}-model-task1.pt"
        task1_files[packed] = {"source": str(source), "sha256": digest}
        args = f["trainArgs"]
        args[args.index("--task1-from") + 1] = packed
        f["task1Sha256"] = digest
    record = {"study": study, "device": "approved NVIDIA T4 (Kaggle or Colab)",
              "created": datetime.now(timezone.utc).isoformat(), "fits": fits}
    if task1_files:
        record["task1Files"] = task1_files
    return record


def pack(campaign_path: Path, output: Path, commit: str | None) -> dict:
    files = {}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(HERE.glob("*.py")):
            data = path.read_bytes()
            bundle.writestr(f"glplast/{path.name}", data)
            files[f"glplast/{path.name}"] = sha256_bytes(data)
        data = Path(campaign_path).read_bytes()
        bundle.writestr("campaign.json", data)
        files["campaign.json"] = sha256_bytes(data)
        for packed, info in json.loads(data).get("task1Files", {}).items():
            model = Path(info["source"]).read_bytes()
            if sha256_bytes(model) != info["sha256"]:
                raise ValueError(f"{info['source']} changed since the campaign was planned")
            bundle.writestr(packed, model)
            files[packed] = info["sha256"]
        manifest = {"commit": commit, "created": datetime.now(timezone.utc).isoformat(), "files": files}
        bundle.writestr("packet.json", json.dumps(manifest, indent=2))
    return manifest


def verify(root: Path) -> int:
    manifest = json.loads((Path(root) / "packet.json").read_text(encoding="utf-8"))
    bad = [path for path, digest in manifest["files"].items() if sha256_file(Path(root) / path) != digest]
    print(json.dumps({"files": len(manifest["files"]), "mismatched": bad, "commit": manifest.get("commit")}))
    return 0 if not bad else 1


def gpu_identity() -> dict:
    out = {}
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,uuid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60)
        out["nvidiaSmi"] = smi.stdout.strip() or smi.stderr.strip()
    except (OSError, subprocess.SubprocessError) as error:
        out["nvidiaSmi"] = f"unavailable: {error}"
    import torch

    out["platform"] = ("kaggle" if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else "colab" if "COLAB_RELEASE_TAG" in
                       os.environ else "other")
    out.update(cuda=torch.cuda.is_available(), torch=torch.__version__, cudaVersion=torch.version.cuda,
               device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    return out


def fit(root: Path, index: int, work: Path) -> Path:
    from .train import require_t4

    root, work = Path(root).resolve(), Path(work).resolve()
    if verify(root):
        raise SystemExit("the packet does not match packet.json; refusing to train")
    gpu = require_t4()
    campaign = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    entry = campaign["fits"][index]
    if entry["index"] != index:
        raise SystemExit("campaign.json is out of order")
    fit_dir = work / f"{campaign['study']}-{entry['fit']}"
    fit_dir.mkdir(parents=True, exist_ok=False)  # a fit never runs twice into the same place
    record = {"study": campaign["study"], "index": index, "mode": entry["mode"], "seed": entry["seed"],
              "started": datetime.now(timezone.utc).isoformat(), "gpu": gpu, "identity": gpu_identity()}
    train_args = list(entry["trainArgs"])
    if "--task1-from" in train_args:  # a packed task-1 model, relative to the packet root
        at = train_args.index("--task1-from") + 1
        train_args[at] = str(root / train_args[at])
    command = [sys.executable, "-u", "-m", "glplast.train", "--approved-t4", *train_args, "--output", "run"]
    begin = time.monotonic()
    with (fit_dir / "train.log").open("w", encoding="utf-8") as log:
        log.write("$ " + shlex.join(command) + "\n")
        log.flush()
        proc = subprocess.Popen(command, cwd=fit_dir, env={**os.environ, "PYTHONPATH": str(root)}, stdout=log,
                                stderr=subprocess.STDOUT)
        shown = time.monotonic()
        while proc.poll() is None:
            time.sleep(2.0)
            metrics = fit_dir / "run" / "metrics.jsonl"
            if metrics.exists() and time.monotonic() - shown >= PROGRESS_SECONDS:
                shown = time.monotonic()
                lines = metrics.read_text(encoding="utf-8").splitlines()
                last = json.loads(lines[-1]) if lines else {}
                print(f"  fit {index} {round(time.monotonic() - begin)} s: {last.get('phase')} step "
                      f"{last.get('step')} {last.get('kind')} loss {last.get('loss')}", flush=True)
    record["train"] = {"command": command, "exitCode": proc.returncode, "seconds": round(time.monotonic() - begin, 1)}
    record["finished"] = datetime.now(timezone.utc).isoformat()
    run_json = fit_dir / "run" / "run.json"
    if run_json.exists():
        run = json.loads(run_json.read_text(encoding="utf-8"))
        record["status"] = run["status"]
    record["files"] = {str(p.relative_to(fit_dir)).replace("\\", "/"): sha256_file(p)
                       for p in sorted(fit_dir.rglob("*")) if p.is_file()}
    (fit_dir / "fit.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    archive = work / f"{fit_dir.name}.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for p in sorted(fit_dir.rglob("*")):
            if p.is_file():
                bundle.write(p, f"{fit_dir.name}/{p.relative_to(fit_dir)}".replace("\\", "/"))
    print(json.dumps({"archive": archive.name, "sha256": sha256_file(archive), "bytes": archive.stat().st_size,
                      "exit": proc.returncode, "status": record.get("status")}), flush=True)
    return archive


def batch(root: Path, indices, work: Path, gpus: int, poll: float = 30.0, launch=None) -> list:
    """Several planned fits, at most one per GPU at a time; each fit is its own process that sees one GPU."""
    root, work = Path(root).resolve(), Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)

    def default_launch(index: int, gpu: int):
        log = (work / f"console-{index:02d}.log").open("w", encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": str(root), "CUDA_VISIBLE_DEVICES": str(gpu)}
        return subprocess.Popen([sys.executable, "-u", "-m", "glplast.jobs", "fit", "--approved-t4", "--root",
                                 str(root), "--index", str(index), "--work", str(work)],
                                cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)

    launch = launch or default_launch
    pending, running, done = list(indices), {}, []
    clock = time.monotonic()
    while pending or running:
        for gpu in range(gpus):
            if pending and gpu not in running:
                index = pending.pop(0)
                running[gpu] = (index, launch(index, gpu), time.monotonic())
                print(f"[{round(time.monotonic() - clock)} s] fit {index} started on GPU {gpu}", flush=True)
        time.sleep(poll)
        for gpu, (index, proc, begin) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            del running[gpu]
            done.append({"index": index, "gpu": gpu, "exitCode": code, "seconds": round(time.monotonic() - begin, 1)})
            print(f"[{round(time.monotonic() - clock)} s] fit {index} on GPU {gpu} ended with exit {code}", flush=True)
            (work / "batch.json").write_text(json.dumps({"done": done, "pending": pending}, indent=2), encoding="utf-8")
    return done


CELL = """import glob, hashlib, json, os, shutil, subprocess, sys, zipfile
W = '/kaggle/working'
for z in glob.glob('/kaggle/input/**/packet-*.zip', recursive=True):  # if the dataset kept the zip files
    print('zip', z, hashlib.sha256(open(z, 'rb').read()).hexdigest(), flush=True)
    zipfile.ZipFile(z).extractall(W + '/unz-' + os.path.basename(z)[:-4])
root = None
for pj in glob.glob('/kaggle/input/**/packet.json', recursive=True) + glob.glob(W + '/unz-*/packet.json'):
    src = os.path.dirname(pj)
    if json.load(open(os.path.join(src, 'campaign.json')))['study'] != {study!r} or root:
        continue
    root = W + '/pk-' + {study!r}
    shutil.copytree(src, root)
    r = subprocess.run([sys.executable, '-m', 'glplast.jobs', 'verify', root], cwd=root, capture_output=True, text=True)
    print({study!r}, src, 'packet.json', hashlib.sha256(open(pj, 'rb').read()).hexdigest(), 'verify', r.returncode, r.stdout.strip(), r.stderr[-2000:], flush=True)
    assert r.returncode == 0, 'packet does not match packet.json'
assert root, 'no packet for study ' + {study!r}
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version,uuid', '--format=csv,noheader'], capture_output=True, text=True).stdout, flush=True)
import torch
print('torch', torch.__version__, torch.version.cuda, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
r = subprocess.run([sys.executable, '-u', '-m', 'glplast.jobs', 'batch', '--approved-t4', '--root', root, '--indices', *{indices!r}, '--work', W + '/fits-' + {study!r}, '--gpus', '2'], cwd=root, env={{**os.environ, 'PYTHONPATH': root}})
print('batch', {study!r}, {indices!r}, 'exit', r.returncode, flush=True)
for f in sorted(glob.glob(W + '/fits-*/*.zip')):
    print('ARCHIVE', os.path.basename(f), hashlib.sha256(open(f, 'rb').read()).hexdigest(), os.path.getsize(f), flush=True)
"""


def cell(study: str, indices) -> str:
    """The one-line Kaggle cell that verifies the study's packet and runs the listed fits on two T4s."""
    import base64

    source = CELL.format(study=study, indices=[str(i) for i in indices])
    return f"exec(__import__('base64').b64decode('{base64.b64encode(source.encode()).decode()}'))"


def notebook(line: str) -> dict:
    return {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                       "source": [line]}],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 4}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("cell", help="write the one-line Kaggle cell and a notebook holding it")
    p.add_argument("--study", required=True)
    p.add_argument("--indices", type=int, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True, help="the .ipynb to write; the line goes next to it")
    p = sub.add_parser("plan")
    p.add_argument("--study", required=True)
    p.add_argument("--fit", action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("pack")
    p.add_argument("--campaign", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default=None)
    sub.add_parser("verify").add_argument("root", type=Path)
    for name in ("fit", "batch"):
        p = sub.add_parser(name)
        p.add_argument("--approved-t4", action="store_true", help="confirm the approved NVIDIA T4; required")
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--work", type=Path, required=True)
        if name == "fit":
            p.add_argument("--index", type=int, required=True)
        else:
            p.add_argument("--indices", type=int, nargs="+", required=True)
            p.add_argument("--gpus", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "plan":
        try:
            result = plan(args.study, args.fit)
        except ValueError as error:
            print(f"refused: {error}", file=sys.stderr)
            return 2
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print(f"{len(result['fits'])} fits, seeds {[f['seed'] for f in result['fits']]}")
        return 0
    if args.command == "pack":
        manifest = pack(args.campaign, args.output, args.commit)
        print(f"{args.output}: {len(manifest['files'])} files, sha256 {sha256_file(args.output)}")
        return 0
    if args.command == "verify":
        return verify(args.root)
    if args.command == "cell":
        line = cell(args.study, args.indices)
        args.output.with_suffix(".line").write_text(line, encoding="utf-8")
        args.output.write_text(json.dumps(notebook(line), indent=1), encoding="utf-8")
        print(f"{args.output}: cell sha256 {sha256_bytes(line.encode())}")
        return 0
    if not args.approved_t4:
        parser.error("--approved-t4 is required: fits run only on the approved T4")
    from .train import require_t4

    require_t4()
    if args.command == "fit":
        fit(args.root, args.index, args.work)
        return 0
    done = batch(args.root, args.indices, args.work, args.gpus)
    print(json.dumps(done, indent=2))
    return 0 if all(d["exitCode"] == 0 for d in done) else 1


if __name__ == "__main__":
    sys.exit(main())
