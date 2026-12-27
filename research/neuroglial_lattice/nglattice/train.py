"""One training run on an approved AMD Instinct MI300X or the approved Colab NVIDIA T4. No CPU or other fallback.

    python -m nglattice.train --approved-amd-mi300x --variant leaky-astro --seed 9100000 --output runs/x/run-00
    python -m nglattice.train --approved-colab-t4 --variant dt-recall-w128 --seed 9400000 --output runs/x/run-00

Exactly one approval flag must be given, and the run refuses to start unless the device is the approved one.

Writes into --output: metrics.jsonl (training log and every evaluation), model-final.pt (weights and config, no
optimizer state) and run.json (configuration, runtime provenance, status, final evaluation and file hashes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import tasks
from .dtnet import DTConfig, build_model
from .model import ENERGY_LIMIT, LatticeConfig, parameter_count
from .variants import ALL_VARIANTS

HORIZONS = (("T", 1), ("2T", 2), ("4T", 4))
RECIPES = ("lattice", "dt")
# The "dt" recipe is the training code of Bansal et al. (2022) for mazes (aks2203/deep-thinking, mazes_default.yaml and
# utils/tools.py): Adam with weight decay 2e-4, the recurrent layers' learning rate divided by the number of training
# iterations ("lr_throttle"), exponential warm-up over the first 10 of 50 epochs, no gradient clipping. Our runs have
# no epochs (fresh mazes every step), so the 50 epochs are mapped onto the run's steps in proportion.
DT_WEIGHT_DECAY = 2e-4
DT_EPOCHS, DT_WARMUP_EPOCHS = 50, 10


def require_mi300x() -> str:
    if torch.version.hip is None or not torch.cuda.is_available():
        raise SystemExit("A ROCm build of PyTorch with a visible GPU is required; refusing to train anywhere else.")
    name = torch.cuda.get_device_properties(0).name
    if "MI300X" not in name.upper():
        raise SystemExit(f"Expected an AMD Instinct MI300X, found {name!r}; refusing to train.")
    return name


def require_t4() -> str:
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise SystemExit("A CUDA build of PyTorch with a visible GPU is required; refusing to train anywhere else.")
    name = torch.cuda.get_device_name(0)
    if "T4" not in name.upper():
        raise SystemExit(f"Expected the approved NVIDIA T4, found {name!r}; refusing to train.")
    return name


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_config(variant: str, args) -> LatticeConfig | DTConfig:
    settings = dict(ALL_VARIANTS[variant])
    if settings.pop("arch", None) == "dt-recall":
        return DTConfig(in_channels=tasks.IN_CHANNELS, **settings)
    channels = settings.pop("channels", args.channels)
    return LatticeConfig(in_channels=tasks.IN_CHANNELS, channels=channels, depth=args.depth, **settings)


def parse_deadline(text: str | None) -> float | None:
    """Epoch seconds of an ISO time with a timezone, e.g. 2026-11-14T02:45:00Z; None when no deadline is set."""
    if not text:
        return None
    moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if moment.tzinfo is None:
        raise ValueError("the deadline needs a timezone, for example 2026-11-14T02:45:00Z")
    return moment.timestamp()


def dt_warmup_factor(step: int, steps: int) -> float:
    """ExponentialWarmup(warmup_period=10) of their code, stepped once per epoch; step is 1-based."""
    epoch = (step - 1) * DT_EPOCHS // steps
    return 1.0 - math.exp(-(epoch + 1) / DT_WARMUP_EPOCHS) if epoch < DT_WARMUP_EPOCHS else 1.0


def make_optimizer(model, args):
    """(optimizer, schedule or None); the schedule sets each group's learning rate before a step."""
    if args.recipe == "lattice":
        return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0), None
    named = list(model.named_parameters())
    groups = [{"params": [p for n, p in named if "recur" in n], "lr": args.lr / args.ticks},
              {"params": [p for n, p in named if "recur" not in n], "lr": args.lr}]
    optimizer = torch.optim.Adam(groups, weight_decay=DT_WEIGHT_DECAY)
    base = [group["lr"] for group in optimizer.param_groups]

    def schedule(step: int) -> None:
        factor = dt_warmup_factor(step, args.steps)
        for group, lr in zip(optimizer.param_groups, base):
            group["lr"] = lr * factor

    return optimizer, schedule


def progressive_split(rng, ticks: int) -> tuple[int, int]:
    """Algorithm 1 of Bansal et al. (2022): n ~ U{0, m-1} ticks without gradients, then k ~ U{1, m-n} with."""
    n = int(rng.integers(0, ticks))
    k = int(rng.integers(1, ticks - n + 1))
    return n, k


def from_used_state(model, x, ticks: int, left, used: bool):
    """One training pass and the state it leaves, without gradients. It begins from `left`, the state of the batch before, if
    `used`, and otherwise (or before there is one) from a blank state."""
    outputs, _ = model(x, ticks, start=left if used else None, keep=True)
    return outputs, model.kept


def astro_summary(model) -> dict | None:
    """Learned regulator parameters, for the record (None for variants without astrocytes)."""
    astro = model.astro
    if astro is None:
        return None
    with torch.no_grad():
        summary = {"tau": [float(v) for v in astro.tau()], "kappa": float(astro.kappa()),
                   "logRho": float(astro.log_rho), "diffusion": [float(v) for v in astro.diffusion_rate()]}
        if astro.damping:
            summary["kappaFast"] = float(astro.kappa_fast())
    return summary


@torch.no_grad()
def evaluate(model, sets: dict, ticks: int, chunk: int) -> dict:
    """Exact-match and open-cell accuracy at T, 2T and 4T ticks, plus the mean energy at every tick."""
    model.eval()
    horizons = {label: ticks * factor for label, factor in HORIZONS}
    result = {"diverged": False, "splits": {}}
    for split, (x, y) in sets.items():
        exact = {label: 0 for label in horizons}
        cell_hits = {label: 0 for label in horizons}
        open_total = 0
        energy_sum = torch.zeros(max(horizons.values()), dtype=torch.float64, device=x.device)
        for begin in range(0, x.shape[0], chunk):
            xb, yb = x[begin:begin + chunk], y[begin:begin + chunk] > 0.5
            outputs, energy = model(xb, horizons.values(), record_energy=True)
            energy_sum += energy.double().sum(0)
            open_cells = xb[:, 0] > 0.5
            open_total += int(open_cells.sum())
            for label, tick in horizons.items():
                logits = outputs[tick][:, 0]
                finite = torch.isfinite(logits).flatten(1).all(1)
                correct = (logits > 0) == yb
                exact[label] += int((correct.flatten(1).all(1) & finite).sum())
                cell_hits[label] += int((correct & open_cells & finite[:, None, None]).sum())
        count = x.shape[0]
        energy = (energy_sum / count).tolist()
        bad = [value for value in energy if not math.isfinite(value) or value > ENERGY_LIMIT]
        result["diverged"] = result["diverged"] or bool(bad)
        result["splits"][split] = {
            "count": count,
            "exact": {label: exact[label] / count for label in horizons},
            "openCellAccuracy": {label: cell_hits[label] / max(open_total, 1) for label in horizons},
            "energyPerTick": [value if math.isfinite(value) else None for value in energy],
        }
    model.train()
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--approved-amd-mi300x", action="store_true",
                        help="confirm this runs on the approved MI300X allocation; required")
    parser.add_argument("--approved-colab-t4", "--approved-t4", dest="approved_colab_t4", action="store_true",
                        help="confirm this runs on the approved Colab NVIDIA T4; the alternative to --approved-amd-mi300x")
    parser.add_argument("--variant", choices=sorted(ALL_VARIANTS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--max-seconds", type=int, default=3600)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--ticks", type=int, default=32)
    parser.add_argument("--maze-cells", type=int, default=5)
    parser.add_argument("--train-max-len", type=int, default=24)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--eval-count", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-chunk", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--progressive", type=float, default=0.0,
                        help="weight alpha of the progressive loss of Bansal et al. 2022 (0 = off, the pilot's training)")
    parser.add_argument("--used-start", type=float, default=0.0,
                        help="probability that a training batch starts from the state the last batch left, not from a blank one")
    parser.add_argument("--recipe", choices=RECIPES, default="lattice",
                        help="lattice: AdamW, clip --clip (every lattice run); dt: the Deep Thinking code's recipe")
    parser.add_argument("--deadline-utc", default=None,
                        help="stop training at this time (ISO with timezone) and still evaluate and save")
    args = parser.parse_args(argv)

    if args.approved_amd_mi300x == args.approved_colab_t4:
        parser.error("give exactly one of --approved-amd-mi300x and --approved-colab-t4: training runs only on an "
                     "approved device")
    low, high = tasks.FINAL_RESERVED_SEEDS
    if low <= args.seed <= high or args.seed in tasks.EVAL_SEEDS.values():
        parser.error("the seed belongs to the evaluation sets or the reserved final range")
    try:
        deadline = parse_deadline(args.deadline_utc)
    except ValueError as error:
        parser.error(str(error))
    if not 0.0 <= args.progressive <= 1.0:
        parser.error("--progressive must be between 0 and 1")
    if not 0.0 <= args.used_start <= 1.0 or (args.used_start and (args.progressive or args.recipe == "dt")):
        parser.error("--used-start is a probability and goes with neither --progressive nor --recipe dt")
    if args.recipe == "dt" and ALL_VARIANTS[args.variant].get("arch") != "dt-recall":
        parser.error("--recipe dt is the reference network's recipe; lattice variants train with --recipe lattice")
    gpu = require_mi300x() if args.approved_amd_mi300x else require_t4()
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = bool(args.approved_colab_t4)  # faster kernels on the T4; same model and data

    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc)
    commit = git_commit()  # read at launch: the checkout may move on while a long run is still going
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    split_rng = np.random.default_rng([args.seed, 1])  # separate stream: the mazes do not depend on --progressive
    start_rng, left = np.random.default_rng([args.seed, 2]), None  # and not on --used-start either
    config = build_config(args.variant, args)
    model = build_model(config).to(device)
    optimizer, schedule = make_optimizer(model, args)

    sets = {}
    for split in ("in", "long"):
        x, y, _ = tasks.eval_set(split, args.maze_cells, args.eval_count, args.train_max_len)
        sets[split] = (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))

    log_path = args.output / "metrics.jsonl"
    status, step, last_eval = "completed", 0, None
    clock = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        def write(record):
            log.write(json.dumps(record) + "\n")
            log.flush()

        for step in range(1, args.steps + 1):
            xb, yb, _ = tasks.make_batch(rng, args.batch, args.maze_cells, 2, args.train_max_len)
            x, y = torch.from_numpy(xb).to(device), torch.from_numpy(yb).to(device)
            if args.used_start > 0:
                outputs, left = from_used_state(model, x, args.ticks, left, start_rng.random() < args.used_start)
            else:
                outputs, _ = model(x, args.ticks)
            loss = F.binary_cross_entropy_with_logits(outputs[args.ticks][:, 0], y)
            if args.progressive > 0:
                skipped, trained = progressive_split(split_rng, args.ticks)
                partial, _ = model(x, skipped + trained, no_grad_ticks=skipped)
                progressive = F.binary_cross_entropy_with_logits(partial[skipped + trained][:, 0], y)
                loss = (1.0 - args.progressive) * loss + args.progressive * progressive
            if not torch.isfinite(loss):
                status = "diverged"
                write({"kind": "diverged", "step": step, "loss": None})
                break
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            limit = args.clip if args.recipe == "lattice" else math.inf  # inf: the norm is measured, nothing clipped
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), limit))
            if schedule is not None:
                schedule(step)
            optimizer.step()
            elapsed = time.monotonic() - clock
            if step % args.log_every == 0 or step == 1:
                write({"kind": "train", "step": step, "loss": float(loss.detach()), "gradNorm": grad_norm,
                       "seconds": round(elapsed, 2)})
            if step % args.eval_every == 0:
                last_eval = evaluate(model, sets, args.ticks, args.eval_chunk)
                write({"kind": "eval", "step": step, **last_eval})
                # Kept if the run is killed at the wall-clock limit; weights only, no optimizer state.
                torch.save({"config": config.to_dict(), "step": step, "state_dict": model.state_dict()},
                           args.output / "model-latest.pt")
            if elapsed > args.max_seconds or (deadline is not None and time.time() > deadline):
                status = "time_limit"
                break

        final = evaluate(model, sets, args.ticks, args.eval_chunk)
        write({"kind": "final", "step": step, **final})

    model_path = args.output / "model-final.pt"
    torch.save({"config": config.to_dict(), "state_dict": model.state_dict()}, model_path)
    record = {
        "variant": args.variant,
        "seed": args.seed,
        "status": status,
        "stepsCompleted": step if status != "diverged" else step - 1,
        "stepsPlanned": args.steps,
        "seconds": round(time.monotonic() - clock, 2),
        "started": started.isoformat(),
        "finished": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "parameters": parameter_count(model),
        "astro": astro_summary(model),
        "args": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "evaluationSeeds": tasks.EVAL_SEEDS,
        "final": final,
        "runtime": {"gpu": gpu, "torch": torch.__version__, "hip": torch.version.hip, "cuda": torch.version.cuda,
                    "cudnnBenchmark": torch.backends.cudnn.benchmark, "python": platform.python_version(),
                    "commit": commit, "argv": sys.argv},
        "files": {"model-final.pt": sha256(model_path), "metrics.jsonl": sha256(log_path)},
    }
    (args.output / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"variant": args.variant, "seed": args.seed, "status": status,
                      "exact": {split: final["splits"][split]["exact"] for split in final["splits"]}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
