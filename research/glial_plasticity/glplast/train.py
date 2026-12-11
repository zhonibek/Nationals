"""One fit on the approved NVIDIA T4 (Kaggle or Colab). No CPU or other fallback.

    python -m glplast.train --approved-t4 --mode sequential --seed 9710000 --arms finetune random:0.5 glia:0.5 \
        ewc:1000 --output fits/s0
    python -m glplast.train --approved-t4 --mode joint --seed 9710100 --output fits/j0

sequential  the lattice learns task 1 (maze) once; then every listed arm starts from that same model and learns
            task 2 (flood) with the same task-2 data. The arms therefore differ only in how task 2 is learned:
              finetune     every territory stays plastic
              random:q     a fraction q of the territories, chosen at random from the seed, is frozen
              glia:q       the same number of territories is frozen, chosen by the glial units: each territory's
                           importance is the loss reduction its own synapses produced during task 1 (the path
                           integral of Zenke et al. 2017, summed per territory), smoothed by one step of diffusion
                           between neighbouring territories (rate D), and the most important ones are frozen
              ewc:lambda   every territory stays plastic, with the EWC penalty (lambda / 2) sum F (theta - theta1)^2,
                           F the empirical Fisher of task 1 from single-example gradients
joint       the lattice learns both tasks at once (half of every batch from each), as many examples of each task
            as a sequential fit sees; a capacity reference.

Writes into --output: metrics.jsonl (training log and evaluation curves), model files (weights only), run.json
(configuration, runtime provenance, every evaluation, importance, frozen territories, knock-out maps, file hashes).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import tasks
from .model import TerritoryConfig, TerritoryLattice, parameter_count, per_territory_sum, scale_gradients

ARM_KINDS = ("finetune", "random", "glia", "ewc")
HORIZONS = (("T", 1), ("2T", 2))


def require_t4() -> str:
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise SystemExit("A CUDA build of PyTorch with a visible GPU is required; refusing to train anywhere else.")
    name = torch.cuda.get_device_name(0)
    if "T4" not in name.upper():
        raise SystemExit(f"Expected the approved NVIDIA T4, found {name!r}; refusing to train.")
    return name


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_arm(spec: str) -> dict:
    kind, _, value = spec.partition(":")
    if kind not in ARM_KINDS:
        raise ValueError(f"unknown arm {spec!r}")
    if kind == "finetune":
        if value:
            raise ValueError("finetune takes no value")
        return {"spec": spec, "kind": kind}
    if not value:
        raise ValueError(f"{kind} needs a value, e.g. {kind}:0.5")
    number = float(value)
    if kind in ("random", "glia") and not 0.0 < number < 1.0:
        raise ValueError("the frozen fraction must be in (0, 1)")
    if kind == "ewc" and number <= 0:
        raise ValueError("lambda must be positive")
    return {"spec": spec, "kind": kind, ("fraction" if kind != "ewc" else "lambda"): number}


def frozen_count(fraction: float, territories: int) -> int:
    return max(1, min(territories - 1, int(round(fraction * territories))))


def diffuse(importance: torch.Tensor, grid: tuple, rate: float) -> torch.Tensor:
    """One explicit diffusion step on the territory grid, no flux through the boundary (rate <= 1/6 is stable)."""
    s = importance.reshape(1, 1, *grid).double()
    p = F.pad(s, (1, 1, 1, 1, 1, 1), mode="replicate")
    centre = p[:, :, 1:-1, 1:-1, 1:-1]
    lap = (p[:, :, :-2, 1:-1, 1:-1] + p[:, :, 2:, 1:-1, 1:-1] + p[:, :, 1:-1, :-2, 1:-1]
           + p[:, :, 1:-1, 2:, 1:-1] + p[:, :, 1:-1, 1:-1, :-2] + p[:, :, 1:-1, 1:-1, 2:] - 6.0 * centre)
    return (s + rate * lap).reshape(-1)


def glia_frozen(importance: torch.Tensor, grid: tuple, rate: float, count: int) -> list:
    """The `count` territories with the highest diffused importance (ties broken by the lower index)."""
    smoothed = diffuse(importance, grid, rate).tolist()
    order = sorted(range(len(smoothed)), key=lambda i: (-smoothed[i], i))
    return sorted(order[:count])


def random_frozen(seed: int, territories: int, count: int) -> list:
    """A random set fixed by the seed; nested across fractions (the first `count` of one permutation)."""
    permutation = np.random.default_rng([seed, 3]).permutation(territories)
    return sorted(int(i) for i in permutation[:count])


@torch.no_grad()
def evaluate(model, sets: dict, ticks: int, chunk: int, limit: int | None = None, silence=None) -> dict:
    """Exact-match (every cell right) at T and 2T on each task's evaluation set."""
    model.eval()
    horizons = {label: ticks * factor for label, factor in HORIZONS}
    result = {}
    for task, (x, y) in sets.items():
        n = x.shape[0] if limit is None else min(limit, x.shape[0])
        exact = {label: 0 for label in horizons}
        for begin in range(0, n, chunk):
            xb, yb = x[begin:min(begin + chunk, n)], y[begin:min(begin + chunk, n)] > 0.5
            outputs, _ = model(xb, horizons.values(), silence=silence)
            for label, tick in horizons.items():
                logits = outputs[tick][:, 0]
                finite = torch.isfinite(logits).flatten(1).all(1)
                exact[label] += int((((logits > 0) == yb).flatten(1).all(1) & finite).sum())
        result[task] = {label: exact[label] / n for label in horizons}
    model.train()
    return result


def knockout(model, sets: dict, ticks: int, chunk: int, count: int) -> dict:
    """Exact-match at T with each territory silenced in turn, on the first `count` examples of each set."""
    device = next(model.parameters()).device
    base = evaluate(model, sets, ticks, chunk, count)
    maps = {task: [] for task in sets}
    for index in range(model.territories):
        silence = (1.0 - model.territory_cells(index)).to(device)
        scores = evaluate(model, sets, ticks, chunk, count, silence)
        for task in sets:
            maps[task].append(scores[task]["T"])
    return {"count": count, "intact": {task: base[task]["T"] for task in sets}, "silenced": maps}


def compile_layer(model, device, tolerance: float = 1e-4) -> dict:
    """Amendment 1 (2026-12-09): the territory layer runs under torch.compile, the same function computed faster.

    Before any training, the compiled layer is compared with the eager one on a fixed random state (its own
    generator, so the fit's random streams are untouched): output and kernel gradient must agree to `tolerance`
    relative to their largest magnitude, or the fit refuses to train."""
    generator = torch.Generator(device=device).manual_seed(0)
    c, depth, size = model.config.channels, model.config.depth, model.config.size
    h = torch.randn(8, c, depth, size, size, generator=generator, device=device)

    def output_and_grad(layer):
        out = layer(h)
        return out.detach(), torch.autograd.grad(out.pow(2).sum(), model.kernel)[0]

    eager = output_and_grad(model.neighbours)
    # Amendment 2: static shapes. With dynamic shapes the check's batch of 8 made every later batch use slower
    # shape-generic kernels (0.64 instead of 0.44 s per step on the T4); each batch size now compiles its own kernels.
    model.neighbours = torch.compile(model.neighbours, dynamic=False)
    compiled = output_and_grad(model.neighbours)
    differences = [float((a - b).abs().max() / b.abs().max().clamp_min(1e-12)) for a, b in zip(compiled, eager)]
    if not all(d <= tolerance for d in differences):
        raise SystemExit(f"the compiled layer differs from the eager one ({differences}); refusing to train")
    return {"layer": "torch.compile(neighbours, dynamic=False)", "relativeDifference": {"output": differences[0],
                                                                         "kernelGradient": differences[1]},
            "tolerance": tolerance}


def batch_tensors(task: str, rng, size: int, device):
    x, y = tasks.make_batch(task, rng, size)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def fisher(model, rng, samples: int, ticks: int, device) -> dict:
    """Empirical Fisher of task 1: the mean over single examples of the squared gradient of their loss."""
    total = {name: torch.zeros_like(p) for name, p in model.named_parameters()}
    for _ in range(samples):
        x, y = batch_tensors("maze", rng, 1, device)
        model.zero_grad(set_to_none=True)
        outputs, _ = model(x, ticks)
        F.binary_cross_entropy_with_logits(outputs[ticks][:, 0], y).backward()
        for name, p in model.named_parameters():
            total[name] += p.grad.detach() ** 2
    model.zero_grad(set_to_none=True)
    return {name: value / samples for name, value in total.items()}


class Logger:
    def __init__(self, path: Path):
        self.handle = path.open("w", encoding="utf-8")

    def __call__(self, record: dict) -> None:
        self.handle.write(json.dumps(record) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def train_phase(model, *, phase: str, steps: int, batch_fn, args, sets, log, clock, deadline,
                plastic=None, anchor=None, importance=False) -> dict:
    """Train for `steps`; returns {status, steps, importance (T,) or None}. EWC when `anchor` = (fisher, theta, lam)."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    path_integral = torch.zeros(model.territories, dtype=torch.float64, device=next(model.parameters()).device)
    status, step = "completed", 0
    for step in range(1, steps + 1):
        x, y = batch_fn()
        outputs, _ = model(x, args.ticks)
        loss = F.binary_cross_entropy_with_logits(outputs[args.ticks][:, 0], y)
        penalty = None
        if anchor is not None:
            weights, theta, lam = anchor
            penalty = sum((weights[n] * (p - theta[n]) ** 2).sum() for n, p in model.named_parameters())
            loss = loss + 0.5 * lam * penalty
        if not torch.isfinite(loss):
            status = "diverged"
            log({"kind": "diverged", "phase": phase, "step": step})
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if plastic is not None:
            scale_gradients(model, plastic)
        if importance:
            raw = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
            before = {n: p.detach().clone() for n, p in model.named_parameters()}
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip))
        optimizer.step()
        if importance:  # loss reduction produced by each territory's own synapses: -g . delta theta
            path_integral += per_territory_sum(model, {n: -raw[n] * (p.detach() - before[n])
                                                       for n, p in model.named_parameters()})
        elapsed = time.monotonic() - clock
        if step == 1 or step % args.log_every == 0:
            record = {"kind": "train", "phase": phase, "step": step, "loss": float(loss.detach()),
                      "gradNorm": grad_norm, "seconds": round(elapsed, 2)}
            if penalty is not None:
                record["penalty"] = float(penalty.detach())
            log(record)
        if step % args.eval_every == 0:
            log({"kind": "curve", "phase": phase, "step": step,
                 **evaluate(model, sets, args.ticks, args.eval_chunk, args.curve_count)})
        if elapsed > args.max_seconds or (deadline is not None and time.time() > deadline):
            status = "time_limit"
            log({"kind": "time_limit", "phase": phase, "step": step})
            break
    return {"status": status, "steps": step if status != "diverged" else step - 1,
            "importance": path_integral.tolist() if importance else None}


def run(args, device: torch.device, gpu: str) -> dict:
    """The whole fit on `device` (tests call this on the CPU with tiny settings)."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc)
    clock = time.monotonic()
    deadline = None
    torch.manual_seed(args.seed)
    config = TerritoryConfig(channels=args.channels)
    model = TerritoryLattice(config).to(device)
    sets = {}
    for task in tasks.TASKS:
        x, y = tasks.eval_set(task, args.eval_count)
        sets[task] = (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))
    log = Logger(out / "metrics.jsonl")
    files = {}
    record = {"mode": args.mode, "seed": args.seed, "config": config.to_dict(), "parameters": parameter_count(model),
              "territories": model.territories, "grid": list(config.grid()), "evaluationSeeds": tasks.EVAL_SEEDS,
              "started": started.isoformat(), "compiled": None}
    if args.compile == "auto" and device.type == "cuda":
        record["compiled"] = compile_layer(model, device)

    def save(name: str, net) -> None:
        path = out / name
        torch.save({"config": config.to_dict(), "state_dict": net.state_dict()}, path)
        files[name] = path

    if args.mode == "joint":
        maze_rng, flood_rng = np.random.default_rng([args.seed, 1]), np.random.default_rng([args.seed, 2])
        half = args.batch // 2

        def mixed():
            xm, ym = batch_tensors("maze", maze_rng, half, device)
            xf, yf = batch_tensors("flood", flood_rng, args.batch - half, device)
            return torch.cat([xm, xf]), torch.cat([ym, yf])

        phase = train_phase(model, phase="joint", steps=2 * args.steps_per_task, batch_fn=mixed, args=args, sets=sets,
                            log=log, clock=clock, deadline=deadline)
        final = evaluate(model, sets, args.ticks, args.eval_chunk)
        log({"kind": "final", "phase": "joint", **final})
        record.update(status=phase["status"], stepsCompleted=phase["steps"], final=final)
        if args.knockout_count:
            record["knockout"] = knockout(model, sets, args.ticks, args.eval_chunk, args.knockout_count)
        save("model-joint.pt", model)
    elif args.task1_from is not None:  # amendment 3: the arms continue from the task-1 model of an earlier fit
        saved = torch.load(args.task1_from, map_location=device)
        if saved["config"] != config.to_dict():
            raise SystemExit("the saved task-1 model has another configuration; refusing to continue from it")
        model.load_state_dict(saved["state_dict"])
        after1 = evaluate(model, sets, args.ticks, args.eval_chunk)
        log({"kind": "eval", "phase": "task1 (loaded)", **after1})
        phase1 = {"status": "completed", "steps": 0, "importance": None}
        importance = None
        record["task1"] = {"status": "loaded", "source": str(args.task1_from), "sha256": sha256(Path(args.task1_from)),
                           "stepsCompleted": 0, "eval": after1, "importance": None, "importanceDiffused": None}
    else:
        maze_rng = np.random.default_rng([args.seed, 1])
        phase1 = train_phase(model, phase="task1", steps=args.steps_per_task,
                             batch_fn=lambda: batch_tensors("maze", maze_rng, args.batch, device), args=args,
                             sets=sets, log=log, clock=clock, deadline=deadline, importance=True)
        after1 = evaluate(model, sets, args.ticks, args.eval_chunk)
        log({"kind": "eval", "phase": "task1", **after1})
        save("model-task1.pt", model)
        importance = torch.tensor(phase1["importance"], dtype=torch.float64)
        record["task1"] = {"status": phase1["status"], "stepsCompleted": phase1["steps"], "eval": after1,
                           "importance": phase1["importance"],
                           "importanceDiffused": diffuse(importance, config.grid(), args.diffusion).tolist()}
    if args.mode == "sequential":
        task1_state = copy.deepcopy(model.state_dict())
        arms = [parse_arm(spec) for spec in args.arms]
        anchor_weights = None
        if phase1["status"] == "completed" and any(a["kind"] == "ewc" for a in arms):
            anchor_weights = fisher(model, np.random.default_rng([args.seed, 4]), args.fisher_samples, args.ticks,
                                    device)
            record["fisherMean"] = float(sum(w.sum() for w in anchor_weights.values())
                                         / sum(w.numel() for w in anchor_weights.values()))
        record["arms"] = {}
        for arm in arms:
            if phase1["status"] != "completed":
                record["arms"][arm["spec"]] = {"status": "skipped: task 1 did not complete"}
                continue
            model.load_state_dict(task1_state)
            plastic, frozen, anchor = None, [], None
            if arm["kind"] in ("random", "glia"):
                count = frozen_count(arm["fraction"], model.territories)
                frozen = (random_frozen(args.seed, model.territories, count) if arm["kind"] == "random"
                          else glia_frozen(importance, config.grid(), args.diffusion, count))
                plastic = torch.ones(model.territories)
                plastic[frozen] = 0.0
                plastic = plastic.to(device)
            if arm["kind"] == "ewc":
                theta = {n: p.detach().clone() for n, p in model.named_parameters()}
                anchor = (anchor_weights, theta, arm["lambda"])
            flood_rng = np.random.default_rng([args.seed, 2])  # every arm sees the same task-2 data
            phase2 = train_phase(model, phase=f"task2 {arm['spec']}", steps=args.steps_per_task,
                                 batch_fn=lambda: batch_tensors("flood", flood_rng, args.batch, device), args=args,
                                 sets=sets, log=log, clock=clock, deadline=deadline, plastic=plastic, anchor=anchor)
            final = evaluate(model, sets, args.ticks, args.eval_chunk)
            log({"kind": "final", "phase": f"task2 {arm['spec']}", **final})
            entry = {**arm, "status": phase2["status"], "stepsCompleted": phase2["steps"], "frozen": frozen,
                     "final": final}
            if frozen:  # the task-1 weights of frozen territories must be untouched
                state = model.state_dict()
                owners = model.owners()
                entry["frozenUnchanged"] = all(
                    torch.equal(state[n][owners[n].tolist().index(t)], task1_state[n][owners[n].tolist().index(t)])
                    for n in owners for t in frozen if t in owners[n].tolist())
            if args.knockout_count:
                entry["knockout"] = knockout(model, sets, args.ticks, args.eval_chunk, args.knockout_count)
            record["arms"][arm["spec"]] = entry
            save(f"model-{arm['spec'].replace(':', '-')}.pt", model)
        record["status"] = ("completed" if phase1["status"] == "completed"
                            and all(a.get("status") == "completed" for a in record["arms"].values()) else "incomplete")
    log.close()
    files["metrics.jsonl"] = out / "metrics.jsonl"
    record.update(seconds=round(time.monotonic() - clock, 2), finished=datetime.now(timezone.utc).isoformat(),
                  args={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                  runtime={"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
                           "python": platform.python_version(), "argv": sys.argv},
                  files={name: sha256(path) for name, path in files.items()})
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--approved-t4", action="store_true", help="confirm the approved NVIDIA T4; required")
    parser.add_argument("--mode", choices=("sequential", "joint"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arms", nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps-per-task", type=int, default=10000)
    parser.add_argument("--max-seconds", type=int, default=11 * 3600)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--ticks", type=int, default=32)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--diffusion", type=float, default=1.0 / 6.0)
    parser.add_argument("--fisher-samples", type=int, default=256)
    parser.add_argument("--eval-count", type=int, default=1024)
    parser.add_argument("--curve-count", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-chunk", type=int, default=128)
    parser.add_argument("--knockout-count", type=int, default=512)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--task1-from", type=Path, default=None,
                        help="sequential only: skip task 1 and start every arm from this saved task-1 model of an "
                             "earlier fit with the same seed (amendment 3); glial arms need that fit's importance")
    parser.add_argument("--compile", choices=("auto", "off"), default="auto",
                        help="auto: on a CUDA device the territory layer runs under torch.compile, checked against "
                             "the eager layer first (amendment 1); off: eager everywhere")
    return parser


def check_args(parser, args) -> None:
    if args.seed in tasks.EVAL_SEEDS.values():
        parser.error("the seed belongs to an evaluation set")
    if args.mode == "sequential" and not args.arms:
        parser.error("a sequential fit needs at least one arm")
    if args.mode == "joint" and args.arms:
        parser.error("a joint fit takes no arms")
    try:
        specs = [parse_arm(spec)["spec"] for spec in args.arms]
    except ValueError as error:
        parser.error(str(error))
    if len(set(specs)) != len(specs):
        parser.error("an arm is listed twice")
    if not 0.0 <= args.diffusion <= 1.0 / 6.0:
        parser.error("--diffusion must be in [0, 1/6]")
    if args.task1_from is not None:
        if args.mode != "sequential":
            parser.error("--task1-from needs a sequential fit")
        if any(parse_arm(spec)["kind"] == "glia" for spec in args.arms):
            parser.error("a glial arm needs the task-1 importance, so it cannot start from a saved task-1 model")


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.approved_t4:
        parser.error("--approved-t4 is required: fits run only on the approved T4")
    check_args(parser, args)
    gpu = require_t4()
    record = run(args, torch.device("cuda"), gpu)
    summary = {"mode": record["mode"], "seed": record["seed"], "status": record["status"]}
    if record["mode"] == "joint":
        summary["final"] = record["final"]
    else:
        summary["task1"] = record["task1"]["eval"]
        summary["arms"] = {spec: arm.get("final") for spec, arm in record["arms"].items()}
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
