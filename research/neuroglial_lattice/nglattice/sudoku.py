"""The second task: recurrent networks on 9x9 sudoku, several of them trained side by side on one graphics card.

    python -m nglattice.sudoku fit --approved-t4 --arm cell --seeds 9610000 9610001 ... --output <dir>

Cells, leak, normalizations, optimizer and loss tick are those of the lattice (nglattice.model); the links are those of the puzzle:
one layer of 81 cells, and at every tick a cell reads itself and the sums over its row, its column and its box. The board enters every
cell at every tick, and every cell answers with a digit. All puzzles can be solved by singles alone (a cell with one possible digit, or
a digit with one possible place in a row, column or box). Their depth is the number of rounds in which all singles are filled in at once,
which plays the part of the path length in the mazes. Cells are numbered box by box, so that a box is nine cells in a row.

Networks trained side by side share nothing but the graphics card: each has its own weights, puzzles, loss, clipping and optimizer state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TICKS, DEPTH = 32, 8  # ticks per puzzle in training; the deepest puzzle in training. "long" goes on to twice that
CHANNELS, LEAK = 128, 0.5
POOLS = {"cell": 1, "box": 9, "grid": 81}  # cells that share one mean and one variance
ARMS = {  # arm: (pool, gain of the input, probability of a used start in training)
    "cell": ("cell", 1.0, 0.0), "box": ("box", 1.0, 0.0), "grid": ("grid", 1.0, 0.0),
    "loud": ("cell", 4.0, 0.0), "used": ("cell", 1.0, 0.5),
    "quarter": ("cell", 1 / 4, 0.0), "sixteenth": ("cell", 1 / 16, 0.0),  # a quiet board (nglattice.sudoku_quiet)
}
POOL_SEED, POOL_SIZE = 8_200_001, 24_000  # the training puzzles, shared by all networks; every use is a new symmetric copy
EVAL_SEEDS = {"in": 8_200_011, "long": 8_200_012}  # development sets
WINDOW = 14  # ticks over which an answer is averaged, as in the mazes
BEFORE, AFTER, LOUD, LOUD_TICKS = 4 * TICKS, 4 * TICKS, 4.0, 16  # the change of the puzzle, as in the reading check
TREATMENTS = ("blank", "used", "loud", "shaken")
# Row and column of the cells in our numbering, and the way back.
ROW = np.array([3 * (i // 27) + i % 9 // 3 for i in range(81)])
COLUMN = np.array([3 * (i // 9 % 3) + i % 3 for i in range(81)])
PLACE = np.empty((9, 9), dtype=np.int64)
PLACE[ROW, COLUMN] = np.arange(81)
UNITS = np.stack([ROW == r for r in range(9)] + [COLUMN == c for c in range(9)] + [np.arange(81) // 9 == b for b in range(9)])


# ---------------------------------------------------------------------------------------------------------- puzzles

def full_grid(rng: np.random.Generator) -> list:
    """One full grid, found by searching the most constrained cell first, with digits in random order."""
    rows, columns, boxes, grid = [0] * 9, [0] * 9, [0] * 9, [0] * 81
    where = [(int(ROW[i]), int(COLUMN[i]), i // 9) for i in range(81)]

    def go(left):
        if not left:
            return True
        best, free, fewest = None, 0, 10
        for i in left:
            r, c, b = where[i]
            options = 511 & ~(rows[r] | columns[c] | boxes[b])
            count = options.bit_count()
            if count < fewest:
                best, free, fewest = i, options, count
                if count < 2:
                    break
        r, c, b = where[best]
        digits = [d for d in range(9) if free >> d & 1]
        rng.shuffle(digits)
        rest = [i for i in left if i != best]
        for d in digits:
            bit = 1 << d
            rows[r] |= bit; columns[c] |= bit; boxes[b] |= bit; grid[best] = d + 1
            if go(rest):
                return True
            rows[r] ^= bit; columns[c] ^= bit; boxes[b] ^= bit
        return False

    order = list(range(81))
    rng.shuffle(order)
    if not go(order):
        raise AssertionError("every order of cells leads to a grid")
    return grid


def rounds(boards: torch.Tensor, limit: int = 81) -> tuple:
    """(rounds of singles until the board is full, or -1 if they get stuck; the boards as far as singles fill them)."""
    units = torch.as_tensor(UNITS, dtype=torch.float32, device=boards.device)
    grid, depth = boards.clone(), torch.full((len(boards),), -1, device=boards.device)
    live = torch.arange(len(boards), device=boards.device)
    for t in range(limit + 1):
        full = (grid[live] > 0).all(1)
        depth[live[full]] = t
        live = live[~full]
        if not len(live):
            break
        g = grid[live]
        there = units @ F.one_hot(g, 10)[..., 1:].float()  # (boards, unit, digit): is the digit already in the unit
        possible = (units.T @ there == 0) & (g == 0)[..., None]
        places = units @ possible.float()
        single = possible & ((possible.sum(-1, keepdim=True) == 1) | (units.T @ (places == 1).float() > 0))
        found = single.any(-1)
        grid[live] = torch.where(found, single.float().argmax(-1) + 1, g)
        live = live[found.any(1)]
    return depth, grid


def thin(full: torch.Tensor, order: torch.Tensor, givens: torch.Tensor) -> torch.Tensor:
    """Take digits away in the given order as long as singles still solve the board and more than `givens` are left."""
    boards, index = full.clone(), torch.arange(len(full), device=full.device)
    for k in range(81):
        tried = boards.clone()
        tried[index, order[:, k]] = 0
        keep = (rounds(tried)[0] >= 0) & ((boards > 0).sum(1) > givens)
        boards = torch.where(keep[:, None], tried, boards)
    return boards


def make_puzzles(seed: int, count: int, device="cpu", low: int = 1, high: int = DEPTH, chunk: int = 4000) -> tuple:
    """(boards, solutions, depths) as uint8 numpy arrays, `count` puzzles with a depth from low to high. The random numbers come from
    numpy and the solver is exact, so the puzzles are the same on every device."""
    rng, found, have = np.random.default_rng(seed), [], 0
    while have < count:
        n = min(chunk, max(64, 2 * (count - have)))
        full = torch.tensor([full_grid(rng) for _ in range(n)], device=device)
        order = torch.from_numpy(rng.random((n, 81)).argsort(1)).to(device)
        givens = torch.from_numpy(rng.integers(22, 41, n)).to(device)
        boards = thin(full, order, givens)
        depth, solved = rounds(boards)
        if not bool((solved == full).all()):
            raise AssertionError("singles led to another solution")
        good = (depth >= low) & (depth <= high)
        found.append([v[good].to(torch.uint8).cpu().numpy() for v in (boards, full, depth)])
        have += int(good.sum())
    return tuple(np.concatenate(parts)[:count] for parts in zip(*found))


def eval_set(name: str, count: int = 512, device="cpu") -> tuple:
    low, high = (1, DEPTH) if name == "in" else (DEPTH + 1, 2 * DEPTH)
    return make_puzzles(EVAL_SEEDS[name], count, device, low, high)


def fingerprint(*arrays) -> str:
    return hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)).hexdigest()


def copies(boards: torch.Tensor, solutions: torch.Tensor, u: torch.Tensor) -> tuple:
    """Symmetric copies that are puzzles of the same depth: digits renamed; bands, stacks, and rows and columns inside them moved; the
    board mirrored on its diagonal. `u` holds 34 uniform random numbers per puzzle, on its last axis."""
    place = torch.as_tensor(PLACE, device=boards.device)
    row, column = (torch.as_tensor(v, device=boards.device) for v in (ROW, COLUMN))

    def lines(v):  # 12 numbers: the order of three bands, then of three lines in each
        band = v[..., :3].argsort(-1)
        inner = v[..., 3:].unflatten(-1, (3, 3)).argsort(-1)
        return (3 * band[..., None] + inner).flatten(-2)

    rename = F.pad(u[..., :9].argsort(-1) + 1, (1, 0))
    r, c = lines(u[..., 9:21])[..., row], lines(u[..., 21:33])[..., column]
    source = torch.where(u[..., 33:] < 0.5, place[r, c], place[c, r])
    return tuple(rename.gather(-1, v.long().gather(-1, source)) for v in (boards, solutions))


# --------------------------------------------------------------------------------------------------------- networks

def centred(v: torch.Tensor) -> torch.Tensor:
    return v - v.mean(-1, keepdim=True)


class Networks(nn.Module):
    """Separate networks side by side: the first axis of every tensor is the network. A state is (networks, boards, 81, channels)."""

    def __init__(self, seeds, channels: int = CHANNELS, pool: str = "cell", gain: float = 1.0, leak: float = LEAK):
        super().__init__()
        self.seeds, self.channels, self.pool, self.gain, self.leak = [int(s) for s in seeds], channels, pool, float(gain), leak
        c = channels

        def draw(shapes):  # the library's initial weights, uniform within 1/sqrt(inputs), from each network's own seed
            slices = []
            for seed in self.seeds:
                generator = torch.Generator().manual_seed(seed)
                slices.append([(2 * torch.rand(shape, generator=generator) - 1) / math.sqrt(inputs) for shape, inputs in shapes])
            return [nn.Parameter(torch.stack(parts)) for parts in zip(*slices)]

        (self.own, self.row, self.column, self.box, self.bias, self.digit, self.digit_bias, self.out, self.out_bias) = draw(
            [((c, c), 4 * c)] * 4 + [((1, c), 4 * c), ((10, c), 10), ((1, c), 10), ((c, 9), c), ((1, 9), c)])
        self.scale = nn.Parameter(torch.ones(len(self.seeds), 1, 1, c))
        self.shift = nn.Parameter(torch.zeros(len(self.seeds), 1, 1, c))

    def config(self) -> dict:
        return {"task": "sudoku", "channels": self.channels, "pool": self.pool, "input_gain": self.gain, "leak": self.leak}

    def encode(self, boards: torch.Tensor) -> torch.Tensor:
        """(networks, boards, 81) digits, 0 for an empty cell, to what the board adds to the drive of every cell."""
        table = (self.digit + self.digit_bias) * self.gain
        return table.gather(1, boards.flatten(1).long()[..., None].expand(-1, -1, self.channels)).unflatten(1, boards.shape[1:])

    def blank(self, boards: int) -> torch.Tensor:
        return self.own.new_zeros(len(self.seeds), boards, 81, self.channels)

    def drive(self, h: torch.Tensor, sound: torch.Tensor) -> torch.Tensor:
        """Recurrent signal plus input, before the normalization."""
        s, b, _, c = h.shape
        total = torch.baddbmm(sound.flatten(1, 2), h.flatten(1, 2), self.own).view(s, b, 3, 3, 3, 3, c)  # box row, box column, row, column
        inside = total.new_empty(0)
        v = h.view(s, b, 3, 3, 3, 3, c)
        for weight, axes in ((self.row, (3, 5)), (self.column, (2, 4)), (self.box, (4, 5))):
            sums = v.sum(axes, keepdim=True) / 3
            part = torch.bmm(sums.flatten(1, -2), weight).view(sums.shape)
            inside = part if inside.numel() == 0 else inside + part
        return (total + inside).view(s, b, 81, c) + self.bias[:, None]

    def norm(self, drive: torch.Tensor) -> torch.Tensor:
        cells = POOLS[self.pool]
        if cells == 1:
            normed = F.layer_norm(drive, drive.shape[-1:])
        else:
            pooled = drive.unflatten(2, (81 // cells, cells))
            normed = F.layer_norm(pooled, pooled.shape[-2:]).flatten(2, 3)
        return torch.addcmul(self.shift, normed, self.scale)

    def tick(self, h: torch.Tensor, sound: torch.Tensor) -> torch.Tensor:
        return torch.lerp(h, F.relu(self.norm(self.drive(h, sound))), self.leak)

    def read(self, h: torch.Tensor) -> torch.Tensor:
        return (h.flatten(1, 2) @ self.out + self.out_bias).unflatten(1, h.shape[1:3])

    def one(self, index: int) -> "Networks":
        """A single network on its own."""
        net = Networks(self.seeds[index:index + 1], self.channels, self.pool, self.gain, self.leak).to(self.own.device)
        net.load_state_dict({k: v[index:index + 1] for k, v in self.state_dict().items()})
        return net


def load(checkpoints: list, device) -> Networks:
    """Several saved networks of one configuration, side by side."""
    configs = [c["config"] for c in checkpoints]
    if any(c != configs[0] for c in configs):
        raise ValueError("networks of different configurations")
    c = configs[0]
    nets = Networks([p["seed"] for p in checkpoints], c["channels"], c["pool"], c["input_gain"], c["leak"])
    nets.load_state_dict({k: torch.cat([p["state_dict"][k] for p in checkpoints]) for k in nets.state_dict()})
    return nets.to(device).eval()


# --------------------------------------------------------------------------------------------------------- training

class Adam:
    """AdamW of the lattices (no weight decay), with a learning rate, a gradient norm and a clipping of its own for every network."""

    def __init__(self, parameters, rates: torch.Tensor, clip: float = 1.0, betas=(0.9, 0.999), eps: float = 1e-8):
        self.parameters, self.rates, self.clip, self.betas, self.eps, self.steps = list(parameters), rates, clip, betas, eps, 0
        self.first, self.second = ([torch.zeros_like(p) for p in self.parameters] for _ in range(2))

    @torch.no_grad()
    def step(self) -> torch.Tensor:
        self.steps += 1
        a, b = self.betas
        norms = torch.stack([p.grad.flatten(1).pow(2).sum(1) for p in self.parameters]).sum(0).sqrt()
        scale = (self.clip / (norms + 1e-6)).clamp(max=1.0)
        scale = torch.where(torch.isfinite(norms), scale, 0.0)
        for p, m, v in zip(self.parameters, self.first, self.second):
            shape = (-1,) + (1,) * (p.dim() - 1)
            g = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0) * scale.view(shape)
            m.mul_(a).add_(g, alpha=1 - a)
            v.mul_(b).addcmul_(g, g, value=1 - b)
            size = (v / (1 - b ** self.steps)).sqrt_().add_(self.eps)
            p.sub_(self.rates.view(shape) / (1 - a ** self.steps) * m / size)
            p.grad = None
        return norms


@torch.no_grad()
def usual_score(nets: Networks, sets: dict, chunk: int = 256) -> dict:
    """The development score every network is trained by eye on: solved puzzles and right cells at T, 2T and 4T from a blank state."""
    horizons = {"T": TICKS, "2T": 2 * TICKS, "4T": 4 * TICKS}
    out = {}
    for name, (boards, solutions) in sets.items():
        solved = {k: torch.zeros(len(nets.seeds), device=boards.device) for k in horizons}
        right = {k: torch.zeros(len(nets.seeds), device=boards.device) for k in horizons}
        for begin in range(0, len(boards), chunk):
            x, y = (v[begin:begin + chunk].expand(len(nets.seeds), -1, -1) for v in (boards, solutions))
            sound, h = nets.encode(x), nets.blank(x.shape[1])
            for t in range(1, max(horizons.values()) + 1):
                h = nets.tick(h, sound)
                for k, tick in horizons.items():
                    if t == tick:
                        hit = nets.read(h).argmax(-1) + 1 == y
                        solved[k] += hit.all(-1).sum(1)
                        right[k] += hit.float().mean(-1).sum(1)
        out[name] = {k: {"solved": (solved[k] / len(boards)).tolist(), "cells": (right[k] / len(boards)).tolist()} for k in horizons}
    return out


def fit(nets: Networks, used: float, steps: int, rates, pool: tuple, sets: dict, log, batch: int = 64, eval_every: int = 1000,
        max_seconds: float = math.inf, draw_every: int = 50, save=None, tick=None) -> dict:
    """Train all networks at once. `pool` and `sets` hold boards and solutions on the device; `tick` may be a compiled `nets.tick`. Returns
    what happened."""
    tick = tick or nets.tick
    device, count = nets.own.device, len(nets.seeds)
    boards, solutions = pool
    generators = [torch.Generator(device).manual_seed(s) for s in nets.seeds]
    starts = [np.random.default_rng([s, 2]) for s in nets.seeds]
    optimizer = Adam(nets.parameters(), torch.as_tensor(rates, dtype=torch.float32, device=device).expand(count))
    network, left, clock, status, last = torch.arange(count, device=device)[:, None], None, time.monotonic(), "completed", None
    for step in range(1, steps + 1):
        k = (step - 1) % draw_every
        if k == 0:  # every network draws the numbers of its next batches from its own generator
            u = torch.stack([torch.rand(draw_every, batch, 35, device=device, generator=g) for g in generators], 1)
            pick = (u[..., 34] * len(boards)).long().clamp(max=len(boards) - 1)
            xs, ys = copies(boards[pick], solutions[pick], u[..., :34])
        sound = nets.encode(xs[k])
        h = nets.blank(batch)
        if used:
            again = torch.tensor([g.random() < used for g in starts], device=device)
            if left is not None:
                h = torch.where(again[:, None, None, None], left, h)
        for _ in range(TICKS):
            h = tick(h, sound)
        losses = F.cross_entropy(nets.read(h).flatten(0, 2), ys[k].flatten() - 1, reduction="none").view(count, -1).mean(1)
        losses.sum().backward()
        norms = optimizer.step()
        left = h.detach() if used else None
        seconds = time.monotonic() - clock
        if step % 100 == 0 or step == 1:
            log({"kind": "train", "step": step, "loss": losses.tolist(), "gradNorm": norms.tolist(), "seconds": round(seconds, 1)})
        if step % eval_every == 0 or step == steps:
            last = usual_score(nets, sets)
            log({"kind": "eval", "step": step, "usual": last, "seconds": round(time.monotonic() - clock, 1)})
            if save is not None:
                save(step)
        if seconds > max_seconds:
            status = "time_limit"
            break
    if last is None or status == "time_limit":
        last = usual_score(nets, sets)
        log({"kind": "eval", "step": step, "usual": last, "seconds": round(time.monotonic() - clock, 1)})
    finite = [bool(all(torch.isfinite(p[i]).all() for p in nets.parameters())) for i in range(count)]
    return {"status": status, "steps": step, "seconds": round(time.monotonic() - clock, 1), "finite": finite, "usual": last}


# ----------------------------------------------------------------------------------------------------- the next puzzle

@torch.no_grad()
def change(nets: Networks, boards: torch.Tensor, solutions: torch.Tensor, chunk: int = 128, before: int = BEFORE, after: int = AFTER) -> dict:
    """Every network runs a puzzle for 4T ticks; then the board is replaced by the next puzzle of the set and it runs 4T more. Answers are
    averaged over the last 14 ticks. All lists have one entry per network, `solved` one row per network and one column per puzzle. Quiet
    cells and loudness are those of the silence check, measured in the last 14 ticks before the change."""
    count, n = len(nets.seeds), len(boards)
    x_new, y_new, x_third = boards.roll(-1, 0), solutions.roll(-1, 0), boards.roll(-2, 0)
    solved: dict = {t: [] for t in ("old", *TREATMENTS[1:])}
    shown: dict = {t: [] for t in solved}
    stuck, ratios, activity = [], [], []
    table = nets.digit * nets.gain
    step = centred(table[:, 1:] - table[:, :1]).pow(2).mean((1, 2)).sqrt()  # what a digit adds to the drive of an empty cell

    def answer(h, sound, ticks, watch=None):
        total = 0.0
        for t in range(1, ticks + 1):
            if watch is not None and t > ticks - WINDOW:
                watch(h, sound(t))
            h = nets.tick(h, sound(t))
            if t > ticks - WINDOW:
                total = total + nets.read(h).softmax(-1)
        return h, total.argmax(-1) + 1

    for b in range(0, n, chunk):
        s = slice(b, b + chunk)
        x, new, third, y, target = (v[s].expand(count, -1, -1) for v in (boards, x_new, x_third, solutions, y_new))
        older, newer, other = (nets.encode(v) for v in (x, new, third))
        sizes, busy = [], []

        def watch(h, sound):
            sizes.append(centred(nets.drive(h, sound)).pow(2).mean((1, 2, 3)).sqrt())
            busy.append(h.pow(2).mean(-1).sqrt())

        h, got = answer(nets.blank(x.shape[1]), lambda t: older, before, watch)
        ratios.append(torch.stack([step / size for size in sizes]).mean(0))
        activity.append(torch.stack(busy).mean(0))
        runs = {"old": (got, y, x)}
        for name, sound in (("used", lambda t: newer), ("loud", lambda t: newer * LOUD if t <= LOUD_TICKS else newer),
                            ("shaken", lambda t: other * LOUD if t <= LOUD_TICKS else newer)):
            runs[name] = (answer(h, sound, after)[1], target, new)
        for name, (got, right, board) in runs.items():
            solved[name].append((got == right).all(-1))
            shown[name].append(((got == board) & (board > 0)).sum(-1) / (board > 0).sum(-1))
        differ = y != target
        stuck.append(((runs["used"][0] == y) & differ).sum(-1) / differ.sum(-1))
    joined = {t: torch.cat(v, 1) for t, v in solved.items()}
    busy = torch.cat(activity, 1).flatten(1).double()
    top = torch.stack([row.quantile(0.95) for row in busy])[:, None]
    joined["blank"] = joined.pop("old").roll(-1, 1)  # from a blank state, puzzle i + 1 was already solved or missed as an older puzzle
    return {"solved": {t: joined[t].cpu().numpy() for t in TREATMENTS},
            "shown": {{"old": "blank"}.get(t, t): torch.cat(v, 1).mean(1).tolist() for t, v in shown.items()},
            "oldDigits": torch.cat(stuck, 1).mean(1).tolist(), "loudness": torch.stack(ratios).mean(0).tolist(), "oneDigitAdds": step.tolist(),
            "quiet": (busy < 0.5 * top).double().mean(1).tolist(), "belowQuarter": (busy < 0.25 * top).double().mean(1).tolist()}


def main(argv=None) -> int:
    from . import train

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = parser.add_subparsers(dest="command", required=True).add_parser("fit")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--arm", choices=sorted(ARMS), required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--channels", type=int, default=CHANNELS)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, nargs="+", default=[1e-3], help="one for all networks, or one per network")
    p.add_argument("--max-seconds", type=float, default=math.inf)
    p.add_argument("--pool-size", type=int, default=POOL_SIZE)
    p.add_argument("--eval-count", type=int, default=512)
    p.add_argument("--compile", action="store_true", help="fuse the operations of a tick; on a T4 this takes 0.57 of the time")
    p.add_argument("--commit", default=None, help="the commit of this code, where there is no git")
    args = parser.parse_args(argv)
    if not args.approved_t4:
        parser.error("--approved-t4 is required: training runs only on the approved T4")
    if len(set(args.seeds)) != len(args.seeds) or len(args.lr) not in (1, len(args.seeds)):
        parser.error("seeds must differ, and --lr takes one value or one per network")
    gpu, device = train.require_t4(), torch.device("cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    commit = args.commit or train.git_commit()
    raw = {"pool": make_puzzles(POOL_SEED, args.pool_size, device), **{k: eval_set(k, args.eval_count, device) for k in EVAL_SEEDS}}
    puzzles = {k: {"count": len(v[0]), "sha256": fingerprint(*v), "depths": np.bincount(v[2], minlength=2 * DEPTH + 1).tolist(),
                   "givens": round(float((v[0] > 0).sum(1).mean()), 2)} for k, v in raw.items()}
    print(json.dumps({"gpu": gpu, "torch": torch.__version__, "arm": args.arm, "networks": len(args.seeds), "puzzles": puzzles,
                      "secondsForPuzzles": round(time.monotonic() - clock, 1)}), flush=True)
    on = {k: tuple(torch.from_numpy(a).to(device).long() for a in v[:2]) for k, v in raw.items()}
    pool, gain, used = ARMS[args.arm]
    nets = Networks(args.seeds, args.channels, pool, gain).to(device)
    path = args.output / "metrics.jsonl"

    def save(step, name="model-latest.pt"):
        torch.save({"config": nets.config(), "arm": args.arm, "seeds": nets.seeds, "step": step, "state_dict": nets.state_dict()}, args.output / name)

    with path.open("w", encoding="utf-8") as handle:
        def log(record):
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            if record["kind"] == "eval":
                print(f"step {record['step']} {record['seconds']} s", flush=True)

        result = fit(nets, used, args.steps, args.lr, on["pool"], {k: on[k] for k in EVAL_SEEDS}, log, args.batch, max_seconds=args.max_seconds, save=save,
                     tick=torch.compile(nets.tick, dynamic=False) if args.compile else None)
    save(result["steps"], "model-final.pt")
    record = {"arm": args.arm, "seeds": nets.seeds, "config": nets.config(), "ticks": TICKS, "depth": DEPTH, "usedStart": used,
              "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, **result, "puzzles": puzzles,
              "weightsPerNetwork": sum(q[0].numel() for q in nets.parameters()), "started": started.isoformat(),
              "finished": datetime.now(timezone.utc).isoformat(), "peakMemory": torch.cuda.max_memory_allocated(),
              "runtime": {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                          "commit": commit, "argv": sys.argv},
              "files": {n: train.sha256(args.output / n) for n in ("model-final.pt", "metrics.jsonl")}}
    (args.output / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("finished", args.arm, result["status"], result["steps"], "steps", result["seconds"], "s", flush=True)  # no score in the log
    return 0


if __name__ == "__main__":
    sys.exit(main())
