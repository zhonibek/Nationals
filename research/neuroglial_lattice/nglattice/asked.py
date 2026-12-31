"""Is it enough to ask elsewhere, too? Sudoku networks that miss the next puzzle are trained for 1,000 more steps, with and without used states.

    python -m nglattice.asked boards --approved-t4 --part quarter-0 --networks <folder with quarter-0 ... sixteenth-1> --output <dir>/quarter-0
    python -m nglattice.asked published --approved-t4 --network hrm-sudoku --arm asked --output <dir>/hrm-sudoku-asked       # needs internet
    python -m nglattice.asked decide <dir>                                                                 # writes verdict.json into it

On the mazes 1,000 more steps repaired all ten failing lattices once half of the batches began from the state that the batch before had left
(nglattice.further). Here the same demand is put to our sudoku networks with a quiet board, and to three published solvers of other groups, one
of each kind: the Hierarchical Reasoning Model and the Tiny Recursive Model with attention and with a token-mixing MLP. Their authors clear the
state whenever a puzzle in the batch gives way to a new one; asking means not to clear it, half of the time. The rule was fixed before any of
these runs (README, "Is it enough to ask elsewhere, too?"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, published
from .answers import session
from .tuning import describe

ARMS = ("on", "asked")
STEPS, USED = 1000, 0.5
COURSE = (250, 500)  # steps after which the small sets are run, for the course only
# Our networks.
BOARDS, HALVES, SEEDS = ("sixteenth", "quarter"), (0, 1), tuple(range(9_710_000, 9_710_020))
PARTS = tuple(f"{board}-{half}" for board in BOARDS for half in HALVES)
RATE, BATCH = 1e-3, 64  # the recipe of their first training
STREAM = 8_500_255  # the puzzles of further training, together with the seed of the network
SETS = {"asked-in": (8_500_251, 1, 8, 256), "asked-long": (8_500_252, 9, 16, 256)}  # seed, fewest and most rounds, puzzles
SMALL_SETS = {"course-in": (8_500_253, 1, 8, 64), "course-long": (8_500_254, 9, 16, 64)}
KEYS = ("blank", "next", "loudness", "oldDigits")
# The published networks: of each kind the one that loses the most, among those whose reported score we could reproduce.
SOLVERS = ("hrm-sudoku", "trm-sudoku-att-3", "trm-sudoku-mlp-4")
RATES = {"hrm": (7e-5, 384), "trm": (1e-4, 768)}  # learning rate and batch of the authors
SOLVER_BATCH, WARMUP, DECAY, BETAS, EMA, EXPLORE = 96, 100, 1.0, (0.9, 0.95), 0.99, 0.1
TEST, TEST_SEED, SMALL, SMALL_SEED, SOLVER_STREAM = 512, 8_600_051, 128, 8_600_052, 8_600_053
BLOCKS, LENGTH, TRAIN_SIZE = 64, 12_000, 718_819_925  # evenly spaced pieces of the public training file
BLOCKS_SHA256 = "a617ce91e555af7149197336c75b4bb8dc5a6bac5665f5142e0b04a25c619466"
HALF, STILL, ABLE, MIN_ABLE, RESAMPLES = 0.5, 0.25, 0.5, 15, 10_000
DECISION_RULE = (
    "Asking elsewhere (predeclared 2026-12-31, after the result of further training on mazes and before any of these fits). Networks that solve sudokus from a blank state and miss the next one are trained for 1,000 more steps in two arms that draw the same puzzles in the same order: "
    "on, where every puzzle starts from a blank state, as in their first training, and asked, where it starts with probability one half from the state that the puzzle before it left, without gradients into it. "
    "Restored share of an arm: (next after it - next before) / (blank before - next before); blank is the share of puzzles solved from a blank state, next the share solved after another puzzle, state kept. "
    "Our networks: the 40 of the quiet board, 20 whose board enters one sixteenth as large (primary) and 20 with one quarter. The recipe is that of their first training (64 puzzles, the answer read at 32 ticks, AdamW with learning rate 0.001 and no weight decay, clipping at 1; the optimizer starts anew), and a batch starts used or blank as a whole. "
    "Before and after, on 512 fresh puzzles (256 with 1 to 8 rounds, 256 with 9 to 16): blank and next after 128 ticks each, averaged over 14 ticks. "
    "Per board size, asked repairs if the mean restored share minus 2 s.e. is above one half; otherwise helps if next is higher than in the arm on, network by network, by more than 2 s.e.; otherwise not-shown; cannot-solve if fewer than 15 of the 20 networks solve at least half of the puzzles from a blank state afterwards. "
    "The control on stays if its mean restored share plus 2 s.e. is below one quarter, moves if minus 2 s.e. it is above, unclear otherwise. The price: costs if blank is lower than in the arm on, network by network, by more than 2 s.e.; no-cost-shown otherwise. "
    "Published networks: of the Hierarchical Reasoning Model, the Tiny Recursive Model with attention and the Tiny Recursive Model with a token-mixing MLP, each the one that lost the most in the study of published networks, among those whose reported score was reproduced: hrm-sudoku, trm-sudoku-att-3, trm-sudoku-mlp-4. "
    "Training follows the public code of the authors: up to 16 supervised steps per puzzle, one update of the weights after each, their loss, their halting with exploration 0.1, weight decay 1. A puzzle that halts gives way to a new one; the authors then clear the state, and in the arm asked it is kept with probability one half. "
    "What differs from them: 96 puzzles in a batch and the learning rate smaller by the square root of the smaller batch (0.000035 for all three), 100 steps of warm-up, AdamW, an average of the weights with 0.99 per step, a fixed puzzle embedding, and symmetric copies of 4,044 puzzles from their training file, because the 1,000 of each group are not known. "
    "Before and after, on 512 fresh puzzles of the public test file: blank and next after 16 supervised steps each. "
    "Per network, with 95% intervals from 10,000 resamples of the puzzles: cannot-solve if after asked it solves fewer than half as many puzzles from a blank state as before; otherwise repairs if the whole interval of the restored share is above one half; otherwise helps if next is higher than in the arm on by more than 2 s.e., puzzle by puzzle; otherwise not-shown. "
    "The control stays if the whole interval of its restored share is below one quarter, moves if it is above, unclear otherwise; the price as above, puzzle by puzzle. "
    "Over the three: repairs-elsewhere if all three repair, some if at least one repairs, helps-elsewhere if none repairs and at least one helps, not-shown otherwise. One trained copy per network and arm: a word about a published network is a word about that network. "
    "The two board sizes and the published networks answer three questions and are not corrected for being three. The course after 250 and 500 steps on 128 other puzzles is descriptive, and so is everything else. No number is read before all parts of a notebook have ended."
)


# ---------------------------------------------------------------------------------------------------- our networks

def puzzles(sets: dict, device, count: int | None = None) -> dict:
    from . import sudoku

    return {name: sudoku.make_puzzles(seed, count or n, device, low, high) for name, (seed, low, high, n) in sets.items()}


def tensors(sets: dict, device) -> dict:
    import torch

    return {name: tuple(torch.from_numpy(a).to(device).long() for a in v[:2]) for name, v in sets.items()}


def scores(nets, sets: dict, ticks: int) -> list:
    """One {"blank", "next", "loudness", "oldDigits"} per network: means over the sets."""
    from . import sudoku

    found = [sudoku.change(nets, *arrays, before=ticks, after=ticks) for arrays in sets.values()]
    pick = {"blank": lambda f, i: float(f["solved"]["blank"][i].mean()), "next": lambda f, i: float(f["solved"]["used"][i].mean()),
            "loudness": lambda f, i: f["loudness"][i], "oldDigits": lambda f, i: f["oldDigits"][i]}
    return [{k: float(np.mean([get(f, i) for f in found])) for k, get in pick.items()} for i in range(len(nets.seeds))]


def boards(part: str, folder: Path, output: Path, device=None, count: int | None = None, steps: int = STEPS, batch: int = BATCH, ticks: int = 128,
           pool: int | None = None) -> dict:
    """Ten networks side by side, both arms. Saves the weights of each arm. Prints progress only."""
    import torch

    from . import sudoku

    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    path = Path(folder) / part / "model-final.pt"
    saved, digest = torch.load(path, map_location="cpu", weights_only=True), heldout.sha256_file(path)
    raw, small = puzzles(SETS, device, count), puzzles(SMALL_SETS, device, count)
    large, course = tensors(raw, device), tensors(small, device)
    training = tensors({"pool": sudoku.make_puzzles(sudoku.POOL_SEED, pool or sudoku.POOL_SIZE, device)}, device)["pool"]
    Path(output).mkdir(parents=True)

    def fresh():
        c = saved["config"]
        nets = sudoku.Networks(saved["seeds"], c["channels"], c["pool"], c["input_gain"], c["leak"])
        nets.load_state_dict(saved["state_dict"])
        return nets.to(device)

    entries = [{"seed": int(s), "board": part.split("-")[0], "before": b, "arms": {}} for s, b in zip(saved["seeds"], scores(fresh(), large, ticks))]
    files = {}
    for arm in ARMS:
        nets, along, log, begin = fresh(), {}, [], time.monotonic()
        nets.seeds = [STREAM * 10 ** 8 + s for s in nets.seeds]  # new draws, the same in both arms

        def watch(step):
            print(f"{step + ARMS.index(arm) * steps} steps", flush=True)  # the notebook shows lines of this form
            if step in COURSE:
                along[step] = scores(nets, course, ticks)

        tick = torch.compile(nets.tick, dynamic=False) if device.type == "cuda" else None
        result = sudoku.fit(nets, USED if arm == "asked" else 0.0, steps, RATE, training, course, log.append, batch, eval_every=min(COURSE), save=watch, tick=tick)
        after = scores(nets, large, ticks)
        torch.save({"config": nets.config(), "arm": arm, "part": part, "seeds": saved["seeds"], "steps": result["steps"], "state_dict": {k: v.cpu() for k, v in nets.state_dict().items()}}, Path(output) / f"{arm}.pt")
        files[f"{arm}.pt"] = heldout.sha256_file(Path(output) / f"{arm}.pt")
        for i, e in enumerate(entries):
            e["arms"][arm] = {"status": result["status"] if result["finite"][i] else "diverged", "steps": result["steps"], "after": after[i], "course": {str(k): v[i] for k, v in along.items()},
                              "losses": [round(r["loss"][i], 5) for r in log if r["kind"] == "train"]}
        entries[0].setdefault("seconds", {})[arm] = round(time.monotonic() - begin, 1)
    result = {"kind": "boards", "part": part, "rule": DECISION_RULE, "entries": entries, "modelSha256": digest, "files": files,
              "sets": {n: sudoku.fingerprint(*v) for n, v in {**raw, **small}.items()}, "countOverride": count, "steps": steps, "batch": batch, "ticks": ticks,
              "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    (Path(output) / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    return result


# ------------------------------------------------------------------------------------------------ published networks

def again(call, tries: int = 4):
    """A download that failed once is tried again: one of 14 parts of an earlier check was lost to that."""
    for k in range(tries):
        try:
            return call()
        except (OSError, http.client.HTTPException):
            if k == tries - 1:
                raise
            time.sleep(5 * 3 ** k)


def blocks(cache: Path) -> bytes:
    """64 pieces of the public training file (0.7 GB) of extreme sudokus, 12,000 bytes each."""
    path = Path(cache) / "train-blocks.bin"
    if not path.exists():
        repository, version, _, _ = published.PUZZLES["sudoku"]

        def piece(k):
            begin = k * (TRAIN_SIZE // BLOCKS)
            wanted = urllib.request.Request(f"{published.HUB}{repository}/resolve/{version}/train.csv", headers={"Range": f"bytes={begin}-{begin + LENGTH - 1}"})
            with urllib.request.urlopen(wanted, timeout=60) as source:
                if source.status != 206:
                    raise ValueError("the server sends the whole file")
                return source.read()

        data = b"".join(again(lambda k=k: piece(k)) for k in range(BLOCKS))
        Path(cache).mkdir(parents=True, exist_ok=True)
        if heldout.sha256_bytes(data) == BLOCKS_SHA256:
            path.write_bytes(data)
    else:
        data = path.read_bytes()
    if heldout.sha256_bytes(data) != BLOCKS_SHA256:
        raise ValueError("not the training puzzles whose hash is recorded")
    return data


def training_puzzles(data: bytes) -> tuple:
    """(boards, solutions), digits row by row with 0 for an empty cell: the whole lines of every piece."""
    rows = [line.split(",") for k in range(BLOCKS) for line in data[k * LENGTH:(k + 1) * LENGTH].decode().split("\n")[1:-1]]
    digits = lambda k: np.array([[int(c) for c in r[k].replace(".", "0")] for r in rows], dtype=np.int64)
    return digits(1), digits(2)


def test_puzzles(path: Path, count: int, seed: int) -> tuple:
    """(boards, solutions) as token numbers, drawn from the public test file as in the study of published networks, with another seed."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()[1:]
    pick = published.SKIP_LINES + np.random.default_rng(seed).choice(len(lines) - published.SKIP_LINES, count, replace=False)
    rows = [lines[i].split(",") for i in pick]
    digits = lambda k: np.array([[int(c) + 1 for c in r[k].replace(".", "0")] for r in rows], dtype=np.uint8)
    return digits(1), digits(2)


class Stream:
    """Symmetric copies of the training puzzles as token numbers, in an order that depends on nothing but the seed."""

    def __init__(self, arrays: tuple, device, chunk: int = 4096):
        import torch

        from . import sudoku

        row_major = torch.as_tensor(sudoku.ROW * 9 + sudoku.COLUMN)  # `sudoku` counts the cells box by box
        self.back, self.source = torch.as_tensor(sudoku.PLACE).flatten(), tuple(torch.from_numpy(a)[:, row_major] for a in arrays)
        self.generator, self.device, self.chunk, self.used = torch.Generator().manual_seed(SOLVER_STREAM), device, chunk, 0
        self.ready = None

    def take(self, count: int) -> tuple:
        import torch

        from . import sudoku

        while self.ready is None or len(self.ready[0]) < count:
            u = torch.rand(self.chunk, 35, generator=self.generator)
            pick = (u[:, 34] * len(self.source[0])).long().clamp(max=len(self.source[0]) - 1)
            new = tuple(v[:, self.back].to(self.device) + 1 for v in sudoku.copies(self.source[0][pick], self.source[1][pick], u[:, :34]))
            self.ready = new if self.ready is None else tuple(torch.cat(p) for p in zip(self.ready, new))
        out, self.ready = tuple(v[:count] for v in self.ready), tuple(v[count:] for v in self.ready)
        self.used += count
        return out


def stablemax_loss(logits, labels):
    """The authors' loss: cross entropy with s(x) = x + 1 above zero and 1 / (1 - x) below it in place of the exponential. One mean per puzzle."""
    import torch

    x = logits.double()
    s = torch.where(x < 0, 1 / (1 - x + 1e-30), x + 1)
    return -torch.log(s / s.sum(-1, keepdim=True)).gather(-1, labels[..., None]).squeeze(-1).mean(-1)


def supervised(net, state: tuple, sound) -> tuple:
    """One supervised step as `Recursive.step`, with the authors' gradients: the TRM through its last cycle, the HRM through the last update of each state."""
    import torch

    z_h, z_l = state
    total, whole = net.shape.h_cycles * net.shape.l_cycles, net.modules["H_level"] is net.modules["L_level"]
    first = (net.shape.h_cycles - 1) * net.shape.l_cycles if whole else total - 1  # the first update that gets a gradient
    done = 0
    for h in range(net.shape.h_cycles):
        for _ in range(net.shape.l_cycles):
            with torch.set_grad_enabled(torch.is_grad_enabled() and done >= first):
                z_l = net.level("L_level", z_l + z_h + sound)
            done += 1
        with torch.set_grad_enabled(torch.is_grad_enabled() and h == net.shape.h_cycles - 1):
            z_h = net.level("H_level", z_h + z_l)
    return z_h, z_l


def clean(weights: dict, device) -> dict:
    """The tensors of a checkpoint under short names, in full precision."""
    import torch

    return {k.removeprefix("_orig_mod.").removeprefix("model.").removeprefix("inner."): v.detach().to(device=device, dtype=torch.float32, copy=True) for k, v in weights.items()}


FIXED = ("H_init", "L_init", "puzzle_emb.weights")  # the authors never train the first two; the last has an optimizer of its own


def build(weights: dict, name: str, device, dtype):
    from .recursive import Recursive, Shape

    return Recursive(weights, Shape(*next(v for k, v in published.CYCLES.items() if name.startswith(k))), 81, device, dtype)


def solve(weights: dict, name: str, arrays: tuple, device, dtype, chunk: int = 256) -> dict:
    """{"blank", "next"}: which new puzzles are solved after 16 steps; the new puzzle of puzzle i is puzzle i + 1."""
    import torch

    x, y = (torch.from_numpy(v).to(device).long() for v in arrays)
    net, out = build(weights, name, device, dtype), {"blank": [], "next": []}
    with torch.no_grad():
        for b in range(0, len(x), chunk):
            s, state = slice(b, b + chunk), net.blank(len(x[b:b + chunk]))
            for key, board, target in (("blank", x[s], y[s]), ("next", x.roll(-1, 0)[s], y.roll(-1, 0)[s])):
                sound = net.embed(board)
                for _ in range(published.STEPS):
                    state = net.step(state, sound)
                out[key].append((net.answer(state) == target).all(1).cpu())
    out = {k: torch.cat(v).numpy() for k, v in out.items()}
    return {"blank": np.roll(out["blank"], -1), "next": out["next"]}


def train(weights: dict, name: str, arm: str, stream: Stream, device, dtype, steps: int, batch: int, watch=None, other=None) -> tuple:
    """1,000 updates of the weights by the authors' recipe. Returns (averaged weights, what happened). `other` makes something else of the
    used states, for the puzzles that start from them (nglattice.noise); the check itself does not use it."""
    import torch
    import torch.nn.functional as F

    kind, rng = name.split("-")[0], torch.Generator().manual_seed(SOLVER_STREAM + 1)
    rate = RATES[kind][0] * math.sqrt(SOLVER_BATCH / RATES[kind][1])
    w = clean(weights, device)
    learned = {k: v.requires_grad_() for k, v in w.items() if k not in FIXED}
    average = {k: v.detach().clone() for k, v in w.items()}
    optimizer = torch.optim.AdamW(learned.values(), lr=rate, betas=BETAS, weight_decay=DECAY)
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16, init_scale=2.0 ** 12)
    halted, age = torch.ones(batch, dtype=torch.bool, device=device), torch.zeros(batch, dtype=torch.long, device=device)
    x, y = (torch.zeros(batch, 81, dtype=torch.long, device=device) for _ in range(2))
    state, counts, losses = None, {"new": 0, "used": 0, "skipped": 0}, []
    for step in range(1, steps + 1):
        net = build(w, name, device, dtype)  # the weights in half precision, with gradients back to full precision
        first = net.blank(batch)
        where = halted.nonzero().flatten()
        if len(where):
            x[where], y[where] = stream.take(len(where))
        coins = torch.rand(batch, 3, generator=rng).to(device)  # used start, exploration, its number of steps: the same draws in both arms
        keep = ~halted if state is None or arm == "on" else ~halted | (coins[:, 0] < USED)
        counts["new"] += len(where)
        counts["used"] += int((keep & halted).sum())
        if other is not None and state is not None:
            state = tuple(torch.where((keep & halted)[:, None, None], n, s) for n, s in zip(other(state), state))
        state = tuple(f.contiguous() for f in first) if state is None else tuple(torch.where(keep[:, None, None], s, f) for s, f in zip(state, first))
        age = torch.where(halted, 0, age) + 1
        sound = net.embed(x)
        z_h, z_l = supervised(net, state, sound)
        logits, q = F.linear(z_h, net.head)[:, net.prefix:], F.linear(z_h[:, 0].float(), w["q_head.weight"], w["q_head.bias"])
        state = (z_h.detach(), z_l.detach())
        with torch.no_grad():
            right, last = (logits.argmax(-1) == y).all(1), age >= published.STEPS
            stop = q[:, 0] > (0 if kind == "trm" else q[:, 1])
            least = (coins[:, 1] < EXPLORE) * (2 + (coins[:, 2] * (published.STEPS - 1)).long())
            halted = (last | stop) & (age >= least)
            if kind == "hrm":  # the value of going on, from the next step
                ahead = F.linear(net.step(state, sound.detach())[0][:, 0].float(), w["q_head.weight"], w["q_head.bias"])
                target = torch.where(last, ahead[:, 0], ahead.amax(1)).sigmoid()
        loss = stablemax_loss(logits, y).sum() + 0.5 * F.binary_cross_entropy_with_logits(q[:, 0], right.float(), reduction="sum")
        if kind == "hrm":
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(q[:, 1], target, reduction="sum")
        loss = loss / batch
        if not torch.isfinite(loss):
            return average, {"status": "diverged", "steps": step, "losses": losses, **counts}
        for group in optimizer.param_groups:
            group["lr"] = rate * min(1.0, step / WARMUP)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        counts["skipped"] += int(scaler.get_scale() < before)
        with torch.no_grad():
            for k, v in learned.items():
                average[k].lerp_(v, 1 - EMA)
        if step % 50 == 0 or step == 1:
            losses.append(round(float(loss.detach()), 5))
        if watch:
            watch(step, average)
        if step % 250 == 0:
            print(f"{step} steps", flush=True)  # the notebook shows lines of this form
    return average, {"status": "completed", "steps": steps, "rate": rate, "losses": losses, **counts}


def solver(name: str, arm: str, output: Path, cache: Path, device=None, count: int | None = None, steps: int = STEPS, batch: int = SOLVER_BATCH, weights: dict | None = None,
           arrays: tuple | None = None) -> dict:
    """One published network, one arm: before, 1,000 steps, after. Saves every puzzle's outcome and the averaged weights. Prints progress only."""
    import torch

    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    started, clock = datetime.now(timezone.utc), time.monotonic()
    task, repository, version, file, digest, _ = published.NETWORKS[name]
    if weights is None:
        weights = published.weights_of(again(lambda: published.fetch(repository, version, file, digest, Path(cache))))
    if arrays is None:
        path = again(lambda: published.fetch(*published.PUZZLES[task], Path(cache)))
        arrays = test_puzzles(path, count or TEST, TEST_SEED), test_puzzles(path, count or SMALL, SMALL_SEED)
    test, small = arrays
    stream, course = Stream(training_puzzles(blocks(cache)), device), {}
    before = solve(clean(weights, device), name, test, device, dtype)

    def watch(step, average):
        if step in COURSE:
            course[str(step)] = {k: float(v.mean()) for k, v in solve(average, name, small, device, dtype).items()}

    trained, result = train(weights, name, arm, stream, device, dtype, steps, batch, watch)
    after = solve(trained, name, test, device, dtype)
    Path(output).mkdir(parents=True)
    np.savez_compressed(Path(output) / "solved.npz", **{f"{w}_{k}": v for w, d in (("before", before), ("after", after)) for k, v in d.items()})
    torch.save({k: v.cpu().to(torch.float32 if k == "q_head.bias" else torch.float16) for k, v in trained.items()}, Path(output) / "weights.pt")
    record = {"kind": "published", "part": f"{name}-{arm}", "network": name, "arm": arm, "rule": DECISION_RULE, **result, "course": course, "batch": batch, "countOverride": count,
              "sets": {"test": heldout.fingerprint(*test), "small": heldout.fingerprint(*small), "training": BLOCKS_SHA256}, "checkpoint": digest,
              "files": {n: heldout.sha256_file(Path(output) / n) for n in ("solved.npz", "weights.pt")}, "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    (Path(output) / "measures.json").write_text(json.dumps(record), encoding="utf-8")
    return record


# ------------------------------------------------------------------------------------------------------ numpy only

above = lambda d, limit: d["mean"] - 2 * d["se"] > limit
below = lambda d, limit: d["mean"] + 2 * d["se"] < limit


def restored(e: dict, arm: str) -> float:
    return (e["arms"][arm]["after"]["next"] - e["before"]["next"]) / (e["before"]["blank"] - e["before"]["next"])


def one_board(entries: list) -> dict:
    """The twenty networks of one board size."""
    if sorted(e["seed"] for e in entries) != list(SEEDS) or any(a not in e["arms"] or e["arms"][a]["status"] != "completed" for e in entries for a in ARMS):
        return {"verdict": "incomplete", "networks": len(entries)}
    after = lambda e, arm, k: e["arms"][arm]["after"][k]
    share, control = (describe([restored(e, a) for e in entries]) for a in ("asked", "on"))
    more, price = (describe([after(e, "asked", k) - after(e, "on", k) for e in entries]) for k in ("next", "blank"))
    able = sum(after(e, "asked", "blank") >= ABLE for e in entries)
    word = "cannot-solve" if able < MIN_ABLE else "repairs" if above(share, HALF) else "helps" if above(more, 0) else "not-shown"
    table = {"before": {k: describe([e["before"][k] for e in entries]) for k in KEYS}, **{a: {k: describe([after(e, a, k) for e in entries]) for k in KEYS} for a in ARMS}}
    course = {a: {s: {k: describe([e["arms"][a]["course"][s][k] for e in entries]) for k in KEYS} for s in entries[0]["arms"][a]["course"]} for a in ARMS}
    return {"verdict": word, "restored": share, "moreThanOn": more, "able": able, "control": {"verdict": "stays" if below(control, STILL) else "moves" if above(control, STILL) else "unclear", "restored": control},
            "price": {"verdict": "costs" if below(price, 0) else "no-cost-shown", "difference": price}, "table": table, "course": course}


def interval(before: dict, after: np.ndarray, seed: int = 0) -> dict:
    """Restored share with a 95% interval from resampled puzzles."""
    blank, used, now = (np.asarray(v, dtype=float) for v in (before["blank"], before["next"], after))
    share = lambda b, u, t: (t - u) / (b - u)
    rng, n, values = np.random.default_rng(seed), len(blank), []
    for _ in range(RESAMPLES // 1000):
        pick = rng.integers(0, n, (1000, n))
        values.append(share(*(v[pick].mean(1) for v in (blank, used, now))))
    low, high = np.percentile(np.concatenate(values), (2.5, 97.5))
    return {"share": float(share(blank.mean(), used.mean(), now.mean())), "low": float(low), "high": float(high)}


def one_solver(runs: dict) -> dict:
    """`runs` is {arm: (record, {"before": {...}, "after": {...}})}. Both arms measure the network before training; the share uses the measurement of its own arm."""
    if set(runs) != set(ARMS) or any(r["status"] != "completed" for r, _ in runs.values()):
        return {"verdict": "incomplete"}
    (_, asked), (_, on) = runs["asked"], runs["on"]
    mean = lambda v: float(np.mean(v))
    share, control = interval(asked["before"], asked["after"]["next"]), interval(on["before"], on["after"]["next"])
    more, price = (published.paired(asked["after"][k], on["after"][k]) for k in ("next", "blank"))
    word = ("cannot-solve" if mean(asked["after"]["blank"]) < mean(asked["before"]["blank"]) / 2 else "repairs" if share["low"] > HALF else "helps" if above(more, 0) else "not-shown")
    return {"verdict": word, "restored": share, "moreThanOn": more, "control": {"verdict": "stays" if control["high"] < STILL else "moves" if control["low"] > STILL else "unclear", "restored": control},
            "price": {"verdict": "costs" if below(price, 0) else "no-cost-shown", "difference": price},
            "scores": {"before": {k: mean(v) for k, v in asked["before"].items()}, **{a: {k: mean(v) for k, v in runs[a][1]["after"].items()} for a in ARMS}},
            "beforeAgrees": all(mean(asked["before"][k] == on["before"][k]) > 0.99 for k in ("blank", "next")),
            "course": {a: runs[a][0]["course"] for a in ARMS}, "puzzles": {a: {k: runs[a][0][k] for k in ("new", "used", "skipped")} for a in ARMS}}


def overall(words: list) -> str:
    return ("incomplete" if "incomplete" in words else "repairs-elsewhere" if all(w == "repairs" for w in words) else "some" if "repairs" in words else "helps-elsewhere" if "helps" in words else "not-shown")


def decide(folder: Path) -> dict:
    entries, runs, seen, prints = {b: [] for b in BOARDS}, {n: {} for n in SOLVERS}, set(), {}
    for path in sorted(Path(folder).rglob("measures.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r["rule"] != DECISION_RULE or r["part"] in seen or prints.setdefault(r["kind"], r["sets"]) != r["sets"]:
            raise ValueError(f"{path}: another rule, other puzzles, or a part twice")
        seen.add(r["part"])
        if r["kind"] == "boards":
            for e in r["entries"]:
                entries[e["board"]].append(e)
        else:
            if heldout.sha256_file(path.parent / "solved.npz") != r["files"]["solved.npz"]:
                raise ValueError(f"{path.parent}: the outcomes are not those of the record")
            with np.load(path.parent / "solved.npz") as z:
                solved = {w: {k: z[f"{w}_{k}"] for k in ("blank", "next")} for w in ("before", "after")}
            runs[r["network"]][r["arm"]] = (r, solved)
    solvers = {n: one_solver(v) for n, v in runs.items()}
    return {"rule": DECISION_RULE, "boards": {b: one_board(e) for b, e in entries.items()}, "published": {"verdict": overall([s["verdict"] for s in solvers.values()]), "networks": solvers}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("boards")
    p.add_argument("--approved-t4", action="store_true", required=True)
    p.add_argument("--part", choices=PARTS, required=True)
    p.add_argument("--networks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("published")
    p.add_argument("--approved-t4", action="store_true", required=True)
    p.add_argument("--network", choices=SOLVERS, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("/tmp/downloads"))
    commands.add_parser("decide").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "boards":
        boards(args.part, args.networks, args.output)
    elif args.command == "published":
        solver(args.network, args.arm, args.output, args.cache)
    else:
        result = decide(args.folder)
        (args.folder / "verdict.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        word = lambda r: {"asked": r["verdict"], "on": r.get("control", {}).get("verdict"), "price": r.get("price", {}).get("verdict")}
        print(json.dumps({**{b: word(r) for b, r in result["boards"].items()}, "published": result["published"]["verdict"], **{n: word(r) for n, r in result["published"]["networks"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
