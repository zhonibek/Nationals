"""Can a network notice by itself that it has missed the problem? Evaluation only.

    python -m nglattice.selfcheck lattices  --approved-t4 --packets <the reading check's packets> --output <dir>/lattices
    python -m nglattice.selfcheck own       --approved-t4 --networks <cell-*, quarter-* and sixteenth-* of the sudoku studies> --output <dir>/own
    python -m nglattice.selfcheck published --approved-t4 --network <name> --output <dir>/published/<name>       # needs internet, as nglattice.published
    python -m nglattice.selfcheck decide <dir>                                                          # writes selfcheck.json into it

Problems follow one another at irregular times and nobody tells the network. A small loop around it looks at the answer at every step. If the
answer has contradicted the present input for a while, the loop clears the state. Nothing is trained, and no solution is needed. The rule was
fixed after a look at saved answers and before any of these runs (README, "Can a network notice by itself?"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import io
import json
import platform
import statistics
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, published, reading, silence, tasks
from .tuning import describe

PROBLEMS, WINDOW = 8, 14
PATIENCE = {"lattices": 64, "own": 64, "published": 8}  # 2T ticks of our networks; half of the 16 steps that the published ones get
STREAMS = {"lattices": 64, "own": 64, "maze": 24, "sudoku": 64}
CHUNK = {"maze": 8, "sudoku": 64}  # streams of the published networks that run side by side
MODES = {"lattices": ("never", "told", "input", "rules"), "own": ("never", "told", "input", "rules"), "published": ("never", "told", "input")}
MAZES = {"in": (8_500_141, 5, 2, 24, 256), "long": (8_500_142, 5, 25, 48, 256)}
SUDOKUS = {"easier": (8_600_041, 1, 8, 256), "harder": (8_600_042, 9, 16, 256)}
SEED = 8_600_043  # the order of our problems and the times of the changes
DRAW = {"maze": 996, "sudoku": 4096}  # drawn from the public files as in the check of the published networks: all mazes but the four of its look
OWN_ARMS = ("cell", "quarter", "sixteenth")
MIN_LOSS, MIN_LOSING, HALF, HARM, RESAMPLES = 0.1, 10, 0.5, 0.05, 10_000
DECISION_RULE = (
    "Can a network notice by itself? (predeclared 2026-12-28, after a look at saved answers.) Trained networks only, fresh problems. A network solves "
    "eight problems in a row. The time of each is drawn at random between 3b and 4b steps, with b = 64 ticks for our networks and 8 supervised "
    "steps for the published ones, and nobody tells the network when a problem changes. An answer is scored at the last step of its problem; the "
    "answers of our networks are averaged over at most 14 ticks. Around the network runs a loop that never sees a solution. It compares the "
    "answer with the present input at every step and clears the state once they have contradicted each other at b steps in a row, and after that at "
    "2b in a row as long as no answer agrees with the input. never: the state is never cleared. told: it is cleared at every change; a loop that "
    "compares each input with the one before gets this for nothing, so told is the ceiling. input: the loop asks only whether the answer "
    "contradicts the input, that is, a printed digit is not shown, a wall is marked as route, or the start or the goal is not marked. rules: it "
    "also asks whether the answer breaks the rules of the puzzle (a digit twice in a row, column or box; a marked cell of the route without "
    "exactly two marked neighbours, or an end without exactly one). In our puzzles an answer that breaks neither is the solution, so rules cannot "
    "miss a wrong answer, and tests only the timing of the loop. Scores are over problems 2 to 8. Regained share = (score with the loop - never) / "
    "(told - never), for networks with told - never of at least 0.1. Question 1 (primary), the published networks within 0.1 of their reported "
    "score (told): a network notices if the 95% interval of its regained share with input, from 10,000 resamplings of the streams, is above one "
    "half, does-not-notice if it is below, unclear otherwise; over the networks that lose: they-notice if at least three quarters notice, "
    "they-do-not if at most one quarter does, mixed otherwise. Question 2 (primary), our lattices, the LayerNorm networks trained on T4s that were "
    "not in the look of the reading check: notice if the mean regained share with input minus 2 s.e. over networks is above one half, "
    "do-not-notice if plus 2 s.e. it is below, unclear otherwise, too-few with fewer than 10 losing networks. Question 3, our sudoku networks with "
    "a board one quarter and one sixteenth as large, each arm by the words of question 2. Question 4, harm: every network of any kind whose score "
    "with the loop is below never by more than 0.05 beyond 2 s.e. over streams is named. rules by the same words, the number of clearings and "
    "their delay are descriptive."
)


# ------------------------------------------------------------------------------------------------------------ the loop

def ends(streams: int, base: int, seed: int = SEED) -> np.ndarray:
    """(streams, problems): the last step of every problem, counted from 1."""
    return np.random.default_rng(seed).integers(3 * base, 4 * base + 1, (streams, PROBLEMS)).cumsum(1)


class Loop:
    """Counts contradictions in a row for every stream; `look` returns the streams whose state is to be cleared now."""

    def __init__(self, count: int, base: int, device=None):
        import torch

        self.base, self.torch = base, torch
        self.row, self.patience = torch.zeros(count, dtype=torch.long, device=device), torch.full((count,), base, dtype=torch.long, device=device)

    def look(self, contradicts):
        where = self.torch.where
        self.row = where(contradicts, self.row + 1, 0)
        self.patience = where(contradicts, self.patience, self.base)
        clear = self.row >= self.patience
        self.row, self.patience = where(clear, 0, self.row), where(clear, 2 * self.base, self.patience)
        return clear


def live(modes, last: np.ndarray, base: int, blank, tick, emit, read, boards, sounds, contradicts, right, device, window: int = WINDOW) -> dict:
    """Run every mode on the same streams side by side.

    `blank(n)` is the starting state of n networks, a tuple of tensors with the network first; `tick(state, sound)` is one step; `emit(state)` what is
    averaged over at most `window` steps and `read` its answer. `boards` and `sounds` are (streams, problems, ...). `contradicts[mode](answer, board)` and
    `right(answer, stream, problem)` give one truth value per row.
    """
    import torch

    streams, count = len(last), len(modes) * len(last)
    begins = np.concatenate([np.zeros((streams, 1), int), last[:, :-1]], 1)
    place = np.stack([(last < t).sum(1).clip(max=PROBLEMS - 1) for t in range(1, last.max() + 1)])  # which problem is shown at step t
    rows, all_streams = torch.arange(count, device=device), torch.arange(streams, device=device).repeat(len(modes))
    part = lambda mode: slice(modes.index(mode) * streams, (modes.index(mode) + 1) * streams)
    loops = {m: Loop(streams, base, device) for m in modes if m in contradicts}
    start = state = blank(count)
    spread = lambda mask, v: mask.view(-1, *[1] * (v.dim() - 1))
    history, valid = None, torch.zeros(window, count, dtype=torch.bool, device=device)
    solved, clears, first = (np.zeros((len(modes), streams, PROBLEMS), t) for t in (bool, int, int))
    log = []
    for t in range(1, last.max() + 1):
        now = place[t - 1]
        if t == 1 or (now != place[t - 2]).any():
            index = torch.from_numpy(now).to(device).repeat(len(modes))
            sound, board = sounds[all_streams, index], boards[all_streams, index]
            if t > 1 and "told" in modes:
                fresh = torch.zeros(count, dtype=torch.bool, device=device)
                fresh[part("told")] = torch.from_numpy(now != place[t - 2]).to(device)
                state = tuple(torch.where(spread(fresh, v), s, v) for v, s in zip(state, start))
                valid = valid & ~fresh
        state = tick(state, sound)
        out = emit(state)
        if history is None:
            history = out.new_zeros((window, *out.shape))
        slot = t % window
        history[slot], valid[slot] = out, True
        weight = valid.view(window, count, *[1] * (out.dim() - 1))
        answer = read((history * weight).sum(0) / weight.sum(0) if window > 1 else out)
        done = np.nonzero((last == t).any(1))[0]
        if len(done):
            s = torch.from_numpy(np.concatenate([done + k * streams for k in range(len(modes))])).to(device)
            q = np.tile(now[done], len(modes))
            hit = right(answer[s], torch.from_numpy(np.tile(done, len(modes))).to(device), torch.from_numpy(q).to(device)).cpu().numpy().reshape(len(modes), -1)
            solved[:, done, now[done]] = hit
        clear = torch.zeros(count, dtype=torch.bool, device=device)
        for m, loop in loops.items():
            clear[part(m)] = loop.look(contradicts[m](answer[part(m)], board[part(m)]))
        state = tuple(torch.where(spread(clear, v), s, v) for v, s in zip(state, start))
        valid = valid & ~clear
        log.append(clear)
    for t, clear in enumerate(torch.stack(log).cpu().numpy().reshape(len(log), len(modes), streams), 1):
        m, s = np.nonzero(clear & (t <= last[:, -1]))
        p = place[t - 1][s]
        clears[m, s, p] += 1
        new = first[m, s, p] == 0
        first[m[new], s[new], p[new]] = t - begins[s, p][new]
    return {"solved": solved, "clears": clears, "first": first}


# ---------------------------------------------------------------------------------------------- what an answer may not be

def maze_input(answer, maze):
    """answer (n, H, W) booleans, maze (n, 3, H, W): a wall is marked, or the start or the goal is not."""
    return ((answer & (maze[:, 0] < 0.5)) | ((maze[:, 1] + maze[:, 2] > 0.5) & ~answer)).flatten(1).any(1)


def maze_rules(answer, maze):
    import torch.nn.functional as F

    a = F.pad(answer.float(), (1, 1, 1, 1))
    near = a[:, :-2, 1:-1] + a[:, 2:, 1:-1] + a[:, 1:-1, :-2] + a[:, 1:-1, 2:]
    wanted = 2.0 - (maze[:, 1] + maze[:, 2] > 0.5).float()
    return maze_input(answer, maze) | (answer & (near != wanted)).flatten(1).any(1)


def sudoku_input(answer, board):
    """answer (n, 81) digits, board with 0 for an empty cell."""
    return ((answer != board) & (board > 0)).any(1)


def sudoku_rules(answer, board):
    import torch
    import torch.nn.functional as F

    from .sudoku import UNITS

    units = torch.from_numpy(UNITS).to(answer.device).float()
    counts = torch.einsum("uc,ncd->nud", units, F.one_hot(answer - 1, 9).float())
    return sudoku_input(answer, board) | (counts != 1).flatten(1).any(1)


def tokens_input(task: str):
    """The same question for the published networks, in their own tokens: mazes # 1, open 2, S 3, G 4; sudokus empty 1, digits from 2."""
    if task == "sudoku":
        return lambda answer, board: ((answer != board) & (board > 1)).any(1)
    return lambda answer, board: (((answer != board) & (board != 2)) | ((board == 2) & ((answer == 1) | (answer == 3) | (answer == 4)))).any(1)


# --------------------------------------------------------------------------------------------------------- GPU side

def shuffled(parts: list, streams: int) -> list:
    """Arrays of the same problems, joined over the sets, mixed with a fixed seed and laid out as (streams, problems, ...)."""
    joined = [np.concatenate(v) for v in zip(*parts)]
    order = np.random.default_rng(SEED).permutation(len(joined[0]))[:streams * PROBLEMS]
    return [v[order].reshape(streams, PROBLEMS, *v.shape[1:]) for v in joined]


def mazes(count: int | None = None) -> list:
    return [tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2] for seed, cells, low, high, n in MAZES.values()]


def sudokus(count: int | None = None, device="cpu") -> list:
    from . import sudoku

    return [sudoku.make_puzzles(seed, count or n, device, low, high)[:2] for seed, low, high, n in SUDOKUS.values()]


def one_lattice(model, x: np.ndarray, y: np.ndarray, device, base: int = PATIENCE["lattices"], last: np.ndarray | None = None) -> dict:
    import torch

    boards, target, depth = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device) > 0.5, model.config.depth
    model.eval()
    with torch.no_grad():
        encoded = model.encode(boards.flatten(0, 1)).unflatten(0, boards.shape[:2])
        channels, size = encoded.shape[2], boards.shape[-2:]

        def blank(n):
            h = encoded.new_zeros(n, channels, depth, *size)
            return (h,) if model.astro is None else (h, model.astro.init_state(h))

        def tick(state, sound):
            inject = torch.cat([sound.unsqueeze(2), sound.new_zeros(len(sound), channels, depth - 1, *size)], 2)
            h, regulator = model.tick(state[0], inject, state[1] if len(state) > 1 else None)
            return (h,) if regulator is None else (h, regulator)

        return live(MODES["lattices"], ends(len(x), base) if last is None else last, base, blank, tick, lambda s: torch.sigmoid(model.readout(s[0][:, :, -1])[:, 0]), lambda v: v > 0.5, boards, encoded,
                    {"input": maze_input, "rules": maze_rules}, lambda a, s, p: (a == target[s, p]).flatten(1).all(1), device)


def one_sudoku(net, x: np.ndarray, y: np.ndarray, device, base: int = PATIENCE["own"], last: np.ndarray | None = None) -> dict:
    """`net` is a sudoku.Networks of a single network."""
    import torch

    boards, target = (torch.from_numpy(v.astype(np.int64)).to(device) for v in (x, y))
    with torch.no_grad():
        encoded = net.encode(boards.flatten(0, 1)[None])[0].unflatten(0, boards.shape[:2])
        return live(MODES["own"], ends(len(x), base) if last is None else last, base, lambda n: (net.blank(n)[0],), lambda state, sound: (net.tick(state[0][None], sound[None])[0],),
                    lambda state: net.read(state[0][None])[0].softmax(-1), lambda v: v.argmax(-1) + 1, boards, encoded, {"input": sudoku_input, "rules": sudoku_rules},
                    lambda a, s, p: (a == target[s, p]).all(1), device)


def one_published(net, task: str, x: np.ndarray, y: np.ndarray, base: int = PATIENCE["published"], chunk: int | None = None) -> dict:
    import torch

    parts, last = [], ends(len(x), base)
    with torch.no_grad():
        for b in range(0, len(x), chunk or CHUNK[task]):
            s = slice(b, b + (chunk or CHUNK[task]))
            boards, target = (torch.from_numpy(v[s].astype(np.int64)).to(net.device) for v in (x, y))
            encoded = net.embed(boards.flatten(0, 1)).unflatten(0, boards.shape[:2])
            parts.append(live(MODES["published"], last[s], base, net.blank, net.step, net.answer, lambda v: v, boards, encoded, {"input": tokens_input(task)},
                              lambda a, i, p: (a == target[i, p]).all(1), net.device, window=1))
    return {k: np.concatenate([p[k] for p in parts], 1) for k in parts[0]}


def fresh_published(task: str, path: Path, count: int) -> tuple:
    """Problems of the public file that no earlier check of the published networks has used, in the order in which they are drawn."""
    boards, solutions = published.puzzles(task, path, DRAW[task])
    used = {row.tobytes() for row in published.puzzles(task, path, published.COUNT[task])[0]}
    free = [i for i, row in enumerate(boards) if row.tobytes() not in used][:count]
    if len(free) < count:
        raise ValueError(f"only {len(free)} fresh problems")
    return boards[free], solutions[free]


def session(device) -> tuple:
    import torch

    gpu = heldout.require_t4() if device is None else str(device)
    return torch.device("cuda") if device is None else torch.device(device), {
        "gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(), "numpy": np.__version__}


def save(output: Path, kind: str, networks: list, records: list, problems: str, clock: float, started, runtime: dict, **extra) -> dict:
    """The outcome of every problem in one file, one row per network; the scores are counted by `decide`."""
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "outcomes.npz", **{k: np.stack([r[k] for r in records]) for k in ("solved", "clears", "first")})
    record = {"rule": DECISION_RULE, "kind": kind, "modes": MODES[kind], "networks": networks, "problems": problems, "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1),
              "runtime": runtime, "files": {"outcomes.npz": heldout.sha256_file(output / "outcomes.npz")}, **extra}
    (output / "record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(kind, len(networks), "networks", record["seconds"], "s", flush=True)
    return record


def lattices(folder: Path, output: Path, device=None, count: int | None = None, streams: int = STREAMS["lattices"], limit: int | None = None) -> dict:
    device, runtime = session(device)
    started, clock, networks, records = datetime.now(timezone.utc), time.monotonic(), [], []
    x, y = shuffled(mazes(count), streams)
    with tempfile.TemporaryDirectory() as scratch:
        for data in silence.packets(folder).values():
            with zipfile.ZipFile(io.BytesIO(data)) as bundle:
                bundle.extractall(scratch, [n for n in bundle.namelist() if n.startswith("models/") and ".." not in n.split("/")])
        for run_dir in sorted(p.parent for p in Path(scratch).glob("models/*/run-*/run.json")):
            record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            if reading.group_of(run_dir.parent.name, record["variant"], float(record["args"].get("progressive") or 0)) != "layernorm" or len(networks) == limit:
                continue
            model, record, digest = heldout.load_model(run_dir, device)
            records.append(one_lattice(model, x, y, device))
            networks.append({"study": run_dir.parent.name, "run": run_dir.name, "seed": record["seed"], "modelSha256": digest})
            if len(networks) % 10 == 0:
                print(len(networks), "lattices", flush=True)
    return save(output, "lattices", networks, records, heldout.fingerprint(x, y), clock, started, runtime, countOverride=count)


def own(folder: Path, output: Path, device=None, count: int | None = None, streams: int = STREAMS["own"]) -> dict:
    import torch

    from . import sudoku

    device, runtime = session(device)
    started, clock, networks, records = datetime.now(timezone.utc), time.monotonic(), [], []
    x, y = shuffled(sudokus(count, device), streams)
    for path in sorted(p for arm in OWN_ARMS for p in Path(folder).glob(f"{arm}-*/run.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["status"] != "completed" or heldout.sha256_file(path.parent / "model-final.pt") != record["files"]["model-final.pt"]:
            raise ValueError(f"{path.parent}: not a completed part, or not the recorded checkpoint")
        saved = torch.load(path.parent / "model-final.pt", map_location="cpu", weights_only=True)
        c = saved["config"]
        nets = sudoku.Networks(saved["seeds"], c["channels"], c["pool"], c["input_gain"], c["leak"])
        nets.load_state_dict(saved["state_dict"])
        nets = nets.to(device).eval()
        for i, seed in enumerate(saved["seeds"]):
            records.append(one_sudoku(nets.one(i), x, y, device))
            networks.append({"arm": record["arm"], "seed": seed, "part": path.parent.name, "modelSha256": record["files"]["model-final.pt"]})
        print(path.parent.name, flush=True)
    return save(output, "own", networks, records, heldout.fingerprint(x, y), clock, started, runtime, countOverride=count)


def run_published(name: str, output: Path, cache: Path, device=None, streams: int | None = None) -> dict:
    import torch

    from .recursive import Recursive, Shape

    device, runtime = session(device)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    task, repository, version, file, digest, reported = published.NETWORKS[name]
    streams = streams or STREAMS[task]
    boards, solutions = fresh_published(task, published.fetch(*published.PUZZLES[task], cache), streams * PROBLEMS)
    weights = published.weights_of(published.fetch(repository, version, file, digest, cache))
    net = Recursive(weights, Shape(*next(v for k, v in published.CYCLES.items() if name.startswith(k))), boards.shape[1], device, torch.float16 if device.type == "cuda" else torch.float32)
    x, y = (v.reshape(streams, PROBLEMS, -1) for v in (boards, solutions))
    return save(output, "published", [{"network": name, "task": task, "sha256": digest, "reported": reported}], [one_published(net, task, x, y)], heldout.fingerprint(x, y), clock, started, runtime)


# ------------------------------------------------------------------------------------------------------ numpy only

def scores(solved: np.ndarray, modes) -> dict:
    """Problems 2 to 8; the first one starts from a blank state in every mode."""
    return {m: float(solved[k, :, 1:].mean()) for k, m in enumerate(modes)}


def regained(score: dict, mode: str) -> float:
    return (score[mode] - score["never"]) / (score["told"] - score["never"])


def interval(solved: np.ndarray, modes, mode: str, seed: int = 0) -> dict:
    """95% interval of the regained share from resampled streams."""
    per = {m: solved[modes.index(m), :, 1:].mean(1) for m in ("never", "told", mode)}
    rng, n, out = np.random.default_rng(seed), solved.shape[1], []
    for _ in range(RESAMPLES // 1000):
        pick = rng.integers(0, n, (1000, n))
        a, b, c = (per[m][pick].mean(1) for m in ("never", "told", mode))
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append(np.where(b > a, (c - a) / (b - a), np.nan))
    low, high = np.nanpercentile(np.concatenate(out), (2.5, 97.5))
    return {"low": float(low), "high": float(high)}


def harmed(solved: np.ndarray, modes) -> list:
    """The loops with which a network scores clearly less than if its state were never cleared."""
    out = []
    for m in modes[2:]:
        d = (solved[0, :, 1:].astype(float) - solved[modes.index(m), :, 1:]).mean(1)
        if d.mean() - 2 * d.std(ddof=1) / len(d) ** 0.5 > HARM:
            out.append(m)
    return out


def arm_word(shares: dict | None) -> str:
    return "too-few" if shares is None or shares["n"] < MIN_LOSING else "notice" if reading.above(shares) else "do-not-notice" if reading.below(shares) else "unclear"


def group(rows: list) -> dict:
    """`rows` are (network, scores) of one kind of our own networks."""
    losing = [s for _, s in rows if s["told"] - s["never"] >= MIN_LOSS]
    shares = {m: describe(regained(s, m) for s in losing) if len(losing) > 1 else None for m in ("input", "rules")}
    return {"networks": len(rows), "losing": len(losing), "verdict": arm_word(shares["input"]), "rules": arm_word(shares["rules"]), "regained": shares,
            "scores": {m: describe(s[m] for _, s in rows) for m in rows[0][1]} if len(rows) > 1 else None}


def decide(folder: Path) -> dict:
    kinds: dict = {"lattices": [], "own": [], "published": []}
    harm, table = [], {}
    for path in sorted(Path(folder).rglob("record.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if heldout.sha256_file(path.parent / "outcomes.npz") != record["files"]["outcomes.npz"]:
            raise ValueError(f"{path.parent}: the outcomes are not those of the record")
        modes = tuple(record["modes"])
        with np.load(path.parent / "outcomes.npz") as z:
            for n, solved, clears, first in zip(record["networks"], z["solved"], z["clears"], z["first"]):
                kinds[record["kind"]].append((n, scores(solved, modes)))
                name = n.get("network") or f"{n.get('arm') or n['study']} {n['seed']}"
                harm += [f"{name}: {m}" for m in harmed(solved, modes)]
                if record["kind"] == "published":
                    s = kinds["published"][-1][1]
                    row = {"task": n["task"], "scores": s, "counts": abs(s["told"] - n["reported"]) <= published.REPRODUCED, "loses": s["told"] - s["never"] >= MIN_LOSS,
                           "clearings": float(clears[modes.index("input"), :, 1:].mean()), "delay": float(np.median(first[2][:, 1:][first[2][:, 1:] > 0])) if (first[2][:, 1:] > 0).any() else None}
                    if row["loses"]:
                        ci = interval(solved, modes, "input")
                        row.update(regained=regained(s, "input"), interval=ci, verdict="notices" if ci["low"] > HALF else "does-not-notice" if ci["high"] < HALF else "unclear")
                    table[n["network"]] = row
    result = {"rule": DECISION_RULE, "harmed": harm, "published": table}
    counted = [r for r in table.values() if r["counts"] and r["loses"]]
    good = sum(r["verdict"] == "notices" for r in counted)
    result["question1"] = "incomplete" if set(table) != set(published.NETWORKS) else "too-few" if len(counted) < 4 else "they-notice" if 4 * good >= 3 * len(counted) else "they-do-not" if 4 * good <= len(counted) else "mixed"
    result["counted"], result["noticing"] = len(counted), good
    unseen = [(n, s) for n, s in kinds["lattices"] if n["seed"] not in reading.LOOKED]
    result["lattices"] = {"verdict": "incomplete", "networks": len(unseen)} if len(unseen) != 54 else group(unseen)
    result["own"] = {}
    for arm in OWN_ARMS:
        rows = [(n, s) for n, s in kinds["own"] if n["arm"] == arm]
        result["own"][arm] = {"verdict": "incomplete", "networks": len(rows)} if len(rows) != 20 else group(rows)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, source in (("lattices", "--packets"), ("own", "--networks"), ("published", "--cache")):
        p = sub.add_parser(name)
        p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
        p.add_argument("--output", type=Path, required=True)
        p.add_argument(source, type=Path, **({"default": Path("downloads")} if name == "published" else {"required": True}))
        if name == "published":
            p.add_argument("--network", choices=sorted(published.NETWORKS), required=True)
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "decide":
        result = decide(args.folder)
        (args.folder / "selfcheck.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        quiet = lambda v: {k: quiet(w) for k, w in v.items() if k != "values"} if isinstance(v, dict) else v
        print(json.dumps(quiet({k: v for k, v in result.items() if k != "rule"}), indent=1))
        return 0
    if not args.approved_t4:
        parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
    if args.command == "lattices":
        lattices(args.packets, args.output)
    elif args.command == "own":
        own(args.networks, args.output)
    else:
        run_published(args.network, args.output, args.cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
