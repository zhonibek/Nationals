"""Further training: a trained network that misses the next maze is trained for 1,000 more steps. Is it enough to ask it to take the next maze?

    python -m nglattice.further run --approved-t4 --part 0..4 --packets <folder with the reading check's packets> --output <dir>/0
    python -m nglattice.further decide <dir>                                      # writes verdict.json into it

In training every maze starts from a blank state, so nothing asks a network to take a maze over the state that another one has left, and the
recurrent weights grow to more than three times their size while the input weights do not. Three ways to go on from the same trained network
with the same mazes: as before (on), with half of the batches started from the state that the batch before left (asked), and as before but
with the recurrent signal first divided by what its weights have grown (small). The rule was fixed before any of these runs (README, "Further
training"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import exchange, heldout, listening, pulse, reading, tasks
from .answers import session
from .tuning import describe

NETWORKS = (9_100_006, 9_100_008, 9_100_009, 9_300_000, 9_300_015, 9_300_018, 9_510_001, 9_510_003, 9_510_005, 9_510_009)
PART = 2  # networks in one part of the run
ARMS = ("on", "asked", "small")
STEPS, BATCH, T, LEARNING_RATE, CLIP, USED = 1000, 64, 32, 1e-3, 1.0, 0.5  # the recipe of the networks; USED: that of the remedy "used"
COURSE = (0, 250, 500)  # steps at which the small sets are run, for the course only
STREAM = 8_500_241  # the mazes of further training, together with the seed of the network
SETS = {"further-in": (8_500_242, 5, 2, 24, 256), "further-long": (8_500_243, 5, 25, 48, 256)}  # seed, cells, shortest, longest, mazes
SMALL_SETS = {"course-in": (8_500_244, 5, 2, 24, 64), "course-long": (8_500_245, 5, 25, 48, 64)}
LISTEN = {"further-listen": (8_500_246, 5, 2, 24, 256)}
HALF, STILL, ABLE = 0.5, 0.25, 0.5
DECISION_RULE = (
    "Further training (predeclared 2026-12-31, after the measurements of loudness before and after training and of the listening time, and before any of these fits). Ten trained networks with LayerNorm per cell: the first ten, in the order of their seeds, of the 26 not in the look of the reading check that there solved at least 0.9 of the "
    "mazes from a blank state and lost at least one half after another maze. Each is trained for 1,000 more steps with the recipe of its first training (64 mazes of 5x5 rooms with paths of 2 to 24 grid steps, the answer read at T = 32, AdamW with learning rate 0.001 and no weight decay, clipping at 1; the optimizer starts anew), "
    "in three arms that see the same mazes in the same order. on: every batch starts from a blank state, as before. asked: each batch starts with probability one half from the state that the batch before left, without gradients into it. small: as on, but before the first step the recurrent weights and their bias are divided by "
    "what the recurrent kernel has grown in the first training (its size over that of the initial weights of the same seed). Before and after, on 512 fresh mazes (256 with paths of 2 to 24 grid steps, 256 with 25 to 48): blank, solved from a blank state after 4T ticks; next, solved 4T ticks after another maze, state kept; both averaged over 14 ticks. "
    "Restored share of an arm: (next after it - next before) / (blank before - next before), network by network. "
    "Question 1 (primary), asked: repairs if the mean restored share minus 2 s.e. is above one half; otherwise helps if next is higher than in the arm on, network by network, by more than 2 s.e.; otherwise not-shown. cannot-solve if fewer than 7 of the 10 networks solve at least half of the mazes from a blank state afterwards. "
    "Question 2, small: the same words. Question 3, the control on: stays if its mean restored share plus 2 s.e. is below one quarter, moves if minus 2 s.e. it is above, unclear otherwise. "
    "Question 4, the price, for asked and small: costs if blank is lower than in the arm on, network by network, by more than 2 s.e.; no-cost-shown otherwise. "
    "Question 5, how asked does it: listens-longer if the listening time (as in the check of that name) is longer than in the arm on by more than 2 s.e., and louder if the loudness of the reading check is higher by more than 2 s.e.; not-shown otherwise. "
    "The two primary-like questions 1 and 2 are not corrected for being two. The course of the scores at 0, 250 and 500 steps on 128 other mazes is descriptive, and so is everything else. No number is read before all five parts have ended."
)


def build(sets: dict, count: int | None = None) -> dict:
    return {name: tasks.make_batch(np.random.default_rng(seed), count or n, cells, low, high)[:2] for name, (seed, cells, low, high, n) in sets.items()}


def fingerprints(count: int | None = None) -> dict:
    return {name: heldout.fingerprint(*arrays) for sets in (SETS, SMALL_SETS, LISTEN) for name, arrays in build(sets, count).items()}


def stream(seed: int, steps: int, batch: int) -> list:
    """The mazes of further training: the same for all arms of a network. [(x, y), ...]"""
    rng = np.random.default_rng([STREAM, seed])
    return [tasks.make_batch(rng, batch, 5, 2, 24)[:2] for _ in range(steps)]


# ---------------------------------------------------------------------------------------------------------- GPU side

def growth(model, seed: int) -> float:
    """The size of the recurrent kernel over the size that it had before training."""
    import torch

    from .model import NeuroglialLattice

    torch.manual_seed(seed)
    first = NeuroglialLattice(model.config).neighbours.weight
    return float(model.neighbours.weight.detach().norm().cpu() / first.detach().norm())


def shrink(model, by: float) -> None:
    import torch

    with torch.no_grad():
        model.neighbours.weight.div_(by)
        model.neighbours.bias.div_(by)


def scores(model, sets: dict, device, ticks: int) -> dict:
    """{"blank", "next", "loudness"}: means over the sets; the next maze at full size."""
    import torch

    found = []
    with torch.no_grad():
        for x, y in sets.values():
            net, loud = exchange.Lattice(model, x, y, device, ticks), []
            state = net.usual(lambda h: loud.append(net.loudness(h)))
            found.append({"blank": net.solved(net.blank, net.blank_state, 1.0), "next": net.solved(*state, 1.0), "loudness": statistics.fmean(loud)})
    return {k: statistics.fmean(f[k] for f in found) for k in found[0]}


def train(model, arm: str, mazes: list, device, seed: int, watch=None, other=None) -> dict:
    """1,000 steps as in nglattice.train. `watch(step)` is called before the first step and then after every step. `other` makes something else
    of the state that the batch before left, for the batches that start from it (nglattice.noise); the check itself does not use it."""
    import torch
    import torch.nn.functional as F

    from .train import from_used_state

    optimizer, start, left, losses = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0), np.random.default_rng([STREAM, seed, 1]), None, []
    if watch:
        watch(0)
    for step, (xb, yb) in enumerate(mazes, 1):
        x, y = torch.from_numpy(xb).to(device), torch.from_numpy(yb).to(device)
        if arm == "asked":
            outputs, left = from_used_state(model, x, T, left if other is None or left is None else other(left), start.random() < USED)
        else:
            outputs, _ = model(x, T)
        loss = F.binary_cross_entropy_with_logits(outputs[T][:, 0], y)
        if not torch.isfinite(loss):
            return {"status": "diverged", "step": step, "losses": losses}
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()
        if step % 100 == 0 or step == 1:
            losses.append(round(float(loss.detach()), 5))
        if watch:
            watch(step)
    return {"status": "completed", "step": len(mazes), "losses": losses}


def one(run_dir: Path, device, output: Path, sets: tuple, steps: int, batch: int, ticks: int) -> dict:
    """The three arms of one network. Saves the weights of each."""
    import torch

    large, small, listen = sets
    model, record, digest = heldout.load_model(run_dir, device)
    seed, grown = record["seed"], growth(model, record["seed"])
    measure = lambda m: {**scores(m.eval(), large, device, ticks), "listening": listening.listening_time({"listen": listening.listen_mazes(m, *listen, device)})}
    entry, mazes = {"seed": seed, "study": run_dir.parent.name, "run": run_dir.name, "modelSha256": digest, "growth": grown, "before": measure(model), "arms": {}}, stream(seed, steps, batch)
    for arm in ARMS:
        net, _, _ = heldout.load_model(run_dir, device)
        if arm == "small":
            shrink(net, grown)
        course = {}

        def watch(step):
            if step in COURSE:
                course[step] = scores(net.eval(), small, device, ticks)
                net.train()

        begin = time.monotonic()
        for p in net.parameters():
            p.requires_grad_(True)
        result = train(net.train(), arm, mazes, device, seed, watch)
        after = measure(net)
        path = Path(output) / f"{seed}-{arm}.pt"
        torch.save({"config": net.config.to_dict(), "seed": seed, "arm": arm, "steps": result["step"], "state_dict": {k: v.cpu() for k, v in net.state_dict().items()}}, path)
        entry["arms"][arm] = {**result, "after": after, "course": {str(k): v for k, v in course.items()}, "kernel": float(net.neighbours.weight.detach().pow(2).mean().sqrt()), "modelSha256": heldout.sha256_bytes(path.read_bytes()), "seconds": round(time.monotonic() - begin, 1)}
    return entry


def go(part: int, folder: Path, output: Path, device=None, count: int | None = None, steps: int = STEPS, batch: int = BATCH, ticks: int = reading.CHANGE) -> dict:
    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, entries, wanted = datetime.now(timezone.utc), time.monotonic(), [], NETWORKS[part * PART:(part + 1) * PART]
    if device.type == "cuda":
        import torch

        torch.backends.cudnn.benchmark = True  # as in the first training on a T4
    Path(output).mkdir(parents=True)
    sets = build(SETS, count), build(SMALL_SETS, count), build(LISTEN, count)["further-listen"]
    with tempfile.TemporaryDirectory() as scratch:
        found = {json.loads((d / "run.json").read_text(encoding="utf-8"))["seed"]: d for _, _, d in exchange.networks(folder, scratch, ("layernorm",))}
        for seed in wanted:
            entries.append(one(found[seed], device, output, sets, steps, batch, ticks))
            print(len(entries), "networks", flush=True)
    result = {"part": part, "rule": DECISION_RULE, "entries": entries, "sets": fingerprints(count), "countOverride": count, "steps": steps, "batch": batch, "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    (Path(output) / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    return result


# ------------------------------------------------------------------------------------------------------ numpy only

def restored(e: dict, arm: str) -> float:
    return (e["arms"][arm]["after"]["next"] - e["before"]["next"]) / (e["before"]["blank"] - e["before"]["next"])


def against(entries: list, arm: str, key: str) -> dict:
    """The arm minus the arm `on`, network by network."""
    return describe([e["arms"][arm]["after"][key] - e["arms"]["on"]["after"][key] for e in entries])


above = lambda d, limit: d["mean"] - 2 * d["se"] > limit
below = lambda d, limit: d["mean"] + 2 * d["se"] < limit


def judge(entries: list, arm: str) -> dict:
    share, more = describe([restored(e, arm) for e in entries]), against(entries, arm, "next")
    able = sum(e["arms"][arm]["after"]["blank"] >= ABLE for e in entries)
    price = against(entries, arm, "blank")
    word = "cannot-solve" if able < 7 else "repairs" if above(share, HALF) else "helps" if above(more, 0) else "not-shown"
    return {"verdict": word, "restored": share, "moreThanOn": more, "able": able, "price": {"verdict": "costs" if below(price, 0) else "no-cost-shown", "difference": price}, "listening": against(entries, arm, "listening"), "loudness": against(entries, arm, "loudness")}


def verdict(entries: list) -> dict:
    if sorted(e["seed"] for e in entries) != sorted(NETWORKS) or any(a not in e["arms"] or e["arms"][a]["status"] != "completed" for e in entries for a in ARMS):
        return {"verdict": "incomplete", "networks": len(entries)}
    first, small, control = judge(entries, "asked"), judge(entries, "small"), describe([restored(e, "on") for e in entries])
    table = {"before": {k: describe([e["before"][k] for e in entries]) for k in ("blank", "next", "loudness", "listening")}, **{a: {k: describe([e["arms"][a]["after"][k] for e in entries]) for k in ("blank", "next", "loudness", "listening")} for a in ARMS}}
    course = {a: {s: {k: describe([e["arms"][a]["course"][s][k] for e in entries]) for k in ("blank", "next", "loudness")} for s in entries[0]["arms"][a]["course"]} for a in ARMS}
    return {**first, "how": {"listening": "listens-longer" if above(first["listening"], 0) else "not-shown", "loudness": "louder" if above(first["loudness"], 0) else "not-shown"}, "small": small,
            "control": {"verdict": "stays" if below(control, STILL) else "moves" if above(control, STILL) else "unclear", "restored": control}, "growth": describe([e["growth"] for e in entries]), "table": table, "course": course}


def decide(folder: Path) -> dict:
    entries, known = [], {}
    for path in sorted(Path(folder).rglob("measures.json")):
        found = json.loads(path.read_text(encoding="utf-8"))
        count = found["countOverride"]
        known[count] = known.get(count) or fingerprints(count)
        if found["rule"] != DECISION_RULE or found["sets"] != known[count]:
            raise ValueError(f"{path}: another rule or other mazes")
        entries += found["entries"]
    if len({e["seed"] for e in entries}) != len(entries):
        raise ValueError("a network twice")
    return {"rule": DECISION_RULE, **verdict(entries)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", required=True)
    p.add_argument("--part", type=int, choices=range(len(NETWORKS) // PART), required=True)
    p.add_argument("--packets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    commands.add_parser("decide").add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        go(args.part, args.packets, args.output)
        return 0
    result = decide(args.folder)
    (args.folder / "verdict.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"asked": result["verdict"], "small": result.get("small", {}).get("verdict"), "on": result.get("control", {}).get("verdict"), "how": result.get("how")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
