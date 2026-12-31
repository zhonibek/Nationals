"""Noise in place of a used state: would any start other than the usual one do as well?

    python -m nglattice.noise lattices --approved-t4 --part 0..4 --networks <folder with the ten networks> --output <dir>/0
    python -m nglattice.noise published --approved-t4 --network hrm-sudoku --output <dir>/hrm-sudoku           # needs internet
    python -m nglattice.noise decide <dir> --further <records of nglattice.further> --asked <records of nglattice.asked>   # writes verdict.json into <dir>

Further training repaired networks that miss the next problem once half of the problems began from the state that another one had left
(nglattice.further, nglattice.asked). A used state is two things at once: it is not the usual start, and it holds another problem. Anil et al.
(2022) start half of the problems from noise, so that a network comes to the same answer from any state. Is that enough here? The same networks
see the same problems again, and those that began from a used state begin from noise of the same size. The rule was fixed before any of these
runs (README, "Noise in place of a used state"). `decide` needs only numpy.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import asked, exchange, further, heldout, listening, published, reading
from .answers import session
from .tuning import describe

ARM = "noise"
LATTICE_SEED, SOLVER_SEED = 8_500_261, 8_600_061  # of the noise in training: the problems and the other draws are those of the two checks before
LATTICE_TEST, SOLVER_TEST = 8_500_262, 8_600_062  # of the noise in the tests
MARGIN, NEAR, SAME = 0.1, 0.02, 0.99  # a used state does more by so much; the networks before training give the recorded outcomes
DECISION_RULE = (
    "Noise in place of a used state (predeclared 2027-01-01, after the results of further training on mazes and of asking elsewhere and before any of these fits). In both checks networks that miss the next problem were repaired by 1,000 more steps in which a problem starts, with probability one half, from the state that the problem before it left (asked), and not by the same steps from blank states only (on). "
    "A used state is not the usual start, and it holds another problem; which of the two does it? Anil et al. (2022) start half of the problems from standard normal noise and the rest from zeros, so that a network reaches the same answer from any state. "
    "Here the same networks are trained once more from the same weights, with the same problems in the same order and the same draws of chance, and where asked started from a used state they start from noise: independent random numbers for every cell and channel, as large as a used state. For the published networks they are normal and scaled to a root mean square of 1 in every token, which is the size that their own normalization gives; "
    "for the lattices, whose states are never negative, they are absolute values of normal numbers, scaled in every layer to the root mean square of the state that the batch before left. Everything else is that of the two checks: the ten lattices of further training, hrm-sudoku, trm-sudoku-att-3 and trm-sudoku-mlp-4, the recipes, and the tests before and after on the same 512 problems. The arms on and asked are taken from the records of the two checks. "
    "Question 1 (primary), does noise repair? The words and limits are those of the two checks. Lattices: repairs if the mean restored share minus 2 s.e. is above one half; otherwise helps if next is higher than in the arm on, network by network, by more than 2 s.e.; otherwise not-shown; cannot-solve if fewer than 7 of the 10 networks solve at least half of the mazes from a blank state afterwards. "
    "A published network: repairs if the whole 95% interval of the restored share from 10,000 resamples of the puzzles is above one half; otherwise helps if next is higher than in the arm on, puzzle by puzzle, by more than 2 s.e.; otherwise not-shown; cannot-solve if it solves fewer than half as many puzzles from a blank state as before. Over the three: repairs-elsewhere if all three repair, some if at least one does, helps-elsewhere if none repairs and at least one helps, not-shown otherwise. "
    "Question 2, is noise enough? The difference in next between asked and noise, network by network for the lattices and puzzle by puzzle for a published network: noise-is-enough if its mean plus 2 s.e. is below 0.1; a-used-state-does-more if its mean minus 2 s.e. is above 0.1; unclear otherwise. "
    "Question 3, the price: costs if blank is lower than in the arm on by more than 2 s.e., network by network or puzzle by puzzle; no-cost-shown otherwise. "
    "The comparison counts only if the networks before training give the recorded outcomes: for a lattice blank and next within 0.02, for a published network the same outcome in at least 0.99 of the puzzles; otherwise not-comparable. The lattices and the published networks are two questions and not corrected for being two. One trained copy per published network and arm, so a word about it is a word about that copy. "
    "Whether the networks solve a problem from a noise start, before and after, is measured as well (noise drawn anew, in the lattices as large as the state after another maze), to see whether such a start asks anything of them; this, the course after 250 and 500 steps, loudness and listening time are descriptive. No number is read before all parts of the notebook have ended."
)


# ---------------------------------------------------------------------------------------------------------- GPU side

def lattice_noise(stream: int, seed: int, device):
    """For `further.train`: noise in place of the state (cells, regulator) that the batch before left, as large as it in every layer and never negative, as its states are."""
    import torch

    generator = torch.Generator(device).manual_seed(stream * 10 ** 8 + seed)

    def other(left):
        cells, regulator = left  # (mazes, channels, layers, height, width)
        if regulator is not None:
            raise ValueError("a lattice with LayerNorm has no state besides its cells")
        size = cells.pow(2).mean((0, 1, 3, 4), keepdim=True).sqrt()
        return torch.randn(cells.shape, generator=generator, device=cells.device, dtype=cells.dtype).abs() * size, None

    return other


def token_noise(stream: int, device):
    """For `asked.train`: noise in place of both states of a published network, with a root mean square of 1 in every token, as their own normalization leaves them."""
    import torch

    generator = torch.Generator(device).manual_seed(stream)

    def other(state):
        made = []
        for z in state:
            n = torch.randn(z.shape, generator=generator, device=z.device)
            made.append((n / n.pow(2).mean(-1, keepdim=True).sqrt()).to(z.dtype))
        return tuple(made)

    return other


def mazes_from_noise(model, sets: dict, device, ticks: int, seed: int) -> float:
    """The share of mazes solved after 4T ticks from a noise start as large as the state after another maze: the mean over the sets."""
    import torch

    other, found = lattice_noise(LATTICE_TEST, seed, device), []
    with torch.no_grad():
        for x, y in sets.values():
            net = exchange.Lattice(model, x, y, device, ticks)
            found.append(net.solved(*other(net.usual()), 1.0))
    return statistics.fmean(found)


def puzzles_from_noise(weights: dict, name: str, arrays: tuple, device, dtype, chunk: int = 256) -> np.ndarray:
    """Which puzzles are solved after 16 steps from a noise start, in the order of `asked.solve`: entry i is puzzle i + 1."""
    import torch

    x, y = (torch.from_numpy(v).to(device).long() for v in arrays)
    net, other, found = asked.build(weights, name, device, dtype), token_noise(SOLVER_TEST, device), []
    with torch.no_grad():
        for b in range(0, len(x), chunk):
            sound = net.embed(x[b:b + chunk])
            state = tuple(z.contiguous() for z in other(net.blank(len(sound))))
            for _ in range(published.STEPS):
                state = net.step(state, sound)
            found.append((net.answer(state) == y[b:b + chunk]).all(1).cpu())
    return np.roll(torch.cat(found).numpy(), -1)


def ten(folder: Path) -> dict:
    """{seed: run directory} of the ten lattices. Their weights are checked against run.json when they are loaded, and against the record of further training in `decide`."""
    found = {}
    for path in sorted(Path(folder).rglob("run.json")):
        seed = json.loads(path.read_text(encoding="utf-8"))["seed"]
        if seed in found:
            raise ValueError(f"{seed} twice")
        found[seed] = path.parent
    if set(found) != set(further.NETWORKS):
        raise ValueError(f"{len(found)} networks, not the ten of the rule")
    return found


def one(run_dir: Path, device, output: Path, sets: tuple, steps: int, batch: int, ticks: int) -> dict:
    """One lattice: before, 1,000 steps with noise, after; measured as in further training. Saves the weights."""
    import torch

    large, small, listen = sets
    model, record, digest = heldout.load_model(run_dir, device)
    seed, begin, course = record["seed"], time.monotonic(), {}
    measure = lambda m: {**further.scores(m.eval(), large, device, ticks), "noise": mazes_from_noise(m, large, device, ticks, seed), "listening": listening.listening_time({"listen": listening.listen_mazes(m, *listen, device)})}
    before = measure(model)
    net, _, _ = heldout.load_model(run_dir, device)

    def watch(step):
        if step in further.COURSE:
            course[str(step)] = further.scores(net.eval(), small, device, ticks)
            net.train()

    for p in net.parameters():
        p.requires_grad_(True)
    result = further.train(net.train(), "asked", further.stream(seed, steps, batch), device, seed, watch, other=lattice_noise(LATTICE_SEED, seed, device))
    after = measure(net)
    path = Path(output) / f"{seed}-{ARM}.pt"
    torch.save({"config": net.config.to_dict(), "seed": seed, "arm": ARM, "steps": result["step"], "state_dict": {k: v.cpu() for k, v in net.state_dict().items()}}, path)
    return {"seed": seed, "study": run_dir.parent.name, "run": run_dir.name, "modelSha256": digest, "before": before, "after": after, "course": course, **result,
            "weightsSha256": heldout.sha256_file(path), "seconds": round(time.monotonic() - begin, 1)}


def lattices(part: int, folder: Path, output: Path, device=None, count: int | None = None, steps: int = further.STEPS, batch: int = further.BATCH, ticks: int = reading.CHANGE) -> dict:
    """Two of the ten lattices. Prints progress only."""
    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    started, clock, entries, wanted = datetime.now(timezone.utc), time.monotonic(), [], further.NETWORKS[part * further.PART:(part + 1) * further.PART]
    if device.type == "cuda":
        import torch

        torch.backends.cudnn.benchmark = True  # as in further training
    found = ten(folder)
    Path(output).mkdir(parents=True)
    sets = further.build(further.SETS, count), further.build(further.SMALL_SETS, count), further.build(further.LISTEN, count)["further-listen"]
    for seed in wanted:
        entries.append(one(found[seed], device, output, sets, steps, batch, ticks))
        print(len(entries), "networks", flush=True)
    return save(output, {"kind": "lattices", "part": part, "entries": entries, "sets": further.fingerprints(count), "countOverride": count, "steps": steps, "batch": batch}, started, clock, runtime)


def solver(name: str, output: Path, cache: Path, device=None, count: int | None = None, steps: int = asked.STEPS, batch: int = asked.SOLVER_BATCH, weights: dict | None = None, arrays: tuple | None = None) -> dict:
    """One published network: before, 1,000 steps with noise, after, as in `asked.solver`. Prints progress only."""
    import torch

    if Path(output).exists():
        raise SystemExit(f"{output} exists")
    device, runtime = session(device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    started, clock = datetime.now(timezone.utc), time.monotonic()
    task, repository, version, file, digest, _ = published.NETWORKS[name]
    if weights is None:
        weights = published.weights_of(asked.again(lambda: published.fetch(repository, version, file, digest, Path(cache))))
    if arrays is None:
        path = asked.again(lambda: published.fetch(*published.PUZZLES[task], Path(cache)))
        arrays = asked.test_puzzles(path, count or asked.TEST, asked.TEST_SEED), asked.test_puzzles(path, count or asked.SMALL, asked.SMALL_SEED)
    test, small = arrays
    stream, course = asked.Stream(asked.training_puzzles(asked.blocks(cache)), device), {}
    measure = lambda w: {**asked.solve(w, name, test, device, dtype), "noise": puzzles_from_noise(w, name, test, device, dtype)}
    before = measure(asked.clean(weights, device))

    def watch(step, average):
        if step in asked.COURSE:
            course[str(step)] = {k: float(v.mean()) for k, v in asked.solve(average, name, small, device, dtype).items()}

    trained, result = asked.train(weights, name, "asked", stream, device, dtype, steps, batch, watch, other=token_noise(SOLVER_SEED, device))
    after = measure(trained)
    Path(output).mkdir(parents=True)
    np.savez_compressed(Path(output) / "solved.npz", **{f"{w}_{k}": v for w, d in (("before", before), ("after", after)) for k, v in d.items()})
    torch.save({k: v.cpu().to(torch.float32 if k == "q_head.bias" else torch.float16) for k, v in trained.items()}, Path(output) / "weights.pt")
    return save(output, {"kind": "published", "part": name, "network": name, **result, "course": course, "batch": batch, "countOverride": count,
                         "sets": {"test": heldout.fingerprint(*test), "small": heldout.fingerprint(*small), "training": asked.BLOCKS_SHA256}, "checkpoint": digest,
                         "files": {n: heldout.sha256_file(Path(output) / n) for n in ("solved.npz", "weights.pt")}}, started, clock, runtime)


def save(output: Path, record: dict, started, clock: float, runtime: dict) -> dict:
    record = {**record, "arm": ARM, "rule": DECISION_RULE, "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1), "runtime": runtime}
    (Path(output) / "measures.json").write_text(json.dumps(record), encoding="utf-8")
    return record


# ------------------------------------------------------------------------------------------------------ numpy only

above, below = asked.above, asked.below


def enough(gap: dict) -> str:
    """`gap`: asked minus noise in solved next problems, mean and standard error."""
    return "noise-is-enough" if below(gap, MARGIN) else "a-used-state-does-more" if above(gap, MARGIN) else "unclear"


def priced(price: dict) -> str:
    return "costs" if below(price, 0) else "no-cost-shown"


def ten_lattices(entries: list, recorded: dict) -> dict:
    """`recorded`: {seed: entry of nglattice.further}, with the arms on and asked."""
    if sorted(e["seed"] for e in entries) != sorted(further.NETWORKS) or any(e["status"] != "completed" for e in entries):
        return {"verdict": "incomplete", "networks": len(entries)}
    pairs = [(e, recorded[e["seed"]]) for e in sorted(entries, key=lambda e: e["seed"])]
    if any(e["modelSha256"] != r["modelSha256"] or abs(e["before"][k] - r["before"][k]) > NEAR for e, r in pairs for k in ("blank", "next")):
        return {"verdict": "not-comparable", "networks": len(entries)}
    old = lambda r, arm, k: r["arms"][arm]["after"][k]
    share = describe([(e["after"]["next"] - e["before"]["next"]) / (e["before"]["blank"] - e["before"]["next"]) for e, _ in pairs])
    more, price = (describe([e["after"][k] - old(r, "on", k) for e, r in pairs]) for k in ("next", "blank"))
    gap = describe([old(r, "asked", "next") - e["after"]["next"] for e, r in pairs])
    able = sum(e["after"]["blank"] >= further.ABLE for e, _ in pairs)
    word = "cannot-solve" if able < 7 else "repairs" if above(share, further.HALF) else "helps" if above(more, 0) else "not-shown"
    keys = ("blank", "next", "loudness", "listening")  # of the arms on record; the noise start is new
    return {"verdict": word, "restored": share, "moreThanOn": more, "able": able, "enough": {"verdict": enough(gap), "difference": gap}, "price": {"verdict": priced(price), "difference": price},
            "table": {"before": {k: describe([e["before"][k] for e, _ in pairs]) for k in (*keys, ARM)}, ARM: {k: describe([e["after"][k] for e, _ in pairs]) for k in (*keys, ARM)}, **{arm: {k: describe([old(r, arm, k) for _, r in pairs]) for k in keys} for arm in ("on", "asked")}},
            "course": {s: {k: describe([e["course"][s][k] for e, _ in pairs]) for k in ("blank", "next", "loudness")} for s in pairs[0][0]["course"]}}


def one_solver(run: tuple | None, recorded: dict) -> dict:
    """`run` is (record, {"before", "after": {"blank", "next", "noise": which puzzles}}), `recorded` {"on", "asked": the same from nglattice.asked, without the noise start}."""
    if run is None or run[0]["status"] != "completed":
        return {"verdict": "incomplete"}
    record, new = run
    if any(record["checkpoint"] != r["checkpoint"] or record["sets"] != r["sets"] or (new["before"][k] == s["before"][k]).mean() < SAME for r, s in recorded.values() for k in ("blank", "next")):
        return {"verdict": "not-comparable"}
    mean, (on, used) = (lambda v: float(np.mean(v))), (recorded[arm][1]["after"] for arm in ("on", "asked"))
    share, more, price, gap = asked.interval(new["before"], new["after"]["next"]), published.paired(new["after"]["next"], on["next"]), published.paired(new["after"]["blank"], on["blank"]), published.paired(used["next"], new["after"]["next"])
    word = "cannot-solve" if mean(new["after"]["blank"]) < mean(new["before"]["blank"]) / 2 else "repairs" if share["low"] > asked.HALF else "helps" if above(more, 0) else "not-shown"
    return {"verdict": word, "restored": share, "moreThanOn": more, "enough": {"verdict": enough(gap), "difference": gap}, "price": {"verdict": priced(price), "difference": price},
            "scores": {"before": {k: mean(v) for k, v in new["before"].items()}, ARM: {k: mean(v) for k, v in new["after"].items()}, "on": {k: mean(v) for k, v in on.items()}, "asked": {k: mean(v) for k, v in used.items()}},
            "course": record["course"], "puzzles": {k: record[k] for k in ("new", "used", "skipped")}}


def outcomes(folder: Path) -> tuple:
    """(record, {"before", "after": {"blank", "next", in the new runs "noise": which puzzles}}) of one published network, checked against the hash in its record."""
    record = json.loads((folder / "measures.json").read_text(encoding="utf-8"))
    if heldout.sha256_file(folder / "solved.npz") != record["files"]["solved.npz"]:
        raise ValueError(f"{folder}: the outcomes are not those of the record")
    with np.load(folder / "solved.npz") as z:
        return record, {w: {k.removeprefix(f"{w}_"): z[k].astype(bool) for k in z.files if k.startswith(f"{w}_")} for w in ("before", "after")}


def decide(folder: Path, further_out: Path, asked_out: Path) -> dict:
    entries, runs, seen = [], {}, set()
    for path in sorted(Path(folder).rglob("measures.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r["rule"] != DECISION_RULE or (r["kind"], r["part"]) in seen:
            raise ValueError(f"{path}: another rule, or a part twice")
        seen.add((r["kind"], r["part"]))
        if r["kind"] == "lattices":
            entries += [{**e, "sets": r["sets"]} for e in r["entries"]]
        else:
            runs[r["network"]] = outcomes(path.parent)
    recorded = {}
    for path in sorted(Path(further_out).rglob("measures.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r["rule"] != further.DECISION_RULE or any(e["sets"] != r["sets"] for e in entries):
            raise ValueError(f"{path}: another rule or other mazes")
        recorded |= {e["seed"]: e for e in r["entries"]}
    solvers = {n: one_solver(runs.get(n), {arm: outcomes(Path(asked_out) / f"{n}-{arm}") for arm in ("on", "asked")}) for n in asked.SOLVERS}
    words = [s["verdict"] for s in solvers.values()]
    return {"rule": DECISION_RULE, "lattices": ten_lattices(entries, recorded), "published": {"verdict": "not-comparable" if "not-comparable" in words else asked.overall(words), "networks": solvers}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("lattices")
    p.add_argument("--approved-t4", action="store_true", required=True)
    p.add_argument("--part", type=int, choices=range(len(further.NETWORKS) // further.PART), required=True)
    p.add_argument("--networks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("published")
    p.add_argument("--approved-t4", action="store_true", required=True)
    p.add_argument("--network", choices=asked.SOLVERS, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("/tmp/downloads"))
    p = commands.add_parser("decide")
    p.add_argument("folder", type=Path)
    p.add_argument("--further", type=Path, required=True)
    p.add_argument("--asked", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "lattices":
        lattices(args.part, args.networks, args.output)
    elif args.command == "published":
        solver(args.network, args.output, args.cache)
    else:
        result = decide(args.folder, args.further, args.asked)
        (args.folder / "verdict.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        word = lambda r: {"noise": r["verdict"], "enough": r.get("enough", {}).get("verdict"), "price": r.get("price", {}).get("verdict")}
        print(json.dumps({"lattices": word(result["lattices"]), "published": result["published"]["verdict"], **{n: word(r) for n, r in result["published"]["networks"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
