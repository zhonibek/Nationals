"""The stream: eight mazes one after another, the state never cleared. Does the failure on the next maze stay, grow or go away? Evaluation only.

    python -m nglattice.stream run --approved-t4 --packets <dir> --output <dir>       # networks of the reading check
    python -m nglattice.stream decide <dir>                                             # writes stream.json into it

Every earlier check changed the maze once. The rule was fixed before the run (README, "The stream").
"""
from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import heldout, reading, silence
from .answers import session
from .reading import CHANGE, WINDOW
from .tuning import describe, fisher_two_sided

LENGTH, MARGIN, COUNT, ALPHA = 8, 0.05, 256, 0.05
GROUPS = ("layernorm", "territory", "astro")
DECISION_RULE = (
    "The stream (predeclared 2026-12-28). Trained lattices only: the 60 LayerNorm networks with one mean and variance per cell, the 20 with one "
    "per territory and the 35 original astrocytes trained on T4s; the 256 in and 256 long mazes of the reading check. Each network solves eight "
    "mazes in a row, 4T = 128 ticks each, and its state is never cleared; every maze of a set is the first of one stream and the later mazes are "
    "the ones that follow it in the set. The answer to every maze is averaged over its last 14 ticks; scores are the shares of mazes with every "
    "cell right, averaged over the two sets. Question 1 (primary), over the 54 LayerNorm networks per cell that were not in the look of the "
    "reading check: D is a network's mean score on mazes 3 to 8 minus its score on maze 2. stays if the mean of D plus and minus 2 s.e. lies "
    "within 0.05 of zero, gets-worse if the mean plus 2 s.e. is below zero and it does not stay, recovers if the mean minus 2 s.e. is above zero "
    "and it does not stay, unclear otherwise. Question 2, the networks per territory against the same 54: helps if on mazes 3 to 8 their mean "
    "score is higher by more than 2 pooled s.e. and more of them reach 0.9 (two-sided Fisher, p < 0.05); not-shown otherwise. Descriptive: "
    "question 1 for the other two groups, and the score at every place of the stream."
)


def play(model, x_np, device, length: int = LENGTH, ticks: int = CHANGE) -> list:
    """[answers of place 1, 2, ...] as (mazes, H, W) booleans. At place p, stream i shows maze i + p - 1."""
    import torch

    x, depth, out = torch.from_numpy(x_np).to(device), model.config.depth, []
    model.eval()
    with torch.no_grad():
        encoded = model.encode(x).unsqueeze(2)
        sound = torch.cat([encoded, encoded.new_zeros(len(x), encoded.shape[1], depth - 1, *x.shape[-2:])], 2)
        h = torch.zeros_like(sound)
        state = model.astro.init_state(h) if model.astro is not None else None
        for place in range(length):
            now, total = sound.roll(-place, 0), 0.0
            for t in range(1, ticks + 1):
                h, state = model.tick(h, now, state)
                if t > ticks - WINDOW:
                    total = total + torch.sigmoid(model.readout(h[:, :, -1])[:, 0])
            out.append((total / WINDOW > 0.5).cpu().numpy())
    return out


def run(folder: Path, output: Path, device=None, count: int | None = None) -> dict:
    device, runtime = session(device)
    started, clock, sets, networks, solved = datetime.now(timezone.utc), time.monotonic(), reading.build(count), [], {}
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as scratch:
        for data in silence.packets(folder).values():
            with zipfile.ZipFile(io.BytesIO(data)) as bundle:
                bundle.extractall(scratch, [n for n in bundle.namelist() if n.startswith("models/") and ".." not in n.split("/")])
        for run_dir in sorted(p.parent for p in Path(scratch).glob("models/*/run-*/run.json")):
            record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            study = run_dir.parent.name
            group = reading.group_of(study, record["variant"], float(record["args"].get("progressive") or 0))
            if group not in GROUPS:
                continue
            model, record, digest = heldout.load_model(run_dir, device)
            entry = {"study": study, "run": run_dir.name, "seed": record["seed"], "group": group, "modelSha256": digest, "scores": {}}
            for name, (x, y) in sets.items():
                right = np.stack([(a == (np.roll(y, -p, 0).reshape(a.shape) > 0.5)).all((1, 2)) for p, a in enumerate(play(model, x, device))])
                solved[f"{study}--{run_dir.name}--{name}"] = np.packbits(right, axis=1)
                entry["scores"][name] = right.mean(1).tolist()
            networks.append(entry)
            if len(networks) % 20 == 0:
                print(len(networks), "networks", flush=True)
    np.savez_compressed(output / "solved.npz", **solved)
    result = {"rule": DECISION_RULE, "networks": networks, "sets": reading.fingerprints(count), "countOverride": count, "packets": silence.PACKETS, "started": started.isoformat(),
              "seconds": round(time.monotonic() - clock, 1), "runtime": runtime, "files": {"solved.npz": heldout.sha256_file(output / "solved.npz")}}
    (output / "record.json").write_text(json.dumps(result), encoding="utf-8")
    print(len(networks), "networks, done", flush=True)
    return result


# ------------------------------------------------------------------------------------------------------ numpy only

def places(entry: dict) -> list:
    return [statistics.fmean(v) for v in zip(*entry["scores"].values())]


def later(entry: dict) -> float:
    return statistics.fmean(places(entry)[2:])


def drift(group: list) -> dict:
    d = describe(later(n) - places(n)[1] for n in group)
    low, high = d["mean"] - 2 * d["se"], d["mean"] + 2 * d["se"]
    return {"verdict": "stays" if low > -MARGIN and high < MARGIN else "gets-worse" if high < 0 else "recovers" if low > 0 else "unclear", **d}


def decide(networks: list) -> dict:
    groups = {g: [n for n in networks if n["group"] == g] for g in GROUPS}
    result = {"rule": DECISION_RULE, "networks": {g: len(v) for g, v in groups.items()}}
    if result["networks"] != {g: reading.GROUPS[g] for g in GROUPS}:
        return {**result, "verdict": "incomplete"}
    fresh, pool = [n for n in groups["layernorm"] if n["seed"] not in reading.LOOKED], groups["territory"]
    a, b = describe(map(later, fresh)), describe(map(later, pool))
    ratio = (b["mean"] - a["mean"]) / (a["se"] ** 2 + b["se"] ** 2) ** 0.5
    counts = [sum(later(n) >= 0.9 for n in g) for g in (fresh, pool)]
    p = fisher_two_sided(counts[0], len(fresh), counts[1], len(pool))
    more = counts[1] / len(pool) > counts[0] / len(fresh)
    return {**result, "verdict": drift(fresh)["verdict"], "primary": drift(fresh), "pool": {"verdict": "helps" if ratio > 2 and more and p < ALPHA else "not-shown", "cell": a, "territory": b,
            "ratio": ratio, "counts": counts, "fisherP": p}, "others": {g: drift(groups[g]) for g in ("territory", "astro")},
            "places": {"fresh": [describe(v) for v in zip(*map(places, fresh))], **{g: [describe(v) for v in zip(*map(places, groups[g]))] for g in GROUPS}}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--packets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("decide")
    p.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.packets, args.output)
        return 0
    record = json.loads((args.folder / "record.json").read_text(encoding="utf-8"))
    if reading.fingerprints(record["countOverride"]) != record["sets"] or heldout.sha256_file(args.folder / "solved.npz") != record["files"]["solved.npz"]:
        raise SystemExit("not the mazes or the outcomes of the record")
    result = decide(record["networks"])
    (args.folder / "stream.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: ({q: w for q, w in v.items() if q != "values"} if isinstance(v, dict) else v) for k, v in result.items() if k in ("verdict", "primary", "networks")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
