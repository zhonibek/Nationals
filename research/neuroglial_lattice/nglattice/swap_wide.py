"""The wider swap check: the 99 trained networks that were never given a new maze mid-run. Evaluation only.

    python -m nglattice.swap_wide pack --part a|b --output packet.zip --commit <hash>
    python -m nglattice.swap_wide run --approved-t4 --models <packet>/models --output <dir>
    python -m nglattice.swap_wide decide <dir a> <dir b>                           # writes swap-wide.json into the first

The swap check (nglattice.swap, 2026-12-24) covers the models trained on T4s and three regulators on 7x7 mazes. This check
gives every other trained network of the project the same mazes and the same change, and the 5x5 ones also the small
changes of nglattice.change. The rule below was fixed before any of these evaluations (README, "Wider swap check").
`pack` and `decide` need only numpy.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import change, heldout, readout, rhythm, swap
from .tuning import describe

FAMILY = swap.FAMILY  # the mazes of the swap check, so the numbers can stand side by side; new to these networks
LAYERNORM, ASTRO, DAMPED = "leaky-layernorm", "leaky-astro", "leaky-astro-pd"
NET = "dt-recall"
PLATFORM_ARM = 15  # MI300X models per arm of question 1
GROUPS = {  # name: ({(study, variant), ...}, models)
    "progressive loss": ({("progressive", LAYERNORM)}, 5),
    "deep thinking": ({(NET, "dt-recall-w128")}, 4),
    "no diffusion": ({("pilot", "leaky-astro-nodiff"), ("h1-7x7", "leaky-astro-nodiff")}, 10),
    "damped": ({("damping", DAMPED)}, 10),
    "fast": ({("pilot", "leaky-astro-fast"), ("h1-7x7", "leaky-astro-fast")}, 10),
}
LIMIT, MIN_ABLE = 0.1, 3
PARTS = {  # study: models, for the two GPUs
    "a": {"damping": 30, "progressive": 15, NET: 9},
    "b": {"pilot": 30, "h1-7x7": 15},
}
SMALL = change.SETS["5x5"]
DECISION_RULE = (
    "Wider swap check (predeclared 2026-12-25): the 99 trained networks of the project that the swap check left out, no "
    "training, on the mazes of the swap check (family swap-2026-12-24) and with its measures: own score = mean "
    "exact-match over same-in and same-long at 4T, averaged over the 14 ticks up to it; swap score = the same 4T after "
    "every maze was replaced by the next one with the state kept; loss = own minus swap score. Question 1 (primary), "
    "another platform: the 15 original astrocytes against the 15 LayerNorm models trained on the MI300X with the naive "
    "loss (pilot and damping study), swap score, the two criteria of the swap check: means beyond 2 pooled s.e. and "
    "counts of models at 0.9 or more (two-sided Fisher p < 0.05); astrocyte-recovers if both favour the astrocyte, "
    "astrocyte-recovers-on-means-only or -on-counts-only if one does and the other says neither, layernorm-recovers if "
    "either favours LayerNorm, not-shown otherwise, incomplete if one of the 30 was not evaluated. For questions 2 to 4 "
    "a group's verdict rests on its able models (own score of at least 0.5): keeps if their mean loss plus 2 s.e. is "
    "below 0.1, loses if it minus 2 s.e. is above 0.1, unclear otherwise, too-few with fewer than 3 able models, "
    "incomplete if a model of the group was not evaluated. Question 2: the 5 LayerNorm models trained with the "
    "progressive loss; keeps means that this known way of training repairs LayerNorm. Question 3: the 4 Deep Thinking "
    "recall networks of width 128. Question 4, parts of the astrocyte: without diffusion (5x5 and 7x7 together, 10), "
    "damped (damping study, 10) and fast, tau = 1 (5x5 and 7x7 together, 10), one verdict each. Everything else is "
    "descriptive: the 10 gated lattices, the 5 unregulated ones, the 5 Deep Thinking networks of width 20, the 10 "
    "astrocyte models with the progressive loss, and, for every 5x5 network, the small changes of the change check."
)


def study_of(entry: dict) -> str:
    return NET if entry["study"].startswith(NET) else entry["study"]


def fingerprints(count: int | None = None) -> dict:
    """SHA-256 of every array used: the two swapped sets of each maze size and the 5x5 problems of the change check."""
    out = {}
    for cells, longest in heldout.FAMILIES[FAMILY]:
        sets = heldout.build_sets(cells, longest, count_override=count, family=FAMILY)
        out[f"{cells}x{cells}/L{longest}"] = {k: heldout.fingerprint(*sets[k][:2]) for k in swap.SWAPPED}
    return {**out, "change/5x5": change.fingerprint(change.build("5x5", count))}


# ---------------------------------------------------------------------------------------------------------- GPU side

class AsLattice:
    """A Deep Thinking recall network with the lattice's interface: one layer, no regulator.

    Its thought starts from the first input it sees. Later inputs reach it only through recall, so a new maze changes
    what is concatenated at every tick and nothing else, as in Bansal et al. (2022, Section 5.2)."""
    astro = None

    def __init__(self, net):
        self.net, self.config = net, SimpleNamespace(channels=net.config.in_channels, depth=1)

    def eval(self):
        self.net.eval()
        return self

    def encode(self, x):
        return x

    def tick(self, h, inject, state):
        import torch

        x = inject[:, :, 0]
        thought = self.net.projection(x) if state is None else h[:, :, 0]
        return self.net.recur(torch.cat([thought, x], 1)).unsqueeze(2), "started"

    def readout(self, top):
        return self.net.head(top)


def run(models_root: Path, output: Path, chunk: int = 128, count: int | None = None, device=None) -> dict:
    """Evaluate every packed network. Prints progress only; the numbers are first read by `decide`."""
    import torch

    from .dtnet import DTRecall

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    output.mkdir(parents=True, exist_ok=False)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    runtime = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
               "numpy": np.__version__, "platform": platform.platform()}
    print(json.dumps({"runtime": runtime}), flush=True)
    sets = {key: heldout.build_sets(*key, count_override=count, family=FAMILY) for key in heldout.FAMILIES[FAMILY]}
    problems, statuses = change.build("5x5", count), []
    runs = sorted(p.parent for p in Path(models_root).glob("*/run-*/run.json"))
    for index, run_dir in enumerate(runs, 1):
        study, name, begin = run_dir.parent.name, run_dir.name, time.monotonic()
        entry = {"study": study, "run": name}
        try:
            model, record, digest = heldout.load_model(run_dir, device)
            model = AsLattice(model) if isinstance(model, DTRecall) else model
            args = record["args"]
            cells, longest, ticks = (int(args[k]) for k in ("maze_cells", "train_max_len", "ticks"))
            if (cells, longest, ticks) not in ((5, 24, 32), (7, 48, 64)):
                raise ValueError(f"unknown recipe {(cells, longest, ticks)}")
            own, swapped = {}, {}
            for key in swap.SWAPPED:
                x, y, _ = sets[cells, longest][key]
                later = (swap.AFTER[key] if cells == 5 else 4) * ticks
                own[key], swapped[key], _ = swap.evaluate(model, x, y, swap.BEFORE * ticks, chunk, device, later)
            entry.update(variant=record["variant"], seed=record["seed"], status="evaluated", modelSha256=digest,
                         trainingStatus=record["status"], cells=cells, ticks=ticks, sets=own, swap=swapped)
            if cells == 5:
                entry["change"] = {"sets": {"5x5": change.evaluate(model, problems, chunk, device)}}
        except ValueError as error:
            entry.update(status="rejected", error=str(error))
        entry["seconds"] = round(time.monotonic() - begin, 2)
        target = output / "models" / study
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{name}.json").write_text(json.dumps(entry), encoding="utf-8")
        statuses.append({k: entry.get(k) for k in ("study", "run", "variant", "seed", "status", "seconds")})
        print(f"[{index}/{len(runs)}] {study}/{name} {entry['status']} {entry['seconds']}s", flush=True)
    manifest = {"started": started.isoformat(), "finished": datetime.now(timezone.utc).isoformat(),
                "seconds": round(time.monotonic() - clock, 2), "runtime": runtime, "rule": DECISION_RULE,
                "family": FAMILY, "countOverride": count, "sets": fingerprints(count), "runs": statuses}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ------------------------------------------------------------------------------------------------------ numpy only

def word_for(losses: dict | None) -> str:
    if losses is None or losses["n"] < MIN_ABLE:
        return "too-few"
    if losses["mean"] + 2 * losses["se"] < LIMIT:
        return "keeps"
    return "loses" if losses["mean"] - 2 * losses["se"] > LIMIT else "unclear"


def group_verdict(entries: list, wanted: int) -> dict:
    able = [e for e in entries if swap.own_score(e) >= swap.ABLE]
    losses = describe(map(swap.loss, able))
    out = {"models": len(entries), "able": len(able), "loss": losses, "own": describe(map(swap.own_score, able)),
           "swap": describe(map(swap.swap_score, able))}
    return {"verdict": word_for(losses) if len(entries) == wanted else "incomplete", **out}


def table(entries: list) -> dict:
    """Descriptive: every arm of every study, all of its models and the able ones."""
    out = {}
    for key in sorted({(e["cells"], study_of(e), e["variant"]) for e in entries}):
        arm = [e for e in entries if (e["cells"], study_of(e), e["variant"]) == key]
        able = [e for e in arm if swap.own_score(e) >= swap.ABLE]
        row = {"models": len(arm), "able": len(able), "own": describe(map(swap.own_score, arm)),
               "swap": describe(map(swap.swap_score, arm)), "able own": describe(map(swap.own_score, able)),
               "able swap": describe(map(swap.swap_score, able)), "able loss": describe(map(swap.loss, able)),
               "able, one tick after the swap": describe(swap.swap_score(e, 4, "single") for e in able),
               "at 0.9 or more": [sum(f(e) >= rhythm.THRESHOLD for e in arm) for f in (swap.own_score, swap.swap_score)],
               "oscillating": sum(readout.energy_range(e) >= readout.SETTLED for e in arm)}
        small = [e["change"] for e in able if "change" in e]
        if small:
            row["able, 5x5 problems solved"] = {v: describe(change.solved(c, "5x5", v) for c in small) for v in ("zero", *SMALL[6])}
        out[f"{key[0]}x{key[0]}/{key[1]}/{key[2]}"] = row
    return out


def decide(entries: list) -> dict:
    good = [e for e in entries if e["status"] == "evaluated"]
    platform_arms = [[e for e in good if e["study"] in heldout.PRIMARY_STUDIES and e["variant"] == v] for v in (LAYERNORM, ASTRO)]
    result = {"rule": DECISION_RULE, "evaluated": len(good),
              "notEvaluated": [f"{e['study']}/{e['run']}" for e in entries if e not in good]}
    if all(len(arm) == PLATFORM_ARM for arm in platform_arms):
        first = rhythm.compare(*([swap.swap_score(e) for e in arm] for arm in platform_arms))
        result.update(verdict=swap.name_first(first), primary=first,
                      usualTest=rhythm.compare(*([swap.own_score(e) for e in arm] for arm in platform_arms)))
    else:
        result.update(verdict="incomplete")
    result["groups"] = {name: group_verdict([e for e in good if (study_of(e), e["variant"]) in members], wanted)
                        for name, (members, wanted) in GROUPS.items()}
    result["table"] = table(good)
    return result


def pack(part: str, output: Path, commit: str | None, root: Path) -> dict:
    """This code and run.json/model-final.pt of each network, each checked against its run.json hash."""
    source = Path(__file__).resolve().parent
    files = {f"nglattice/{p.name}": p.read_bytes() for p in sorted(source.glob("*")) if p.suffix in (".py", ".json")}
    found = {}
    with zipfile.ZipFile(root / "runs/colab-heldout/heldout-packet.zip") as old:
        for name in sorted(old.namelist()):
            bits = name.split("/")
            if bits[0] == "models" and bits[-1] == "run.json" and bits[1] in PARTS[part]:
                if bits[1] == "h1-7x7" and json.loads(old.read(name))["variant"] in swap.SEVEN:
                    continue  # already in the swap check
                found["/".join(bits[1:3])] = old.read(name), old.read("/".join(bits[:3]) + "/model-final.pt")
    if NET in PARTS[part]:
        for path in sorted((root / "runs/dt-reference").glob("*/models/*/run-*/run.json")):
            found[f"{path.parent.parent.name}/{path.parent.name}"] = path.read_bytes(), (path.parent / "model-final.pt").read_bytes()
    count: dict[str, int] = {}
    for base, (record, weights) in found.items():
        if heldout.sha256_bytes(weights) != json.loads(record)["files"]["model-final.pt"]:
            raise ValueError(f"{base}: the checkpoint is not the one its run.json recorded")
        files[f"models/{base}/run.json"], files[f"models/{base}/model-final.pt"] = record, weights
        study = NET if base.startswith(NET) else base.split("/")[0]
        count[study] = count.get(study, 0) + 1
    if count != PARTS[part]:
        raise ValueError(f"unexpected models: {count}, wanted {PARTS[part]}")
    manifest = {"commit": commit, "part": part, "models": count, "created": datetime.now(timezone.utc).isoformat(),
                "sets": fingerprints(), "files": {name: heldout.sha256_bytes(data) for name, data in files.items()}}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
        bundle.writestr("packet.json", json.dumps(manifest, indent=2))
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--part", choices=sorted(PARTS), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", default=None)
    p.add_argument("--root", type=Path, default=Path("."))
    p = sub.add_parser("run")
    p.add_argument("--approved-t4", action="store_true", help="confirm the approved T4; required")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    sub.add_parser("decide").add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "pack":
        manifest = pack(args.part, args.output, args.commit, args.root)
        print(args.output, manifest["models"], args.output.stat().st_size, "bytes sha256", heldout.sha256_file(args.output))
    elif args.command == "run":
        if not args.approved_t4:
            parser.error("--approved-t4 is required: the evaluation runs only on the approved T4")
        run(args.models, args.output)
    else:
        result = decide([e for folder in args.folders for e in readout.load(folder)])
        (args.folders[0] / "swap-wide.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k not in ("table", "rule")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
