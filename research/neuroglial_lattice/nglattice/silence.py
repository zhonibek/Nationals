"""The silence check: does one normalization per cell keep every cell busy, and is that why the input is quiet? Evaluation only.

    python -m nglattice.silence run --approved-t4 --packets <folder with the parts of the reading check's packets> --output <dir>
    python -m nglattice.silence decide <dir>                                                  # writes silence.json into it

The reading check (nglattice.reading) asks whether networks miss the next maze because their input is quiet next to their own activity.
This one asks where the quiet comes from. A normalization brings its pool to one size. If the pool is a single cell, a cell with nothing
to say is made as loud as the others; if it is a territory, a few cells can be loud and the rest silent. The rule below was fixed after a
look at 33 networks and before any other network was measured (README, "The silence check"). Only `run` needs PyTorch.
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

from . import heldout, reading
from .tuning import describe

PACKETS = {"reading-layernorm": "bf99c73d23682f87a7e4a6892951ba7308e2a90faa50c0aa808611395134977b",
           "reading-others": "1bc3316ccf160705b2cafe35b1c18fc39bbbcb1513b40a73d1302d53c334f910"}
# Networks of the look at silence, besides the six LayerNorm networks of the reading check's look and the progressive arm.
LOOKED = reading.LOOKED | {9_550_002, 9_550_005, 9_550_006, 9_530_004, 9_530_005, 9_560_000, 9_560_004}
FRESH = {"layernorm": 54, "territory": 17, "astro": 33, "onecell": 18}
QUIET, TOP, SAME = 0.5, 0.95, (0.8, 1.25)
PAIRS = {"territory over cell": ("territory", "layernorm"), "astrocyte over one cell": ("astro", "onecell")}
DECISION_RULE = (
    "The silence check (predeclared 2026-12-27, after a look at 33 trained networks, before the verdict of the reading check was known). "
    "Trained networks only, no training, the 512 mazes of the reading check. Each network runs a maze for 4T = 128 ticks from a blank "
    "state; everything is measured in the last 14 of them. The activity of a cell is the root mean square of its channels. A cell is quiet "
    "if its activity is below half of the 95th percentile over all cells of all six layers and all mazes of the set; the quiet share of a "
    "network is the share of its cells that are. What one opened wall adds and loudness are those of the reading check. All numbers are "
    "means over the two sets. Networks that were looked at do not count, which leaves 54 LayerNorm networks with one mean and variance per "
    "cell, 17 with one per territory, 33 original astrocyte networks and 18 whose units see one cell. Question 1, the pool: "
    "pool-allows-silence if the quiet share is higher with a territory than with a cell, and higher in the original astrocytes than in "
    "those that see one cell, each by more than 2 pooled s.e.; not-shown otherwise. Question 2, the input itself: same-input if in both "
    "pairs the ratio of the mean sizes of what one opened wall adds is between 0.8 and 1.25; other-input otherwise. Question 3, within one "
    "kind of network: goes-with-loudness if over the 54 LayerNorm networks the Spearman correlation between quiet share and loudness is "
    "positive with p < 0.01 (two-sided, 100,000 permutations); not-shown otherwise. Verdict: silence if the three answers are "
    "pool-allows-silence, same-input and goes-with-loudness; partly if one or two of them are; no if none is; incomplete if a network is "
    "missing. Question 4, another platform: question 3 for the 15 LayerNorm networks trained on the MI300X, with p < 0.05. Everything else "
    "is descriptive: cells below a quarter and a tenth, the layers one by one, and how the quiet share goes with the scores after a change."
)


# --------------------------------------------------------------------------------------------------------- GPU side

def measure(model, x_np, device, ticks: int = reading.CHANGE) -> dict:
    """The usual run on one set of mazes, all at once."""
    import torch

    x, depth = torch.from_numpy(x_np).to(device), model.config.depth
    centred = lambda v, dim: v - v.mean(dim, keepdim=True)
    model.eval()
    with torch.no_grad():
        encoded = model.encode(x).unsqueeze(2)
        sound = torch.cat([encoded, encoded.new_zeros(len(x), encoded.shape[1], depth - 1, *x.shape[-2:])], 2)
        h, activity, drives = torch.zeros_like(sound), 0.0, []
        state = model.astro.init_state(h) if model.astro is not None else None
        for t in range(1, ticks + 1):
            if t > ticks - reading.WINDOW:
                recurrent, heard = model.drive(h, sound)
                drives.append(centred((recurrent + heard)[:, :, 0], 1).pow(2).mean())
            h, state = model.tick(h, sound, state)
            if t > ticks - reading.WINDOW:
                activity = activity + h.pow(2).mean(1).sqrt() / reading.WINDOW  # (mazes, layer, H, W)
        cells = x.new_zeros(2, x.shape[1], 1, 1)
        cells[1, 0] = 1.0  # a wall and an open cell
        wall, opened = model.heard(model.encode(cells).unsqueeze(2)).flatten(1)
        step = centred(opened - wall, 0).pow(2).mean().sqrt()
        top = np.quantile(activity.double().cpu().numpy(), TOP)
        share = lambda part, below: float((activity[:, part] < below * top).double().mean())
        every = slice(None)
        return {"quiet": share(every, QUIET), "belowQuarter": share(every, 0.25), "belowTenth": share(every, 0.1),
                "quietByLayer": [share(slice(z, z + 1), QUIET) for z in range(depth)], "top": float(top),
                "wallAdds": float(step), "drive": float(torch.stack(drives).mean().sqrt()), "loudness": float((step / torch.stack(drives).sqrt()).mean())}


def packets(folder: Path) -> dict:
    """The two packets of the reading check, joined from their parts and checked."""
    found = {}
    for name, digest in PACKETS.items():
        data = b"".join(p.read_bytes() for p in sorted(Path(folder).rglob(f"{name}-0*.bin")))
        if heldout.sha256_bytes(data) != digest:
            raise ValueError(f"{name}: the parts do not give the recorded packet")
        found[name] = data
    return found


def run(folder: Path, output: Path, device=None, count: int | None = None) -> dict:
    """Measure every network of the reading check. Prints progress only."""
    import torch

    gpu = heldout.require_t4() if device is None else str(device)
    device = torch.device("cuda") if device is None else torch.device(device)
    started, clock, sets, entries = datetime.now(timezone.utc), time.monotonic(), reading.build(count), []
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as scratch:
        for data in packets(folder).values():
            with zipfile.ZipFile(io.BytesIO(data)) as bundle:
                bundle.extractall(scratch, [n for n in bundle.namelist() if n.startswith("models/") and ".." not in n.split("/")])
        runs = sorted(p.parent for p in Path(scratch).glob("models/*/run-*/run.json"))
        for index, run_dir in enumerate(runs, 1):
            model, record, digest = heldout.load_model(run_dir, device)
            study = run_dir.parent.name
            entries.append({"study": study, "run": run_dir.name, "variant": record["variant"], "seed": record["seed"], "modelSha256": digest,
                            "group": reading.group_of(study, record["variant"], float(record["args"].get("progressive") or 0)),
                            "silence": {k: measure(model, x, device) for k, (x, _) in sets.items()}})
            if index % 20 == 0 or index == len(runs):
                print(f"{index}/{len(runs)}", flush=True)
    result = {"rule": DECISION_RULE, "entries": entries, "sets": reading.fingerprints(count), "countOverride": count, "packets": PACKETS,
              "started": started.isoformat(), "seconds": round(time.monotonic() - clock, 1),
              "runtime": {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
                          "numpy": np.__version__, "platform": platform.platform()}}
    (output / "measures.json").write_text(json.dumps(result), encoding="utf-8")
    return result


# ------------------------------------------------------------------------------------------------------ numpy only

def value(entry: dict, key: str) -> float:
    return statistics.fmean(entry["silence"][k][key] for k in reading.SETS)


def further(high: list, low: list, key: str) -> dict:
    a, b = describe(value(e, key) for e in high), describe(value(e, key) for e in low)
    pooled = (a["se"] ** 2 + b["se"] ** 2) ** 0.5
    return {"higher": a, "lower": b, "difference": a["mean"] - b["mean"], "pooledSe": pooled, "beyond": a["mean"] - b["mean"] > 2 * pooled,
            "ratio": a["mean"] / b["mean"] if b["mean"] else None}


def decide(entries: list) -> dict:
    groups = {name: [e for e in entries if e["group"] == name] for name in reading.GROUPS}
    fresh = {name: [e for e in groups[name] if e["seed"] not in LOOKED] for name in FRESH}
    result = {"rule": DECISION_RULE, "networks": {k: len(v) for k, v in groups.items()}, "fresh": {k: len(v) for k, v in fresh.items()}}
    if result["networks"] != reading.GROUPS or result["fresh"] != FRESH:
        return {**result, "verdict": "incomplete"}
    quiet = {name: further(fresh[a], fresh[b], "quiet") for name, (a, b) in PAIRS.items()}
    walls = {name: further(fresh[a], fresh[b], "wallAdds") for name, (a, b) in PAIRS.items()}
    along = lambda group: reading.spearman([value(e, "quiet") for e in group], [value(e, "loudness") for e in group])
    within, other = along(fresh["layernorm"]), along(groups["layernorm-mi300x"])
    answers = {"pool": "pool-allows-silence" if all(v["beyond"] for v in quiet.values()) else "not-shown",
               "input": "same-input" if all(SAME[0] <= v["ratio"] <= SAME[1] for v in walls.values()) else "other-input",
               "within": "goes-with-loudness" if within["r"] > 0 and within["p"] < reading.ALPHA else "not-shown"}
    right = sum(answers[k] == w for k, w in (("pool", "pool-allows-silence"), ("input", "same-input"), ("within", "goes-with-loudness")))
    table = {name: {"networks": len(group), **{key: describe(value(e, key) for e in group) for key in ("quiet", "belowQuarter", "belowTenth", "wallAdds", "drive", "loudness")},
                    "quietByLayer": [statistics.fmean(statistics.fmean(e["silence"][k]["quietByLayer"][z] for k in reading.SETS) for e in group) for z in range(6)]}
             for name, group in groups.items()}
    return {**result, "verdict": ("no", "partly", "partly", "silence")[right], "answers": answers, "quiet": quiet, "wallAdds": walls, "within": within,
            "secondPlatform": {"verdict": "goes-with-loudness" if other["r"] > 0 and other["p"] < reading.ALPHA_SMALL else "not-shown", **other},
            "table": table}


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
    else:
        result = decide(json.loads((args.folder / "measures.json").read_text(encoding="utf-8"))["entries"])
        (args.folder / "silence.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        quiet = lambda v: {k: quiet(w) for k, w in v.items() if k != "values"} if isinstance(v, dict) else v
        print(json.dumps(quiet({k: v for k, v in result.items() if k not in ("table", "rule")}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
