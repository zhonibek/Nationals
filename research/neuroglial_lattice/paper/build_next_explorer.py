"""Interactive companion of the simpler paper: one offline HTML file with what every network answers on the next maze.

    python paper/build_next_explorer.py [--runs runs] [--output paper/explorer/next.html]

Reads the saved answers of the check cell by cell and the loudness of the reading check. The page shows measured values only and names neither the
authors nor the repository, so it can go into the supplement.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import statistics as st
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KINDS = {"layernorm": "LayerNorm per cell", "territory": "LayerNorm per 32 cells", "astro": "astrocyte per 32 cells", "onecell": "astrocyte per cell"}
SETS, EACH, GRID = ("read-in", "read-long"), 16, 11  # sixteen pairs of mazes from each set; the last row and column of the grid are padding


def payload(runs: Path) -> dict:
    folder = runs / "answers" / "out" / "lattices"
    record, verdict = (json.loads((folder / n).read_text(encoding="utf-8")) for n in ("record.json", "answers.json"))
    counted = {(n["study"], n["run"]): n for n in verdict["networks"]}
    loudness = {}
    for path in sorted((runs / "reading" / "out").glob("*/models/*/run-*.json")):
        e = json.loads(path.read_text(encoding="utf-8"))
        loudness[e["study"], e["run"]] = st.fmean(e["reading"][s]["loudness"] for s in SETS)
    with np.load(folder / "mazes.npz") as z:
        x, y = {s: z[f"{s}_x"] for s in SETS}, {s: z[f"{s}_y"] for s in SETS}
    size = x[SETS[0]].shape[-1]
    pack = lambda a: np.packbits(np.asarray(a).reshape(-1, size * size) > 0, axis=1).tobytes()
    # the mazes 1 to 17 of each set; pair p shows maze p + 1 and then maze p + 2
    mazes = b"".join(pack(np.stack([*x[s][k], y[s][k].reshape(size, size)])) for s in SETS for k in range(1, EACH + 2))
    networks, answers = [], []
    for n in record["networks"]:
        if n["group"] not in KINDS:
            continue
        c = counted[n["study"], n["run"]]
        with np.load(folder / n["answers"]) as z:
            for s in SETS:
                for k in range(1, EACH + 1):  # answer k belongs to the change from maze k to maze k + 1
                    answers += [z[f"{s}_blank"][k - 1].tobytes(), z[f"{s}_blank"][k].tobytes(), z[f"{s}_used"][k].tobytes(), z[f"{s}_loud"][k].tobytes()]
        shown = lambda key: round(c["used"][key], 4) if math.isfinite(c["used"][key]) else None
        networks.append({"kind": list(KINDS).index(n["group"]), "seed": n["seed"], "loudness": round(loudness[n["study"], n["run"]], 4), "usual": c["blank"]["score"], "next": c["used"]["score"], "fresh": shown("new"), "old": shown("old")})
    text = lambda b: base64.b64encode(b).decode("ascii")
    return {"kinds": list(KINDS.values()), "networks": networks, "size": size, "grid": GRID, "pairs": 2 * EACH, "first": [q * (EACH + 1) + k for q in range(2) for k in range(EACH)], "long": [0] * EACH + [1] * EACH,
            "maxLoudness": 1.0, "answers": text(b"".join(answers)), "mazes": text(mazes),
            "note": f"{len(networks)} networks trained on NVIDIA T4s. Scores and shares are means over 512 fresh mazes, half with paths as in training and half with paths up to twice as long; the page shows the first 32 pairs. "
                    "The shares of the two routes count the cells that lie on one of them only, over mazes whose predecessor was solved. The answer is averaged over the last 14 of 128 ticks."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=HERE.parent / "runs")
    parser.add_argument("--output", type=Path, default=HERE / "explorer" / "next.html")
    args = parser.parse_args()
    data = payload(args.runs)
    page = (HERE / "explorer" / "next-template.html").read_text(encoding="utf-8")
    if page.count("/*DATA*/null") != 1:
        raise SystemExit("next-template.html: the place for the data is not found exactly once")
    args.output.write_text(page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":"))), encoding="utf-8", newline="\n")
    print(args.output, len(data["networks"]), "networks,", args.output.stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
