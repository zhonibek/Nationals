"""Interactive companion of the read-out check: one offline HTML file with the per-tick accuracy of its 150 models.

    python paper/build_explorer.py --readout <main results> <replication results> [--output paper/explorer/explorer.html]

The page shows measured values only. It names neither the authors nor the repository, so it can go into the supplement.
"""
from __future__ import annotations

import argparse
import array
import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build import CONFIRM_SELECTED, READ_T, load_readout, read_arm  # noqa: E402

SETS, MODES, TICKS = ("same-in", "same-long", "larger"), (1, 7, 14, 21, 28), 4 * READ_T
LN = ("leaky-layernorm", "LayerNorm", "LayerNorm", "ln")
TUNED = (CONFIRM_SELECTED, "tuned astrocyte", "tuned", "variant")
ORIGINAL = ("leaky-astro", "original astrocyte", "original", "original")
DAMPED = ("leaky-astro-pd", "damped astrocyte", "damped", "variant")
STUDIES = [
    ("astro-confirm", "Confirmation: LayerNorm and the tuned astrocyte, 30 seeds each", (LN, TUNED),
     "Predeclared comparison. Single tick: LayerNorm leads. Averaged over 14 ticks: the gap is not shown (1.97 s.e. against a "
     "bar of 2), which is not evidence that the arms are equal. The other windows are descriptive."),
    ("astro-tuning-b", "Tuning study, stage B: the same two arms, 15 seeds each", (LN, TUNED),
     "Descriptive in the read-out check. Averaging closes less of the gap here."),
    ("platform-t4", "Platform check: LayerNorm and the original astrocyte, 15 seeds each", (LN, ORIGINAL),
     "Descriptive, on seeds known before. It is a lead to be tested on fresh seeds, not a result."),
    ("damping", "Damping study: LayerNorm, original and damped astrocyte, 10 seeds each", (LN, ORIGINAL, DAMPED),
     "Descriptive in the read-out check. Trained on another GPU platform."),
]


def payload(entries) -> dict:
    values, seeds, studies = array.array("H"), [], []
    counts = [entries[0]["sets"][s]["count"] for s in SETS]
    for prefix, name, wanted, status in STUDIES:
        arms = []
        for variant, title, short, colour in wanted:
            models = []
            for e in sorted(read_arm(entries, prefix, variant), key=lambda e: e["seed"]):
                models.append(len(seeds))
                seeds.append(e["seed"])
                for s, count in zip(SETS, counts):
                    record = e["sets"][s]
                    if record["count"] != count:
                        raise SystemExit(f"{e['study']} {e['run']}: {s} has {record['count']} mazes, expected {count}")
                    for w in MODES:
                        curve = (record["single"] if w == 1 else record["averaged"][str(w)])[:TICKS]
                        values.extend(65535 if v is None else round(v * count) for v in curve)
            arms.append(dict(name=title, short=short, colour=colour, models=models))
        studies.append(dict(name=name, status=status, arms=arms))
    if sys.byteorder != "little":
        values.byteswap()
    return dict(ticks=TICKS, modes=MODES, counts=counts, seeds=seeds, studies=studies,
                values=base64.b64encode(values.tobytes()).decode("ascii"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--readout", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=HERE / "explorer" / "explorer.html")
    args = parser.parse_args()
    data = payload([e for folder in args.readout for e in load_readout(folder)])
    page = (HERE / "explorer" / "template.html").read_text(encoding="utf-8")
    if page.count("/*DATA*/null") != 1:
        raise SystemExit("template.html: the place for the data is not found exactly once")
    args.output.write_text(page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":"))),
                           encoding="utf-8", newline="\n")
    print(args.output, len(data["seeds"]), "models,", args.output.stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
