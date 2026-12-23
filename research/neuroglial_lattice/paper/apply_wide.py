"""Put the prepared text of the wider read-out check into the paper, after paper/apply_rhythm.py.

    python paper/apply_wide.py --try holds recovers no-gain --main <main.tex>      # layout check, before the decision
    python paper/apply_wide.py <results folder>/wide.json                          # after the decision, edits main.tex

Every sentence comes from tmlr/wide-readings.tex, written before any result was read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from apply_rhythm import TMLR, blocks

QUESTIONS = (("rhythm", "rhythm"), ("sevenBySeven", "seven"), ("deepThinking", "net"))


def apply(main: str, readings: str, verdicts: tuple) -> str:
    b = blocks(readings)
    rhythm, seven, net = verdicts

    def once(old: str, new: str) -> None:
        nonlocal main
        if main.count(old) != 1:
            raise SystemExit(f"main.tex: found {main.count(old)} times, expected once: {old[:70]!r}")
        main = main.replace(old, new)

    text = "\n".join((b["intro"], b[f"rhythm-{rhythm}"], b[f"seven-{seven}"], b[f"net-{net}"]))
    once("both could follow from how a model was trained.\n", "both could follow from how a model was trained.\n\n" + text + "\n")
    once("but over all\nstudies the lattices", "but over the\nstudies above the lattices")
    row = b["row"].replace("@VERDICT@", "; ".join((b[f"row-rhythm-{rhythm}"], b[f"row-{seven}"], b[f"row-{net}"])))
    end = "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n\\paragraph{Contributions.}"
    once(end, row + "\n" + end)
    once("the read-out check covers\n        the $5\\times5$ task only.", b["limitation"])
    if net != "incomplete":
        once("held-out sets\n(Table~\\ref{tab:reference}).", "held-out sets\n(Table~\\ref{tab:reference}). " + b["reference"])
    last = main.index("\\end{itemize}", main.index("\\label{sec:rules}"))
    main = main[:last] + b["rule"] + "\n" + main[last:]
    words = [w for w in ("two", "three") if f"This is why the last {w} rules count" in main]
    once(f"This is why the last {words[0]} rules count", "This is why the comparisons from the confirmation on count")
    once("the per-tick records of the read-out check", "the per-tick records of the wider read-out check, of the read-out check")
    once("\\input{generated/readout.tex}\n", "\\input{generated/readout.tex}\n")  # still there: the new table follows the old order
    once("\\input{generated/platform_seeds.tex}\n", "\\input{generated/platform_seeds.tex}\n\\input{generated/wide.tex}\n")
    return main


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", type=Path, nargs="?", help="wide.json, written by nglattice.readout_wide decide")
    parser.add_argument("--try", dest="attempt", nargs=3, metavar=("RHYTHM", "SEVEN", "NET"), help="layout check only; needs --main")
    parser.add_argument("--main", type=Path, default=TMLR / "main.tex")
    args = parser.parse_args(argv)
    if bool(args.attempt) == bool(args.record):
        parser.error("give either wide.json or --try")
    if args.attempt and args.main.resolve() == (TMLR / "main.tex").resolve():
        parser.error("--try writes only outside paper/tmlr; give --main")
    if args.attempt:
        verdicts = tuple(args.attempt)
    else:
        record = json.loads(args.record.read_text(encoding="utf-8"))
        verdicts = tuple(record[key]["verdict"] for key, _ in QUESTIONS)
        if "\\numWideOscN" not in (TMLR / "generated" / "numbers.tex").read_text(encoding="utf-8"):
            raise SystemExit("run paper/build.py --wide first: its numbers are not there")
    text = apply(args.main.read_text(encoding="utf-8"), (TMLR / "wide-readings.tex").read_text(encoding="utf-8"), verdicts)
    args.main.write_text(text, encoding="utf-8", newline="\n")
    print(args.main, *verdicts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
