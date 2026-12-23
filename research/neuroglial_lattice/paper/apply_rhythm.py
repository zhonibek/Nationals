"""Put the prepared text of one verdict of the rhythm study into the paper.

    python paper/apply_rhythm.py --try astrocyte-better --output <folder>/main.tex    # layout check, before the decision
    python paper/apply_rhythm.py <results folder>/rhythm.json                         # after the decision, edits main.tex

Every sentence comes from tmlr/rhythm-readings.tex, written before any result was read; this script only places it and
stops if a place in main.tex is not found exactly once.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TMLR = Path(__file__).resolve().parent / "tmlr"
SHORT = {"astrocyte-better": "better", "astrocyte-better-on-means-only": "means", "astrocyte-better-on-counts-only": "counts",
         "not-confirmed": "not", "layernorm-better": "layernorm", "incomplete": "incomplete"}
LARGER = {"astrocyte-better-on-larger": "larger-better", "layernorm-better-on-larger": "larger-layernorm",
          "not-confirmed-on-larger": "larger-not"}


def blocks(text: str) -> dict:
    parts = re.split(r"(?m)^%% BLOCK (\S+)\n", text)
    found = list(zip(parts[1::2], (p.strip("\n") for p in parts[2::2])))
    if len(dict(found)) != len(found):
        raise SystemExit("rhythm-readings.tex: a block name appears twice")
    return dict(found)


def apply(main: str, readings: str, verdict: str, larger: str | None, worse_ticks: int) -> str:
    b, v = blocks(readings), SHORT[verdict]
    done = v != "incomplete"

    def once(start: str, end: str, new: str) -> None:
        """Replace the one passage from `start` up to and including the first `end` at or after it (it may lie inside `start`)."""
        nonlocal main
        if main.count(start) != 1:
            raise SystemExit(f"main.tex: found {main.count(start)} times, expected once: {start[:70]!r}")
        i = main.index(start)
        j = main.index(end, i) + len(end)
        main = main[:i] + new + main[j:]

    if v == "better":
        once("\\title{", "}\n", "\\title{" + b["title-better"] + "}\n")
    abstract = {"better": "abstract-better-worse-at-ticks" if worse_ticks else "abstract-better-not-worse-at-ticks"}
    once("With the\noriginal, untuned astrocyte every one", "needs fresh\nseeds.", "\n" + b[abstract.get(v, f"abstract-{v}")] + "\n")
    once("  \\item \\textbf{A lead.}", "we do not claim it.", b[f"bullet-{v}"])
    row = b["row"].replace("@RESULT@", b["row-result" if done else "row-result-incomplete"]).replace("@VERDICT@", b[f"row-verdict-{v}"])
    once("averaging recovers the answer \\\\\n", "\\bottomrule", "averaging recovers the answer \\\\\n" + row + "\n\\bottomrule")
    once("read-out check after an exploratory look at 20 of its 60 models.}", "read-out check after an exploratory look at 20 of its 60 models.}",
         "read-out check after an exploratory look at 20 of its 60 models, and the rhythm check after the descriptive part of the\n"
         "read-out check.}")
    once("\\subsection{A lead: the original astrocyte}", "\\subsection{A lead: the original astrocyte}",
         b["heading" if done else "heading-incomplete"])
    once("% The rhythm study (README", "subsection.\n", "")
    text = [b["why"], b[f"result-{v}"] + ("\n" + b[LARGER[larger]] if done else "")]
    text += [b["ticks"]] if done else []
    once("We report this as a lead and claim nothing from it.", "always oscillates.", "\n\n".join(text + [b["trap"]]))
    if done:
        once("  \\item \\textbf{Astrocyte design and tuning.}", "\\textbf{Astrocyte design and tuning.}",
             b["limitation"] + "\n  \\item \\textbf{Astrocyte design and tuning.}")
    once("        as descriptive.\n\\end{itemize}", "\\end{itemize}", "        as descriptive.\n" + b["rule"] + "\n\\end{itemize}")
    once("The original astrocyte,\nwhich never settled, kept the answer", "when the question was asked.", b[f"conclusion-{v}"])
    if done:
        once("This is why the last two rules count", "This is why the last two rules count", "This is why the last three rules count")
    once("the per-tick records of the read-out check,", "the per-tick records of the read-out check,",
         "the per-tick records of the read-out check" + (" and of the rhythm check," if done else ","))
    return main


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", type=Path, nargs="?", help="rhythm.json, written by nglattice.rhythm decide")
    parser.add_argument("--try", dest="attempt", choices=SHORT, help="layout check only; needs --output")
    parser.add_argument("--larger", choices=LARGER, default="not-confirmed-on-larger", help="with --try")
    parser.add_argument("--worse-ticks", type=int, default=None,
                        help="ticks of the last cycle at which LayerNorm is ahead by more than 2 s.e. (read_ from numbers.tex)")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if bool(args.attempt) == bool(args.record):
        parser.error("give either rhythm.json or --try")
    if args.attempt:
        if args.output is None or args.output.resolve().parent == TMLR:
            parser.error("--try writes only outside paper/tmlr; give --output")
        verdict, larger, worse = args.attempt, args.larger, 1 if args.worse_ticks is None else args.worse_ticks
    else:
        record = json.loads(args.record.read_text(encoding="utf-8"))
        verdict, larger = record["verdict"], record.get("largerVerdict")
        found = re.search(r"\\numRhyTickWorse\}\{(\d+)\}", (TMLR / "generated" / "numbers.tex").read_text(encoding="utf-8"))
        if verdict != "incomplete" and not found:
            raise SystemExit("run paper/build.py --rhythm first: its numbers are not there")
        worse = int(found[1]) if found else 0
    out = args.output or TMLR / "main.tex"
    text = apply((TMLR / "main.tex").read_text(encoding="utf-8"),
                 (TMLR / "rhythm-readings.tex").read_text(encoding="utf-8"), verdict, larger, worse)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"{out}: {verdict}, {larger}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
