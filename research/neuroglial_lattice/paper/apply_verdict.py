"""Put the prepared confirmation text of one verdict into the paper.

    python paper/apply_verdict.py --try confirmed --output <folder>/main.tex   # layout check, before the decision
    python paper/apply_verdict.py runs/confirm/fits/confirmation.json          # after the decision, edits main.tex

Every sentence comes from tmlr/confirm-readings.tex, which was written before any result was read; this script only
places it. It stops if a place in main.tex is not found exactly once. The verdict `reversed` changes the paper's main
claim, so main.tex is then rewritten by hand and this script refuses to edit it.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TMLR = Path(__file__).resolve().parent / "tmlr"
VERDICTS = ("confirmed", "confirmed-on-means-only", "confirmed-on-counts-only", "not-confirmed", "reversed", "incomplete")


def body(text: str) -> str:
    """A block without its comment lines."""
    return "\n".join(l for l in text.splitlines() if not l.startswith("%")).strip("\n")


def shared_blocks(shared: str) -> dict:
    out = {}
    for part in re.split(r"(?m)^% --- ", shared)[1:]:
        head, _, rest = part.partition("\n")
        out[head] = rest
    return out


def pick(blocks: dict, start: str) -> str:
    found = [v for k, v in blocks.items() if k.startswith(start)]
    if len(found) != 1:
        raise SystemExit(f"confirm-readings.tex: {len(found)} blocks start with {start!r}")
    return found[0]


def verdict_parts(text: str, verdict: str) -> dict:
    """results, abstract, conclusion (may be empty) and the verdict cell or full row of Table 1."""
    parts = re.split(r"(?m)^% -+ VERDICT: ([a-z-]+)$", text)
    sections = dict(zip(parts[1::2], parts[2::2]))
    if set(sections) != set(VERDICTS):
        raise SystemExit(f"confirm-readings.tex holds the verdicts {sorted(sections)}")
    out = {}
    for piece in re.split(r"(?m)^(?=% (?:Results paragraph|Abstract|Table 1|Conclusion))", sections[verdict])[1:]:
        key = re.match(r"% (\w+)", piece).group(1).lower()
        # "Abstract: no sentence. Table 1 verdict cell:" announces the table cell only
        key = "table" if key == "abstract" and "Table 1 verdict cell" in piece.splitlines()[0] else key
        out[key] = body(piece)
    return out


def table_row(text: str, verdict: str) -> str:
    row = verdict_parts(text, "confirmed")["table"]
    if verdict == "confirmed":
        return row
    if verdict == "incomplete":  # no gap is claimed in Table 1
        row = re.sub(r"(?s)\n  & \\numConfGap.*?& Confirmed", lambda m: "\n  & Fewer than 26 seeds in one arm & Confirmed", row)
    cell = verdict_parts(text, verdict)["table"].strip()
    if not cell.startswith("& ") or row.count("& Confirmed \\\\") != 1:
        raise SystemExit("the Table 1 row does not have the expected shape")
    return row.replace("& Confirmed \\\\", cell)


def apply(main: str, readings: str, verdict: str, unexposed_incomplete: bool) -> str:
    shared, _, rest = readings.partition("% " + "=" * 104 + " VERDICTS")
    if not rest:
        raise SystemExit("confirm-readings.tex has no VERDICTS line")
    blocks, v = shared_blocks(shared), verdict_parts(rest, verdict)

    def once(old: str, new: str) -> None:
        nonlocal main
        if main.count(old) != 1:
            raise SystemExit(f"main.tex: found {main.count(old)} times, expected once: {old[:70]!r}")
        main = main.replace(old, new)

    once("and the reference study (Section~\\ref{sec:reference}) trained the networks of\n"
         "Table~\\ref{tab:reference}; all of these ran on free NVIDIA T4 GPUs (Colab and Kaggle)",
         body(pick(blocks, 'Section "Task and protocol"')))
    rule = body(pick(blocks, 'Section "Predeclared decision rules": a new item'))
    once("\\end{itemize}\nThese are fixed thresholds", rule + "\n\\end{itemize}\nThese are fixed thresholds")
    once("under a rule written before\nits archive was opened.",
         "under a rule written before\nits archive was opened.\n\n" + body(pick(blocks, 'Section "Predeclared decision rules", dev')))
    once("Two further checks, each declared before its runs, asked whether the tuning verdict and the held-out verdict survive\n"
         "training the same seeds again.", body(pick(blocks, "Introduction")))
    results = pick(blocks, "Results: a new subsection")
    marker = "% (one VERDICT paragraph goes here, then the table and the figure)"
    if results.count(marker) != 1:
        raise SystemExit("confirm-readings.tex: the place of the verdict paragraph is not marked once")
    paragraph = v["results"]
    if verdict != "incomplete":
        descriptive = pick(blocks, "Descriptive sentences")
        always, _, tail = descriptive.partition("% Amendment 10")
        normal, _, short = tail.partition("% If it is incomplete:")
        paragraph += "\n\n" + body(always) + "\n" + body(short if unexposed_incomplete else normal.partition("\n")[2])
    once("\\subsection{Reference: the Deep Thinking recall network on our task}",
         body(results.replace(marker, paragraph)) + "\n\n\\subsection{Reference: the Deep Thinking recall network on our task}")
    once("The rules we fixed were stated on\nmeans and their verdicts stand; a follow-up should predeclare the count of seeds that extrapolate as well.",
         body(pick(blocks, 'Section "Seeds split')))
    once("5--15 seeds per arm (2 per setting", "5--30 seeds per arm (2 per setting")
    once("the tuning study, the two checks and the reference network", "the tuning study, the three checks and the reference network")
    once("of the 30 platform-check reruns and of the reference fits",
         "of the 30 platform-check reruns, of the confirmation's fits and of the reference fits")
    once("  & No shift; not shown; \\textbf{not replicated} \\\\\n\\bottomrule",
         "  & No shift; not shown; \\textbf{not replicated} \\\\\n" + table_row(rest, verdict) + "\n\\bottomrule")
    once("reproduction and platform checks were declared after the verdicts that prompted them.}",
         "reproduction and platform checks were declared after the verdicts that prompted them, and the confirmation after a\n"
         "pre-submission review.}")
    if v.get("abstract"):
        once("short of the bar fixed in advance. Trained on", "short of the bar fixed in advance.\n" + v["abstract"] + "\nTrained on")
    if v.get("conclusion"):
        once("territory size were tuned. The margins are", "territory size were tuned.\n" + v["conclusion"] + "\nThe margins are")
    return main


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("confirmation", type=Path, nargs="?", help="confirmation.json, written by nglattice.confirm decide")
    parser.add_argument("--try", dest="attempt", choices=VERDICTS, help="layout check only; needs --output")
    parser.add_argument("--unexposed-incomplete", action="store_true", help="with --try: the check without r1 is incomplete")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if bool(args.attempt) == bool(args.confirmation):
        parser.error("give either confirmation.json or --try")
    if args.attempt:
        if args.output is None or args.output.resolve().parent == TMLR:
            parser.error("--try writes only outside paper/tmlr; give --output")
        verdict, short = args.attempt, args.unexposed_incomplete
    else:
        record = json.loads(args.confirmation.read_text(encoding="utf-8"))
        verdict, short = record["verdict"], record["withoutExposed"]["verdict"] == "incomplete"
        if verdict == "reversed":
            raise SystemExit("verdict reversed: the paper is rewritten by hand around it, as fixed in the rule")
    out = args.output or TMLR / "main.tex"
    text = apply((TMLR / "main.tex").read_text(encoding="utf-8"),
                 (TMLR / "confirm-readings.tex").read_text(encoding="utf-8"), verdict, short)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"{out}: verdict {verdict}")
    if verdict == "not-confirmed":
        print("BY HAND: wherever the tuned astrocyte is said to stay behind LayerNorm in the abstract, introduction and "
              "conclusion, add that the confirmation did not reproduce the gap.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
