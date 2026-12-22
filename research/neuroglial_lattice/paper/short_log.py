"""Render the condensed research log (paper/short-log.md) for the supplement.

    python paper/short_log.py runs/confirm                          # draft, writes paper/build/short-log-draft.md
    python paper/short_log.py runs/confirm --verdict <text.md>      # final, writes paper/build/short-log.md

The table of confirmation fits comes from the campaign files, the archives' names and hashes and the loss markers'
names. The draft opens no archive and no fit record, so it keeps the study blind. The final version is for after the
decision: it also reads the start time, end time and GPU of each fit from its fit.json, and it needs the verdict text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = timezone(timedelta(hours=5))
LIGHTNING = {"a-03", "a-04", "a-24", "a-25", "a-26", "a-27", "a-28", "a-29"}  # amendments 5 and 6
REPLACES = {"r1": "b-23", "r2": "a-05", "r3": "a-10", "r4": "b-24", "r5": "b-28", "r6": "b-29",
            "r7": "b-06"}
SHORT = {"leaky-astro-t2-244": "`t2-244`", "leaky-layernorm": "LayerNorm"}


def planned(confirm: Path) -> list:
    """(label, study, run record, archive path) of the 60 planned fits and every prepared replacement."""
    rows = []
    for c in "ab":
        campaign = json.loads((confirm / f"campaign-{c}.json").read_text(encoding="utf-8"))
        for i, run in enumerate(campaign["runs"]):
            rows.append((f"{c}-{i:02d}", campaign["study"], run, confirm / "out" / f"{campaign['study']}-run-{i:02d}.zip"))
    for path in sorted((confirm / "replace").glob("campaign-r*.json"), key=lambda p: int(p.stem.split("-r")[1])):
        campaign = json.loads(path.read_text(encoding="utf-8"))
        rows.append((path.stem.split("-")[1], campaign["study"], campaign["runs"][0],
                     confirm / "replace" / "out" / f"{campaign['study']}-run-00.zip"))
    return rows


def fit_times(confirm: Path, study: str, run: str) -> tuple:
    """Start, end and GPU of one fit. Reads fit.json, so it is called only after the decision."""
    record = json.loads((confirm / "fits" / f"{study}-{run}" / "fit.json").read_text(encoding="utf-8"))
    start, end = (datetime.fromisoformat(record[k]).astimezone(LOCAL).strftime("%m-%d %H:%M")
                  for k in ("started", "finished"))
    gpu = re.search(r"GPU-([0-9a-f]{8})", json.dumps(record["identity"]))
    return start, end, gpu.group(1) if gpu else "?"


def table(confirm: Path, final: bool) -> tuple:
    rows = planned(confirm)
    replaced_by = {lost: r for r, lost in REPLACES.items()}
    prepared = {label for label, *_ in rows if label.startswith("r")}
    if prepared != set(REPLACES):
        raise SystemExit(f"replacements {sorted(prepared)} do not match the list in short_log.py and short-log.md")
    head = ["Fit", "Variant", "Seed", "Platform", "State", "Archive SHA-256"] + (["Start", "End", "GPU"] if final else [])
    lines, kept, lost, pending = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)], {}, 0, 0
    for label, study, run, archive in rows:
        marker = confirm / "colab" / f"{label}-lost.txt"
        extra = ["–"] * 3
        if archive.exists():
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            state, sha = "preserved", f"`{digest[:8]}…{digest[-4:]}`"
            kept[run["variant"]] = kept.get(run["variant"], 0) + 1
            if label in REPLACES:
                state = f"preserved, replaces {REPLACES[label]}"
            if final:
                extra = list(fit_times(confirm, study, run["run"]))
        elif marker.exists():
            if label not in replaced_by:
                raise SystemExit(f"{label} is lost but has no replacement in short_log.py")
            state, sha, lost = f"lost, replaced by {replaced_by[label]}", "–", lost + 1
        else:
            state, sha, pending = "not run", "–", pending + 1
        platform = "–" if state == "not run" else "Lightning AI" if label in LIGHTNING else "Colab"
        lines.append("| " + " | ".join([label, SHORT[run["variant"]], f"{run['seed']:,}", platform, state, sha]
                                       + (extra if final else [])) + " |")
    if lost != len(REPLACES):
        raise SystemExit(f"{lost} loss markers but {len(REPLACES)} replacements")
    total = sum(kept.values())
    summary = (f"Preserved: {total} fits, {kept.get('leaky-astro-t2-244', 0)} `t2-244` and "
               f"{kept.get('leaky-layernorm', 0)} LayerNorm. Lost and replaced: {lost}. Not run: {pending}.")
    if final:
        summary += " Times are local (UTC+5), 2026; the GPU column gives the first block of its UUID."
    return summary + "\n\n" + "\n".join(lines), pending


def render(confirm: Path, verdict: str | None = None) -> str:
    """The condensed log. Without a verdict it is a draft that says so and reads no result record."""
    text = (HERE / "short-log.md").read_text(encoding="utf-8")
    final = verdict is not None
    if final and not (confirm / "fits" / "confirmation.json").exists():
        raise SystemExit("no confirmation.json: the decision has not been made, so only a draft can be rendered")
    fits, _ = table(confirm, final)
    first = (verdict.strip().splitlines() or [""])[0].strip("*. ") if final else "pending"
    if final and not first:
        raise SystemExit("the verdict text is empty")
    body = verdict.strip() if final else "*Pending: no result of this study has been read.*"
    for key, value in (("{{FITS}}", fits), ("{{VERDICT_SHORT}}", first), ("{{VERDICT}}", body)):
        if text.count(key) != 1:
            raise SystemExit(f"{key} must appear exactly once in short-log.md")
        text = text.replace(key, value)
    return text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("confirm", type=Path, help="the confirmation's run folder, runs/confirm")
    parser.add_argument("--verdict", type=Path, default=None,
                        help="text of the Result section; its first line is the short verdict for the first table")
    args = parser.parse_args(argv)
    verdict = args.verdict.read_text(encoding="utf-8") if args.verdict else None
    out = HERE / "build" / ("short-log.md" if verdict is not None else "short-log-draft.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text(render(args.confirm, verdict), encoding="utf-8", newline="\n")
    print(out, len(out.read_text(encoding="utf-8").splitlines()), "lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
