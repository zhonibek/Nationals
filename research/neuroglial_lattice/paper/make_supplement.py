"""Build the anonymous supplementary ZIP for the TMLR submission (tmlr/listen.tex).

    sh paper/build_supplement.sh        # the full command, with every folder

Collects the code, tests, the condensed log (paper/short-log.md), the commit list (dates and subjects, no author
names), the per-run records and one checkpoint of every model, and the records of every check; replaces strings that identify
the author or their infrastructure; and refuses to write the archive if any identifying string is left in a text member.
`model-latest.pt` is left out: main() checks that it holds the same weights as `model-final.pt` before it drops a file.
"""
from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import short_log  # noqa: E402  (paper/short_log.py)

ROOT = HERE.parent  # research/neuroglial_lattice
DENY = re.compile(r"kassi|kassym|zh[ao]nibek|janibek|innotech|gmail|claude\.ai|roboproof|antigravity|129\.212|nationals|"
                  r"imagine[- ]cup|shared-docker|droplet-2026", re.I)
REPLACE = [
    (re.compile(r"/shared-docker/Nationals"), "/workspace/repo"),
    (re.compile(r"\(<https://claude\.ai/artifact/[^>]+>\)"), "(not included)"),
    (re.compile(r"the private RoboProof"), "the private"),
    (re.compile(r"runs/droplet-2026-11-13"), "runs/archive"),
    (re.compile(r"RoboProof/"), ""),
    (re.compile(r"C:([/\\]+)Users[/\\]+kassi\b"), r"C:\1Users\1author"),
    # The run log names the author's main Google account in a few 2026-12-16 entries; the log stays append-only.
    (re.compile(r" \(Zhanibek Kassimov\)|, Zhanibek Kassimov"), ""),
]
TEXT = {".py", ".sh", ".md", ".json", ".jsonl", ".csv", ".txt", ".log", ".tex", ".html"}

README = """# Supplementary material (anonymous)

Code and records for "{title}".
Table {summary} of the paper lists every check with its rule and outcome; the names below are those of its rows.

## Where to look

| Question | File |
|---|---|
| Was a rule fixed before its runs? | `log/CONDENSED_LOG.md`, `log/commits.txt` |
| What did the project ask before this paper? | `earlier.pdf`: text, rules, tables and figures of the first eleven checks |
| What exactly does a rule say? | `DECISION_RULE` in `code/nglattice/<check>.py`, the appendix with the rules, and `earlier.pdf` |
| Does a verdict follow from the records? | `code/recheck/`, one short script per check, sharing no code with `nglattice` |
| Where does a number in the paper come from? | `code/paper/build.py`, `build_merged.py`, `build_listen.py` |
| What does one network answer on the next maze? | `next.html` |
| How does one model behave over time? | `explorer.html` |

## Rebuild the numbers

Needs Python 3 with numpy, matplotlib and markdown. No GPU, no network, about a minute each.

```
cd code
python paper/build.py --packet ../records --heldout ../records/heldout-5x5 ../records/heldout-7x7 \\
  --reference ../records/reference --tuning-a ../records/tuning-stage-a --tuning-b ../records/tuning-stage-b \\
  --tuning-repro ../records/tuning-repro --platform ../records/platform-t4 --confirm ../records/confirm \\
  --readout ../records/readout-main ../records/readout-replication --rhythm ../records/rhythm --wide ../records/wide --no-pdf
python paper/build_merged.py --runs ../records
python paper/build_listen.py --runs ../records
python recheck/reading.py ../records/reading/out/reading-layernorm-results ../records/reading/out/reading-others-results
python recheck/published.py ../records/published/out
```

`build_listen.py` makes the numbers, tables and figures of the main text, `build_merged.py` those of the checks from the swap check to the early
change, `build.py` those of the usual test (`earlier.pdf`). All write LaTeX macros to `code/paper/tmlr/generated/`. Each recounts the verdicts it uses and
stops if one differs from the recorded one. How to call a `recheck` script is written in its first lines. Unit tests:
`cd code && python -m unittest discover -s tests` (also needs PyTorch).

## Contents

- `code/nglattice/`: model, tasks, trainer and the decision rules. Main text: `swap.py`, `swap_wide.py`, `change.py` (the next problem is missed), `reading.py`
  (what brings it back, and how loud it is), `exchange.py` (activity, loudness and size exchanged between networks), `borrowed.py` (LayerNorm in the architecture of Bansal et al.), `cause.py`, `onecell.py`, `early.py`, `silence.py` (why the input is quiet), `remedies.py`, `floor.py` (one constant in LayerNorm), `sudoku.py`, `sudoku_study.py`, `sudoku_quiet.py`, `published.py`,
  `recursive.py` (inference for the published networks), `oldanswer.py`, `newroute.py`, `answers.py` (what wrong answers show), `stream.py`, `louder.py`, `release.py`, `selfcheck.py`, `notice.py` (a pause, and an input that is loud where it changes), `hum.py` (a signal that all cells share, and the traces of the old maze), `pulse.py` (a rhythm in the input, and the swing of the astrocytes), `held.py` and `held_boards.py` (regulators held at one value, on mazes and on sudoku), `way.py` (louder signals from every layer to the next), `listening.py` (for how long a network needs its input), `further.py` (further training), `asked.py` (the same for sudoku networks, ours and published ones), `noise.py` (noise in place of used states). Appendix: `larger.py` (loudness on 7x7 mazes). Earlier studies: `campaign.py` (pilot, 7x7), `damping.py`, `heldout.py`, `tuning.py`,
  `platform_check.py`, `confirm.py`, `readout.py`, `rhythm.py`, `readout_wide.py`. `consumed_seeds.json` is the seed ledger.
- `code/tests/`: unit tests. `code/run_pilot.sh`, `code/run_study.sh`: launchers used on the training GPU of the first campaigns.
- `code/recheck/`: second counts of the verdicts, from the raw records only. All but `swap.py` were written before the result they
  count was known; `swap.py` was written for this archive, because the script used at the time was not kept.
- `code/paper/data/`: per-model output of `build.py`, the activity of the four networks of the figure on silence, written by `silence_example.py`, what the bottom layers show just before a change, written by `walls_before.py`, and the factors of the loudness of 80 networks, written by `loudness_gap.py`.
- `next.html`: an interactive page for the main text. Pick any of 135 networks and any of 32 pairs of mazes, and see its answers from a blank state, after another maze, and
  after a louder one. Built from `records/answers` and `records/reading` by `code/paper/build_next_explorer.py`.
- `explorer.html`: an interactive page for the read-out check (`earlier.pdf`). Both open in a browser and need no network.
- `log/CONDENSED_LOG.md`: a shortened version of the project log: every decision rule with the commit that fixed it
  before its runs, every amendment, verdict, lost run and deviation. Day-to-day operation is left out; the full log is
  available to the editor on request. `log/commits.txt`: the commits that touched the project (UTC time and subject), so that the
  order of rules and results can be checked.

Trained models. Each folder holds `run.json` (configuration, runtime, final development evaluation, file hashes) and
`model-final.pt`; fits trained on T4s come with `fit.json` (GPU identity, commands, exit codes, SHA-256 of every file) and logs.

- `records/cause-fits/`, `records/onecell-fits/`: the 40 and 20 fits behind Section "Why the input is quiet". `records/remedies-fits/`: the 60 fits of the remedies.
  `records/floor-fits/`: the six pilot fits with a constant in LayerNorm, two for each of three constants. The arm was not trained. `records/floor/`: what the pilots read, and the size of the drive.
- `records/sudoku/study/fits/`: the 100 sudoku networks, ten to a file, with their logs. `records/quiet/networks/`: those with a quiet board; `records/quiet/lost/` holds the
  marker of the one fit that was lost when its session was closed, and was run again.
- `records/pilot`, `h1-7x7`, `damping`, `progressive`: the 105 models of the first campaigns, trained on the MI300X.
- `records/reference/`: the fits of the Deep Thinking reference study; `lost/` holds the markers of the three
  fits whose runtime was lost before their archive was kept.
- `records/tuning-stage-a/`, `records/tuning-stage-b/`: the 12 and 30 fits of the tuning study, with `selection.json` and
  `decision.json`. `tuning-stage-a/notes/` holds the loss marker of fit 0 and its resolution (it was later found preserved).
- `records/tuning-repro/`: the reruns of the reproduction check, with `reproduction.json`. They are not part of the stage B verdict.
- `records/platform-t4/`: the reruns of the platform check, with `campaign.json` and `platform.json`.
- `records/confirm/`: the fits of the confirmation at 30 seeds per arm, with the campaign files and `confirmation.json`. Lost fits
  are listed in the condensed log. `records/rhythm-fits/`: the 20 original astrocytes of the rhythm check.
- The published networks are not included. `code/nglattice/published.py` names their public addresses, versions and hashes.

Records of evaluations, one JSON file per model or network, with the GPU, the software, the hashes of the problems and the verdict file.

- `records/swap/`, `change/`, `swap-wide/`, `cause/`, `onecell/`, `early/`, `reading/`, `remedies/`: result folders under `out/`, one per GPU of the session.
- `records/silence/`, `published/`, `oldanswer/`, `newroute/`, `answers/`, `stream/`, `louder/`, `selfcheck/`, `notice/`, `exchange/`, `hum/`, `pulse/`, `held/`, `way/`, `boards/`, `listening/`, `further/`, `asked/`, `noise/`, `borrowed/`, `sudoku/study/results/`, `quiet/results/`, `release/results/`, `larger/results/`: the other checks; `.npz` files hold the outcome of every puzzle. `further/` also has the weights of the networks after their further training (`<seed>-<arm>.pt`), and `further/look/` what a look with separate code measured in them. The weights of the sudoku networks after theirs (`asked/`, 180 MB) are left out for size; their hashes are in the `measures.json` next to them, and `asked/look/` has the look with separate code. `noise/` has the weights of the lattices after training from noise; those of the three published networks are left out in the same way. `noise/look/out/` is the look at the published networks, `noise/look/lattices/` that at the lattices.
- `records/heldout-5x5/`, `heldout-7x7/`, `readout-main/`, `readout-replication/`, `rhythm/`, `wide/`: the checks of the usual test. Their per-maze
  arrays are left out for size.

## What was changed or left out

Absolute paths in the run records and a few infrastructure names in the scripts and log were replaced. In `log/commits.txt` author
names are removed, and subjects that say on whose login a fit was run are shortened and marked `[shortened]`. The trainer saves the
final weights twice, as `model-final.pt` and with the step number as `model-latest.pt`. The second copy is left out; before that we checked
for every model that both hold the same weights. `fit.json` still lists its hash.{dropped} Nothing else was edited. The hashes of
`model-final.pt` in each `run.json` match the included files.
"""

CHECKS = ("swap", "change", "swap-wide", "cause", "onecell", "early", "reading", "remedies", "floor")  # result folders of our own networks under out/
FLAT = {"silence": "published/tools/recheck_silence.py", "published": "published/tools/recheck.py", "oldanswer": "oldanswer/tools/recheck.py",
        "newroute": "newroute/tools/recheck.py", "answers": "answers/tools/recheck.py", "stream": "stream/tools/recheck.py",
        "louder": "louder/tools/recheck.py", "selfcheck": "selfcheck/tools/recheck.py", "notice": "notice/tools/recheck.py", "exchange": "exchange/tools/recheck.py", "hum": "hum/tools/recheck.py", "pulse": "pulse/tools/recheck.py", "held": "held/tools/recheck.py", "way": "way/tools/recheck.py", "boards": "boards/tools/recheck.py", "listening": "listening/tools/recheck.py", "further": "further/tools/recheck.py", "asked": "asked/tools/recheck.py", "noise": "noise/tools/recheck.py", "borrowed": "borrowed/tools/recheck.py"}  # everything under out/ as it left the session, and the second script
LOGIN = re.compile(r"account|google|teammate|main-owned", re.I)


def scrub(text: str) -> str:
    for pattern, replacement in REPLACE:
        text = pattern.sub(replacement, text)
    return text


def neutral(subject: str) -> str:
    """The subject without the clauses that say on whose login a run was made."""
    if not LOGIN.search(subject):
        return subject
    head, colon, rest = subject.partition(": ")
    if LOGIN.search(head) or not colon:
        return "operational note [shortened]"
    rest = re.sub(r" ?\([^()]*\)", lambda m: "" if LOGIN.search(m.group()) else m.group(), rest)
    rest = "".join(part for part in re.split(r"(?=[;,] )", rest) if not LOGIN.search(part)).strip(" ;,")
    return f"{head}: {rest or 'operational note'} [shortened]"


def same_weights(latest: bytes, final: bytes) -> bool:
    import torch

    a, b = (torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)["state_dict"] for data in (latest, final))
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def commits() -> str:
    out = subprocess.run(["git", "log", "--date=iso-strict-local", "--format=%h %ad %s", "--", "."], cwd=ROOT,
                         capture_output=True, text=True, check=True, env={"TZ": "UTC", **__import__("os").environ,
                                                                           "TZ": "UTC"}).stdout
    lines = [f"{h} {when} {neutral(subject)}" for h, when, subject in (line.split(" ", 2) for line in out.splitlines())]
    return ("Commits touching the project directory, newest first (UTC). Author names are removed; [shortened] marks subjects\n"
            "without the words that say on whose login a fit was run.\n\n") + "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, nargs="+", required=True)
    parser.add_argument("--reference", type=Path, required=True, help="unpacked fit archives of the reference study")
    parser.add_argument("--lost", type=Path, nargs="*", default=[], help="exposure-loss markers of lost fits")
    parser.add_argument("--tuning-a", type=Path, default=None, help="unpacked stage A fits of the tuning study")
    parser.add_argument("--tuning-b", type=Path, default=None, help="unpacked stage B fits of the tuning study")
    parser.add_argument("--tuning-notes", type=Path, nargs="*", default=[], help="markers and notes of the tuning study")
    parser.add_argument("--tuning-repro", type=Path, default=None, help="unpacked reruns of the reproduction check")
    parser.add_argument("--platform", type=Path, default=None, help="unpacked reruns of the platform check")
    parser.add_argument("--confirm", type=Path, default=None, help="unpacked fits of the confirmation at 30 seeds")
    parser.add_argument("--confirm-notes", type=Path, nargs="*", default=[],
                        help="cell logs and loss markers of the confirmation")
    parser.add_argument("--confirm-root", type=Path, default=ROOT / "runs" / "confirm",
                        help="run folder of the confirmation, for the table in the condensed log")
    parser.add_argument("--readout", type=Path, nargs=2, default=None, help="main and replication results of the read-out check")
    parser.add_argument("--rhythm", type=Path, default=None, help="results of the rhythm study, with rhythm.json")
    parser.add_argument("--rhythm-fits", type=Path, default=None, help="unpacked fits of the rhythm study")
    parser.add_argument("--wide", type=Path, default=None, help="results of the wider read-out check, with wide.json")
    parser.add_argument("--checks", type=Path, default=None,
                        help="run folder with the later checks (swap, change, swap-wide, cause, onecell, early)")
    parser.add_argument("--no-weights", nargs="*", default=[], help="record folders whose weights are left out for size")
    parser.add_argument("--draft", action="store_true", help="build without the checks that have not ended")
    parser.add_argument("--verdict", type=Path, default=None, help="Result text of the condensed log (see short_log.py)")
    parser.add_argument("--output", type=Path, default=HERE / "build" / "supplement.zip")
    args = parser.parse_args(argv)
    if args.confirm and args.verdict is None:
        parser.error("--confirm needs --verdict, so that the condensed log is not shipped as a draft")
    if bool(args.rhythm) != bool(args.rhythm_fits):
        parser.error("--rhythm and --rhythm-fits go together")
    paper = (HERE / "tmlr" / "listen.tex").read_text(encoding="utf-8")
    title = re.search(r"\\title\{(.+?)\}\n", paper).group(1)
    summary = re.search(r"\\newlabel\{tab:summary\}\{\{(\d+)\}", (HERE / "tmlr" / "listen.aux").read_text(encoding="utf-8")).group(1)
    without = f" The weights of {', '.join(f'`records/{n}/`' for n in args.no_weights)} are left out for size; their records are complete, with the hashes in the `fit.json` or `run.json` next to them." if args.no_weights else ""
    members: dict[str, bytes] = {"README.md": README.replace("{title}", title).replace("{summary}", summary).replace("{dropped}", without).encode()}
    members["earlier.pdf"] = (HERE / "tmlr" / "earlier.pdf").read_bytes()
    if (HERE / "tmlr" / "earlier.pdf").stat().st_mtime < (HERE / "tmlr" / "earlier.tex").stat().st_mtime:
        parser.error("earlier.pdf is older than earlier.tex: run build_all.sh")
    for path in sorted((ROOT / "nglattice").iterdir()):  # code and the seed ledger (consumed_seeds.json)
        if path.is_file():
            members[f"code/nglattice/{path.name}"] = path.read_bytes()
    for path in sorted((ROOT / "tests").glob("*.py")):
        members[f"code/tests/{path.name}"] = path.read_bytes()
    for name in ("run_pilot.sh", "run_study.sh"):
        members[f"code/{name}"] = (ROOT / name).read_bytes()
    for name in ("build.py", "build_merged.py", "build_listen.py", "silence_example.py", "data/silence-example.json", "walls_before.py", "data/walls-before.json", "loudness_gap.py", "data/loudness-gap.json"):
        members[f"code/paper/{name}"] = (HERE / name).read_bytes()
    if args.readout:
        members["explorer.html"] = (HERE / "explorer" / "explorer.html").read_bytes()
        members["next.html"] = (HERE / "explorer" / "next.html").read_bytes()
        members["code/paper/build_next_explorer.py"] = (HERE / "build_next_explorer.py").read_bytes()
        members["code/paper/explorer/next-template.html"] = (HERE / "explorer" / "next-template.html").read_bytes()
        members["code/paper/build_explorer.py"] = (HERE / "build_explorer.py").read_bytes()
        members["code/paper/explorer/template.html"] = (HERE / "explorer" / "template.html").read_bytes()
    members["code/paper/data/per-model.csv"] = (HERE / "data" / "per-model.csv").read_bytes()
    verdict = args.verdict.read_text(encoding="utf-8") if args.verdict else None
    members["log/CONDENSED_LOG.md"] = short_log.render(args.confirm_root, verdict).encode()
    members["log/commits.txt"] = commits().encode()
    with zipfile.ZipFile(args.packet) as bundle:
        for name in bundle.namelist():
            m = re.match(r"^models/([a-z0-9-]+)/(run-\d+)/(run\.json|model-final\.pt)$", name)
            if m:
                members[f"records/{m.group(1)}/{m.group(2)}/{m.group(3)}"] = bundle.read(name)
    for archive in args.heldout:
        with zipfile.ZipFile(archive) as bundle:
            for name in bundle.namelist():
                m = re.match(r"^heldout-results-([57]x[57])/(.+)$", name)
                if m and not name.endswith("/") and m.group(2) != "packet.json":
                    members[f"records/heldout-{m.group(1)}/{m.group(2)}"] = bundle.read(name)
    for path in sorted(p for p in args.reference.rglob("*") if p.is_file()):
        rel = path.relative_to(args.reference).as_posix()
        if "/" in rel:  # files inside a fit folder; summary.json is rebuilt by `nglattice.colab summarize`
            members[f"records/reference/{rel}"] = path.read_bytes()
    for path in args.lost:
        members[f"records/reference/lost/{path.parent.name}-{path.name}"] = path.read_bytes()
    for stage, folder in (("tuning-stage-a", args.tuning_a), ("tuning-stage-b", args.tuning_b),
                          ("tuning-repro", args.tuning_repro), ("platform-t4", args.platform),
                          ("confirm", args.confirm)):
        if folder is None:
            continue
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            rel = path.relative_to(folder).as_posix()
            if "/" in rel or rel in ("selection.json", "decision.json", "reproduction.json", "campaign.json",
                                     "platform.json", "campaign-a.json", "campaign-b.json",
                                     "confirmation.json") or re.fullmatch(r"campaign-r\d+\.json", rel):
                members[f"records/{stage}/{rel}"] = path.read_bytes()
    for part, folder in zip(("readout-main", "readout-replication"), args.readout or ()):
        for path in sorted(p for p in folder.rglob("*.json") if p.name != "packet.json"):
            members[f"records/{part}/{path.relative_to(folder).as_posix()}"] = path.read_bytes()
    if args.rhythm:
        for path in sorted(p for p in args.rhythm.rglob("*.json") if p.name != "packet.json"):
            members[f"records/rhythm/{path.relative_to(args.rhythm).as_posix()}"] = path.read_bytes()
        for path in sorted(p for p in args.rhythm_fits.rglob("*") if p.is_file()):
            members[f"records/rhythm-fits/{path.relative_to(args.rhythm_fits).as_posix()}"] = path.read_bytes()
        members["records/rhythm-fits/campaign.json"] = (args.rhythm_fits.parent / "campaign.json").read_bytes()
    if args.wide:
        for path in sorted(p for p in args.wide.rglob("*.json") if p.name != "packet.json"):
            members[f"records/wide/{path.relative_to(args.wide).as_posix()}"] = path.read_bytes()

    def ended(check: str, folder: Path) -> bool:
        """A check without results is left out of a draft and stops the final archive."""
        if not folder.is_dir():
            if not args.draft:
                parser.error(f"{folder} is missing")
            print("left out, not ended:", check)
        return folder.is_dir()

    for check in CHECKS if args.checks else ():
        out = args.checks / check / "out"
        if not ended(check, out):
            continue
        for path in sorted(p for p in out.glob("*-results/**/*") if p.is_file() and p.name != "packet.json"):
            if path.suffix in (".json", ".log"):
                members[f"records/{check}/out/{path.relative_to(out).as_posix()}"] = path.read_bytes()
        members[f"code/recheck/{check.replace('-', '_')}.py"] = (
            (args.checks / check / "tools" / "recheck.py").read_bytes().replace(f"runs/{check}/tools/recheck.py".encode(),
                                                                                 f"recheck/{check.replace('-', '_')}.py".encode()))
    for check, second in FLAT.items() if args.checks else ():
        out = args.checks / check / "out"
        if not ended(check, out):
            continue
        weights = lambda p: p.suffix == ".pt" and (check == "further" or check == "noise" and p.parent.name.isdigit())  # the lattices after their further training; the published networks are too large
        for path in sorted(p for p in out.rglob("*") if p.is_file() and (p.suffix in (".json", ".npz", ".txt") or weights(p))):
            members[f"records/{check}/out/{path.relative_to(out).as_posix()}"] = path.read_bytes()
        members[f"code/recheck/{check}.py"] = (args.checks / second).read_bytes().replace(f"runs/{second}".encode(), f"recheck/{check}.py".encode())
        if check == "held":  # measured after the verdict: how loud the quiet maze is after the change
            for path in sorted((args.checks / "held/after").glob("quiet-*-of-*.json")):
                members[f"records/held/after/{path.name}"] = path.read_bytes()
        if check == "further":  # a look after the verdict: several mazes in a row, memory, quiet mazes, and what still fails
            for k in (1, 2, 3):
                members[f"records/further/look/look{k}.json"] = (args.checks / f"further/look/look{k}.json").read_bytes()
                members[f"code/recheck/further_look{k}.py"] = (args.checks / f"further/look/look{k}.py").read_bytes()
        if check == "asked":  # the same for the published networks: several puzzles in a row, an early change, an empty board
            members["records/asked/look/look.json"] = (args.checks / "asked/look/look.json").read_bytes()
            members["code/recheck/asked_look.py"] = (args.checks / "asked/look/look.py").read_bytes()
        if check == "noise":  # the same looks after training from noise
            for name in ("out/look", "lattices/first", "lattices/second"):
                members[f"records/noise/look/{name}.json"] = (args.checks / f"noise/look/{name}.json").read_bytes()
            for name, own in (("look", "noise_look"), ("lattices", "noise_look_lattices")):
                members[f"code/recheck/{own}.py"] = (args.checks / f"noise/look/{name}.py").read_bytes()
    if args.checks:  # every lattice before and after training (descriptive)
        for path in sorted((args.checks / "born/out").glob("*.json")):
            members[f"records/born/out/{path.name}"] = path.read_bytes()
        members["code/recheck/born_measure.py"] = (args.checks / "born/tools/measure.py").read_bytes()
    study = args.checks / "sudoku" / "study" if args.checks else None
    if study and ended("sudoku", study):
        for path in sorted(p for p in study.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl", ".npz", ".txt", ".log", ".pt")):
            rel = path.relative_to(study).as_posix()
            members[f"records/sudoku/study/{rel if rel.startswith('results/') else 'fits/' + rel}"] = path.read_bytes()
        members["code/recheck/sudoku.py"] = (args.checks / "sudoku/tools/recheck.py").read_bytes().replace(b"runs/sudoku/tools/recheck.py", b"recheck/sudoku.py")
    for check, parts in (("quiet", ("networks", "results", "lost")), ("larger", ("results",)), ("release", ("results",))) if args.checks else ():
        folder = args.checks / check
        if not ended(check, folder / "results"):
            continue
        for path in sorted(p for name in parts for p in (folder / name).rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl", ".npz", ".txt", ".log", ".pt")):
            members[f"records/{check}/{path.relative_to(folder).as_posix()}"] = path.read_bytes()
        members[f"code/recheck/{check}.py"] = (folder / "tools/recheck.py").read_bytes().replace(f"runs/{check}/tools/recheck.py".encode(), f"recheck/{check}.py".encode())
    for check in ("cause", "onecell", "remedies", "floor", "borrowed") if args.checks else ():  # the weights of "borrowed-fits" are too large: --no-weights
        folder = args.checks / check
        for path in sorted(p for p in (folder / "fits").rglob("*") if p.is_file()):
            members[f"records/{check}-fits/{path.relative_to(folder / 'fits').as_posix()}"] = path.read_bytes()
        for path in sorted(folder.glob("campaign-*.json")):
            members[f"records/{check}-fits/{path.name}"] = path.read_bytes()
        if check == "remedies" and ended(check, folder / "out"):  # a look after the verdict: memory, and mazes of half size
            members["records/remedies/look/look.json"] = (folder / "look/look.json").read_bytes()
            members["code/recheck/remedies_look.py"] = (folder / "look/look.py").read_bytes()
        if check == "floor":  # the numbers of its pilots and the look at the size of the drive
            for path in [*sorted(folder.glob("pilot-*.json")), *sorted((folder / "look").glob("drive_size*"))]:
                members[f"records/floor/{path.relative_to(folder).as_posix()}"] = path.read_bytes()
    dropped = [name for name in members if name.endswith("/model-latest.pt")]
    for name in dropped:
        final = name.replace("model-latest", "model-final")
        if not same_weights(members[name], members[final]):
            raise SystemExit(f"{name} does not hold the weights of {final}")
        del members[name]
    print(f"{len(dropped)} second copies of the final weights left out")
    for folder in args.no_weights:
        heavy = [name for name in members if name.startswith(f"records/{folder}/") and name.endswith(".pt")]
        print(f"{len(heavy)} weights of {folder} left out, {sum(len(members.pop(name)) for name in heavy) / 1e6:.1f} MB")
    for path in args.confirm_notes:
        members[f"records/confirm/notes/{path.name}"] = path.read_bytes()
    for path in args.tuning_notes:
        members[f"records/tuning-stage-a/notes/{path.name}"] = path.read_bytes()
    leaks = []
    for name in list(members):
        if Path(name).suffix in TEXT:
            text = scrub(members[name].decode("utf-8"))
            members[name] = text.encode("utf-8")
            for match in DENY.finditer(text):
                leaks.append((name, text[max(0, match.start() - 40): match.end() + 40].replace("\n", " ")))
        if name.endswith(".pdf"):  # a PDF is compressed: look into its streams, too
            streams = [members[name]]
            for match in re.finditer(rb"stream\r?\n(.*?)endstream", members[name], re.S):
                try:
                    streams.append(zlib.decompressobj().decompress(match.group(1)))
                except zlib.error:
                    pass
            if any(DENY.search(part.decode("latin-1")) for part in streams):
                leaks.append((name, "inside the PDF"))
        if DENY.search(name):
            leaks.append((name, "in the file name"))
    if leaks:
        for name, context in leaks[:30]:
            print("LEAK", name, "|", context)
        raise SystemExit(f"{len(leaks)} identifying strings left; nothing written")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in sorted(members):
            bundle.writestr(name, members[name])
    size = args.output.stat().st_size
    print(f"{args.output}: {len(members)} files, {size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
