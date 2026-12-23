"""Build the anonymous supplementary ZIP for the TMLR submission.

    python paper/make_supplement.py --packet runs/colab-heldout/heldout-packet.zip \
        --heldout runs/colab-heldout/results/heldout-results-5x5.zip runs/colab-heldout/results/heldout-results-7x7.zip \
        --reference runs/dt-reference --lost runs/colab-dt/fit-04-lost.txt runs/colab-dt/fit-06-lost.txt \
        runs/colab-dt-replace/fit-01-lost.txt --tuning-a runs/tuning-stage-a --tuning-b runs/tuning-stage-b \
        --tuning-notes runs/colab-tuning/a-00-lost.txt --tuning-repro runs/tuning-repro --platform runs/platform-t4 \
        --confirm runs/confirm/fits --verdict paper/build/verdict.md \
        --readout runs/readout/out/readout-results-main runs/readout/out/readout-results-replication \
        --rhythm runs/rhythm/out/rhythm-results --rhythm-fits runs/rhythm/fits     # once the rhythm study is decided

Collects the code, tests, the condensed log (paper/short-log.md), the commit list (dates and subjects, no author
names), the per-run records and
checkpoints of all 105 models and the held-out records; replaces strings that identify the author or their
infrastructure; and refuses to write the archive if any identifying string is left in a text member.
"""
from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys
import zipfile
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

Code and records for "When the Answer Oscillates: A Single Read-out Tick Overstates the Gap between Astrocyte-like Gain
Control and LayerNorm in a Recurrent Lattice".

- `explorer.html`: an interactive page for the read-out check (Section 6). Open it in a browser; it needs no network. Move the
  tick and see which of the 150 models hold their answer, read at one tick or averaged over 7 to 28 ticks. Built from
  `records/readout-main` and `records/readout-replication` by `code/paper/build_explorer.py`.
- `code/nglattice/`: model, tasks, trainer, campaign planner, decision rules (`campaign.py` for the pilot and the
  7x7 replication, `damping.py` for the damping study, `heldout.py` for the held-out evaluation), reports.
- `code/tests/`: unit tests (`cd code && python -m unittest discover -s tests`; needs numpy and PyTorch).
- `code/run_pilot.sh`, `code/run_study.sh`: launchers used on the training GPU.
- `code/paper/build.py`: builds every table, number and figure of the paper from `records/`
  (`cd code && python paper/build.py --packet ../records --heldout ../records/heldout-5x5 ../records/heldout-7x7
  --reference ../records/reference --tuning-a ../records/tuning-stage-a --tuning-b ../records/tuning-stage-b
  --tuning-repro ../records/tuning-repro --platform ../records/platform-t4 --confirm ../records/confirm
  --readout ../records/readout-main ../records/readout-replication --no-pdf`;
  needs numpy, matplotlib and markdown); `code/paper/data/` holds its
  per-model output.
- `log/CONDENSED_LOG.md`: a shortened version of the project log: every decision rule with the commit that fixed it
  before its runs, every amendment, verdict, lost run and deviation. Day-to-day operation is left out; the full log is
  available to the editor on request. `log/commits.txt`: the commits that touched the project (UTC time and subject; author names
  removed), so the order of rules and results can be checked.
- `records/<study>/run-NN/`: `run.json` (configuration, runtime, final development evaluation, file hashes) and
  `model-final.pt` for each of the 105 trained models. Studies: `pilot`, `h1-7x7`, `damping`, `progressive`.
- `records/heldout-5x5/`, `records/heldout-7x7/`: per-model held-out records, run metadata and console logs.
- `records/reference/<fit>/`: the preserved fits of the Deep Thinking reference study (Appendix D), one folder per
  fit as written on the training GPU: `fit.json` (GPU identity, commands, exit codes, SHA-256 of every file),
  training and held-out logs, the run record and checkpoint under `models/`, and the held-out record under `heldout/`.
- `records/reference/lost/`: the markers of the three fits whose runtime was lost before their archive was kept.
- `records/tuning-stage-a/<fit>/`, `records/tuning-stage-b/<fit>/`: the 12 stage A and 30 stage B fits of the tuning
  study (Section 5.4), in the same layout, with `selection.json` and `decision.json` as written by
  `python -m nglattice.tuning select|decide`. `records/tuning-stage-a/notes/` holds the loss marker of stage A fit 0
  and its resolution (the fit was later found preserved).
- `records/tuning-repro/<fit>/`: the reruns of the reproduction check (Section 5.4), same layout, with
  `reproduction.json` as written by `python -m nglattice.tuning reproduce`. They reuse stage B seeds and fit numbers
  and are not part of the stage B verdict.
- `records/platform-t4/<fit>/`: the T4 reruns of the platform check (the naive models of the held-out comparison
  retrained with their MI300X seeds), same layout, with `campaign.json` (each original's step-1 loss and gradient norm)
  and `platform.json` as written by `python -m nglattice.platform_check decide`.
- `records/confirm/<fit>/`: the fits of the confirmation at 30 seeds per arm (two campaigns, `astro-confirm-a` and
  `astro-confirm-b`, and a one-run campaign `astro-confirm-rN` for each replacement of a lost fit), same layout, with
  the campaign files (`campaign-a.json`, `campaign-b.json`, `campaign-rN.json`) and `confirmation.json` as written by
  `python -m nglattice.confirm decide`. Lost fits are listed in the condensed log.
- `records/readout-main/`, `records/readout-replication/`: the read-out check (Section 6), one JSON file per model with
  the exact-match at every tick, read at that tick and averaged, and the energy trace; `manifest.json` (GPU, software,
  hashes of the mazes) and `readout.json` as written by `python -m nglattice.readout decide`. The per-maze arrays
  (`.npz`) are left out for size.

Anonymization: absolute paths in the run records and a few infrastructure names in the scripts and log were replaced;
nothing else was edited. The `model-final.pt` hashes recorded in each `run.json` still match the included files.
"""

RHYTHM_README = """- `records/rhythm/`: the rhythm check (Section 6.2): per-model records in the layout of `readout-main`, `manifest.json` and
  `rhythm.json` as written by `python -m nglattice.rhythm decide`. `records/rhythm-fits/<fit>/`: its trained astrocyte
  models, in the layout of the other fits, with `campaign.json`. The 60 LayerNorm models it reads are those of `confirm`,
  `tuning-stage-b` and `platform-t4`.
"""

WIDE_README = """- `records/wide/`: the wider read-out check (Section 6.1): the models of `pilot`, `progressive`, `h1-7x7` and `reference`
  read at every tick and averaged, in the layout of `readout-main`, with `manifest.json` and `wide.json` as written by
  `python -m nglattice.readout_wide decide`.
"""


def scrub(text: str) -> str:
    for pattern, replacement in REPLACE:
        text = pattern.sub(replacement, text)
    return text


def commits() -> str:
    out = subprocess.run(["git", "log", "--date=iso-strict-local", "--format=%h %ad %s", "--", "."], cwd=ROOT,
                         capture_output=True, text=True, check=True, env={"TZ": "UTC", **__import__("os").environ,
                                                                           "TZ": "UTC"}).stdout
    return "Commits touching the project directory, newest first (UTC; author names removed).\n\n" + out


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
    parser.add_argument("--verdict", type=Path, default=None, help="Result text of the condensed log (see short_log.py)")
    parser.add_argument("--output", type=Path, default=HERE / "build" / "supplement.zip")
    args = parser.parse_args(argv)
    if args.confirm and args.verdict is None:
        parser.error("--confirm needs --verdict, so that the condensed log is not shipped as a draft")
    if bool(args.rhythm) != bool(args.rhythm_fits):
        parser.error("--rhythm and --rhythm-fits go together")
    readme = README
    if args.rhythm:
        end, last = "\nAnonymization:", "../records/readout-replication --no-pdf`"
        assert readme.count(end) == 1 and readme.count(last) == 1
        readme = readme.replace(end, RHYTHM_README + end).replace(last, "../records/readout-replication\n  --rhythm ../records/rhythm --no-pdf`")
    if args.wide:
        end, last = "\nAnonymization:", " --no-pdf`"
        assert readme.count(end) == 1 and readme.count(last) == 1
        readme = readme.replace(end, WIDE_README + end).replace(last, " --wide ../records/wide --no-pdf`")
    members: dict[str, bytes] = {"README.md": readme.encode()}
    for path in sorted((ROOT / "nglattice").iterdir()):  # code and the seed ledger (consumed_seeds.json)
        if path.is_file():
            members[f"code/nglattice/{path.name}"] = path.read_bytes()
    for path in sorted((ROOT / "tests").glob("*.py")):
        members[f"code/tests/{path.name}"] = path.read_bytes()
    for name in ("run_pilot.sh", "run_study.sh"):
        members[f"code/{name}"] = (ROOT / name).read_bytes()
    members["code/paper/build.py"] = (HERE / "build.py").read_bytes()
    if args.readout:
        members["explorer.html"] = (HERE / "explorer" / "explorer.html").read_bytes()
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
