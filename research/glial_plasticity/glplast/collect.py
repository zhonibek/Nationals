"""Check and unpack the fit archives of one Kaggle job. Standard library only; prints no accuracy unless asked.

    python -m glplast.collect <job output folder> <job log text> <destination> [--show]

The job log is the notebook's output text, copied from the Kaggle page; its ARCHIVE lines give every archive's name,
SHA-256 and size as the job wrote them. Each archive found under the output folder must match its line. It is then
unpacked into <destination>/<fit name>/ (never over a different existing fit), and every file listed in its fit.json
and run.json must match its recorded SHA-256. Exit status 0 only if everything matches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ARCHIVE = re.compile(r"ARCHIVE\s+(\S+\.zip)\s+([0-9a-f]{64})\s+(\d+)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_lines(log_text: str) -> dict:
    found = {}
    for name, digest, size in ARCHIVE.findall(log_text):
        if name in found and found[name] != (digest, int(size)):
            raise SystemExit(f"two different ARCHIVE lines for {name}")
        found[name] = (digest, int(size))
    return found


def check(output: Path, log_text: str, destination: Path, show: bool = False) -> dict:
    expected = archive_lines(log_text)
    archives = {p.name: p for p in Path(output).rglob("*.zip") if p.name in expected}
    report = {"expected": len(expected), "found": len(archives), "fits": {}}
    for name, (digest, size) in sorted(expected.items()):
        entry = report["fits"].setdefault(name, {})
        path = archives.get(name)
        if path is None:
            entry["problem"] = "archive missing from the output"
            continue
        if sha256(path) != digest or path.stat().st_size != size:
            entry["problem"] = "archive does not match its ARCHIVE line"
            continue
        target = Path(destination) / name[:-4]
        with zipfile.ZipFile(path) as bundle:
            names = bundle.namelist()
            if not all(n.startswith(name[:-4] + "/") for n in names):
                entry["problem"] = "unexpected paths inside the archive"
                continue
            if target.exists():
                if any((Path(destination) / n).exists() and sha256(Path(destination) / n) != hashlib.sha256(
                        bundle.read(n)).hexdigest() for n in names if not n.endswith("/")):
                    entry["problem"] = "a different fit with this name is already unpacked"
                    continue
            bundle.extractall(destination)
        fit = json.loads((target / "fit.json").read_text(encoding="utf-8"))
        bad = [f for f, d in fit["files"].items() if not (target / f).exists() or sha256(target / f) != d]
        run_json = target / "run" / "run.json"
        run = json.loads(run_json.read_text(encoding="utf-8")) if run_json.exists() else None
        if run:
            bad += [f"run/{f}" for f, d in run["files"].items()
                    if not (target / "run" / f).exists() or sha256(target / "run" / f) != d]
        entry.update(exit=fit.get("train", {}).get("exitCode"), status=fit.get("status"), gpu=fit.get("gpu"),
                     identity=fit.get("identity", {}).get("nvidiaSmi"), filesChecked=len(fit["files"]),
                     mismatched=bad, seconds=fit.get("train", {}).get("seconds"))
        if run and show:
            entry["result"] = ({"final": run.get("final")} if run["mode"] == "joint" else
                               {"task1": run["task1"]["eval"], "arms": {s: a.get("final") for s, a in
                                                                        run["arms"].items()}})
    report["ok"] = (report["found"] == report["expected"] > 0
                    and all("problem" not in f and not f["mismatched"] and f["exit"] == 0
                            for f in report["fits"].values()))
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--show", action="store_true", help="also print the evaluations (not for a blind check)")
    args = parser.parse_args(argv)
    report = check(args.output, args.log.read_text(encoding="utf-8"), args.destination, args.show)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
