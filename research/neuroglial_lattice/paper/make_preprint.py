"""Named preprint for arXiv, built from the same source as the submission. Nothing is uploaded.

    python paper/make_preprint.py            # after paper/build.py and paper/make_supplement.py

Writes to paper/build/preprint/: `source/` (flat LaTeX source with the .bbl, plus `anc/` with the ancillary files),
`arxiv-source.zip` (the same, ready for the arXiv form) and `preprint.pdf`. The differences from the submission are the
style option, which shows the author block, and the sentences that point to the journal's supplementary material.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "build" / "preprint"
LIMIT = 50_000_000  # arXiv's limit for a submission, bytes
SWAPS = [
    (r"\usepackage{tmlr}            % submission (anonymous)", r"\usepackage[preprint]{tmlr}"),
    ("% \\usepackage[preprint]{tmlr}  % arXiv preprint with author names\n", ""),
    ("% \\usepackage[accepted]{tmlr}  % camera-ready\n", ""),
    (r"\newcommand{\figdir}{../figures}", r"\newcommand{\figdir}{figures}"),
    ("The supplementary material contains a condensed log and the commit list, but a reader", "The ancillary files contain a condensed log and the commit list, but a reader"),
    (r"\paragraph{Reproducibility.} The supplementary material contains the code,", r"\paragraph{Reproducibility.} The ancillary files contain the code,"),
    ("answer of every model of the read-out check at every tick, read there or averaged.",
     "answer of every model of the read-out check at every tick, read there or averaged. The trained checkpoints are left out for size\nand are available on request."),
    ("condensed version of the log and the commit list are in the supplementary material.", "condensed version of the log and the commit list are in the ancillary files."),
    ("except for those of the earlier studies, which are in the supplementary material.", "except for those of the earlier studies, which are in the ancillary files."),
    ("document \\texttt{earlier.pdf} in the supplementary material has", "document \\texttt{earlier.pdf} in the ancillary files has"),
    ("the condensed log in the\nsupplementary material records each with its date.", "the condensed log in the\nancillary files records each with its date."),
]


def text() -> str:
    source = (HERE / "tmlr" / "listen.tex").read_text(encoding="utf-8")
    for old, new in SWAPS:
        if source.count(old) != 1:
            raise SystemExit(f"listen.tex changed: found {source.count(old)} times: {old[:70]!r}")
        source = source.replace(old, new)
    body = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in source.splitlines())
    for word in ("supplementary material", "anonymous", "to the editor", "\\pending{"):
        if word in body.lower().replace("\\newcommand{\\pending}", ""):
            raise SystemExit(f"still in the text: {word!r}")
    return re.sub(r"(?m)^%.*\n", "", source)  # arXiv shows the source to everyone: no working notes


def earlier(work: Path) -> None:
    """The document on the earlier studies, with the author's name and the section numbers of this preprint (main.aux)."""
    tex = (HERE / "tmlr" / "earlier.tex").read_text(encoding="utf-8")
    for old, new in [*SWAPS[:4], ("\\externaldocument[P-]{listen}", "\\externaldocument[P-]{main}"), ("Part of the supplementary material}", "Ancillary file}")]:
        if tex.count(old) != 1:
            raise SystemExit(f"earlier.tex changed: found {tex.count(old)} times: {old[:70]!r}")
        tex = tex.replace(old, new)
    (work / "earlier.tex").write_text(tex, encoding="utf-8", newline="\n")
    for name in re.findall(r"\\input\{(generated/[\w.-]+)\}", tex):
        shutil.copy(HERE / "tmlr" / name, work / name)
    for name in re.findall(r"\\figdir/([\w.-]+)", tex):
        shutil.copy(HERE / "figures" / name, work / "figures" / name)
    latex(work, "earlier")


def ancillary(target: Path) -> None:
    """The supplement without the checkpoints; the page and the log also as plain files."""
    with zipfile.ZipFile(HERE / "build" / "supplement.zip") as full, \
            zipfile.ZipFile(target / "code-and-records.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as light:
        for name in full.namelist():
            if name.endswith(".pt") or name == "earlier.pdf":  # the named one stands next to this archive
                continue
            data = full.read(name)
            if name == "README.md":
                head = "# Supplementary material (anonymous)\n"
                note = data.decode("utf-8")
                assert note.startswith(head)
                data = ("# Code and records\n\nThe checkpoints (`*.pt`) named below are left out for size; they are "
                        "available on request.\n" + note[len(head):]).encode()
            light.writestr(name, data)
        for page in ("explorer.html", "next.html"):
            (target / page).write_bytes(full.read(page))
        (target / "CONDENSED_LOG.md").write_bytes(full.read("log/CONDENSED_LOG.md"))


def latex(work: Path, name: str) -> None:
    done = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", f"{name}.tex"], cwd=work, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    log = (work / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    problems = [line for line in log.splitlines() if "undefined" in line or line.startswith(("!", "Overfull"))]
    if done.returncode or problems:
        raise SystemExit(f"LaTeX, {name}: " + "\n".join(problems[:10] or [done.stdout[-800:]]))


def main() -> int:
    source = OUT / "source"
    if OUT.exists():
        shutil.rmtree(OUT)
    (source / "anc").mkdir(parents=True)
    tex = text()
    (source / "main.tex").write_text(tex, encoding="utf-8", newline="\n")
    for name in ("tmlr.sty", "tmlr.bst", "fancyhdr.sty", "refs.bib"):
        shutil.copy(HERE / "tmlr" / name, source / name)
    for name in re.findall(r"\\input\{(generated/[\w.-]+)\}", tex):
        (source / "generated").mkdir(exist_ok=True)
        shutil.copy(HERE / "tmlr" / name, source / name)
    for name in re.findall(r"\\figdir/([\w.-]+)", tex):
        (source / "figures").mkdir(exist_ok=True)
        shutil.copy(HERE / "figures" / name, source / "figures" / name)
    work = OUT / "work"
    shutil.copytree(source, work, ignore=shutil.ignore_patterns("anc"))
    latex(work, "main")
    earlier(work)
    (source / "refs.bib").unlink()  # arXiv needs only the .bbl
    shutil.copy(work / "main.bbl", source / "main.bbl")
    shutil.copy(work / "main.pdf", OUT / "preprint.pdf")
    shutil.copy(work / "earlier.pdf", source / "anc" / "earlier.pdf")
    shutil.rmtree(work)
    ancillary(source / "anc")
    archive = OUT / "arxiv-source.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(p for p in source.rglob("*") if p.is_file()):
            bundle.write(path, path.relative_to(source).as_posix())
    size = archive.stat().st_size
    print(f"{OUT / 'preprint.pdf'}\n{archive} {size / 1e6:.1f} MB")
    if size > LIMIT:
        raise SystemExit("larger than arXiv accepts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
