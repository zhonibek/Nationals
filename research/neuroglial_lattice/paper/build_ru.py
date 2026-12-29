"""Russian reading version of the main text (tmlr/listen-ru.tex), for the author; it is not submitted.

    python paper/build_ru.py            # after build_all.sh: it needs the number files and listen.aux

Writes tmlr/generated/numbers-ru.tex (the same numbers with a decimal comma), stops if the translation does not use every number of the English
main text as often as the English text does, and compiles tmlr/listen-ru.pdf with xelatex.
"""
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

T = Path(__file__).resolve().parent / "tmlr"


def russian(value: str) -> str:
    value = re.sub(r"(?<=\d)\{,\}(?=\d{3})", r"\\,", value)  # thousands
    value = re.sub(r"(?<=\d)\.(?=\d)", "{,}", value)
    value = re.sub(r"^([-+\d{},]+) to ([-+\d{},]+)$", r"от \1 до \2", value)
    value = re.sub(r"^(\d+) of (\d+)$", r"\1 из \2", value)
    return value.replace(r"\% and ", r"\,\% и ").replace(r"\%", r"\,\%").replace(r"\,\,", r"\,")


def body(name: str) -> str:
    text = (T / name).read_text(encoding="utf-8")
    text = text[text.index(r"\begin{abstract}"):text.index(r"\bibliography{refs}")]
    return re.sub(r"(?m)(?<!\\)%.*$", "", text)


def main() -> int:
    lines = []
    for name in ("numbers", "merged-numbers", "listen-numbers"):
        for line in (T / "generated" / f"{name}.tex").read_text(encoding="utf-8").splitlines():
            m = re.fullmatch(r"\\newcommand\{(\\num\w+)\}\{(.*)\}\s*", line)
            if m:
                lines.append(f"\\newcommand{{{m.group(1)}}}{{{russian(m.group(2))}}}")
    (T / "generated" / "numbers-ru.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    count = [Counter(re.findall(r"\\(num\w+)", body(name))) for name in ("listen.tex", "listen-ru.tex")]
    differ = {k: (count[0][k], count[1][k]) for k in count[0] | count[1] if count[0][k] != count[1][k]}
    if differ:
        sys.exit(f"numbers used (English, Russian): {differ}")
    for mark in (r"\pending{", r"\citep{", r"\citet{", r"\paragraph{", r"\item", r"\section{", r"\includegraphics"):
        if body("listen.tex").count(mark) != body("listen-ru.tex").count(mark):
            sys.exit(f"{mark}: {body('listen.tex').count(mark)} in the English text, {body('listen-ru.tex').count(mark)} in the Russian")
    done = subprocess.run(["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", "listen-ru.tex"], cwd=T, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    log = (T / "listen-ru.log").read_text(encoding="utf-8", errors="replace")
    bad = [line for line in log.splitlines() if "undefined" in line or line.startswith("!") or "Missing character" in line]
    if done.returncode or bad:
        sys.exit("\n".join(bad[:15] or [done.stdout[-1500:]]))
    print(sum(count[0].values()), "numbers,", re.search(r"\((\d+) pages?", log.replace("\n", "")).group(1), "pages:", T / "listen-ru.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
