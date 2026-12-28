#!/bin/sh
# Rebuild every table, number and figure of the paper (tmlr/listen.tex) from the run records, then its PDF. Run from anywhere.
# main.tex (the first paper) and merged.tex (the long version of this one) use the same numbers and are no longer compiled here.
set -e
cd "$(dirname "$0")/.."
PYTHONUTF8=1 ../../.cache/nglattice-venv/Scripts/python.exe paper/build.py --packet runs/colab-heldout/heldout-packet.zip \
  --heldout runs/colab-heldout/results/heldout-results-5x5.zip runs/colab-heldout/results/heldout-results-7x7.zip \
  --reference runs/dt-reference --tuning-a runs/tuning-stage-a --tuning-b runs/tuning-stage-b \
  --tuning-repro runs/tuning-repro --platform runs/platform-t4 --confirm runs/confirm/fits \
  --readout runs/readout/out/readout-results-main runs/readout/out/readout-results-replication \
  --rhythm runs/rhythm/out/rhythm-results --wide runs/wide/out/wide-results --no-pdf > paper/build/numbers.json
# The later checks: build_merged.py for those from the swap check to the early change, build_listen.py for those after them.
PYTHONUTF8=1 ../../.cache/nglattice-venv/Scripts/python.exe paper/build_merged.py > paper/build/numbers-merged.json
PYTHONUTF8=1 ../../.cache/nglattice-venv/Scripts/python.exe paper/build_listen.py > paper/build/numbers-listen.json
PYTHONUTF8=1 ../../.cache/nglattice-venv/Scripts/python.exe paper/build_next_explorer.py
cd paper/tmlr
latexmk -pdf -interaction=nonstopmode -halt-on-error listen.tex > ../build/latexmk-listen.txt 2>&1 || { tail -30 ../build/latexmk-listen.txt; exit 1; }
grep -c "undefined" listen.log || true
grep "Output written" listen.log
# The details of the first eleven checks, for the supplement. It takes the numbers of the paper's sections from listen.aux.
latexmk -g -pdf -interaction=nonstopmode -halt-on-error earlier.tex > ../build/latexmk-earlier.txt 2>&1 || { tail -30 ../build/latexmk-earlier.txt; exit 1; }
grep -c "undefined" earlier.log || true
grep "Output written" earlier.log
cd ../.. && PYTHONUTF8=1 ../../.cache/nglattice-venv/Scripts/python.exe paper/build_ru.py  # the Russian reading version of the main text; stops if a number is missing in it
