#!/bin/sh
# Rebuild every table, number and figure of the paper from the run records, then the TMLR PDF. Run from anywhere.
set -e
cd "$(dirname "$0")/.."
PYTHONUTF8=1 ../../.cache/nglattice-venv/Scripts/python.exe paper/build.py --packet runs/colab-heldout/heldout-packet.zip \
  --heldout runs/colab-heldout/results/heldout-results-5x5.zip runs/colab-heldout/results/heldout-results-7x7.zip \
  --reference runs/dt-reference --tuning-a runs/tuning-stage-a --tuning-b runs/tuning-stage-b \
  --tuning-repro runs/tuning-repro --platform runs/platform-t4 --confirm runs/confirm/fits \
  --readout runs/readout/out/readout-results-main runs/readout/out/readout-results-replication \
  --rhythm runs/rhythm/out/rhythm-results --wide runs/wide/out/wide-results --no-pdf > paper/build/numbers.json
cd paper/tmlr
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > ../build/latexmk.txt 2>&1 || { tail -30 ../build/latexmk.txt; exit 1; }
grep -c "undefined" main.log || true
grep "Output written" main.log
# The merged paper (draft): its own numbers, table and figure, then its PDF.
cd ../..
PYTHONUTF8=1 ../../.cache/nglattice-venv/Scripts/python.exe paper/build_merged.py > paper/build/numbers-merged.json
cd paper/tmlr
latexmk -pdf -interaction=nonstopmode -halt-on-error merged.tex > ../build/latexmk-merged.txt 2>&1 || { tail -30 ../build/latexmk-merged.txt; exit 1; }
grep -c "undefined" merged.log || true
grep "Output written" merged.log
