#!/bin/sh
# Build paper/build/supplement.zip, the anonymous archive for the reviewers. Run from anywhere. The limit is 100 MB, so the weights
# of a few studies that no main claim rests on stay out; their records and hashes are in the archive.
set -e
cd "$(dirname "$0")/.."
PYTHONUTF8=1 ../../.cache/nglattice-venv/Scripts/python.exe paper/make_supplement.py --packet runs/colab-heldout/heldout-packet.zip \
  --heldout runs/colab-heldout/results/heldout-results-5x5.zip runs/colab-heldout/results/heldout-results-7x7.zip \
  --reference runs/dt-reference --lost runs/colab-dt/fit-04-lost.txt runs/colab-dt/fit-06-lost.txt runs/colab-dt-replace/fit-01-lost.txt \
  --tuning-a runs/tuning-stage-a --tuning-b runs/tuning-stage-b --tuning-notes runs/colab-tuning/a-00-*.txt \
  --tuning-repro runs/tuning-repro --platform runs/platform-t4 --confirm runs/confirm/fits --verdict paper/build/verdict.md \
  --readout runs/readout/out/readout-results-main runs/readout/out/readout-results-replication \
  --rhythm runs/rhythm/out/rhythm-results --rhythm-fits runs/rhythm/fits --wide runs/wide/out/wide-results --checks runs \
  --no-weights remedies-fits reference progressive tuning-stage-a tuning-repro sudoku/study/fits/box-0 sudoku/study/fits/box-1 sudoku/study/fits/grid-0 sudoku/study/fits/grid-1 "$@"
