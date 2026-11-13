#!/usr/bin/env bash
# Launcher for later neuroglial-lattice studies on one AMD Instinct MI300X. Same checks and custody as
# run_pilot.sh (kept unchanged because it launched the pilot and the 7x7 replication), plus two options:
#
#   SUMMARY=<module>        python module whose `summarize <root>` applies the study's own rule
#                           (default nglattice.campaign, the H1 rule)
#   DEADLINE_EPOCH=<secs>   do not start a run at or after this time; give the trainers the same moment with
#                           --train-args "--deadline-utc ..." so running ones stop, evaluate and save
#
#   research/neuroglial_lattice/run_study.sh <planner options>            # dry run
#   research/neuroglial_lattice/run_study.sh --launch <planner options>   # start
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
PYTHON=${PYTHON:-python3}
SUMMARY=${SUMMARY:-nglattice.campaign}
DEADLINE_EPOCH=${DEADLINE_EPOCH:-0}
LAUNCH=0
OUTPUT_ROOT=""
ARGS=()
while (($#)); do
  case "$1" in
    --launch) LAUNCH=1; shift ;;
    --output-root) OUTPUT_ROOT=$2; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
OUTPUT_ROOT=${OUTPUT_ROOT:-runs/pilot-$(date -u +%Y%m%dT%H%M%SZ)}

if ((LAUNCH == 0)); then
  "$PYTHON" -m nglattice.campaign plan --output-root "$OUTPUT_ROOT" --python "$PYTHON" "${ARGS[@]}"
  echo "Dry run only: nothing was started. Add --launch on the MI300X droplet to start the study."
  exit 0
fi

# --- launch checks: real MI300X under ROCm, a clean pinned commit, passing unit tests ---
command -v timeout >/dev/null || { echo "coreutils timeout is required" >&2; exit 1; }
"$PYTHON" - <<'PY'
import torch
assert torch.version.hip is not None and torch.cuda.is_available(), "a ROCm build of PyTorch with a visible GPU is required"
name = torch.cuda.get_device_properties(0).name
assert "MI300X" in name.upper(), f"expected an AMD Instinct MI300X, found {name}"
print(f"GPU check passed: {name}, HIP {torch.version.hip}, {torch.cuda.device_count()} visible")
PY
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "The working tree has uncommitted changes; run the study from a clean, pinned commit" >&2
  exit 1
fi
"$PYTHON" -m unittest discover -s tests -v

"$PYTHON" -m nglattice.campaign plan --output-root "$OUTPUT_ROOT" --python "$PYTHON" --write "${ARGS[@]}"
read -r PER_RUN PARALLEL WALL < <("$PYTHON" -c "import json,sys; c=json.load(open(sys.argv[1])); print(c['perRunLimitSeconds'], c['parallel'], c['wallClockLimitSeconds'])" "$OUTPUT_ROOT/campaign.json")
{
  echo "commit $(git rev-parse HEAD)"
  echo "started $(date -u +%FT%TZ)"
  echo "cpus $(nproc)"
  free -g || true
  (rocm-smi --showproductname || amd-smi static) 2>/dev/null || true
} > "$OUTPUT_ROOT/host.txt"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "env OMP_NUM_THREADS=$OMP_NUM_THREADS SUMMARY=$SUMMARY DEADLINE_EPOCH=$DEADLINE_EPOCH" >> "$OUTPUT_ROOT/host.txt"
mapfile -t COMMANDS < <("$PYTHON" - "$OUTPUT_ROOT/campaign.json" <<'PY'
import json, shlex, sys
for run in json.load(open(sys.argv[1]))["runs"]:
    print(shlex.join(run["command"]))
PY
)
PIDS=()
echo "Starting ${#COMMANDS[@]} runs, at most $PARALLEL at a time, each killed after $PER_RUN s (whole campaign at most $WALL s)."
for index in "${!COMMANDS[@]}"; do
  while (( $(jobs -rp | wc -l) >= PARALLEL )); do wait -n || true; done
  name=$(printf 'run-%02d' "$index")
  if ((DEADLINE_EPOCH > 0 && $(date -u +%s) >= DEADLINE_EPOCH)); then
    echo "$(date -u +%FT%TZ) not started $name: past the deadline" >> "$OUTPUT_ROOT/host.txt"
    continue
  fi
  echo "$(date -u +%FT%TZ) start $name" >> "$OUTPUT_ROOT/host.txt"
  (
    status=0
    timeout --kill-after=120 "$PER_RUN" bash -c "${COMMANDS[$index]}" > "$OUTPUT_ROOT/$name.log" 2>&1 || status=$?
    echo "$status" > "$OUTPUT_ROOT/$name.exit-code"
  ) &
  PIDS+=($!)
done
echo "All ${#PIDS[@]} runs started. Logs: $OUTPUT_ROOT/run-XX.log"
for pid in "${PIDS[@]}"; do wait "$pid" || true; done

echo "finished $(date -u +%FT%TZ)" >> "$OUTPUT_ROOT/host.txt"
"$PYTHON" -m "$SUMMARY" summarize "$OUTPUT_ROOT" | tee "$OUTPUT_ROOT/summary.txt"
(cd "$OUTPUT_ROOT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
NAME=$(basename "$OUTPUT_ROOT")
(
  cd "$(dirname "$OUTPUT_ROOT")"
  tar -czf "$NAME.tar.gz" "$NAME"
  sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256"
  tar -czf "$NAME.results.tar.gz" --exclude="*.pt" "$NAME"
  sha256sum "$NAME.results.tar.gz" > "$NAME.results.tar.gz.sha256"
)
ls -la "$OUTPUT_ROOT".*tar.gz
echo "Next: copy both archives with their .sha256 files to the computer, verify them, upload to the private RoboProof"
echo "Drive folder, record seeds-consumed.json in nglattice/consumed_seeds.json, then DESTROY the droplet."
