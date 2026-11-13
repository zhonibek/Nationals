#!/usr/bin/env bash
# Neuroglial-lattice H1 pilot on one AMD Instinct MI300X (AMD Developer Cloud droplet).
#
#   research/neuroglial_lattice/run_pilot.sh --hourly-rate-usd 1.99 --approved-max-cost-usd 10            # dry run
#   research/neuroglial_lattice/run_pilot.sh --launch --hourly-rate-usd 1.99 --approved-max-cost-usd 10   # start
#
# Defaults: 6 variants x 5 seeds = 30 runs in parallel, 10,000 steps each, at most 1 h of training per run plus a
# 15 min evaluation reserve. Every run is predeclared in campaign.json before anything starts and is killed at the
# wall-clock limit so the cost ceiling holds. Run it inside tmux. Other planner options pass through.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
PYTHON=${PYTHON:-python3}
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
  echo "Dry run only: nothing was started. Add --launch on the MI300X droplet to start the pilot."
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
  echo "The working tree has uncommitted changes; run the pilot from a clean, pinned commit" >&2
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
echo "env OMP_NUM_THREADS=$OMP_NUM_THREADS" >> "$OUTPUT_ROOT/host.txt"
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
"$PYTHON" -m nglattice.campaign summarize "$OUTPUT_ROOT" | tee "$OUTPUT_ROOT/summary.txt"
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
