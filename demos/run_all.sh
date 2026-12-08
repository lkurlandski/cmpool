#!/usr/bin/env bash
# The demos' experiments (docs/experiments/demos.md), one run after another on one GPU.
#
# Usage: [RESULTS_DIR=...] demos/run_all.sh GPU [DEMO...]
#   GPU          the one GPU to use (check nvidia-smi that it is free)
#   DEMO         genome1d, mammogram2d and/or ct3d (default: all three, in that order)
#   RESULTS_DIR  default /scratch/$USER/cmpool-demos/results
#
# Needs each demo's data (demos/<demo>/prepare.sh). Each run appends JSON lines to
# RESULTS_DIR/<demo>.jsonl and its output to RESULTS_DIR/<demo>-<run>.log; a finished run leaves
# RESULTS_DIR/<demo>-<run>.done and is skipped when the script is rerun (a failed or interrupted
# run starts over). Summary table:
#   uv run --group demos python -m demos.summarize RESULTS_DIR
#
# Per demo: (1) cmpool at full size, trained; (2) cmpool with the other pool, trained (not 2D,
# where max pooling runs out of memory); (3) naive and checkpointing at full size, 50-step
# measurement runs of memory and time (cmpool is exact, so their accuracy would equal (1)'s);
# (4) naive at the largest size that fits (genomes cropped to 2 Mb, images and volumes
# downscaled 2x), trained, for the accuracy given up when the input must shrink to fit.
set -euo pipefail
cd "$(dirname "$0")/.."

gpu=$1
shift
results=${RESULTS_DIR:-/scratch/$USER/cmpool-demos/results}
if (( $# )); then demos=("$@"); else demos=(genome1d mammogram2d ct3d); fi
mkdir -p "$results"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}

run() {  # run DEMO RUN ARGS...
  local demo=$1 name=$2
  shift 2
  local done=$results/$demo-$name.done
  if [[ -e $done ]]; then
    echo "run_all.sh: $demo $name done before; skipped"
    return 0
  fi
  echo "run_all.sh: $(date '+%F %T') $demo $name"
  uv run --group demos python -m "demos.$demo.train" --gpu "$gpu" --name "$name" \
    --out "$results/$demo.jsonl" "$@" > "$results/$demo-$name.log" 2>&1
  touch "$done"
}

for demo in "${demos[@]}"; do
  case $demo in
    genome1d)
      run genome1d cmpool-max --method cmpool --pool max
      run genome1d cmpool-attention --method cmpool --pool attention
      run genome1d naive-max-measure --method naive --pool max --max-steps 50
      run genome1d checkpoint-max-measure --method checkpoint --pool max --max-steps 50
      run genome1d naive-max-2Mb --method naive --pool max --max-length 2097152
      ;;
    mammogram2d)
      run mammogram2d cmpool-attention --method cmpool --pool attention
      run mammogram2d cmpool-max-measure --method cmpool --pool max --max-steps 5
      run mammogram2d naive-attention-measure --method naive --pool attention --max-steps 50
      run mammogram2d checkpoint-attention-measure --method checkpoint --pool attention \
        --max-steps 50
      run mammogram2d naive-attention-half --method naive --pool attention --downscale 2
      ;;
    ct3d)
      run ct3d cmpool-attention --method cmpool --pool attention
      run ct3d cmpool-max --method cmpool --pool max
      run ct3d naive-attention-measure --method naive --pool attention --max-steps 50
      run ct3d checkpoint-attention-measure --method checkpoint --pool attention --max-steps 50
      run ct3d naive-attention-half --method naive --pool attention --downscale 2
      ;;
    *) echo "run_all.sh: unknown demo $demo" >&2; exit 2 ;;
  esac
done
echo "run_all.sh: $(date '+%F %T') finished"
uv run --group demos python -m demos.summarize "$results"
