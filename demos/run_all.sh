#!/usr/bin/env bash
# The demos' experiments (demos/README.md), one run after another on one GPU.
#
# Usage: [RESULTS_DIR=...] demos/run_all.sh GPU [DEMO...]
#   GPU          the one GPU to use (check nvidia-smi that it is free)
#   DEMO         genome1d, mammogram2d and/or ct3d (default: all three, in that order)
#   RESULTS_DIR  default $CMPOOL_DEMOS_DIR/results
#   RUNS         the runs to do, e.g. "scaling cmpool-max" (default: all); to split a demo over
#                GPUs, start one run_all.sh per GPU, each with its own RUNS
#   EXTRA_ARGS   appended to every training run, for a test of the whole pipeline (e.g.
#                "--limit 40 --epochs 2"; use a separate RESULTS_DIR)
#
# Needs each demo's data in $CMPOOL_DEMOS_DIR/<demo> (demos/<demo>/prepare.sh). Each run
# appends JSON lines to RESULTS_DIR/<demo>.jsonl and its output to RESULTS_DIR/<demo>-<run>.log;
# a rerun does every run again and appends, so clear RESULTS_DIR (or the demo's files in it)
# first. Summary table:
#   uv run --group demos python -m demos.summarize RESULTS_DIR
#
# Per demo: (0) memory and time vs input size, every method (demos/scaling.py; plotted at the
# end into RESULTS_DIR/scaling/<demo>.png); (1) cmpool at full size, trained; (2) cmpool with a
# second pool, trained (1D attention, 2D and 3D max); (3) naive and checkpointing at full
# size, 50-step measurement runs of memory and time (cmpool is exact, so their accuracy would
# equal (1)'s); (4) naive at the largest size that fits (genomes cut to 2 Mb, images and
# volumes downscaled 2x), trained, for the accuracy given up when the input must shrink.
set -euo pipefail
cd "$(dirname "$0")/.."

gpu=$1
shift
results=${RESULTS_DIR:-${CMPOOL_DEMOS_DIR:?set CMPOOL_DEMOS_DIR or RESULTS_DIR}/results}
read -r -a extra <<< "${EXTRA_ARGS:-}"
runs=${RUNS:-}
if (( $# )); then demos=("$@"); else demos=(genome1d mammogram2d ct3d); fi
mkdir -p "$results"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}

selected() {  # selected RUN: whether RUNS includes it
  [[ -z $runs || " $runs " == *" $1 "* ]]
}

fail() {  # fail WHAT LOG: report a failed step and stop
  echo "run_all.sh: $(date '+%F %T') $1 FAILED; the end of $2:" >&2
  tail -n 5 "$2" >&2
  exit 1
}

scaling() {  # scaling DEMO
  selected scaling || return 0
  echo "run_all.sh: $(date '+%F %T') $1 scaling"
  mkdir -p "$results/scaling"
  uv run --group demos python -m demos.scaling --demo "$1" --gpu "$gpu" \
    --out "$results/scaling/$1.json" > "$results/scaling/$1.log" 2>&1 \
    || fail "$1 scaling" "$results/scaling/$1.log"
}

run() {  # run DEMO RUN ARGS...
  local demo=$1 name=$2
  shift 2
  selected "$name" || return 0
  echo "run_all.sh: $(date '+%F %T') $demo $name"
  uv run --group demos python -m "demos.$demo.train" --gpu "$gpu" --name "$name" \
    --out "$results/$demo.jsonl" "$@" ${extra[@]+"${extra[@]}"} \
    > "$results/$demo-$name.log" 2>&1 \
    || fail "$demo $name" "$results/$demo-$name.log"
}

for demo in "${demos[@]}"; do
  case $demo in
    genome1d)
      scaling genome1d
      run genome1d cmpool-max --method cmpool --pool max
      run genome1d cmpool-attention --method cmpool --pool attention
      run genome1d naive-max-measure --method naive --pool max --max-steps 50
      run genome1d checkpoint-max-measure --method checkpoint --pool max --max-steps 50
      run genome1d naive-max-2Mb --method naive --pool max --crop 2097152
      ;;
    mammogram2d)
      scaling mammogram2d
      run mammogram2d cmpool-attention --method cmpool --pool attention
      run mammogram2d cmpool-max --method cmpool --pool max
      run mammogram2d naive-attention-measure --method naive --pool attention --max-steps 50
      run mammogram2d checkpoint-attention-measure --method checkpoint --pool attention \
        --max-steps 50
      run mammogram2d naive-attention-half --method naive --pool attention --downscale 2
      ;;
    ct3d)
      scaling ct3d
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
uv run --with matplotlib python demos/benchmarks/plot.py "$results/scaling"
