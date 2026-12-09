#!/usr/bin/env bash
# demos/run_all.sh as a SLURM job on tigris (one GH200; setup in docs/workflow.md).
#
# Usage, from the repository root (the venv must exist: uv sync --group demos):
#   mkdir -p /scratch/$USER/cmpool-demos/results
#   sbatch [--account=...] demos/run_all.sbatch [DEMO...]
# DEMO as in run_all.sh (default: all three, one after another). One job per demo runs them in
# parallel, one GPU each; give each its own --time (1.5x the estimate in
# docs/experiments/demos.md): genome1d 10:00:00, mammogram2d 6:20:00, ct3d 12:20:00.
# CPUs: one per data loader process (train.py's --workers, 4) plus the main process.
#SBATCH --job-name=cmpool-demos
#SBATCH --account=admalware
#SBATCH --partition=tigris
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=64G
#SBATCH --time=12:20:00
#SBATCH --output=/scratch/%u/cmpool-demos/results/slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CMPOOL_DEMOS_DIR=${CMPOOL_DEMOS_DIR:-/scratch/$USER/cmpool-demos}

# Triton needs a C compiler; the system one is hidden on tigris.
source /tools/spack/share/spack/setup-env.sh
eval "$(spack load --sh /wmxcv23 /i3qekam)"

# Jobs share the venv in the home directory: never let `uv run` change it mid-run.
export UV_NO_SYNC=1

echo "run_all.sbatch: job $SLURM_JOB_ID on $(hostname), demos: ${*:-all}," \
  "commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-5}
# GPU load every 60 s, to see afterwards whether data loading kept up.
results=${RESULTS_DIR:-$CMPOOL_DEMOS_DIR/results}
mkdir -p "$results"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 \
  > "$results/gpu-$SLURM_JOB_ID.csv" &
monitor=$!
trap 'kill "$monitor"' EXIT
# SLURM exposes the allocated GPU as device 0.
demos/run_all.sh 0 "$@"
