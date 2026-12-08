#!/usr/bin/env bash
# demos/run_all.sh as a SLURM job on tigris (one GH200; setup in docs/workflow.md).
#
# Usage, from the repository root (the venv must exist: uv sync --group demos):
#   mkdir -p /scratch/$USER/cmpool-demos/results
#   sbatch [--account=...] demos/run_all.sbatch [DEMO...]
# DEMO as in run_all.sh (default: all three, one after another). One job per demo runs them in
# parallel, one GPU each. Finished runs are skipped when a job is resubmitted.
#SBATCH --job-name=cmpool-demos
#SBATCH --account=admalware
#SBATCH --partition=tigris
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/%u/cmpool-demos/results/slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Triton needs a C compiler; the system one is hidden on tigris.
source /tools/spack/share/spack/setup-env.sh
eval "$(spack load --sh /wmxcv23 /i3qekam)"

# Jobs share the venv in the home directory: never let `uv run` change it mid-run.
export UV_NO_SYNC=1

echo "run_all.sbatch: job $SLURM_JOB_ID on $(hostname), demos: ${*:-all}, commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# SLURM exposes the allocated GPU as device 0.
demos/run_all.sh 0 "$@"
