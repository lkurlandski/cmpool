#!/usr/bin/env bash
# Thorough random bodies, one thread and one process per seed (about 3.5 minutes for 10,000 each):
#   agent/experiments/fuzzing/deep.sh OUT_DIR FIRST LAST     (at most 16 seeds at a time)
# Then: python3 agent/experiments/fuzzing/triage.py OUT_DIR/h*.txt
set -u
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 HYPOTHESIS_PROFILE=thorough
mkdir -p "$1"
for k in $(seq "$2" "$3"); do
  timeout 560 uv run pytest -q -p no:cacheprovider tests/test_random_bodies.py \
    --hypothesis-seed="$k" > "$1/h$k.txt" 2>&1 &
done
wait
for k in $(seq "$2" "$3"); do echo "$k: $(tail -1 "$1/h$k.txt")"; done
