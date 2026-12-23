#!/usr/bin/env bash
# One mode of a fuzzer on several seeds, one thread and process each:
#   [FUZZ_...=...] agent/experiments/fuzzing/modes.sh FUZZER OUT_DIR FIRST LAST
# FUZZER is a file here without .py. See fuzz_options.py for the modes. On the CPU unless
# CUDA_VISIBLE_DEVICES names one GPU.
set -u
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}" OMP_NUM_THREADS=1 PYTHONPATH=tests
export HYPOTHESIS_PROFILE="${HYPOTHESIS_PROFILE:-thorough}"
mkdir -p "$2"
for k in $(seq "$3" "$4"); do
  timeout "${LIMIT:-1500}" uv run pytest -q -p no:cacheprovider --tb=short \
    "agent/experiments/fuzzing/$1.py" --hypothesis-seed="$k" > "$2/h$k.txt" 2>&1 &
done
wait
for k in $(seq "$3" "$4"); do echo "$k: $(tail -1 "$2/h$k.txt")"; done
