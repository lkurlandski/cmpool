"""
Run a test or fuzzer written for the CPU on the GPU, by making the GPU torch's default device:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=tests uv run python agent/experiments/fuzzing/on_gpu.py \
        agent/experiments/fuzzing/fuzz_ties.py CASES SEED

or, for pytest, with PYTHONPATH=tests:agent/experiments/fuzzing and `-p on_gpu`.
"""

import runpy
import sys

import torch

torch.cuda.init()
torch.set_default_device("cuda")
_manual_seed = torch.manual_seed


def manual_seed(seed: int) -> torch.Generator:
    """As in torch, but returns the GPU's generator."""
    _manual_seed(seed)
    return torch.cuda.default_generators[torch.cuda.current_device()]


torch.manual_seed = manual_seed

if __name__ == "__main__":
    del sys.argv[0]
    runpy.run_path(sys.argv[0], run_name="__main__")
