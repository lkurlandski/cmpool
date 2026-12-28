import gc
import os
from importlib.metadata import version

import pytest
from hypothesis import settings

# NOTE: torch 2.11 and 2.12 reuse compiled code from their cache on disk without comparing
# the autocast dtype, so float16 and bfloat16 tests would get each other's code. Set before
# torch is imported.
if tuple(map(int, version("torch").split(".")[:2])) < (2, 13):
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "0"

# Profiles: "dev" (default, fast), "thorough" (pre-merge / nightly).
# Select with HYPOTHESIS_PROFILE=thorough.
settings.register_profile("dev", max_examples=60, deadline=None)
settings.register_profile("thorough", max_examples=2000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


@pytest.fixture(autouse=True)
def _no_garbage_on_the_gpu(request: pytest.FixtureRequest) -> None:
    """
    Free what earlier tests left on the GPU. Otherwise Python may free it during a
    memory measurement, which then reads too low.
    """
    if request.node.get_closest_marker("gpu"):
        gc.collect()
