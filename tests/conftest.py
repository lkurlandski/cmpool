import os

from hypothesis import settings

# Profiles: "dev" (default, fast), "thorough" (pre-merge / nightly).
# Select with HYPOTHESIS_PROFILE=thorough.
settings.register_profile("dev", max_examples=60, deadline=None)
settings.register_profile("thorough", max_examples=2000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))
