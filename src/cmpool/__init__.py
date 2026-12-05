"""cmpool: constant-memory pooling over convolutional feature extractors."""

from cmpool import functional
from cmpool._geometry import Geometry
from cmpool.analysis import local
from cmpool.modules import MaxPool
from cmpool.validation import VerifyReport
from cmpool.validation import verify

__all__ = [
    "Geometry",
    "MaxPool",
    "VerifyReport",
    "functional",
    "local",
    "verify",
]
__version__ = "0.0.1"
