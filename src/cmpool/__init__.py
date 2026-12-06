"""cmpool: constant-memory pooling over convolutional feature extractors."""

from cmpool import functional
from cmpool import streaming
from cmpool._geometry import Geometry
from cmpool.analysis import local
from cmpool.modules import MaxPool
from cmpool.modules import Reduce
from cmpool.reductions import AttentionPool
from cmpool.validation import VerifyReport
from cmpool.validation import verify

__all__ = [
    "AttentionPool",
    "Geometry",
    "MaxPool",
    "Reduce",
    "VerifyReport",
    "functional",
    "local",
    "streaming",
    "verify",
]
__version__ = "0.0.1"
