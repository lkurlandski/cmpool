"""
cmpool: constant-memory pooling over convolutional feature extractors.

The public API is the names below. Modules with a leading underscore are
internal and may change without notice.
"""

from cmpool import functional
from cmpool._analysis import local
from cmpool._geometry import Geometry
from cmpool._modules import MaxPool
from cmpool._modules import Reduce
from cmpool._reductions import AttentionPool
from cmpool._streaming import Stream
from cmpool._validation import VerifyReport
from cmpool._validation import verify

__all__ = [
    "AttentionPool",
    "Geometry",
    "MaxPool",
    "Reduce",
    "Stream",
    "VerifyReport",
    "functional",
    "local",
    "verify",
]
__version__ = "0.1.0"
