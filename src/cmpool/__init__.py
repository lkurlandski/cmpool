"""cmpool: constant-memory pooling over convolutional feature extractors."""

from cmpool import functional
from cmpool._geometry import Geometry
from cmpool.modules import MaxPool

__all__ = [
    "Geometry",
    "MaxPool",
    "functional",
]
__version__ = "0.0.1"
