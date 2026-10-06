"""bodyned.core: the vendorable maths shared by WSW experiments E7-E10.

Quaternions and frames (``quat``, ``conventions``, ``frames``), canonical IMU logs and loaders (``data``),
synthetic generators (``sim``), error metrics (``metrics``) and plotting helpers (``plotting``).

Rules for this subpackage (it is copied into wsw-gyro-drift, wsw-sensor-fusion, wsw-rate-estimation):
no Experiment-7-specific logic, only relative imports inside ``core``, and only numpy (required), scipy,
matplotlib, PyYAML (optional, imported lazily) and satsim (optional, imported lazily).
"""

CORE_VERSION = "1.0.0"

from . import conventions, frames, metrics, quat  # noqa: E402
from .conventions import Convention, ConventionMismatchError, Quat  # noqa: E402

__all__ = ["CORE_VERSION", "Convention", "ConventionMismatchError", "Quat", "conventions", "frames", "metrics",
           "quat"]
