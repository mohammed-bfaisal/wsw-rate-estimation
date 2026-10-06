"""Quaternion conventions and a typed wrapper that refuses to mix them.

The library's working convention is HAMILTON_SCALAR_FIRST: Hamilton product (i*j = k), storage (w, x, y, z),
and the quaternion is ACTIVE body -> reference: ``v_ref = q (x) v_body (x) q*``. This is the convention of the
BNO055 quaternion registers and of the satsim truth sidecar.

The four conventions named in PLAN_00 and how each relates to ours (each relation is checked by a test):

| Convention                | storage      | meaning of the numbers                     | to HAMILTON_SCALAR_FIRST      |
|---------------------------|--------------|--------------------------------------------|-------------------------------|
| HAMILTON_SCALAR_FIRST     | (w, x, y, z) | active body -> reference (BNO055, satsim)  | identity                      |
| HAMILTON_SCALAR_LAST      | (x, y, z, w) | same as above, scalar last (scipy)         | reorder                       |
| SHUSTER_SCALAR_LAST       | (x, y, z, w) | passive attitude A = C_ref->body, JPL       | reorder (same four numbers)   |
|                           |              | product (42, generic_adcs, COTS-ST)        | product order reversed        |
| LEFT_HANDED_SCALAR_FIRST  | (w, x, y, z) | GUNNS / Trick / JEOD left-handed           | conjugate                     |

Why "reorder" works for Shuster: the passive attitude matrix A(q_bar) of the scalar-last quaternion
(Markley & Crassidis 2014 eq. 2.125) equals R(q_H)^T where R is the active rotation matrix of the Hamilton
quaternion with the same four numbers; A transforms reference coordinates to body coordinates, R^T does the same.
The JPL product composes matrices as A(p (x) q) = A(p) A(q), i.e. the Hamilton product of the operands in reverse.
For the left-handed form GUNNS QtoM([s, v]) = A([-v, s]) (proved by the PLAN 15 oracle E7-GUNNS-EULER), so the
GUNNS quaternion is the conjugate of ours; its ordinary Hamilton product of the stored numbers composes the
matrices passively, M(a (x) b) = M(a) M(b).

NASA-INSPIRATION:
  source:   nasa-itc/42@edc7457615c81e6b969a5c61c03aaf67df7e763d  Kit/Source/dcmkit.c::Q2C, mathkit.c::QxQ
  licence:  NOSA-1.3
  role:     ORACLE
  what we took:   nothing copied; 42's scalar-last passive quaternion and JPL product define SHUSTER_SCALAR_LAST.
  what we changed and why: one typed wrapper converts every convention to active Hamilton scalar-first explicitly.
  verified by:    tests/oracle/test_oracle_42.py::test_qxq_is_shuster_product
NASA-INSPIRATION:
  source:   nasa/gunns@b633c7617d26eb41f6e0ab85f0dfb055761d4a47  aspects/dynamics/GunnsDynUtils.cpp::QtoM
  licence:  NOSA-1.3
  role:     ORACLE
  what we took:   nothing copied; GUNNS's left-handed scalar-first quaternion (the conjugate of ours) defines
                  LEFT_HANDED_SCALAR_FIRST.
  what we changed and why: explicit conversion functions instead of mixed conventions in one code base.
  verified by:    tests/oracle/test_oracle_gunns.py::test_euler_extraction_matches_gunns
NASA-INSPIRATION:
  source:   nasa-itc/generic_adcs@09a604fc10c8c79981ffeb2ee1792c7719674a10  fsw/shared/generic_adcs_utilities.c::QxV, QTxV, Q2C
  licence:  none/all-rights-reserved
  role:     CITED-ONLY
  what we took:   nothing (read and cite only); its scalar-last convention is listed in CONVENTION_USERS.
  what we changed and why: n/a
  verified by:    tests/oracle/test_oracle_generic_adcs.py::test_qxv_qtxv_q2c
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Convention(str, Enum):
    HAMILTON_SCALAR_FIRST = "hamilton_wxyz"
    HAMILTON_SCALAR_LAST = "hamilton_xyzw"
    SHUSTER_SCALAR_LAST = "shuster_xyzw"
    LEFT_HANDED_SCALAR_FIRST = "left_handed_wxyz"


#: Who uses which convention (documentation and report tables).
CONVENTION_USERS = {
    Convention.HAMILTON_SCALAR_FIRST: "BNO055 registers 0x20-0x27, satsim truth sidecar, this library",
    Convention.HAMILTON_SCALAR_LAST: "scipy.spatial.transform.Rotation.as_quat()",
    Convention.SHUSTER_SCALAR_LAST: "nasa-itc/42 dcmkit, nasa-itc/generic_adcs, nasa/COTS-Star-Tracker",
    Convention.LEFT_HANDED_SCALAR_FIRST: "nasa/gunns GunnsDynUtils, Trick / JEOD left transformation quaternions",
}


class ConventionMismatchError(TypeError):
    """Raised when an operation is asked to combine quaternions stored in different conventions."""


def _arr(q) -> np.ndarray:
    a = np.asarray(q, dtype=float)
    if a.shape[-1] != 4:
        raise ValueError(f"a quaternion needs 4 components on the last axis, got shape {a.shape}")
    return a


def to_hamilton_wxyz(q, convention: Convention) -> np.ndarray:
    """Convert stored numbers in ``convention`` to HAMILTON_SCALAR_FIRST (the library convention)."""
    a = _arr(q)
    c = Convention(convention)
    if c is Convention.HAMILTON_SCALAR_FIRST:
        return a.copy()
    if c in (Convention.HAMILTON_SCALAR_LAST, Convention.SHUSTER_SCALAR_LAST):
        return np.concatenate([a[..., 3:4], a[..., 0:3]], axis=-1)
    if c is Convention.LEFT_HANDED_SCALAR_FIRST:
        return a * np.array([1.0, -1.0, -1.0, -1.0])
    raise ValueError(f"unknown convention {convention!r}")  # pragma: no cover


def from_hamilton_wxyz(q, convention: Convention) -> np.ndarray:
    """Convert HAMILTON_SCALAR_FIRST numbers to the storage of ``convention``."""
    a = _arr(q)
    c = Convention(convention)
    if c is Convention.HAMILTON_SCALAR_FIRST:
        return a.copy()
    if c in (Convention.HAMILTON_SCALAR_LAST, Convention.SHUSTER_SCALAR_LAST):
        return np.concatenate([a[..., 1:4], a[..., 0:1]], axis=-1)
    if c is Convention.LEFT_HANDED_SCALAR_FIRST:
        return a * np.array([1.0, -1.0, -1.0, -1.0])
    raise ValueError(f"unknown convention {convention!r}")  # pragma: no cover


def convert(q, src: Convention, dst: Convention) -> np.ndarray:
    """Re-express the same attitude from convention ``src`` in convention ``dst``."""
    return from_hamilton_wxyz(to_hamilton_wxyz(q, src), dst)


@dataclass(frozen=True, eq=False, init=False, repr=False)
class Quat:
    """A quaternion (or an array of them, shape (..., 4)) that remembers its convention.

    ``Quat(w, x, y, z)`` builds a HAMILTON_SCALAR_FIRST quaternion; ``Quat.of(array, convention)`` wraps stored
    numbers in any convention. Operations between two ``Quat`` require the same convention and raise
    :class:`ConventionMismatchError` otherwise; convert explicitly with :meth:`to`.
    """

    data: np.ndarray
    convention: Convention = Convention.HAMILTON_SCALAR_FIRST

    def __init__(self, *components, convention: Convention = Convention.HAMILTON_SCALAR_FIRST) -> None:
        if len(components) == 1:
            arr = _arr(components[0])
        elif len(components) == 4:
            arr = _arr(np.array(components, dtype=float))
        else:
            raise ValueError("Quat(w, x, y, z) or Quat(array_of_shape_(...,4))")
        object.__setattr__(self, "data", arr)
        object.__setattr__(self, "convention", Convention(convention))

    @classmethod
    def of(cls, array, convention: Convention) -> "Quat":
        return cls(np.asarray(array, dtype=float), convention=convention)

    # ------------------------------------------------------------- conversion
    def to(self, convention: Convention) -> "Quat":
        return Quat.of(convert(self.data, self.convention, convention), convention)

    def hamilton(self) -> np.ndarray:
        """Numbers in the library convention (HAMILTON_SCALAR_FIRST, active body -> reference)."""
        return to_hamilton_wxyz(self.data, self.convention)

    def _same(self, other: "Quat") -> None:
        if not isinstance(other, Quat):
            raise TypeError(f"expected Quat, got {type(other).__name__}")
        if other.convention is not self.convention:
            raise ConventionMismatchError(
                f"refusing to combine {self.convention.value} with {other.convention.value}; "
                f"convert one explicitly with .to(...)")

    # ------------------------------------------------------------- algebra
    def __mul__(self, other: "Quat") -> "Quat":
        """Composition in this convention's own product rule (both operands must share the convention)."""
        from . import quat as Q

        self._same(other)
        a, b = self.hamilton(), other.hamilton()
        if self.convention is Convention.SHUSTER_SCALAR_LAST:
            h = Q.multiply(b, a)                      # JPL product: A(a (x) b) = A(a) A(b)
        elif self.convention is Convention.LEFT_HANDED_SCALAR_FIRST:
            # stored numbers multiply with the ordinary Hamilton rule
            return Quat.of(Q.multiply(self.data, other.data), self.convention)
        else:
            h = Q.multiply(a, b)
        return Quat.of(from_hamilton_wxyz(h, self.convention), self.convention)

    def conjugate(self) -> "Quat":
        from . import quat as Q

        return Quat.of(from_hamilton_wxyz(Q.conjugate(self.hamilton()), self.convention), self.convention)

    def normalized(self) -> "Quat":
        from . import quat as Q

        return Quat.of(from_hamilton_wxyz(Q.normalize(self.hamilton()), self.convention), self.convention)

    def rotate_active(self, v) -> np.ndarray:
        """Body vector -> reference vector (the attitude applied to a vector)."""
        from . import quat as Q

        return Q.rotate_active(self.hamilton(), v)

    def rotate_passive(self, v) -> np.ndarray:
        """Reference-frame coordinates -> body-frame coordinates of the same physical vector."""
        from . import quat as Q

        return Q.rotate_passive(self.hamilton(), v)

    def to_dcm(self) -> np.ndarray:
        """Active body -> reference rotation matrix R (v_ref = R v_body)."""
        from . import quat as Q

        return Q.to_dcm(self.hamilton())

    def angle_to(self, other: "Quat") -> np.ndarray:
        from . import quat as Q

        self._same(other)
        return Q.angle_between(self.hamilton(), other.hamilton())

    def __repr__(self) -> str:
        return f"Quat({np.array2string(self.data, precision=6)}, convention={self.convention.value})"
