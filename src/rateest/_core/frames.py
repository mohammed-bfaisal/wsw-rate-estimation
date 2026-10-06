"""Reference and body frames: ENU <-> NED, FLU <-> FRD, and the BNO055 -> NED/FRD mapping.

Frames used across E7-E10:

* ENU: local East-North-Up (the satsim truth sidecar's reference, and the world frame of the twin's BNO055).
* NED: local North-East-Down (the challenge's frame, g_NED = (0, 0, +9.81)).
* FLU: body Forward-Left-Up, which is the BNO055 chip frame as mounted in satsim ("x forward, y left, z up when
  the board lies flat").
* FRD: body Forward-Right-Down, the aerospace body frame paired with NED.

Every matrix here is a coordinate transformation ``v_dst = C @ v_src``; each is a proper rotation (det +1) and is
its own inverse. Quaternions are active "body -> reference" in the library convention, so re-expressing an
attitude means ``q_b2ned = q(C_ENU_TO_NED) (x) q_b2enu (x) q(C_FRD_TO_FLU)``.

NASA-INSPIRATION:
  source:   nasa/simupy-flight@70754e6916afc206e8c0abb386d1a9c98bf8f561  simupy_flight/kinematics.py::body_to_NED_dcm
  licence:  NOSA-1.3
  role:     ORACLE
  what we took:   nothing copied; its FRD/NED Euler matrix is the judge of our FRD -> NED rotation (it returns the
                  NED -> body matrix, so the comparison uses its transpose: a documented trap).
  what we changed and why: we name directions explicitly (q_flu_enu_to_frd_ned, predict_gravity_body).
  verified by:    tests/oracle/test_oracle_simupy.py::test_body_to_ned_dcm_is_ned_to_body
"""

from __future__ import annotations

import numpy as np

from . import quat as Q

#: ENU coordinates -> NED coordinates (swap x/y, flip z)
C_ENU_TO_NED = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
C_NED_TO_ENU = C_ENU_TO_NED.T.copy()
#: FLU body coordinates -> FRD body coordinates (180 deg about x)
C_FLU_TO_FRD = np.diag([1.0, -1.0, -1.0])
C_FRD_TO_FLU = C_FLU_TO_FRD.T.copy()

Q_ENU_TO_NED = Q.from_dcm(C_ENU_TO_NED)   # 180 deg about (1, 1, 0)/sqrt(2)
Q_FLU_TO_FRD = Q.from_dcm(C_FLU_TO_FRD)   # (0, 1, 0, 0)
Q_FRD_TO_FLU = Q.conjugate(Q_FLU_TO_FRD)

#: standard gravity (CGPM 1901), used by satsim's twin
G_STANDARD = 9.80665
#: the value written in the WSW 2026 challenge formula, g_NED = (0, 0, +9.81)
G_CHALLENGE = 9.81


def enu_to_ned(v) -> np.ndarray:
    return np.asarray(v, float) @ C_ENU_TO_NED.T


def ned_to_enu(v) -> np.ndarray:
    return np.asarray(v, float) @ C_NED_TO_ENU.T


def flu_to_frd(v) -> np.ndarray:
    return np.asarray(v, float) @ C_FLU_TO_FRD.T


def frd_to_flu(v) -> np.ndarray:
    return np.asarray(v, float) @ C_FRD_TO_FLU.T


def q_ref_enu_to_ned(q_b2enu) -> np.ndarray:
    """Re-express an attitude body -> ENU as body -> NED (same body frame)."""
    return Q.multiply(Q_ENU_TO_NED, q_b2enu)


def q_ref_ned_to_enu(q_b2ned) -> np.ndarray:
    return Q.multiply(Q.conjugate(Q_ENU_TO_NED), q_b2ned)


def q_body_flu_to_frd(q_flu2ref) -> np.ndarray:
    """Re-express an attitude FLU -> ref as FRD -> ref (same reference frame)."""
    return Q.multiply(q_flu2ref, Q_FRD_TO_FLU)


def q_body_frd_to_flu(q_frd2ref) -> np.ndarray:
    return Q.multiply(q_frd2ref, Q_FLU_TO_FRD)


def q_flu_enu_to_frd_ned(q_flu2enu) -> np.ndarray:
    """The single attitude re-expression used for the BNO055: chip (FLU) -> ENU  ==>  FRD -> NED."""
    return Q.canonical(q_body_flu_to_frd(q_ref_enu_to_ned(q_flu2enu)))


def q_frd_ned_to_flu_enu(q_frd2ned) -> np.ndarray:
    return Q.canonical(q_body_frd_to_flu(q_ref_ned_to_enu(q_frd2ned)))


def gravity_ned(g: float = G_CHALLENGE) -> np.ndarray:
    """Gravitational acceleration in NED: (0, 0, +g), down positive (the challenge's g_NED)."""
    return np.array([0.0, 0.0, float(g)])


def predict_gravity_body(q_b2ned, g: float = G_CHALLENGE) -> np.ndarray:
    """g_body = q_(NED->Body) (x) g_NED (x) q*_(NED->Body) with q_(NED->Body) = conj(q_b2ned).

    In this library's active convention that is ``rotate_passive(q_b2ned, g_NED)``: the coordinates of the
    gravitational acceleration (pointing down) in the body frame paired with ``q_b2ned``.
    """
    return Q.rotate_passive(q_b2ned, gravity_ned(g))


def specific_force_to_gravity(f) -> np.ndarray:
    """An accelerometer at rest reads the specific force, the reaction to gravity (pointing UP): g = -f."""
    return -np.asarray(f, float)


def vector_angle_deg(a, b) -> np.ndarray:
    """Angle between vectors (degrees, 0..180), robust near 0 and 180 (atan2 of |a x b| and a.b)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    cr = np.linalg.norm(np.cross(a, b), axis=-1)
    dt = np.sum(a * b, axis=-1)
    return np.degrees(np.arctan2(cr, dt))
