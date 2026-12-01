"""Squat metrics. All coordinates in PIXELS, image y points DOWN.

Sign conventions (side view):
  facing = +1 if the lifter faces +x (right in the image), -1 otherwise.
  Positive bulge / positive lumbar angle = FLEXION (rounding).
  Negative = extension (arching), which must never trigger a flexion alert.
"""
from __future__ import annotations

import math

import numpy as np

from core.config import LUMBAR_CHAIN, SPINE_CHAIN, SP_HIP, SP_SPINE_02, SP_SPINE_04


# ---------------------------------------------------------------- MediaPipe metrics
def depth_ratio(hip: np.ndarray, knee: np.ndarray, thigh_len: float) -> float:
    """F-SQ-01, at the bottom frame. >= 0 means hip at or below the knee."""
    return float((hip[1] - knee[1]) / thigh_len)


def trunk_incl_deg(shoulder: np.ndarray, hip: np.ndarray) -> float:
    """F-SQ-04. Angle of hip->shoulder from vertical: 0 = upright, 90 = horizontal."""
    v = shoulder - hip
    return float(math.degrees(math.atan2(abs(v[0]), -v[1])))


def hip_rise_ratio(hip_y: np.ndarray, sh_y: np.ndarray, i0: int, i_w: int,
                   thigh_len: float) -> float | None:
    """F-SQ-03, over the first part of the ascent (i0 = bottom, i_w = end of window).
    Values well above 1 mean the hips rise while the chest stays down."""
    if i_w <= i0:
        return None
    a, b, c, d = hip_y[i0], hip_y[i_w], sh_y[i0], sh_y[i_w]
    if np.isnan([a, b, c, d]).any():
        return None
    hip_up = (a - b) / thigh_len
    sh_up = (c - d) / thigh_len
    return float(hip_up / max(sh_up, 1e-3))


# ---------------------------------------------------------------- SpinePose metrics
def bulge_ratio(points: np.ndarray, facing: int) -> float | None:
    """Max signed offset of interior chain points from the chord P0 -> Pn,
    divided by chord length. Positive = curving backward (posterior) = flexion.

    The normal is defined by rotating the chord, not by comparing with a fixed
    image direction, so it stays correct even when the trunk is near horizontal:
      facing +1 -> n = ( c_y, -c_x) / L
      facing -1 -> n = (-c_y,  c_x) / L
    Dimensionless, so it does not depend on body size or trunk angle.
    """
    p0, pn = points[0], points[-1]
    c = pn - p0
    L = float(np.hypot(*c))
    if L < 1e-6 or len(points) < 3:
        return None
    n = facing * np.array([c[1], -c[0]]) / L
    s = (points[1:-1] - p0) @ n
    return float(s.max() / L)


def lumbar_angle_deg(kps: np.ndarray, facing: int) -> float:
    """Secondary thesis metric: signed angle between hip->spine_02 and
    spine_02->spine_04. Positive = the upper lumbar segment bends forward = flexion."""
    u = kps[SP_SPINE_02] - kps[SP_HIP]
    v = kps[SP_SPINE_04] - kps[SP_SPINE_02]
    cross = u[0] * v[1] - u[1] * v[0]
    return float(facing * math.degrees(math.atan2(cross, float(u @ v))))


def spine_frame_valid(scores: np.ndarray, min_score: float) -> bool:
    return float(np.median(scores[SPINE_CHAIN])) >= min_score


def spine_values(kps: np.ndarray, facing: int) -> dict:
    return {
        "spine_bulge": bulge_ratio(kps[SPINE_CHAIN], facing),
        "lumbar_bulge": bulge_ratio(kps[LUMBAR_CHAIN], facing),
        "lumbar_angle": lumbar_angle_deg(kps, facing),
    }


def aggregate_spine(frames: list[tuple[np.ndarray, np.ndarray]], facing: int,
                    min_score: float, min_valid: int) -> tuple[dict | None, int]:
    """Median over valid keyframes. Returns (values or None, n_valid)."""
    vals = [spine_values(k, facing) for k, s in frames if spine_frame_valid(s, min_score)]
    vals = [v for v in vals if v["spine_bulge"] is not None and v["lumbar_bulge"] is not None]
    if len(vals) < min_valid:
        return None, len(vals)
    out = {key: float(np.median([v[key] for v in vals])) for key in vals[0]}
    return out, len(vals)
