"""Per-person calibration from the first standing_window_s of the clip.

Assumption (goes in the thesis limitations): the clip starts with the lifter
standing still, side-on to the camera, for at least one second.
"""
from __future__ import annotations

import numpy as np

from core.config import MP_LEFT, MP_NOSE, MP_RIGHT, side_indices
from core.types import Calibration, PoseFrame


class CalibrationError(RuntimeError):
    pass


def standing_window(fps: float, cfg: dict) -> int:
    return max(int(round(cfg["calibration"]["standing_window_s"] * fps)), 3)


def calibrate(frames: list[PoseFrame], fps: float, cfg: dict) -> Calibration:
    vmin = cfg["visibility_min"]
    n_win = standing_window(fps, cfg)
    window = [f.kps for f in frames[:n_win] if f.kps is not None]
    if len(window) < max(3, n_win // 2):
        raise CalibrationError(
            f"person found in only {len(window)}/{n_win} frames of the standing window; "
            "the clip must start with the lifter standing still and fully in frame")
    K = np.stack(window)                                   # (m, 33, 4)

    left = [MP_LEFT[k] for k in ("shoulder", "hip", "knee", "ankle")]
    right = [MP_RIGHT[k] for k in ("shoulder", "hip", "knee", "ankle")]
    side = "left" if K[:, left, 3].mean() >= K[:, right, 3].mean() else "right"
    S = side_indices(side)

    good = (K[:, S.hip, 3] >= vmin) & (K[:, S.knee, 3] >= vmin)
    if good.sum() < 3:
        raise CalibrationError(f"hip/knee on the {side} side not visible while standing")
    Kg = K[good]

    hip_y_stand = float(np.median(Kg[:, S.hip, 1]))
    thigh_len = float(np.median(np.linalg.norm(Kg[:, S.hip, :2] - Kg[:, S.knee, :2], axis=1)))
    if thigh_len < 10:
        raise CalibrationError(f"thigh length {thigh_len:.1f}px is implausibly small")

    toe_dx = float(np.median(Kg[:, S.toe, 0] - Kg[:, S.heel, 0]))
    if abs(toe_dx) >= 2.0:
        facing = 1 if toe_dx > 0 else -1
    else:                                                   # feet unreliable: use nose vs ear
        nose_dx = float(np.median(Kg[:, MP_NOSE, 0] - Kg[:, S.ear, 0]))
        facing = 1 if nose_dx >= 0 else -1

    return Calibration(side=side, facing=facing, hip_y_stand=hip_y_stand, thigh_len=thigh_len)
