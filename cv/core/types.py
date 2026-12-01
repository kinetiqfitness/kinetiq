"""Data contracts for the CV pipeline.

Every module reads and writes only these types. Field names in RepResult and
FaultEvent deliberately match the planned `reps` and `fault_events` tables.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PoseFrame:
    idx: int
    t: float                        # seconds = idx / fps
    kps: np.ndarray | None          # (33, 4): x_px, y_px, z, visibility; None if no person


@dataclass
class SpineFrame:
    idx: int
    kps: np.ndarray                 # (37, 2) pixel coordinates in the FULL frame
    scores: np.ndarray              # (37,)


@dataclass
class Calibration:
    side: str                       # "left" or "right": the side facing the camera
    facing: int                     # +1 if the lifter faces +x (right in the image), -1 otherwise
    hip_y_stand: float              # px
    thigh_len: float                # px
    spine_bulge_stand: float | None = None    # full chain, hip -> neck
    lumbar_bulge_stand: float | None = None   # lumbar chain, hip -> spine_04
    spine_baseline_frames: list[int] | None = None  # frames the two values above came from


@dataclass
class FaultEvent:
    id: str                         # e.g. "F-SQ-05"
    severity: str                   # "warn" | "danger"
    value: float
    frame: int


@dataclass
class RepResult:
    rep: int
    i_start: int
    i_bottom: int
    i_end: int
    t_start: float
    t_bottom: float
    t_ascent_start: float           # when the state machine CONFIRMED the ascent
    t_end: float
    depth_ratio: float | None
    trunk_incl_deg: float | None
    trunk_incl_frame: int | None
    hip_rise_ratio: float | None
    spine_flex: float | None = None         # full-chain bulge minus standing baseline
    lumbar_flex: float | None = None        # lumbar-chain bulge minus standing baseline
    lumbar_angle_deg: float | None = None   # secondary metric for the thesis
    spine_bulge: float | None = None        # raw full-chain bulge at the bottom (no baseline)
    lumbar_bulge: float | None = None       # raw lumbar-chain bulge at the bottom (no baseline)
    spine_valid_frames: int = 0
    faults: list[FaultEvent] = field(default_factory=list)
    alert: bool = False
    alert_reason: str | None = None         # e.g. "F-SQ-05" or "END_SET:F-SQ-05"
    ascent_ms: float = 0.0
    spine_ms: float | None = None           # None when SpinePose did not run

    @property
    def alert_on_time(self) -> bool | None:
        if self.spine_ms is None:
            return None
        return self.spine_ms < self.ascent_ms
