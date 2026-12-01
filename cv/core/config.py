"""Config loading and landmark index tables."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_KEY = "squat_v1"
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "thresholds.yaml"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if CONFIG_KEY not in cfg:
        raise KeyError(f"'{CONFIG_KEY}' section missing from {path}")
    return cfg[CONFIG_KEY]


# ---------------------------------------------------------------- MediaPipe (33 points)
MP_NOSE = 0
MP_LEFT = dict(ear=7, shoulder=11, hip=23, knee=25, ankle=27, heel=29, toe=31)
MP_RIGHT = dict(ear=8, shoulder=12, hip=24, knee=26, ankle=28, heel=30, toe=32)

MP_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]


@dataclass(frozen=True)
class Side:
    name: str
    ear: int
    shoulder: int
    hip: int
    knee: int
    ankle: int
    heel: int
    toe: int


def side_indices(side: str) -> Side:
    table = MP_LEFT if side == "left" else MP_RIGHT
    return Side(name=side, **table)


# ---------------------------------------------------------------- SpinePose (37 points)
# Taken from spinepose 2.1.0 metainfo.py + SpinePoseEstimator.SPINE_IDS, and the
# skeleton links hip -> spine_01 -> ... -> spine_05 -> neck -> neck_02 -> neck_03 -> head.
# Still draw them once on a real frame (python cv/pose/spinepose_runner.py img.jpg)
# and confirm the order before trusting any number.
SP_HIP, SP_NECK = 19, 18
SP_SPINE_01, SP_SPINE_02, SP_SPINE_03, SP_SPINE_04, SP_SPINE_05 = 26, 27, 28, 29, 30
SP_NECK_02, SP_NECK_03 = 35, 36

# Pelvis -> neck. Cervical points are excluded on purpose: head position would
# otherwise leak into the trunk-curvature number.
SPINE_CHAIN = [SP_HIP, SP_SPINE_01, SP_SPINE_02, SP_SPINE_03, SP_SPINE_04, SP_SPINE_05, SP_NECK]

# Lumbar region. spine_01..03 share one colour in the package metainfo and
# spine_04..05 another, which suggests 01..03 are lumbar; spine_04 closes the chord.
LUMBAR_CHAIN = [SP_HIP, SP_SPINE_01, SP_SPINE_02, SP_SPINE_03, SP_SPINE_04]

# Full chain for drawing, including the cervical points.
SPINE_DRAW_CHAIN = SPINE_CHAIN + [SP_NECK_02, SP_NECK_03]
