"""End-to-end test of pass 2 + outputs, with no models involved.

A synthetic lifter (left side to camera, facing +x) does 3 squats:
  rep 1 clean, rep 2 heavy forward lean (F-SQ-04 danger),
  rep 3 rounded lumbar spine (F-SQ-05 danger -> second danger in a row -> END_SET).
MediaPipe is replaced by generated PoseFrames, SpinePose by a fake runner.
"""
import csv
import json

import cv2
import numpy as np

from core.config import load_config
from core.types import PoseFrame
from output.writer import csv_rows, write_csv
from pipeline import analyze_clip

FPS, W, H = 30.0, 640, 480
REPS = [  # (max trunk lean deg, lumbar bulge px)
    (35, 0.0),
    (68, 0.0),
    (35, 16.0),
]


def squat_profile():
    s = [0.0] * int(1.5 * FPS)                                  # standing window
    for _ in REPS:
        td = np.linspace(0, 1, int(1.2 * FPS), endpoint=False)
        s += list((1 - np.cos(np.pi * td)) / 2)
        tu = np.linspace(0, 1, int(1.0 * FPS))
        s += list((1 + np.cos(np.pi * tu)) / 2)
        s += [0.0] * int(1.0 * FPS)
    return np.array(s)


def rep_index(i, profile):
    """Which rep (0-based) frame i belongs to, by counting completed dips."""
    start = int(1.5 * FPS)
    per = int(1.2 * FPS) + int(1.0 * FPS) + int(1.0 * FPS)
    return min(max((i - start) // per, 0), len(REPS) - 1)


def make_pose(i, s, lean_max):
    k = np.zeros((33, 4), dtype=np.float32)      # unset landmarks stay invisible (vis 0)
    hip = np.array([300 - 40 * s, 250 + 90 * s])
    knee = np.array([310 + 25 * s, 330])
    theta = np.radians(15 + (lean_max - 15) * s)
    shoulder = hip + 120 * np.array([np.sin(theta), -np.cos(theta)])
    pts = {11: shoulder, 23: hip, 25: knee, 27: (300, 410), 29: (290, 420), 31: (330, 420),
           13: shoulder + (20, 50), 15: shoulder + (40, 60),
           7: shoulder + (-5, -35), 0: shoulder + (12, -40)}
    for j, p in pts.items():
        k[j, :2] = p
        k[j, 3] = 0.95
    for lft, r in [(11, 12), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32), (13, 14), (15, 16), (7, 8)]:
        k[r, :2] = k[lft, :2] + (3, 0)
        k[r, 3] = 0.3                                          # far side barely visible
    return k


class FakeSpine:
    """Returns a 37-point skeleton whose lumbar points bulge backward by a set amount.
    Call 0 = standing baseline; call n = rep n."""

    def __init__(self):
        self.calls = 0

    def infer(self, images, bboxes):
        bulge = 0.0 if self.calls == 0 else REPS[min(self.calls - 1, len(REPS) - 1)][1]
        self.calls += 1
        out = []
        for box in bboxes:
            x1, y1, x2, y2 = box
            hip = np.array([(x1 + x2) / 2, y1 + 0.55 * (y2 - y1)])
            k = np.zeros((37, 2), dtype=np.float32)
            chain = [19, 26, 27, 28, 29, 30, 18]
            for j, idx in enumerate(chain + [35, 36]):   # straight, 20 px per segment, upward
                k[idx] = hip + (0, -20 * j)
            for idx in (26, 27, 28):                     # lumbar points pushed posterior (-x)
                k[idx, 0] -= bulge
            out.append((k, np.full(37, 0.9, dtype=np.float32)))
        return out, 12.0


def _run(tmp_path, cfg):
    profile = squat_profile()
    frames = []
    for i, s in enumerate(profile):
        lean = REPS[rep_index(i, profile)][0]
        frames.append(PoseFrame(i, i / FPS, make_pose(i, s, lean)))

    video = tmp_path / "synthetic_squat.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for _ in frames:
        vw.write(np.full((H, W, 3), 40, dtype=np.uint8))
    vw.release()

    out = tmp_path / "out"
    res = analyze_clip(video, cfg, "unused", out, spine_runner=FakeSpine(),
                       overlay=True, plot=True, pose_frames=frames, fps=FPS)
    return res, out


def test_end_to_end(tmp_path):
    # Tests the alert mechanism (incl. END_SET after two danger reps), independent of which
    # faults v1 ships with: both faults are switched on here on purpose.
    cfg = load_config()
    cfg["alert"]["faults"] = ["F-SQ-04_trunk_lean", "F-SQ-05_lumbar_flex"]
    res, out = _run(tmp_path, cfg)

    assert res["calibration"]["side"] == "left"
    assert res["calibration"]["facing"] == 1
    assert res["summary"]["reps"] == 3
    r1, r2, r3 = res["reps"]
    assert r1["alert"] is False
    assert r2["alert_reason"] == "F-SQ-04"
    assert r3["alert_reason"] == "END_SET:F-SQ-05"
    assert r3["lumbar_flex"] > cfg["faults"]["F-SQ-05_lumbar_flex"]["danger"]
    assert abs(r1["lumbar_flex"]) < 1e-6
    assert all(r["timing"]["alert_on_time"] for r in res["reps"])

    data = json.loads((out / "synthetic_squat.json").read_text())
    assert "_reps" not in data and len(data["reps"]) == 3
    assert (out / "synthetic_squat_overlay.mp4").stat().st_size > 0
    assert (out / "synthetic_squat_signal.png").exists()
    assert len(list((out / "synthetic_squat").glob("rep*_k*.jpg"))) >= 9

    write_csv(out / "results.csv", csv_rows(res["clip_id"], res["_reps"]))
    rows = list(csv.DictReader(open(out / "results.csv")))
    assert [r["rep"] for r in rows] == ["1", "2", "3"]


def test_v1_config_back_rounding_is_measured_but_never_alerts(tmp_path):
    """v1 decision 2026-11-30: F-SQ-05 is experimental. With the shipped config the rounded
    rep still gets its F-SQ-05 danger fault in the output, but no alert; trunk lean still alerts."""
    cfg = load_config()
    assert cfg["alert"]["faults"] == ["F-SQ-04_trunk_lean"]
    res, _ = _run(tmp_path, cfg)
    r1, r2, r3 = res["reps"]
    assert r2["alert_reason"] == "F-SQ-04"
    assert any(f["id"] == "F-SQ-05" and f["severity"] == "danger" for f in r3["faults"])
    assert r3["alert"] is False and r3["alert_reason"] is None
