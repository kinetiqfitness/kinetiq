"""Outputs: per-clip JSON, results.csv rows, overlay video, and the d(t) plot."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from core.config import MP_CONNECTIONS
from core.types import Calibration, RepResult, SpineFrame
from pose.spinepose_runner import draw_spine
from rules.engine import alert_message

CSV_COLUMNS = [
    "clip_id", "rep", "t_start", "t_end", "depth_ratio", "trunk_incl_deg", "hip_rise_ratio",
    "spine_flex", "lumbar_flex", "lumbar_angle_deg", "spine_valid", "faults", "alert",
    "alert_reason", "ascent_ms", "spine_ms", "alert_on_time",
]


def _r(v, nd=4):
    return None if v is None else round(float(v), nd)


def rep_to_dict(r: RepResult) -> dict:
    return {
        "rep": r.rep,
        "t_start": _r(r.t_start, 3), "t_bottom": _r(r.t_bottom, 3), "t_end": _r(r.t_end, 3),
        "frames": {"start": r.i_start, "bottom": r.i_bottom, "end": r.i_end},
        "depth_ratio": _r(r.depth_ratio), "trunk_incl_deg": _r(r.trunk_incl_deg, 2),
        "hip_rise_ratio": _r(r.hip_rise_ratio), "spine_flex": _r(r.spine_flex),
        "lumbar_flex": _r(r.lumbar_flex), "lumbar_angle_deg": _r(r.lumbar_angle_deg, 2),
        "spine_bulge": _r(r.spine_bulge), "lumbar_bulge": _r(r.lumbar_bulge),
        "spine_valid_frames": r.spine_valid_frames,
        "faults": [{"id": f.id, "severity": f.severity, "value": _r(f.value), "frame": f.frame}
                   for f in r.faults],
        "alert": r.alert, "alert_reason": r.alert_reason,
        "timing": {"ascent_ms": _r(r.ascent_ms, 1), "spine_ms": _r(r.spine_ms, 1),
                   "alert_on_time": r.alert_on_time},
    }


def build_json(clip_id: str, fps: float, calib: Calibration, reps: list[RepResult],
               aborts: int, cfg: dict) -> dict:
    return {
        "clip_id": clip_id, "exercise": "squat", "view": "side", "fps": round(fps, 3),
        "calibration": {
            "side": calib.side, "facing": calib.facing,
            "thigh_len_px": _r(calib.thigh_len, 2), "hip_y_stand_px": _r(calib.hip_y_stand, 2),
            "spine_bulge_stand": _r(calib.spine_bulge_stand),
            "lumbar_bulge_stand": _r(calib.lumbar_bulge_stand),
            "spine_baseline_frames": calib.spine_baseline_frames,
        },
        "reps": [rep_to_dict(r) for r in reps],
        "summary": {
            "reps": len(reps), "aborted": aborts, "alerts": sum(r.alert for r in reps),
            "thresholds_version": cfg.get("thresholds_version", "unknown"),
        },
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def csv_rows(clip_id: str, reps: list[RepResult]) -> list[dict]:
    rows = []
    for r in reps:
        rows.append({
            "clip_id": clip_id, "rep": r.rep, "t_start": _r(r.t_start, 3), "t_end": _r(r.t_end, 3),
            "depth_ratio": _r(r.depth_ratio), "trunk_incl_deg": _r(r.trunk_incl_deg, 2),
            "hip_rise_ratio": _r(r.hip_rise_ratio), "spine_flex": _r(r.spine_flex),
            "lumbar_flex": _r(r.lumbar_flex), "lumbar_angle_deg": _r(r.lumbar_angle_deg, 2),
            "spine_valid": r.lumbar_flex is not None,
            "faults": ";".join(f"{f.id}:{f.severity}" for f in r.faults),
            "alert": r.alert, "alert_reason": r.alert_reason or "",
            "ascent_ms": _r(r.ascent_ms, 1), "spine_ms": _r(r.spine_ms, 1),
            "alert_on_time": r.alert_on_time,
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- overlay video
def _put(img, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render_overlay(video: Path, out_path: Path, fps: float, sm: np.ndarray, valid: np.ndarray,
                   phase: list[str], counts: np.ndarray, d: np.ndarray,
                   spine_frames: dict[int, SpineFrame], reps: list[RepResult],
                   banner_s: float = 1.5) -> None:
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    banners = [(r.t_end, alert_message(r.alert_reason)) for r in reps if r.alert]
    s = max(h / 720.0, 0.6)
    i = 0
    while True:
        ok, img = cap.read()
        if not ok or i >= len(phase):
            break
        t = i / fps
        if valid[i]:
            pts = sm[i]
            for a, b in MP_CONNECTIONS:
                cv2.line(img, tuple(map(int, pts[a])), tuple(map(int, pts[b])),
                         (0, 220, 255), max(2, int(2 * s)), cv2.LINE_AA)
            for j in range(11, 33):
                cv2.circle(img, tuple(map(int, pts[j])), max(3, int(3 * s)), (0, 160, 255), -1)
        if i in spine_frames:
            sf = spine_frames[i]
            draw_spine(img, sf.kps, sf.scores)
            _put(img, "SPINE KEYFRAME", (int(20 * s), int(160 * s)), 0.7 * s, (255, 0, 255))
        _put(img, f"REPS {int(counts[i])}", (int(20 * s), int(45 * s)), 1.1 * s)
        _put(img, phase[i], (int(20 * s), int(90 * s)), 0.8 * s, (200, 255, 200))
        if not np.isnan(d[i]):
            _put(img, f"d = {d[i]:.2f}", (int(20 * s), int(125 * s)), 0.7 * s)
        for t0, msg in banners:
            if t0 <= t < t0 + banner_s and msg:
                cv2.rectangle(img, (0, h - int(80 * s)), (w, h), (0, 0, 200), -1)
                _put(img, msg, (int(20 * s), h - int(28 * s)), 1.0 * s)
                break
        vw.write(img)
        i += 1
    cap.release()
    vw.release()


# ---------------------------------------------------------------- signal plot (Step 3)
def plot_signals(out_png: Path, fps: float, d: np.ndarray, trunk: np.ndarray,
                 events: list[tuple], rep_params, title: str,
                 ref: np.ndarray | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(d)) / fps
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    a1.plot(t, d, lw=1.2, label="d(t) = hip drop / thigh length")
    if ref is None:                       # old behaviour: thresholds measured from d = 0
        ref = np.zeros_like(d)
    a1.plot(t, ref, lw=1.0, color="black", alpha=0.6, label="standing reference")
    for y, name, ls in [(rep_params.descend_start, "ref + descend_start", "--"),
                        (rep_params.stand_end, "ref + stand_end", ":"),
                        (rep_params.min_rep_depth, "ref + min_rep_depth", "-.")]:
        a1.plot(t, ref + y, ls=ls, lw=0.8, color="gray", label=name)
    for name, i, _t in events:
        if name == "BOTTOM":
            a1.plot(_t, d[i], "rv", ms=6)
        elif name == "REP_END":
            a1.axvline(_t, color="green", lw=0.8)
        elif name == "REP_ABORT":
            a1.axvline(_t, color="orange", lw=0.8, ls="--")
    a1.invert_yaxis()                     # deeper squat plotted lower, like the body
    a1.set_ylabel("d (thigh lengths)")
    a1.legend(loc="lower right", fontsize=8)
    a1.set_title(title)
    a2.plot(t, trunk, lw=1.2, color="purple")
    a2.set_ylabel("trunk incl (deg)")
    a2.set_xlabel("time (s)")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
