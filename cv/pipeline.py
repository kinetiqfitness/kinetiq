"""CV pipeline v1 - squat, side view.

    python cv/pipeline.py data/clips/sq_side_01.mp4 [--plot] [--no-spine] [--no-overlay]

Pass 1: MediaPipe on every frame (cached to out/<clip>_mp.npz).
Pass 2: streaming analysis in the same order the phone will run it:
        smooth -> d(t) -> state machine -> keyframe buffer -> SpinePose at
        ASCENT_START -> metrics + rules + alert at REP_END.
Pass 3: overlay video (needs results from pass 2, e.g. spine keyframes).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.calibration import calibrate  # noqa: E402
from core.config import load_config, side_indices  # noqa: E402
from core.types import PoseFrame, RepResult, SpineFrame  # noqa: E402
from filters.one_euro import OneEuro  # noqa: E402
from metrics import squat as M  # noqa: E402
from output import writer as W  # noqa: E402
from pose.mediapipe_runner import get_pose_frames  # noqa: E402
from pose.spinepose_runner import bbox_from_mediapipe, draw_spine  # noqa: E402
from reps.keyframes import KeyframeBuffer  # noqa: E402
from reps.state_machine import RepCounter, RepParams  # noqa: E402
from rules.engine import AlertPolicy, evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent          # monorepo root


def _run_spine(runner, buffered, pose_frames, vmin, frame_wh):
    """SpinePose on buffered frames. Returns ([(idx, kps_full, scores)], ms) or ([], None)."""
    imgs, boxes, kept = [], [], []
    for bf in buffered:
        box = bbox_from_mediapipe(pose_frames[bf.idx].kps, vmin, frame_wh)
        if box is None:
            continue
        imgs.append(bf.image)
        boxes.append([v * bf.scale for v in box])
        kept.append(bf)
    if not imgs:
        return [], None
    results, ms = runner.infer(imgs, boxes)
    out = [(bf.idx, k / bf.scale, s) for bf, (k, s) in zip(kept, results)]
    return out, ms


def standing_frames_before(buffered, start_idx, d_series, ref, stand_end, n_window, n_pick, n_min):
    """Buffered frames from the last n_window frames before start_idx in which the hip is back
    at the standing reference (d <= ref + stand_end). Returns n_pick of them spread evenly
    (n_pick None = all of them), or [] when fewer than max(n_min, n_pick) frames qualify
    (no real stand before the rep)."""
    cand = [bf for bf in buffered
            if start_idx - n_window <= bf.idx < start_idx
            and np.isfinite(d_series[bf.idx]) and d_series[bf.idx] <= ref + stand_end]
    if len(cand) < max(n_min, n_pick or 1):
        return []
    if n_pick is None:
        return cand
    pick = np.linspace(0, len(cand) - 1, n_pick).round().astype(int)
    return [cand[j] for j in pick]


def _save_keyframes(dirpath: Path, prefix: str, buffered, spine_out, scale_by_idx):
    dirpath.mkdir(parents=True, exist_ok=True)
    by_idx = {bf.idx: bf for bf in buffered}
    for j, (idx, k, s) in enumerate(spine_out):
        bf = by_idx[idx]
        img = bf.image.copy()
        draw_spine(img, k * scale_by_idx[idx], s)
        cv2.putText(img, f"{prefix} k{j} f{idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 0, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(dirpath / f"{prefix}_k{j}.jpg"), img)


def analyze_clip(video: str | Path, cfg: dict, mp_model: str | Path, out_dir: str | Path,
                 spine_runner=None, overlay: bool = True, plot: bool = False,
                 save_keyframes: bool = True, refresh_cache: bool = False,
                 pose_frames: list[PoseFrame] | None = None, fps: float | None = None) -> dict:
    video, out_dir = Path(video), Path(out_dir)
    if not video.exists():
        raise FileNotFoundError(f"clip not found: {video}")
    clip_id = video.stem
    vmin = cfg["visibility_min"]
    fcfg, kcfg = cfg["faults"], cfg["keyframes"]
    lumbar_cfg = fcfg.get("F-SQ-05_lumbar_flex", {})
    min_score = float(lumbar_cfg.get("min_score", 0.3))
    min_valid = int(lumbar_cfg.get("min_valid_frames", 3))
    hip_rise_window = float(fcfg.get("F-SQ-03_hip_rise", {}).get("window", 0.3))

    # ---------------- pass 1: pose
    if pose_frames is None:
        pose_frames, fps = get_pose_frames(video, mp_model, out_dir / f"{clip_id}_mp.npz",
                                           refresh=refresh_cache)
    N = len(pose_frames)
    calib = calibrate(pose_frames, fps, cfg)
    S = side_indices(calib.side)

    # ---------------- pass 2: streaming analysis
    cap = cv2.VideoCapture(str(video))
    W_, H_ = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    filt = OneEuro(**cfg["smoothing"])
    max_gap = float(cfg["smoothing"].get("max_gap_s", 0.3))
    rep_params = RepParams.from_dict(cfg["rep_counter"])
    counter = RepCounter(rep_params)
    policy = AlertPolicy(cfg["alert"])
    buf = KeyframeBuffer(fps, kcfg["buffer_s"], kcfg["max_height_px"])
    half = int(kcfg["half_window"])

    sm = np.full((N, 33, 2), np.nan)
    valid = np.zeros(N, dtype=bool)
    d_series = np.full(N, np.nan)
    ref_series = np.full(N, np.nan)            # standing reference used by the rep counter
    trunk_series = np.full(N, np.nan)
    phase, counts = [], np.zeros(N, dtype=int)
    events_all: list[tuple] = []
    reps: list[RepResult] = []
    spine_frames: dict[int, SpineFrame] = {}
    scale_by_idx: dict[int, float] = {}
    kf_dir = out_dir / clip_id

    # SpinePose standing baseline: taken at a REP_START from the standing frames just before it
    # (where the rep counter's reference is), not from the first second of the clip.
    n_stand = max(int(round(rep_params.stand_window_s * fps)), 1)
    bf_cfg = kcfg.get("baseline_frames", 3)                 # an int, or "all" (experiment)
    n_base = None if str(bf_cfg).lower() == "all" else int(bf_cfg)
    n_base_min = max(n_base or 0, int(round(float(kcfg.get("baseline_min_stand_s", 0.5)) * fps)))
    pending: dict | None = None
    last_valid_t = None

    for i, pf in enumerate(pose_frames):
        ok, bgr = cap.read()
        if not ok:
            break
        bf = buf.push(i, pf.t, bgr)
        scale_by_idx[i] = bf.scale

        # --- smoothing with visibility gating
        k = pf.kps
        d = None
        if k is not None and k[S.hip, 3] >= vmin and k[S.knee, 3] >= vmin:
            if last_valid_t is not None and pf.t - last_valid_t > max_gap:
                filt.reset()
            sm[i] = filt(pf.t, k[:, :2])
            valid[i] = True
            last_valid_t = pf.t
            d = (sm[i, S.hip, 1] - calib.hip_y_stand) / calib.thigh_len
            d_series[i] = d
            if k[S.shoulder, 3] >= vmin:
                trunk_series[i] = M.trunk_incl_deg(sm[i, S.shoulder], sm[i, S.hip])

        # --- state machine
        for ev, ei, et in counter.update(i, pf.t, d):
            events_all.append((ev, ei, et))
            if ev == "REP_START":
                pending = {"start": (ei, et), "spine": None, "spine_ms": None, "n_valid": 0}
                # SpinePose standing baseline, once, from the stand just before this rep.
                # No stand long enough (clip starts mid-rep) -> try again at the next REP_START;
                # reps measured before a baseline exists get no spine_flex / lumbar_flex.
                if spine_runner is not None and calib.spine_baseline_frames is None:
                    base = standing_frames_before(buf.buf, ei, d_series, counter.ref,
                                                  rep_params.stand_end, n_stand, n_base, n_base_min)
                    if base:
                        out, _ = _run_spine(spine_runner, base, pose_frames, vmin, (W_, H_))
                        vals, _n = M.aggregate_spine([(kk, ss) for _, kk, ss in out], calib.facing,
                                                     min_score, min_valid=2)
                        if vals:
                            calib.spine_bulge_stand = vals["spine_bulge"]
                            calib.lumbar_bulge_stand = vals["lumbar_bulge"]
                            calib.spine_baseline_frames = [idx for idx, _, _ in out]
                            if save_keyframes:
                                _save_keyframes(kf_dir, "stand", base, out, scale_by_idx)
            elif ev == "BOTTOM" and pending is not None:
                pending["bottom"] = (ei, et)
            elif ev == "ASCENT_START" and pending is not None:
                pending["ascent"] = (ei, et)
                if spine_runner is not None:
                    kfs = buf.window(pending["bottom"][0], half)
                    out, ms = _run_spine(spine_runner, kfs, pose_frames, vmin, (W_, H_))
                    pending["spine_ms"] = ms
                    for idx, kk, ss in out:
                        spine_frames[idx] = SpineFrame(idx, kk, ss)
                    vals, n_ok = M.aggregate_spine([(kk, ss) for _, kk, ss in out],
                                                   calib.facing, min_score, min_valid)
                    pending["spine"], pending["n_valid"] = vals, n_ok
                    if save_keyframes:
                        _save_keyframes(kf_dir, f"rep{counter.count + 1}", kfs, out, scale_by_idx)
            elif ev == "REP_END" and pending is not None and "ascent" in pending:
                reps.append(_finish_rep(counter.count, pending, (ei, et), sm, trunk_series,
                                        S, calib, hip_rise_window, fcfg, policy))
                pending = None
            elif ev == "REP_ABORT":
                pending = None

        phase.append(counter.state)
        counts[i] = counter.count
        if counter.reference is not None:
            ref_series[i] = counter.reference
    cap.release()
    n_done = len(phase)

    # ---------------- outputs
    result = W.build_json(clip_id, fps, calib, reps, counter.aborts, cfg)
    W.write_json(out_dir / f"{clip_id}.json", result)
    if plot:
        W.plot_signals(out_dir / f"{clip_id}_signal.png", fps, d_series[:n_done],
                       trunk_series[:n_done], events_all, rep_params, clip_id,
                       ref=ref_series[:n_done])
    if overlay:
        W.render_overlay(video, out_dir / f"{clip_id}_overlay.mp4", fps, sm, valid, phase,
                         counts, d_series, spine_frames, reps, cfg["alert"].get("banner_s", 1.5))
    result["_reps"] = reps            # for batch.py; stripped before any JSON dump
    return result


def _finish_rep(n, p, end, sm, trunk_series, S, calib, hr_window, fcfg, policy) -> RepResult:
    (i0, t0), (ib, tb), (_ia, ta), (ie, te) = p["start"], p["bottom"], p["ascent"], end

    depth = None
    if not np.isnan(sm[ib, S.hip, 1]):
        depth = M.depth_ratio(sm[ib, S.hip], sm[ib, S.knee], calib.thigh_len)

    seg = trunk_series[i0:ie + 1]
    trunk, trunk_fr = None, None
    if np.isfinite(seg).any():
        j = int(np.nanargmax(seg))
        trunk, trunk_fr = float(seg[j]), i0 + j

    # hip rise measured from the TRUE bottom, not from the (later) confirmation frame
    i_w = ib + int(round(hr_window * (ie - ib)))
    hip_rise = M.hip_rise_ratio(sm[:, S.hip, 1], sm[:, S.shoulder, 1], ib, i_w, calib.thigh_len)

    rep = RepResult(
        rep=n, i_start=i0, i_bottom=ib, i_end=ie,
        t_start=t0, t_bottom=tb, t_ascent_start=ta, t_end=te,
        depth_ratio=depth, trunk_incl_deg=trunk, trunk_incl_frame=trunk_fr,
        hip_rise_ratio=hip_rise,
        ascent_ms=(te - ta) * 1000.0, spine_ms=p["spine_ms"],
        spine_valid_frames=p["n_valid"],
    )
    sv = p["spine"]
    if sv is not None:
        rep.lumbar_angle_deg = sv["lumbar_angle"]
        rep.spine_bulge, rep.lumbar_bulge = sv["spine_bulge"], sv["lumbar_bulge"]   # raw, no baseline
        # Only the change from the lifter's own standing posture counts.
        if calib.spine_bulge_stand is not None:
            rep.spine_flex = sv["spine_bulge"] - calib.spine_bulge_stand
        if calib.lumbar_bulge_stand is not None:
            rep.lumbar_flex = sv["lumbar_bulge"] - calib.lumbar_bulge_stand

    rep.faults = evaluate(rep, fcfg)
    return policy.apply(rep)


def build_spine_runner(cfg: dict):
    sp = cfg.get("spinepose", {})
    if not sp.get("enabled", True):
        return None
    from pose.spinepose_runner import SpinePoseRunner
    return SpinePoseRunner(mode=sp.get("mode", "small"), version=sp.get("version", "latest"),
                           hardware_acceleration=sp.get("hardware_acceleration", False))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Squat CV pipeline v1 (side view)")
    ap.add_argument("clip")
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=str(ROOT / "models" / "pose_landmarker_full.task"))
    ap.add_argument("--out", default=str(ROOT / "out"))
    ap.add_argument("--no-spine", action="store_true")
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--plot", action="store_true", help="save the d(t) / trunk plot (Step 3)")
    ap.add_argument("--refresh", action="store_true", help="ignore the MediaPipe .npz cache")
    ap.add_argument("--baseline-frames", default=None,
                    help='override keyframes.baseline_frames (an int, or "all") for experiments')
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    if a.baseline_frames is not None:
        cfg["keyframes"]["baseline_frames"] = a.baseline_frames
    runner = None if a.no_spine else build_spine_runner(cfg)
    res = analyze_clip(a.clip, cfg, a.model, a.out, spine_runner=runner,
                       overlay=not a.no_overlay, plot=a.plot, refresh_cache=a.refresh)
    s = res["summary"]
    print(f"{res['clip_id']}: {s['reps']} reps, {s['aborted']} aborted, {s['alerts']} alerts "
          f"[{res['calibration']['side']} side, facing {res['calibration']['facing']:+d}]")
    for r in res["reps"]:
        f = ", ".join(f"{x['id']}:{x['severity']}" for x in r["faults"]) or "-"
        tm = r["timing"]
        print(f"  rep {r['rep']}: depth={r['depth_ratio']} trunk={r['trunk_incl_deg']}deg "
              f"lumbar_flex={r['lumbar_flex']} faults=[{f}] alert={r['alert_reason'] or '-'} "
              f"ascent={tm['ascent_ms']}ms spine={tm['spine_ms']}ms")


if __name__ == "__main__":
    main()
