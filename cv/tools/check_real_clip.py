"""Run the existing cv/ pipeline on one real clip and print a sanity report.

Uses the repo's own code, unchanged:
  pose.mediapipe_runner.get_pose_frames  -> MediaPipe pass (cached to out/<clip>_mp.npz)
  core.calibration.calibrate             -> side, facing, thigh length
  pipeline.analyze_clip                  -> One-Euro -> d(t) -> RepCounter -> metrics -> rules
  pose.spinepose_runner.SpinePoseRunner  -> SpinePose on ONE bottom frame (index/order check)

Prints:
  1. pipeline rep count vs your count
  2. per-rep timing: bottom->top, and the pipeline's ascent_ms (ASCENT_START->REP_END),
     with mean and max of each
  3. % of frames with a pose, and % usable by the pipeline (hip + knee visible)
  4. SpinePose spine-chain indices, coordinates, scores, and an order check on a real bottom frame

No matplotlib, no overlay video (add --overlay if you want one).

Run from C:\\dev\\grad\\cv:
  uv run python tools\\check_real_clip.py ..\\data\\clips\\room-test-11-rep.mp4 --expected 11
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

CV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CV_DIR))

from core.calibration import calibrate  # noqa: E402
from core.config import (SP_HIP, SP_NECK, SP_SPINE_01, SP_SPINE_02, SP_SPINE_03,  # noqa: E402
                         SP_SPINE_04, SP_SPINE_05, SPINE_CHAIN, load_config, side_indices)
from pipeline import ROOT, analyze_clip  # noqa: E402
from pose.mediapipe_runner import get_pose_frames, video_meta  # noqa: E402
from pose.spinepose_runner import bbox_from_mediapipe, draw_spine  # noqa: E402

SPINE_NAMES = {SP_HIP: "hip(pelvis)", SP_SPINE_01: "spine_01", SP_SPINE_02: "spine_02",
               SP_SPINE_03: "spine_03", SP_SPINE_04: "spine_04", SP_SPINE_05: "spine_05",
               SP_NECK: "neck"}


def line(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def stats(vals: list[float]) -> str:
    if not vals:
        return "n/a"
    return f"mean {np.mean(vals):.0f} ms, max {np.max(vals):.0f} ms, min {np.min(vals):.0f} ms"


def read_frame(video: Path, idx: int) -> np.ndarray | None:
    """Sequential read: frame-accurate for any codec (seeking can land on the wrong frame)."""
    cap = cv2.VideoCapture(str(video))
    img = None
    for i in range(idx + 1):
        ok, img = cap.read()
        if not ok:
            img = None
            break
    cap.release()
    return img


def spine_check(video: Path, frame_idx: int, kps_mp: np.ndarray, cfg: dict, out_png: Path,
                facing: int) -> None:
    from pose.spinepose_runner import SpinePoseRunner

    img = read_frame(video, frame_idx)
    if img is None:
        print(f"could not read frame {frame_idx}")
        return
    h, w = img.shape[:2]
    box = bbox_from_mediapipe(kps_mp, cfg["visibility_min"], (w, h))
    if box is None:
        print(f"frame {frame_idx}: MediaPipe box unavailable (too few visible landmarks)")
        return

    sp = cfg.get("spinepose", {})
    runner = SpinePoseRunner(mode=sp.get("mode", "small"), version=sp.get("version", "latest"),
                             hardware_acceleration=sp.get("hardware_acceleration", False))
    (res,), ms = runner.infer([img], [box])
    k, s = res
    min_score = float(cfg["faults"].get("F-SQ-05_lumbar_flex", {}).get("min_score", 0.3))

    p = k[SPINE_CHAIN]
    chord = p[-1] - p[0]
    proj = (p - p[0]) @ chord / float(chord @ chord)     # 0 at pelvis, 1 at neck
    print(f"frame {frame_idx}, box xyxy {[round(v) for v in box]}, "
          f"SpinePose {sp.get('mode', 'small')} on laptop CPU: {ms:.0f} ms (1 frame, not the phone)")
    print("SPINE_CHAIN (pelvis -> neck) from core/config.py:")
    print("  order  idx  name          x_px     y_px   score  along_chord")
    for n, (idx, (x, y), t) in enumerate(zip(SPINE_CHAIN, p, proj)):
        print(f"  {n:>5d}  {idx:>3d}  {SPINE_NAMES[idx]:<12s} {x:7.1f}  {y:7.1f}   "
              f"{s[idx]:.2f}   {t:5.2f}")
    mono = bool(np.all(np.diff(proj) > 0))
    med = float(np.median(s[SPINE_CHAIN]))
    print(f"order check: along_chord strictly increasing pelvis->neck = {mono}")
    print(f"median chain score {med:.2f} vs min_score {min_score} -> "
          f"{'usable' if med >= min_score else 'TOO LOW, frame would be skipped'}")
    print(f"facing {facing:+d} (from calibration)")

    vis = img.copy()
    for i, (x, y) in enumerate(k):                       # every keypoint with its index
        cv2.circle(vis, (int(x), int(y)), 4, (0, 255, 255), -1)
        cv2.putText(vis, str(i), (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 1, cv2.LINE_AA)
    draw_spine(vis, k, s)
    cv2.rectangle(vis, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), vis)
    print(f"saved {out_png}  <- open it: the magenta chain must run pelvis -> neck along her back")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--expected", type=int, required=True, help="your own rep count")
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=str(ROOT / "models" / "pose_landmarker_full.task"))
    ap.add_argument("--out", default=str(ROOT / "out"))
    ap.add_argument("--refresh", action="store_true", help="force a new MediaPipe pass")
    ap.add_argument("--rep", type=int, default=1, help="which rep's bottom frame to use for SpinePose")
    ap.add_argument("--no-spine", action="store_true", help="skip the SpinePose check")
    ap.add_argument("--overlay", action="store_true", help="also write out/<clip>_overlay.mp4")
    a = ap.parse_args(argv)

    video, out_dir = Path(a.clip), Path(a.out)
    if not video.exists():
        raise SystemExit(f"clip not found: {video.resolve()}")
    cfg = load_config(a.config)
    clip_id = video.stem
    cache = out_dir / f"{clip_id}_mp.npz"

    # The cache is keyed by file NAME only. If the video is newer than its cache
    # (edited and saved under the same name), the old keypoints would be reused.
    refresh = a.refresh
    if cache.exists() and cache.stat().st_mtime < video.stat().st_mtime:
        print(f"cache {cache.name} is older than the video -> refreshing")
        refresh = True

    fps_meta, n_meta, w, h = video_meta(video)
    line("video")
    print(f"{video.name}: {w}x{h}, {fps_meta:.2f} fps, {n_meta} frames (container), "
          f"{n_meta / fps_meta:.1f} s")

    from_cache = cache.exists() and not refresh
    t0 = time.perf_counter()
    frames, fps = get_pose_frames(video, a.model, cache, refresh=refresh)
    print(f"MediaPipe: {'loaded from cache ' + cache.name if from_cache else 'ran on every frame'} "
          f"in {time.perf_counter() - t0:.1f} s, {len(frames)} frames")

    # ---- 3. pose detection sanity
    calib = calibrate(frames, fps, cfg)
    S = side_indices(calib.side)
    vmin = cfg["visibility_min"]
    n = len(frames)
    has_pose = sum(f.kps is not None for f in frames)
    usable = sum(f.kps is not None and f.kps[S.hip, 3] >= vmin and f.kps[S.knee, 3] >= vmin
                 for f in frames)
    usable_feet = sum(f.kps is not None and f.kps[S.ankle, 3] >= vmin and f.kps[S.heel, 3] >= vmin
                      for f in frames)
    line("3. pose detection")
    print(f"frames with a pose:                         {has_pose}/{n} = {100 * has_pose / n:.1f}%")
    print(f"frames the pipeline uses (hip+knee vis>={vmin}): {usable}/{n} = {100 * usable / n:.1f}%")
    print(f"frames with ankle+heel visible:             {usable_feet}/{n} = {100 * usable_feet / n:.1f}%")
    print(f"calibration: {calib.side} side to camera, facing {calib.facing:+d}, "
          f"thigh {calib.thigh_len:.1f} px, standing hip_y {calib.hip_y_stand:.1f} px")
    if usable / n < 0.9:
        print("WARNING: under 90% usable frames -> check framing/lighting before trusting reps")

    # ---- run the real pipeline (pass 2), no plot, no SpinePose inside the loop
    res = analyze_clip(video, cfg, a.model, out_dir, spine_runner=None, overlay=a.overlay,
                       plot=False, save_keyframes=False, pose_frames=frames, fps=fps)
    reps = res["_reps"]
    s = res["summary"]

    # ---- 1. rep count
    line("1. rep count")
    diff = s["reps"] - a.expected
    print(f"pipeline {s['reps']} vs yours {a.expected}  -> "
          f"{'MATCH' if diff == 0 else f'OFF BY {diff:+d}'}   (aborted: {s['aborted']})")

    # ---- 2. timing
    line("2. timing per rep")
    print("  rep  t_start  t_bottom    t_end   bottom->top_ms   ascent_ms(confirmed)   depth")
    b2t, asc = [], []
    for r in reps:
        bt = (r.t_end - r.t_bottom) * 1000.0
        b2t.append(bt)
        asc.append(r.ascent_ms)
        dep = "None" if r.depth_ratio is None else f"{r.depth_ratio:+.3f}"
        print(f"  {r.rep:>3d}  {r.t_start:7.2f}  {r.t_bottom:8.2f}  {r.t_end:7.2f}   "
              f"{bt:14.0f}   {r.ascent_ms:20.0f}   {dep}")
    print(f"bottom->top:          {stats(b2t)}")
    print(f"ascent_ms (budget):   {stats(asc)}")
    print("bottom->top = deepest frame -> d back under stand_end.\n"
          "ascent_ms   = ASCENT_START (bottom confirmed) -> REP_END. SpinePose can only start at\n"
          "              ASCENT_START, so this is the real time budget for the 5 keyframes.")
    if asc:
        print(f"per-keyframe budget at the tightest rep: {min(asc) / 5:.0f} ms "
              f"(min ascent_ms / 5 keyframes)")

    # ---- 4. SpinePose indices on a real bottom frame
    line("4. SpinePose spine indices on a bottom frame")
    if a.no_spine:
        print("skipped (--no-spine)")
    elif not reps:
        print("no reps detected, so no bottom frame to check")
    else:
        r = reps[min(max(a.rep, 1), len(reps)) - 1]
        kp = frames[r.i_bottom].kps
        if kp is None:
            print(f"rep {r.rep} bottom frame {r.i_bottom} has no MediaPipe pose")
        else:
            spine_check(video, r.i_bottom, kp, cfg,
                        out_dir / f"{clip_id}_spine_idx_rep{r.rep}_f{r.i_bottom}.jpg", calib.facing)

    print(f"\nJSON written: {out_dir / (clip_id + '.json')}")


if __name__ == "__main__":
    main()
