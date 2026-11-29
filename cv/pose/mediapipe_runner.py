"""Video -> list[PoseFrame] in PIXEL coordinates, with an .npz cache so later
steps can be re-run without running MediaPipe again.

The cache stores the sha256 of the video it was made from. A cache whose fingerprint does
not match the video is rebuilt (2026-11-22: an edited clip with the same file name silently
reused old keypoints). Caches written before fingerprints existed are trusted only if they
are newer than the video, and then get the fingerprint added.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from core.types import PoseFrame


def video_meta(path: str | Path) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return float(fps), n, w, h


def run_mediapipe(path: str | Path, model: str | Path) -> tuple[list[PoseFrame], float]:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    if not Path(model).exists():
        raise FileNotFoundError(f"MediaPipe model not found: {model} (see README, setup)")

    opts = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    frames: list[PoseFrame] = []
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            h, w = bgr.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            # Timestamps must strictly increase: derive them from the frame index,
            # never from CAP_PROP_POS_MSEC.
            res = lm.detect_for_video(img, int(round(i * 1000.0 / fps)))
            kps = None
            if res.pose_landmarks:
                # Convert to PIXELS before any geometry. Normalised x and y are scaled
                # by width and height separately, so angles in normalised space are wrong.
                kps = np.array(
                    [[p.x * w, p.y * h, p.z * w, (p.visibility or 0.0)]
                     for p in res.pose_landmarks[0]],
                    dtype=np.float32,
                )
            frames.append(PoseFrame(i, i / fps, kps))
            i += 1
    cap.release()
    return frames, float(fps)


def video_fingerprint(path: str | Path) -> str:
    """sha256 of the video file's bytes (a 10 MB clip hashes in well under a second)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_npz(path: str | Path, frames: list[PoseFrame], fps: float,
             video_sha256: str | None = None) -> None:
    arr = np.full((len(frames), 33, 4), np.nan, dtype=np.float32)
    for f in frames:
        if f.kps is not None:
            arr[f.idx] = f.kps
    np.savez_compressed(path, kps=arr, fps=np.float32(fps), video_sha256=np.array(video_sha256 or ""))


def cached_fingerprint(path: str | Path) -> str | None:
    """Fingerprint stored in a cache file, or None for a cache written before fingerprints."""
    with np.load(path) as data:
        if "video_sha256" not in data.files:
            return None
        return str(data["video_sha256"]) or None


def load_npz(path: str | Path) -> tuple[list[PoseFrame], float]:
    data = np.load(path)
    arr, fps = data["kps"], float(data["fps"])
    frames = [
        PoseFrame(i, i / fps, None if np.isnan(arr[i, 0, 0]) else arr[i].copy())
        for i in range(arr.shape[0])
    ]
    return frames, fps


def get_pose_frames(video: str | Path, model: str | Path, cache: str | Path,
                    refresh: bool = False) -> tuple[list[PoseFrame], float]:
    cache, video = Path(cache), Path(video)
    fp = video_fingerprint(video)
    if cache.exists() and not refresh:
        cached = cached_fingerprint(cache)
        if cached == fp:
            return load_npz(cache)
        if cached is None and cache.stat().st_mtime >= video.stat().st_mtime:
            frames, fps = load_npz(cache)          # pre-fingerprint cache, newer than the video
            save_npz(cache, frames, fps, fp)
            return frames, fps
        print(f"MediaPipe cache {cache.name} does not match {video.name} -> running MediaPipe again")
    frames, fps = run_mediapipe(video, model)
    cache.parent.mkdir(parents=True, exist_ok=True)
    save_npz(cache, frames, fps, fp)
    return frames, fps
