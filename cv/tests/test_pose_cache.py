"""MediaPipe cache guard: the .npz is reused only for the exact video it was made from.

2026-11-22: a trimmed clip kept its file name, the old cache was reused, and the skeleton
was not on the lifter. MediaPipe itself is replaced by a counting fake here.
"""
import os

import numpy as np

import pose.mediapipe_runner as mr
from core.types import PoseFrame


class FakeMediaPipe:
    def __init__(self):
        self.calls = 0

    def __call__(self, path, model):
        self.calls += 1
        k = np.full((33, 4), float(self.calls), dtype=np.float32)   # run number baked in
        return [PoseFrame(i, i / 30.0, k.copy()) for i in range(5)], 30.0


def setup(tmp_path, monkeypatch):
    fake = FakeMediaPipe()
    monkeypatch.setattr(mr, "run_mediapipe", fake)
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"original video bytes")
    return fake, video, tmp_path / "clip_mp.npz"


def test_same_video_uses_cache(tmp_path, monkeypatch):
    fake, video, cache = setup(tmp_path, monkeypatch)
    mr.get_pose_frames(video, "unused", cache)
    frames, _ = mr.get_pose_frames(video, "unused", cache)
    assert fake.calls == 1 and frames[0].kps[0, 0] == 1.0
    assert mr.cached_fingerprint(cache) == mr.video_fingerprint(video)


def test_edited_video_with_same_name_and_old_mtime_is_rerun(tmp_path, monkeypatch):
    fake, video, cache = setup(tmp_path, monkeypatch)
    mr.get_pose_frames(video, "unused", cache)
    st = video.stat()
    video.write_bytes(b"trimmed video bytes")                      # same name, new content
    os.utime(video, (st.st_atime - 3600, st.st_mtime - 3600))      # and even an OLDER mtime
    frames, _ = mr.get_pose_frames(video, "unused", cache)
    assert fake.calls == 2 and frames[0].kps[0, 0] == 2.0


def test_refresh_flag_still_forces_a_run(tmp_path, monkeypatch):
    fake, video, cache = setup(tmp_path, monkeypatch)
    mr.get_pose_frames(video, "unused", cache)
    mr.get_pose_frames(video, "unused", cache, refresh=True)
    assert fake.calls == 2


def test_legacy_cache_trusted_only_if_newer_than_video(tmp_path, monkeypatch):
    fake, video, cache = setup(tmp_path, monkeypatch)
    legacy = [PoseFrame(i, i / 30.0, np.full((33, 4), 7.0, np.float32)) for i in range(5)]
    mr.save_npz(cache, legacy, 30.0)                               # no fingerprint (old format)
    st = video.stat()
    os.utime(cache, (st.st_atime + 60, st.st_mtime + 60))          # cache newer than the video
    frames, _ = mr.get_pose_frames(video, "unused", cache)
    assert fake.calls == 0 and frames[0].kps[0, 0] == 7.0
    assert mr.cached_fingerprint(cache) == mr.video_fingerprint(video)   # stamped on first use

    mr.save_npz(cache, legacy, 30.0)                               # legacy again, but OLDER
    os.utime(cache, (st.st_atime - 60, st.st_mtime - 60))
    frames, _ = mr.get_pose_frames(video, "unused", cache)
    assert fake.calls == 1 and frames[0].kps[0, 0] == 1.0
