"""SpinePose standing baseline: taken from the standing frames just before a rep starts,
not from the first second of the clip.

Why: lumbar_flex / spine_flex = bulge at the bottom MINUS the lifter's own standing bulge.
If the clip does not start with a still stand (Omar, 2026-11-29; in the app: walking to
the bar), the first second can be a bent or moving posture, and every rep is then
measured against the wrong reference.

The fake SpinePose reads the frame brightness: BRIGHT frames return a rounded lumbar
chain, DARK frames a straight one. So the test controls which frames "look rounded".
"""
import cv2
import numpy as np

from core.config import load_config
from core.types import PoseFrame
from pipeline import analyze_clip, standing_frames_before
from reps.keyframes import BufferedFrame

FPS, W, H = 30.0, 640, 480
DARK, BRIGHT = 40, 200
BULGE_PX = 16.0


def make_pose(s, lean_deg=30.0):
    """Left side to camera, facing +x. s = 0 standing ... 1 bottom (as in test_pipeline_synthetic)."""
    k = np.zeros((33, 4), dtype=np.float32)
    hip = np.array([300 - 40 * s, 250 + 90 * s])
    knee = np.array([310 + 25 * s, 330])
    theta = np.radians(15 + (lean_deg - 15) * s)
    shoulder = hip + 120 * np.array([np.sin(theta), -np.cos(theta)])
    pts = {11: shoulder, 23: hip, 25: knee, 27: (300, 410), 29: (290, 420), 31: (330, 420),
           13: shoulder + (20, 50), 15: shoulder + (40, 60),
           7: shoulder + (-5, -35), 0: shoulder + (12, -40)}
    for j, p in pts.items():
        k[j, :2] = p
        k[j, 3] = 0.95
    for lft, r in [(11, 12), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32), (13, 14), (15, 16), (7, 8)]:
        k[r, :2] = k[lft, :2] + (3, 0)
        k[r, 3] = 0.3
    return k


def rep_profile():
    """One squat: 1.2 s down, 1.0 s up, 1.0 s standing. Values of s per frame."""
    down = (1 - np.cos(np.pi * np.linspace(0, 1, int(1.2 * FPS), endpoint=False))) / 2
    up = (1 + np.cos(np.pi * np.linspace(0, 1, int(1.0 * FPS)))) / 2
    return list(down) + list(up) + [0.0] * int(1.0 * FPS)


class FakeSpineByBrightness:
    def __init__(self):
        self.calls = 0

    def infer(self, images, bboxes):
        self.calls += 1
        out = []
        for img, (x1, y1, x2, y2) in zip(images, bboxes):
            bulge = BULGE_PX if img.mean() > (DARK + BRIGHT) / 2 else 0.0
            hip = np.array([(x1 + x2) / 2, y1 + 0.55 * (y2 - y1)])
            k = np.zeros((37, 2), dtype=np.float32)
            for j, idx in enumerate([19, 26, 27, 28, 29, 30, 18, 35, 36]):
                k[idx] = hip + (0, -20 * j)
            for idx in (26, 27, 28):
                k[idx, 0] -= bulge
            out.append((k, np.full(37, 0.9, dtype=np.float32)))
        return out, 12.0


def run(tmp_path, s_list, bright, name, baseline_frames=None):
    frames = [PoseFrame(i, i / FPS, make_pose(s)) for i, s in enumerate(s_list)]
    video = tmp_path / f"{name}.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for b in bright:
        vw.write(np.full((H, W, 3), BRIGHT if b else DARK, dtype=np.uint8))
    vw.release()
    cfg = load_config()
    if baseline_frames is not None:
        cfg["keyframes"]["baseline_frames"] = baseline_frames
    return cfg, analyze_clip(video, cfg, "unused", tmp_path / "out", spine_runner=FakeSpineByBrightness(),
                             overlay=False, plot=False, pose_frames=frames, fps=FPS)


def test_baseline_ignores_a_bent_first_second(tmp_path):
    """First second: hip partly down and a rounded back (walking in / setting up).
    Then 1.5 s still stand, rep 1 straight, rep 2 rounded at the bottom.
    Old code: baseline = the rounded first second -> rep 1 negative, rep 2 about 0."""
    setup = [0.3] * int(1.0 * FPS)
    stand = [0.0] * int(1.5 * FPS)
    r1, r2 = rep_profile(), rep_profile()
    s_list = setup + stand + r1 + r2
    n0 = len(setup) + len(stand) + len(r1)
    bright = [True] * len(setup) + [False] * (len(stand) + len(r1)) + \
             [i < int(2.2 * FPS) for i in range(len(r2))]          # rep 2 rounded while down
    cfg, res = run(tmp_path, s_list, bright, "bent_start")

    assert res["summary"]["reps"] == 2
    rep1, rep2 = res["reps"]
    base = res["calibration"]["spine_baseline_frames"]
    assert base and min(base) >= len(setup) and max(base) < rep1["frames"]["start"]
    assert abs(rep1["lumbar_flex"]) < 1e-6
    assert rep2["lumbar_flex"] > cfg["faults"]["F-SQ-05_lumbar_flex"]["danger"]
    assert n0 <= rep2["frames"]["start"]


def test_no_stand_before_rep1_takes_baseline_before_rep2(tmp_path):
    """Clip starts in the descent (no still stand before rep 1, like Omar's straight clip).
    Rep 1 gets no spine value instead of one measured against a mid-squat baseline;
    the baseline comes from the stand before rep 2."""
    s_list = rep_profile() + rep_profile() + rep_profile()
    bright = [False] * len(s_list)
    cfg, res = run(tmp_path, s_list, bright, "no_stand_start")

    assert res["summary"]["reps"] == 3
    rep1, rep2, rep3 = res["reps"]
    assert rep1["lumbar_flex"] is None and rep1["spine_flex"] is None
    base = res["calibration"]["spine_baseline_frames"]
    assert base and rep1["frames"]["end"] <= min(base) and max(base) < rep2["frames"]["start"]
    assert abs(rep2["lumbar_flex"]) < 1e-6 and abs(rep3["lumbar_flex"]) < 1e-6


def test_standing_frames_before_picks_only_frames_at_the_reference():
    buf = [BufferedFrame(i, i / FPS, np.zeros((2, 2, 3), np.uint8), 1.0) for i in range(60)]
    d = np.full(60, np.nan)
    d[:40] = 0.0                    # standing
    d[20:25] = 0.3                  # a dip inside the window: not standing
    d[40:] = 0.5                    # rep under way
    got = standing_frames_before(buf, start_idx=45, d_series=d, ref=0.0, stand_end=0.07,
                                 n_window=30, n_pick=3, n_min=10)
    idx = [bf.idx for bf in got]
    assert len(idx) == 3 and all(15 <= i < 40 and not 20 <= i < 25 for i in idx)
    # too few standing frames in the window -> no baseline
    assert standing_frames_before(buf, 45, d, 0.0, 0.07, n_window=30, n_pick=3, n_min=25) == []


def test_baseline_all_standing_frames_and_raw_bulge(tmp_path):
    """Experiment mode baseline_frames = "all": every standing frame in the window before the
    rep goes into the baseline. Raw bottom bulges are written next to the baseline-subtracted
    values, so 'no baseline' can be evaluated from the same JSON."""
    setup = [0.3] * int(1.0 * FPS)
    stand = [0.0] * int(1.5 * FPS)
    r1, r2 = rep_profile(), rep_profile()
    bright = [True] * len(setup) + [False] * (len(stand) + len(r1)) + \
             [i < int(2.2 * FPS) for i in range(len(r2))]
    cfg, res = run(tmp_path, setup + stand + r1 + r2, bright, "all_frames", baseline_frames="all")

    base = res["calibration"]["spine_baseline_frames"]
    n_window = int(round(cfg["rep_counter"]["stand_window_s"] * FPS))
    assert len(base) > 3                                    # more than the default 3
    assert len(base) <= n_window and base == sorted(base)
    rep1, rep2 = res["reps"]
    assert abs(rep1["lumbar_flex"]) < 1e-6
    assert rep2["lumbar_flex"] > cfg["faults"]["F-SQ-05_lumbar_flex"]["danger"]
    for r in (rep1, rep2):
        stand_l = res["calibration"]["lumbar_bulge_stand"]
        stand_s = res["calibration"]["spine_bulge_stand"]
        assert abs(r["lumbar_bulge"] - (r["lumbar_flex"] + stand_l)) < 2e-4
        assert abs(r["spine_bulge"] - (r["spine_flex"] + stand_s)) < 2e-4


def test_standing_frames_before_all():
    buf = [BufferedFrame(i, i / FPS, np.zeros((2, 2, 3), np.uint8), 1.0) for i in range(60)]
    d = np.zeros(60)
    d[20:25] = 0.3
    got = standing_frames_before(buf, start_idx=45, d_series=d, ref=0.0, stand_end=0.07,
                                 n_window=30, n_pick=None, n_min=10)
    assert [bf.idx for bf in got] == [i for i in range(15, 45) if not 20 <= i < 25]
