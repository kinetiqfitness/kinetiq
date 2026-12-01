# CV pipeline v1: squat, side view

Video file in, per-rep scores, faults and safety alerts out. This is the laptop
version of the logic the phone will run: same stages, same order, same contracts.

```
MediaPipe (every frame) → One-Euro → d(t) → rep state machine
      → bottom keyframes → SpinePose at ASCENT_START → metrics → rules → alert at REP_END
```

## Setup (once)

Environment is managed with **uv**: `pyproject.toml` is the intent, `uv.lock` is the exact
tested versions (commit both), `.venv/` is disposable (never committed).

```powershell
cd cv
uv python pin 3.12          # writes .python-version (already committed)
uv sync                     # creates .venv from uv.lock, dev group included
uv run python -c "import cv2, mediapipe, onnxruntime, spinepose; print(cv2.__version__, mediapipe.__version__, onnxruntime.__version__)"
uv pip list | Select-String -Pattern 'torch|opencv'   # expect opencv-contrib-python only, no torch
uv run pytest -q                                      # expect 26 passed
```

Then, from the monorepo root, the MediaPipe model:

```bash
mkdir -p models data/clips out
curl -L -o models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

The first SpinePose run downloads the `small` ONNX model (~20 MB) to
`~/.cache/spinepose/hub`, so be online once.

Why the setup looks like this:
- **torch is never installed.** spinepose declares it (~2 GB) but its inference path never imports it;
  `[tool.uv] override-dependencies` removes it with a marker that is never true.
- **Only `opencv-contrib-python`.** mediapipe depends on it; `opencv-python` writes into the same `cv2`
  folder and silently overwrites it, so it is removed the same way. Capped `<5` until tests pass on 5.x.
- **`onnxruntime` is listed explicitly** because spinepose only declares it for macOS.
- **Teammates still on pip:** `uv export --no-dev --no-hashes -o requirements.txt`. Never edit that file by hand.

Everyday commands: `uv add <pkg>` · `uv sync` after every `git pull` · `uv run <cmd>` ·
`uv lock --upgrade-package <pkg>` then `uv sync` · `uv tree` to see who pulled what in.

## Run

All commands from inside `cv/`:

```bash
# one clip, with the Step 3 signal plot
uv run python pipeline.py ../data/clips/sq_side_01.mp4 --plot

# MediaPipe-only (if SpinePose is giving you trouble: plan Step 6 fallback)
uv run python pipeline.py ../data/clips/sq_side_01.mp4 --no-spine

# every clip -> ../out/results.csv, plus a rep-count check vs labels.csv
uv run python batch.py
uv run python batch.py --overlay          # also render overlay videos (slower)

# check SpinePose indices on a real frame (plan Step 6b)
uv run python pose/spinepose_runner.py ../out/sq_side_01/stand_k0.jpg
```

MediaPipe results are cached in `out/<clip>_mp.npz`, so re-runs after a threshold
change take seconds. Use `--refresh` to ignore the cache.

## Outputs

| File | What it is |
|---|---|
| `out/<clip>.json` | Calibration, every rep with metrics, faults, alert and timing. Shape matches the `reps` / `fault_events` tables. |
| `out/<clip>_overlay.mp4` | Skeleton, phase, rep counter, d value, spine chain on keyframes, red alert banner. |
| `out/<clip>_signal.png` | d(t) with thresholds, bottoms and rep ends, plus trunk angle. **Look at this before trusting rep counts.** |
| `out/<clip>/rep<N>_k<j>.jpg` | The 5 bottom keyframes per rep with the SpinePose chain drawn. |
| `out/<clip>/stand_k<j>.jpg` | SpinePose standing baseline frames: taken from the stand just before the first rep that has >= `baseline_min_stand_s` of standing in front of it (frame numbers in the JSON under `calibration.spine_baseline_frames`). |
| `out/results.csv` | One row per rep, joinable with `data/clips/labels.csv` on `clip_id, rep`. |

## Layout

```
cv/
├── pipeline.py              entry point + streaming analysis loop
├── batch.py                 all clips → results.csv + rep-count check
├── config/thresholds.yaml   squat_v1 section (ALL PLACEHOLDERS)
├── core/                    types.py (contracts), config.py (indices), calibration.py
├── pose/                    mediapipe_runner.py, spinepose_runner.py
├── filters/one_euro.py
├── reps/                    state_machine.py, keyframes.py
├── metrics/squat.py         depth, trunk lean, hip rise, spinal bulge, lumbar angle
├── rules/engine.py          faults + between-rep alert policy
├── output/writer.py         JSON, CSV, overlay, plot
├── tests/                   26 tests incl. a synthetic end-to-end run
├── pyproject.toml / uv.lock / .python-version   (commit all three)
```

## What is verified, and what is not yet

**Verified here (26 tests):** state machine (noise, shallow bobs, bottom wobble,
long pause, timeout, re-arm after timeout, tracking gaps), metric sign conventions
(including a near-horizontal trunk), rules, alert priority and "end the set", the
One-Euro filter, and a synthetic end-to-end run: 3 squats (clean, heavy lean,
rounded lumbar) → correct reps, faults, alerts, JSON, CSV, overlay and plot.

**Not verified yet — needs your machine and real clips:**
1. MediaPipe on real video (the API calls were checked against mediapipe 0.10.33, but
   no real clip has gone through).
2. SpinePose downloading and running (code reads spinepose 2.1.0's real source).
3. The spine index order on a real person: run the Step 6b command above.
4. Every threshold. They are placeholders.

## Findings from the spinepose 2.1.0 source (these change the plan's Step 6)

- There is **no `predict()`** method, despite the model card. The public call is `estimator(image, bboxes)`.
- `SpinePoseEstimator` **always builds a person detector**, even if you pass boxes. We call its
  `RTMPose` pose model directly with the MediaPipe box, so no detector is loaded.
- Boxes are `xyxy` pixels; RTMPose pads ×1.25 and fixes the aspect ratio itself, so we pass a tight box.
- Spine chain, pelvis → neck: `19 hip, 26–30 spine_01..05, 18 neck` (then `35, 36` cervical).
  We measure lumbar flexion on `19, 26, 27, 28, 29`.
- `torch` is listed as a dependency but never imported. Hence the uv override.

## Sign conventions

- Image y points down. `d` grows as the lifter descends; about 0.8–1.0 at parallel.
- `facing = +1` when the toes point right in the image.
- Positive `spine_flex` / `lumbar_flex` / `lumbar_angle_deg` = **flexion (rounding)**.
  Negative = extension, which never triggers the flexion alert.
- `*_flex` values are the change from the lifter's own standing posture, not absolute curvature.

## Troubleshooting

- **Skeleton sideways:** the phone video has rotation metadata. Re-export the clip, or rotate frames before MediaPipe.
- **`CalibrationError`:** the clip must start with ~1 s of standing still, whole body in frame.
- **Rep count off:** open `<clip>_signal.png` first. Noise near the bottom → raise `min_cutoff` or lower `beta`; reps not ending → `stand_end` too strict.
- **`spine_flex` always None:** spine scores below `min_score`. Look at the keyframe JPEGs; the box or lighting is usually the cause.
