"""Rep counting when "standing" is not at d = 0.

Each test reproduces a failure seen on a real clip before the standing reference
was added to the state machine (see claude/kinetiq-cv-log.md in the project).
"""
import numpy as np

from reps.state_machine import RepCounter, RepParams

FPS = 30


def ramp(a, b, sec):
    n = max(int(sec * FPS), 1)
    return list(a + (b - a) * (1 - np.cos(np.pi * np.linspace(0, 1, n, endpoint=False))) / 2)


def flat(v, sec):
    return [v] * int(sec * FPS)


def run(sig):
    c = RepCounter(RepParams())
    names = []
    for i, d in enumerate(sig):
        names += [e[0] for e in c.update(i, i / FPS, float(d))]
    return c, names


def test_incomplete_lockout_between_reps():
    # selfie-R-buttwink: between reps the hip only came back to d ~ 0.10-0.12,
    # above stand_end (0.07), so reps 2 and 3 merged. Expect all 5.
    sig = flat(0.0, 1.0)
    level = 0.0
    for _ in range(5):
        sig += ramp(level, 0.8, 1.0) + ramp(0.8, 0.11, 0.8)
        level = 0.11
        sig += flat(level, 1.0)
    c, ev = run(sig)
    assert c.count == 5, ev
    assert ev.count("REP_ABORT") == 0


def test_camera_moves_mid_set():
    # woman-backsquat (YouTube): the whole signal shifted by +0.2 after rep 2.
    sig = flat(0.0, 1.0)
    for k in range(5):
        base = 0.0 if k < 2 else 0.2
        sig += ramp(base, base + 1.0, 1.0) + ramp(base + 1.0, base, 1.0) + flat(base, 1.0)
    c, _ = run(sig)
    assert c.count == 5


def test_clip_does_not_start_standing_still():
    # selfie-omar-R-straight: calibration window was mid-movement, so real standing
    # sits at d ~ -0.4 and every rep peaks at only +0.2 (depth 0.6 from standing).
    # Before the fix: 0 reps, 10 aborts.
    sig = flat(-0.4, 0.5)
    for _ in range(10):
        sig += ramp(-0.4, 0.2, 0.8) + ramp(0.2, -0.4, 0.8) + flat(-0.4, 0.6)
    c, ev = run(sig)
    assert c.count == 10, ev
    assert ev.count("REP_ABORT") == 0


def test_clip_ends_just_before_full_lockout():
    # selfie-R-buttwink rep 5: the video stopped while d was ~0.1 of a 0.87 rep.
    sig = flat(0.0, 1.0) + ramp(0.0, 0.87, 1.0) + ramp(0.87, 0.10, 0.9)
    c, _ = run(sig)
    assert c.count == 1


def test_pulses_at_the_bottom_count_once():
    # Rising 0.3 off a 1.0-deep bottom and sinking again is not a second rep.
    sig = flat(0.0, 1.0) + ramp(0.0, 1.0, 1.0) + ramp(1.0, 0.7, 0.4) + ramp(0.7, 1.0, 0.4) \
        + ramp(1.0, 0.0, 1.0) + flat(0.0, 1.0)
    c, ev = run(sig)
    assert c.count == 1
    assert ev.count("BOTTOM") == 1


def test_shallow_bobs_from_a_shifted_standing_level():
    # Bobs of 0.25 from a standing level of -0.4 are still not reps.
    sig = flat(-0.4, 1.0)
    for _ in range(4):
        sig += ramp(-0.4, -0.15, 0.6) + ramp(-0.15, -0.4, 0.6) + flat(-0.4, 0.8)
    c, ev = run(sig)
    assert c.count == 0
    assert ev.count("REP_ABORT") == 4


def test_back_to_back_reps_without_a_pause():
    # Fast continuous reps (Omar's ascents were 231-561 ms): no standing pause at all.
    sig = flat(0.0, 0.5)
    for _ in range(6):
        sig += ramp(0.0, 0.9, 0.6) + ramp(0.9, 0.0, 0.4)
    sig += flat(0.0, 0.5)
    c, _ = run(sig)
    assert c.count == 6


def test_reference_is_exposed_for_plots():
    c = RepCounter(RepParams())
    assert c.reference is None
    c.update(0, 0.0, -0.3)
    assert c.reference == -0.3
