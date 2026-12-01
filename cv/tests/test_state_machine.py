import numpy as np

from reps.state_machine import RepCounter, RepParams

FPS = 30


def dips(n, amp, down=1.0, up=1.0, pause=1.0, hold=0.0, wobble=0.0, noise=0.0, seed=0):
    """Synthetic d(t): n smooth dips of depth `amp` separated by standing pauses."""
    seg = [0.0] * int(pause * FPS)
    for _ in range(n):
        td = np.linspace(0, 1, int(down * FPS), endpoint=False)
        seg += list(amp * (1 - np.cos(np.pi * td)) / 2)
        th = np.arange(int(hold * FPS)) / FPS
        seg += list(amp + wobble * np.sin(2 * np.pi * 3 * th))
        tu = np.linspace(0, 1, int(up * FPS))
        seg += list(amp * (1 + np.cos(np.pi * tu)) / 2)
        seg += [0.0] * int(pause * FPS)
    sig = np.array(seg)
    if noise:
        sig = sig + noise * np.random.default_rng(seed).standard_normal(len(sig))
    return sig


def run(sig, values=None):
    c = RepCounter(RepParams())
    events = []
    for i, d in enumerate(sig):
        d = None if values is not None and values[i] is None else float(d)
        events += c.update(i, i / FPS, d)
    names = [e[0] for e in events]
    return c, names


def test_five_clean_reps_with_noise():
    c, ev = run(dips(5, 1.0, noise=0.01))
    assert c.count == 5
    assert ev.count("REP_END") == 5 and ev.count("REP_ABORT") == 0


def test_shallow_bobs_are_not_reps():
    c, ev = run(dips(5, 0.25))
    assert c.count == 0
    assert ev.count("REP_ABORT") == 5


def test_wobble_at_bottom_counts_once():
    # +/-0.02 wobble stays inside bottom_release (0.05): exactly one bottom, one rep
    c, ev = run(dips(1, 1.0, hold=1.0, wobble=0.02))
    assert c.count == 1
    assert ev.count("BOTTOM") == 1


def test_long_pause_at_bottom_still_one_rep():
    c, ev = run(dips(1, 1.0, hold=3.0))
    assert c.count == 1


def test_stuck_at_bottom_times_out():
    c, ev = run(dips(1, 1.0, hold=10.0))      # 12 s > max_rep_s
    assert c.count == 0
    assert "REP_ABORT" in ev


def test_counts_resume_after_timeout():
    sig = np.concatenate([dips(1, 1.0, hold=10.0), dips(2, 1.0)])
    c, _ = run(sig)
    assert c.count == 2


def test_invalid_frames_hold_state():
    sig = dips(3, 1.0)
    vals = [None if 50 <= i <= 55 else 1 for i in range(len(sig))]   # tracking gap mid-rep
    c, _ = run(sig, vals)
    assert c.count == 3


def test_event_order_per_rep():
    _, ev = run(dips(1, 1.0))
    assert ev == ["REP_START", "BOTTOM", "ASCENT_START", "REP_END"]
