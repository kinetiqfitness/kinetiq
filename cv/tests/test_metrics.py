import numpy as np
import pytest

from core.config import SP_HIP, SP_SPINE_02, SP_SPINE_04
from core.types import FaultEvent, RepResult
from filters.one_euro import OneEuro
from metrics import squat as M
from rules.engine import AlertPolicy, evaluate


def arc(p0, p1, offset, n=7):
    """Points from p0 to p1 with a sine offset of `offset` px along the left normal (-c_y, c_x)."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    s = np.linspace(0, 1, n)[:, None]
    c = p1 - p0
    nrm = np.array([-c[1], c[0]]) / np.linalg.norm(c)
    return p0 + s * c + np.sin(np.pi * s) * offset * nrm


# ----------------------------------------------------------- trunk / depth
@pytest.mark.parametrize("shoulder,expected", [((0, -100), 0), ((100, -100), 45),
                                               ((-100, -100), 45), ((100, 0), 90)])
def test_trunk_inclination(shoulder, expected):
    assert M.trunk_incl_deg(np.array(shoulder, float), np.zeros(2)) == pytest.approx(expected)


def test_depth_ratio_sign():
    assert M.depth_ratio(np.array([0, 110.]), np.array([0, 100.]), 100) == pytest.approx(0.1)
    assert M.depth_ratio(np.array([0, 80.]), np.array([0, 100.]), 100) < 0


# ----------------------------------------------------------- spinal bulge sign
def test_bulge_upright_facing_right():
    # facing +x: posterior is -x. Chord hip(0,0) -> neck(0,-100); left normal of
    # c=(0,-100) is (1,0)=anterior, so a NEGATIVE offset bulges backward = flexion.
    flex = arc((0, 0), (0, -100), offset=-10)
    ext = arc((0, 0), (0, -100), offset=+10)
    assert M.bulge_ratio(flex, facing=1) == pytest.approx(0.10, abs=1e-6)
    assert M.bulge_ratio(ext, facing=1) < 0


def test_bulge_mirrors_with_facing():
    pts = arc((0, 0), (0, -100), offset=-10)      # bulges toward -x
    assert M.bulge_ratio(pts, facing=1) > 0       # -x is posterior when facing right
    assert M.bulge_ratio(pts, facing=-1) < 0      # -x is anterior when facing left


def test_bulge_horizontal_trunk_no_ambiguity():
    # Deep forward lean, facing +x: chord points +x, back faces up (-y).
    # Left normal of c=(100,0) is (0,100)=down, so offset -10 bulges up = flexion.
    flex = arc((0, 0), (100, 0), offset=-10)
    assert M.bulge_ratio(flex, facing=1) == pytest.approx(0.10, abs=1e-6)


def test_straight_spine_is_zero():
    assert M.bulge_ratio(arc((0, 0), (30, -100), 0), facing=1) == pytest.approx(0, abs=1e-9)


def test_lumbar_angle_sign_matches_bulge():
    k = np.zeros((37, 2))
    k[SP_HIP] = (0, 0)
    k[SP_SPINE_02] = (-5, -40)        # lower segment tilted back
    k[SP_SPINE_04] = (10, -80)        # upper segment tilted forward -> flexion, facing +x
    assert M.lumbar_angle_deg(k, facing=1) > 0
    assert M.lumbar_angle_deg(k, facing=-1) < 0


def test_aggregate_spine_needs_enough_valid_frames():
    k = np.zeros((37, 2))
    k[[19, 26, 27, 28, 29, 30, 18]] = arc((0, 0), (0, -120), -10)
    good, bad = np.full(37, 0.9), np.full(37, 0.1)
    vals, n = M.aggregate_spine([(k, good), (k, good), (k, bad)], 1, 0.3, min_valid=3)
    assert vals is None and n == 2
    vals, n = M.aggregate_spine([(k, good)] * 3, 1, 0.3, min_valid=3)
    assert n == 3 and vals["spine_bulge"] > 0


# ----------------------------------------------------------- rules / alerts
FAULTS = {
    "F-SQ-01_depth": {"warn_below": 0.0},
    "F-SQ-03_hip_rise": {"warn_above": 1.8, "window": 0.3},
    "F-SQ-04_trunk_lean": {"warn_deg": 45, "danger_deg": 60},
    "F-SQ-05_lumbar_flex": {"metric": "lumbar_flex", "warn": 0.04, "danger": 0.08},
}
ALERT = {"faults": ["F-SQ-04_trunk_lean", "F-SQ-05_lumbar_flex"],
         "priority": ["F-SQ-05", "F-SQ-04"], "stop_after_consecutive_danger": 2}


def rep(**kw):
    base = dict(rep=1, i_start=0, i_bottom=10, i_end=20, t_start=0, t_bottom=0.3,
                t_ascent_start=0.4, t_end=0.7, depth_ratio=0.05, trunk_incl_deg=30,
                trunk_incl_frame=10, hip_rise_ratio=1.0)
    base.update(kw)
    return RepResult(**base)


def test_clean_rep_has_no_faults():
    assert evaluate(rep(lumbar_flex=0.0), FAULTS) == []


def test_unknown_spine_gives_no_lumbar_verdict():
    ids = [f.id for f in evaluate(rep(lumbar_flex=None), FAULTS)]
    assert "F-SQ-05" not in ids


def test_extension_never_flags_flexion():
    assert evaluate(rep(lumbar_flex=-0.2), FAULTS) == []


def test_alert_priority_and_end_set():
    pol = AlertPolicy(ALERT)
    r1 = rep(trunk_incl_deg=65, lumbar_flex=0.1)
    r1.faults = evaluate(r1, FAULTS)
    assert pol.apply(r1).alert_reason == "F-SQ-05"            # lumbar wins
    r2 = rep(trunk_incl_deg=65)
    r2.faults = evaluate(r2, FAULTS)
    assert pol.apply(r2).alert_reason == "END_SET:F-SQ-04"    # second danger in a row
    r3 = rep()
    r3.faults = evaluate(r3, FAULTS)
    assert pol.apply(r3).alert is False and pol.consecutive == 0


def test_warn_does_not_alert():
    pol = AlertPolicy(ALERT)
    r = rep(trunk_incl_deg=50)
    r.faults = evaluate(r, FAULTS)
    assert r.faults == [FaultEvent("F-SQ-04", "warn", 50, 10)]
    assert pol.apply(r).alert is False


# ----------------------------------------------------------- One-Euro
def test_one_euro_reduces_jitter_on_still_point():
    rng = np.random.default_rng(0)
    f = OneEuro(min_cutoff=1.0, beta=0.005)
    raw = 100 + rng.normal(0, 2.0, size=(300, 2))
    out = np.array([f(i / 30, x) for i, x in enumerate(raw)])
    assert out[30:].std() < raw[30:].std() / 2
