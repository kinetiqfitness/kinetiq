"""Rules engine (value -> FaultEvent) and the between-rep alert policy.

Alert policy (exception to "feedback after the set", danger faults only):
  * A fault listed in alert.faults at DANGER level sets rep.alert = True.
  * The alert fires at REP_END: lifter standing, bar not moving.
  * One alert per rep; if several faults are at danger, alert.priority decides.
  * After N consecutive danger reps the message becomes "end the set".
"""
from __future__ import annotations

from core.types import FaultEvent, RepResult


def _fid(key: str) -> str:
    return key.split("_", 1)[0]            # "F-SQ-04_trunk_lean" -> "F-SQ-04"


def evaluate(rep: RepResult, faults_cfg: dict) -> list[FaultEvent]:
    ev: list[FaultEvent] = []

    c = faults_cfg.get("F-SQ-01_depth")
    if c and rep.depth_ratio is not None and rep.depth_ratio < c["warn_below"]:
        ev.append(FaultEvent("F-SQ-01", "warn", rep.depth_ratio, rep.i_bottom))

    c = faults_cfg.get("F-SQ-03_hip_rise")
    if c and rep.hip_rise_ratio is not None and rep.hip_rise_ratio > c["warn_above"]:
        ev.append(FaultEvent("F-SQ-03", "warn", rep.hip_rise_ratio, rep.i_bottom))

    c = faults_cfg.get("F-SQ-04_trunk_lean")
    if c and rep.trunk_incl_deg is not None:
        v, fr = rep.trunk_incl_deg, rep.trunk_incl_frame or rep.i_bottom
        if v >= c["danger_deg"]:
            ev.append(FaultEvent("F-SQ-04", "danger", v, fr))
        elif v >= c["warn_deg"]:
            ev.append(FaultEvent("F-SQ-04", "warn", v, fr))

    c = faults_cfg.get("F-SQ-05_lumbar_flex")
    if c:
        v = getattr(rep, c.get("metric", "lumbar_flex"))
        if v is not None:                  # None = SpinePose confidence too low: no verdict
            if v >= c["danger"]:
                ev.append(FaultEvent("F-SQ-05", "danger", v, rep.i_bottom))
            elif v >= c["warn"]:
                ev.append(FaultEvent("F-SQ-05", "warn", v, rep.i_bottom))
    return ev


class AlertPolicy:
    def __init__(self, alert_cfg: dict):
        self.alert_ids = {_fid(k) for k in alert_cfg.get("faults", [])}
        self.priority = alert_cfg.get("priority", sorted(self.alert_ids))
        self.stop_after = int(alert_cfg.get("stop_after_consecutive_danger", 2))
        self.consecutive = 0

    def apply(self, rep: RepResult) -> RepResult:
        danger = {f.id for f in rep.faults if f.severity == "danger" and f.id in self.alert_ids}
        if not danger:
            self.consecutive = 0
            return rep
        self.consecutive += 1
        reason = next((p for p in self.priority if p in danger), sorted(danger)[0])
        rep.alert = True
        rep.alert_reason = f"END_SET:{reason}" if self.consecutive >= self.stop_after else reason
        return rep


ALERT_TEXT = {
    "F-SQ-05": "lumbar flexion",
    "F-SQ-04": "excessive forward lean",
}


def alert_message(reason: str | None) -> str | None:
    if not reason:
        return None
    if reason.startswith("END_SET:"):
        return f"END THE SET: {ALERT_TEXT.get(reason[8:], reason[8:])}"
    return f"ALERT: {ALERT_TEXT.get(reason, reason)}"
