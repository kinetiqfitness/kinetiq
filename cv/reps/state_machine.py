"""Squat rep counter: STANDING -> DESCENDING -> ASCENDING -> STANDING.

Input signal d = (hip_y - hip_y_stand) / thigh_len. Image y points down, so d
grows as the lifter descends (about 0.8-1.0 at parallel).

BOTTOM is an event, not a state. It is confirmed after the fact, once d has
dropped `bottom_release` below its running maximum. That margin is the
hysteresis that stops a wobble at the bottom from counting as two reps.

Every threshold is measured from a STANDING REFERENCE, not from d = 0:
  * While STANDING, the reference is the lowest d (highest hip) seen in the last
    `stand_window_s` seconds. It is re-measured between every pair of reps.
  * When a rep starts, the reference is frozen for that rep.
Why: d = 0 comes from the calibration window at the start of the clip. If the
camera moves, the lifter does not lock out fully between reps, or the clip does
not start with a still stand, d = 0 is no longer "standing" and a fixed threshold
merges or drops reps (seen on real clips, 2026-11-22 and 2026-11-29).

A rep ENDS when d comes back within `end_frac` of the rep's own depth above the
reference (or within `stand_end`, whichever is larger). Example: depth 0.8,
end_frac 0.2 -> the rep ends once the hip is back within 0.16 thigh lengths of
the standing reference. Pulses near the bottom never reach that, so they do not
end or double-count a rep.

Events are tuples (name, frame_idx, t):
  REP_START, BOTTOM (idx/t of the deepest frame), ASCENT_START, REP_END, REP_ABORT
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

STANDING, DESCENDING, ASCENDING = "STANDING", "DESCENDING", "ASCENDING"


@dataclass
class RepParams:
    descend_start: float = 0.15     # above the standing reference -> a rep starts
    min_rep_depth: float = 0.40     # rep depth (max d - reference) needed to count
    bottom_release: float = 0.05    # rise below the running max that confirms the bottom
    stand_end: float = 0.07         # minimum "back to standing" margin above the reference
    max_rep_s: float = 8.0
    end_frac: float = 0.2           # rep ends within this fraction of its own depth
    stand_window_s: float = 1.0     # how far back the standing reference looks

    @classmethod
    def from_dict(cls, d: dict) -> "RepParams":
        return cls(**{k: float(v) for k, v in d.items() if k in cls.__dataclass_fields__})


class RepCounter:
    def __init__(self, params: RepParams):
        self.P = params
        self.state = STANDING
        self.count = 0
        self.aborts = 0
        self.start = None
        self.max_d = 0.0
        self.bottom = None
        self.need_stand = False            # after a timeout, wait for a real stand before re-arming
        self.ref = 0.0                     # standing reference frozen for the current rep
        self._stand = deque()              # (t, d) while STANDING, for the rolling reference

    # ---------------------------------------------------------------- reference
    @property
    def reference(self) -> float | None:
        """Standing reference in use right now (rolling while standing, frozen in a rep)."""
        if self.state == STANDING:
            return min(v for _, v in self._stand) if self._stand else None
        return self.ref

    def _push_standing(self, t: float, d: float) -> None:
        self._stand.append((t, d))
        while self._stand and t - self._stand[0][0] > self.P.stand_window_s:
            self._stand.popleft()

    def _to_standing(self, t: float, d: float) -> None:
        self.state = STANDING
        self._stand.clear()
        self._push_standing(t, d)

    # ---------------------------------------------------------------- update
    def update(self, i: int, t: float, d: float | None) -> list[tuple]:
        P, ev = self.P, []
        if d is None:                      # invalid frame: hold state, emit nothing
            return ev

        if self.state == STANDING:
            if self.need_stand:
                if d < self.ref + P.stand_end:
                    self.need_stand = False
                    self._to_standing(t, d)
            else:
                self._push_standing(t, d)
                ref = self.reference
                if d > ref + P.descend_start:
                    self.state, self.start, self.ref = DESCENDING, (i, t), ref
                    self.max_d, self.bottom = d, (i, t)
                    ev.append(("REP_START", i, t))

        elif self.state == DESCENDING:
            if d > self.max_d:
                self.max_d, self.bottom = d, (i, t)
            elif d < self.max_d - P.bottom_release and self.max_d - self.ref >= P.min_rep_depth:
                self.state = ASCENDING
                ev.append(("BOTTOM", *self.bottom))
                ev.append(("ASCENT_START", i, t))
            elif d < self.ref + P.stand_end:   # a shallow bob, never reached min depth
                self.aborts += 1
                ev.append(("REP_ABORT", i, t))
                self._to_standing(t, d)

        elif self.state == ASCENDING:
            margin = max(P.stand_end, P.end_frac * (self.max_d - self.ref))
            if d < self.ref + margin:
                self.count += 1
                ev.append(("REP_END", i, t))
                self._to_standing(t, d)

        if self.state != STANDING and t - self.start[1] > P.max_rep_s:
            self.aborts += 1
            self.need_stand = d >= self.ref + P.stand_end
            ev.append(("REP_ABORT", i, t))
            self.state = STANDING
            self._stand.clear()
            if not self.need_stand:
                self._push_standing(t, d)

        return ev
