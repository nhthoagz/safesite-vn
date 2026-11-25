"""Event-level PPE violation rule engine.

Turns a per-frame stream of tracked detections into sparse violation events:
a track missing a required PPE class for ``min_consecutive`` consecutive
processed frames emits one event, with a per ``(track_id, violation_type)``
cooldown to avoid frame-by-frame spam.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

# Dataset class indices (see configs/default.yaml).
CLASS_HELMET = 0
CLASS_NO_HELMET = 1
CLASS_VEST = 2
CLASS_NO_VEST = 3

VIOLATION_CLASSES = {CLASS_NO_HELMET: "no_helmet", CLASS_NO_VEST: "no_vest"}
COMPLIANT_CLASSES = {CLASS_HELMET: "no_helmet", CLASS_VEST: "no_vest"}

SnapshotSaver = Callable[..., str]


@dataclass
class Detection:
    track_id: int
    cls: int
    bbox: tuple[float, float, float, float]
    conf: float = 1.0


@dataclass
class ViolationEvent:
    track_id: int
    violation_type: str
    frame_idx: int
    timestamp_sec: float
    bbox: tuple[float, float, float, float] | None = None
    snapshot_path: str = ""
    event_id: int | None = None


@dataclass
class _TrackState:
    streak: int = 0
    last_event_frame: int | None = None
    missing: int = 0


class ViolationRuleEngine:
    """Stateful rule engine; call :meth:`update` once per processed frame."""

    def __init__(
        self,
        min_consecutive: int = 15,
        cooldown_frames: int = 60,
        max_missing: int = 0,
        db: object | None = None,
        snapshot_saver: SnapshotSaver | None = None,
    ) -> None:
        if min_consecutive < 1:
            raise ValueError("min_consecutive must be >= 1")
        if cooldown_frames < 0:
            raise ValueError("cooldown_frames must be >= 0")
        if max_missing < 0:
            raise ValueError("max_missing must be >= 0")
        self.min_consecutive = int(min_consecutive)
        self.cooldown_frames = int(cooldown_frames)
        self.max_missing = int(max_missing)
        self._db = db
        self._snapshot_saver = snapshot_saver
        self._state: dict[tuple[int, str], _TrackState] = {}

    @staticmethod
    def _other(vtype: str) -> str:
        return "no_vest" if vtype == "no_helmet" else "no_helmet"

    def _state_for(self, track_id: int, vtype: str) -> _TrackState:
        key = (track_id, vtype)
        state = self._state.get(key)
        if state is None:
            state = _TrackState()
            self._state[key] = state
        return state

    def update(
        self,
        frame_idx: int,
        detections: list[Detection],
        fps: float = 30.0,
        frame: object | None = None,
    ) -> list[ViolationEvent]:
        """Process one frame and return any newly emitted violation events."""
        if fps <= 0:
            raise ValueError("fps must be > 0")

        present: dict[int, Detection] = {}
        for det in detections:
            cur = present.get(det.track_id)
            if cur is None or det.conf > cur.conf:
                present[det.track_id] = det

        for track_id, det in present.items():
            if det.cls in VIOLATION_CLASSES:
                vtype = VIOLATION_CLASSES[det.cls]
                state = self._state_for(track_id, vtype)
                state.streak += 1
                state.missing = 0
                other = self._state.get((track_id, self._other(vtype)))
                if other is not None:
                    other.streak = 0
                    other.missing = 0
            elif det.cls in COMPLIANT_CLASSES:
                state = self._state.get((track_id, COMPLIANT_CLASSES[det.cls]))
                if state is not None:
                    state.streak = 0
                    state.missing = 0

        for key, state in self._state.items():
            if key[0] not in present:
                state.missing += 1
                if state.missing > self.max_missing:
                    state.streak = 0

        events: list[ViolationEvent] = []
        for (track_id, vtype), state in self._state.items():
            if state.streak < self.min_consecutive or track_id not in present:
                continue
            if (
                state.last_event_frame is not None
                and frame_idx - state.last_event_frame < self.cooldown_frames
            ):
                continue
            det = present[track_id]
            event = ViolationEvent(
                track_id=track_id,
                violation_type=vtype,
                frame_idx=frame_idx,
                timestamp_sec=frame_idx / fps,
                bbox=det.bbox,
            )
            if self._snapshot_saver is not None and frame is not None:
                event.snapshot_path = self._snapshot_saver(frame, det.bbox, event)
            if self._db is not None:
                event.event_id = self._db.log(
                    track_id, vtype, event.timestamp_sec, frame_idx, event.snapshot_path
                )
            state.last_event_frame = frame_idx
            state.streak = 0
            events.append(event)
        return events