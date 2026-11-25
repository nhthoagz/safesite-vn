"""Unit tests for the event-level violation rule engine and SQLite logger."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.db import ViolationDB
from src.rules import Detection, ViolationRuleEngine

CLS_HELMET = 0
CLS_NO_HELMET = 1
CLS_VEST = 2
CLS_NO_VEST = 3
BBOX = (10.0, 20.0, 50.0, 80.0)


def det(track_id: int, cls: int, conf: float = 0.9) -> Detection:
    return Detection(track_id=track_id, cls=cls, bbox=BBOX, conf=conf)


def run_frames(engine, detections, n_frames, start=0, frame=None):
    events = []
    for idx in range(start, start + n_frames):
        events.extend(engine.update(idx, detections, fps=30.0, frame=frame))
    return events


def test_no_event_before_threshold():
    engine = ViolationRuleEngine()
    assert run_frames(engine, [det(1, CLS_NO_HELMET)], 14) == []


def test_event_at_threshold():
    engine = ViolationRuleEngine()
    events = run_frames(engine, [det(1, CLS_NO_HELMET)], 15)
    assert len(events) == 1
    event = events[0]
    assert event.frame_idx == 14
    assert event.violation_type == "no_helmet"
    assert event.timestamp_sec == pytest.approx(14 / 30.0)


def test_streak_resets_on_missing_frame():
    engine = ViolationRuleEngine()
    run_frames(engine, [det(1, CLS_NO_HELMET)], 10)
    engine.update(10, [], fps=30.0)  # track missing -> streak reset (max_missing=0)
    assert run_frames(engine, [det(1, CLS_NO_HELMET)], 10, start=11) == []


def test_cooldown_dedups_ongoing_violation():
    engine = ViolationRuleEngine()
    events = run_frames(engine, [det(1, CLS_NO_HELMET)], 101)
    assert [event.frame_idx for event in events] == [14, 74]


def test_two_tracks_independent():
    engine = ViolationRuleEngine()
    events = run_frames(engine, [det(1, CLS_NO_VEST), det(2, CLS_NO_VEST)], 15)
    assert len(events) == 2
    assert {event.track_id for event in events} == {1, 2}


def test_helmet_and_vest_are_independent_types():
    engine = ViolationRuleEngine()
    events = run_frames(engine, [det(7, CLS_NO_HELMET), det(8, CLS_NO_VEST)], 15)
    assert len(events) == 2
    assert {event.violation_type for event in events} == {"no_helmet", "no_vest"}


def test_compliant_track_never_emits():
    engine = ViolationRuleEngine()
    assert run_frames(engine, [det(1, CLS_HELMET)], 100) == []


def test_db_persists_event_with_snapshot(tmp_path: Path):
    db = ViolationDB(tmp_path / "violations.db")
    snaps = tmp_path / "snapshots"

    def saver(frame, bbox, event):
        path = snaps / f"{event.track_id}_{event.violation_type}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"img")
        return str(path)

    engine = ViolationRuleEngine(db=db, snapshot_saver=saver)
    events = run_frames(engine, [det(3, CLS_NO_HELMET)], 15, frame=object())
    assert len(events) == 1
    event = events[0]
    assert event.event_id is not None
    assert Path(event.snapshot_path).is_file()

    records = db.fetch_all()
    assert len(records) == 1
    assert records[0].track_id == 3
    assert records[0].violation_type == "no_helmet"
    assert records[0].frame_idx == 14
    assert db.count() == 1
    db.close()