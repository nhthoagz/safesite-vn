"""End-to-end PPE violation pipeline: detect -> track -> rules -> persist."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.config import load_config
from src.db import ViolationDB
from src.rules import Detection, ViolationRuleEngine

CLASS_NAMES = {0: "helmet", 1: "no_helmet", 2: "vest", 3: "no_vest"}
COLORS = {0: (0, 255, 0), 1: (0, 0, 255), 2: (255, 128, 0), 3: (0, 0, 255)}


def save_snapshot(frame, bbox, event, out_dir: Path) -> str:
    x1, y1, x2, y2 = (int(v) for v in bbox)
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = frame[y1:y2, x1:x2]
    path = out_dir / f"{event.frame_idx:06d}_t{event.track_id}_{event.violation_type}.jpg"
    cv2.imwrite(str(path), crop)
    return str(path)


def _draw(frame, detections, events):
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        color = COLORS.get(det.cls, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{det.track_id}:{CLASS_NAMES.get(det.cls, det.cls)}"
        cv2.putText(frame, label, (x1, max(10, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    for ev in events:
        cv2.putText(frame, f"VIOLATION {ev.violation_type} t{ev.track_id}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)


def _serialize(event) -> dict:
    return {
        "event_id": event.event_id,
        "track_id": event.track_id,
        "violation_type": event.violation_type,
        "frame_idx": event.frame_idx,
        "timestamp_sec": round(event.timestamp_sec, 3),
        "snapshot_path": event.snapshot_path,
    }


def run_pipeline(source, cfg, onnx_path, fps=30.0, out_video=None, max_frames=None) -> dict:
    snapshots_dir = Path(cfg["paths"]["snapshots_dir"])
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    db = ViolationDB(cfg["db"]["path"])
    engine = ViolationRuleEngine(
        min_consecutive=cfg["rules"]["min_consecutive"],
        cooldown_frames=cfg["rules"]["cooldown_frames"],
        max_missing=cfg["rules"]["max_missing"],
        db=db,
        snapshot_saver=lambda frame, bbox, event: save_snapshot(frame, bbox, event, snapshots_dir),
    )
    model = YOLO(onnx_path)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        db.close()
        raise SystemExit(f"[pipeline] cannot open source {source}")

    writer = None
    frame_idx = 0
    all_events = []
    while True:
        if max_frames is not None and frame_idx >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        results = model.track(
            frame, persist=True, tracker="bytetrack.yaml",
            conf=cfg["rules"]["conf"], iou=cfg["rules"]["iou"], verbose=False,
            device="cpu",
        )
        detections = []
        result = results[0]
        if result.boxes is not None and result.boxes.id is not None:
            for box in result.boxes:
                detections.append(Detection(
                    track_id=int(box.id[0]),
                    cls=int(box.cls[0]),
                    bbox=tuple(float(v) for v in box.xyxy[0]),
                    conf=float(box.conf[0]),
                ))
        events = engine.update(frame_idx, detections, fps=fps, frame=frame)
        all_events.extend(events)
        _draw(frame, detections, events)

        if writer is None and out_video is not None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if writer is not None:
            writer.write(frame)
        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
    summary = {
        "source": str(source),
        "onnx": str(onnx_path),
        "frames_processed": frame_idx,
        "events": [_serialize(ev) for ev in all_events],
        "db_total": db.count(),
    }
    db.close()
    return summary


def make_demo_video(cfg, out_path: Path, repeat: int = 25) -> Path:
    val_dir = Path(cfg["paths"]["processed_dir"]) / "images" / "val"
    images = sorted(val_dir.glob("*.jpg")) or sorted(val_dir.glob("*"))
    if not images:
        raise SystemExit("[pipeline] no val images for demo")
    frame = cv2.imread(str(images[0]))
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for _ in range(repeat):
        writer.write(frame)
    writer.release()
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--onnx", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    onnx_path = args.onnx or os.path.expanduser(cfg["export"]["fp32_path"])
    outputs_dir = Path(cfg["paths"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        demo_src = make_demo_video(cfg, outputs_dir / "demo_input.mp4")
        summary = run_pipeline(
            str(demo_src), cfg, onnx_path, fps=args.fps,
            out_video=str(outputs_dir / "demo_output.mp4"),
        )
    else:
        if not args.source:
            raise SystemExit("[pipeline] provide --source or use --demo")
        out = args.out or str(outputs_dir / "annotated.mp4")
        summary = run_pipeline(
            args.source, cfg, onnx_path, fps=args.fps,
            out_video=out, max_frames=args.max_frames,
        )

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())