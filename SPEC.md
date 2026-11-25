# SPEC.md — SafeSite-VN

## 1. Project Overview
**SafeSite-VN** is an end-to-end Computer Vision system for factory workplace safety monitoring. It detects workers missing Personal Protective Equipment (PPE: hard hats and safety vests) from CCTV video streams, tracks individuals across frames to emit **event-level** violation alerts (preventing frame-by-frame spam), logs evidence snapshots to SQLite, and runs efficiently on CPU via ONNX INT8 quantization.

## 2. Technical Stack & Constraints
- **Language & Tooling:** Python 3.11, `uv`, `ruff`, `pytest`, `Makefile`
- **Model & Tracking:** `ultralytics` (YOLOv8n or YOLO11n) + ByteTrack
- **Inference & Export:** ONNX Runtime (`FP32` and `INT8` static quantization)
- **Backend & UI:** FastAPI (optional/internal service), Gradio (demo UI), SQLite (`results/violations.db`)
- **Deployment & CI:** Docker (CPU image), GitHub Actions (`.github/workflows/ci.yml`), Hugging Face Spaces (CPU Basic)
- **Hardware & Budget:** 100% free tier; training on local 4GB VRAM GPU (`imgsz=640`, `batch=8`, `amp=True`, `workers=2`). Data stored at `~/data/safesite-vn`.

## 3. Target Classes & Rule Engine Logic
Normalize dataset annotations into 4 unified classes:
- `0`: `helmet` (worker wearing hard hat)
- `1`: `no_helmet` (worker missing hard hat)
- `2`: `vest` (worker wearing high-vis vest)
- `3`: `no_vest` (worker missing high-vis vest)

*(Note: If the chosen dataset uses `person` + `helmet`/`vest` without explicit `no_helmet`/`no_vest` labels, derive missing PPE per tracked person using bounding-box spatial overlap/containment in `src/rules.py` and document the exact mapping in `README.md`.)*

**Event-Level Violation Rule (`src/rules.py`):**
- Track each detected individual with ByteTrack (`track_id`).
- Maintain a sliding window / consecutive counter per `track_id`.
- Trigger **1 violation event** only when a `track_id` lacks required PPE (`no_helmet` or `no_vest`) for **`>= 15` consecutive processed frames**.
- Apply a cooldown (`>= 60` frames) per `track_id` + violation type so the same ongoing violation is not duplicated.
- Save a cropped/annotated evidence snapshot to `outputs/snapshots/` and insert a record into SQLite (`event_id`, `track_id`, `violation_type`, `timestamp_sec`, `frame_idx`, `snapshot_path`).

## 4. Repository Structure
```text
safesite-vn/
├── .github/workflows/ci.yml
├── .roo/rules/rules.md
├── configs/
│   └── default.yaml
├── docs/
│   └── INTERVIEW_NOTES.md
├── logs/
├── outputs/
│   └── snapshots/
├── results/                  # Committed JSON metrics & plots
│   ├── data_stats.json
│   ├── metrics.json
│   ├── bench.json
│   └── confusion_matrix.png
├── scripts/
│   ├── download_data.py
│   ├── train.py
│   ├── eval.py
│   ├── export_onnx.py
│   ├── benchmark.py
│   └── make_readme.py
├── src/
│   ├── detector.py           # Unified wrapper for PyTorch & ONNX Runtime
│   ├── rules.py              # ByteTrack state & event-level rule engine
│   ├── db.py                 # SQLite logger
│   └── pipeline.py           # Video processing loop
├── tests/
│   ├── test_rules.py
│   └── test_pipeline.py
├── app.py                    # Gradio web interface
├── Dockerfile
├── Makefile
├── pyproject.toml
├── README.md
└── SPEC.md