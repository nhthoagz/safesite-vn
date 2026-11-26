"""Regenerate README.md from results/*.json (metrics are never hand-edited)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _round(value: float, nd: int = 4) -> float:
    return round(float(value), nd)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])

    data = _read(results_dir / "data_stats.json")
    eval_m = _read(results_dir / "eval_metrics.json")
    bench = _read(results_dir / "benchmark.json")

    ds = data["dataset"]
    images = data["images"]
    totals = data["instance_totals"]
    names = data["target_classes"]

    eval_lines = "\n".join(
        f"- `{name}`: mAP50 = {_round(eval_m['per_class_map50'].get(name, 0))}, "
        f"mAP50-95 = {_round(eval_m['per_class_map50_95'].get(name, 0))}"
        for name in names
    )

    bench_lines = "\n".join(
        f"- `{label}`: {bench['models'][label]['size_mb']} MB, "
        f"mean latency {_round(bench['latency'][label]['mean_ms'], 2)} ms, "
        f"mAP@0.5 = {_round(bench['map50'][label]['mAP@0.5'])}"
        for label in ("fp32", "int8")
    )

    readme = f"""# SafeSite-VN

End-to-end Computer Vision system for factory workplace PPE (personal protective
equipment) safety monitoring. Detects **helmet** and **safety vest** compliance,
tracks each individual with ByteTrack, and raises **event-level** violation alerts
(timestamped, with an evidence snapshot and a SQLite record) instead of noisy
frame-by-frame alerts.

> Every metric below is generated programmatically by `scripts/make_readme.py`
> from `results/*.json`. No numbers are edited by hand.

## Dataset

- Source: `{ds['workspace']}/{ds['project']}` (version {ds['version']})
- Target classes: {', '.join(names)}
- Images: train {images['train']} / val {images['val']} / test {images['test']}
  (total {data['image_totals']})
- Instances: {', '.join(f"{name} {totals[name]}" for name in names)}

## Model & training

- Architecture: `{eval_m['model']['arch']}` (YOLO11 nano)
- Input size {cfg['model']['imgsz']}px, batch {cfg['model']['batch']},
  {cfg['model']['epochs']} epochs, AMP, workers {cfg['model']['workers']}
  (fits a 4 GB VRAM GPU)

## Evaluation (test split)

- Overall: **mAP50 = {_round(eval_m['map50'])}**, mAP50-95 = {_round(eval_m['map50_95'])}
{eval_lines}

## ONNX export & benchmark (CPU, onnxruntime)

{bench_lines}

## Usage

```bash
make setup       # install deps (uv + Python 3.11)
make data        # download + normalize dataset
make train       # train YOLO11n
make eval        # test-set metrics -> results/eval_metrics.json
make export      # FP32 + INT8 ONNX
make bench       # latency + mAP -> results/benchmark.json
make demo        # end-to-end pipeline on a sample clip
make app         # launch the Gradio web app
```

## Project structure

```
app.py                  # Gradio UI
scripts/                # data / train / eval / export / benchmark / readme
src/detector.py         # ONNX Runtime detector (letterbox + NMS)
src/rules.py            # event-level violation rule engine
src/db.py               # SQLite violation logger
src/pipeline.py         # detect -> track -> rules -> persist
configs/default.yaml    # all tunable parameters
results/*.json          # generated metrics (source of truth for this README)
```
"""
    (Path(__file__).resolve().parents[1] / "README.md").write_text(readme, encoding="utf-8")
    print("[readme] wrote README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())