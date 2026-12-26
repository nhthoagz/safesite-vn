"""Regenerate README.md from results/*.json (metrics are never hand-edited)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import load_config


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _r(value: float, nd: int = 4) -> float:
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
    rules = cfg["rules"]

    class_rows = "\n".join(
        f"| `{n}` | {data['instances'][n]['test']} | "
        f"{_r(eval_m['per_class_map50'].get(n, 0))} | "
        f"{_r(eval_m['per_class_map50_95'].get(n, 0))} |"
        for n in names
    )

    def bench_row(label: str) -> str:
        model = bench["models"][label]
        lat = bench["latency"][label]
        return (
            f"| {label.upper()} | {model['size_mb']} | {_r(lat['mean_ms'], 2)} | "
            f"{_r(lat['median_ms'], 2)} | {_r(lat['p95_ms'], 2)} | "
            f"{_r(bench['map50'][label]['mAP@0.5'])} |"
        )

    fp32, int8 = bench["models"]["fp32"], bench["models"]["int8"]
    lat_fp, lat_q = bench["latency"]["fp32"], bench["latency"]["int8"]
    map_fp = bench["map50"]["fp32"]["mAP@0.5"]
    map_q = bench["map50"]["int8"]["mAP@0.5"]
    size_ratio = fp32["size_mb"] / int8["size_mb"]
    map_drop = map_fp - map_q
    d_mean = lat_q["mean_ms"] - lat_fp["mean_ms"]
    d_median = lat_q["median_ms"] - lat_fp["median_ms"]
    iters = lat_fp["iterations"]
    n_calib = min(int(cfg["export"]["calibration_samples"]), images["val"])
    map_gap = eval_m["map50"] - map_fp

    readme = f"""# SafeSite-VN

End-to-end Computer Vision prototype for factory workplace PPE (personal protective
equipment) safety monitoring. Detects **helmet** and **safety vest** compliance and
raises **event-level** violation alerts (timestamped, with an evidence snapshot and a
SQLite record) instead of noisy frame-by-frame alerts.

Detections are tracked with ByteTrack (run by Ultralytics). The `Person` class is
dropped during data preparation, so tracks follow detected PPE boxes, **not people**:
one person can end up with more than one track.

> Every metric below is generated programmatically by `scripts/make_readme.py`
> from `results/*.json`. No numbers are edited by hand.

## Dataset

- Source: `{ds['workspace']}/{ds['project']}` on Roboflow Universe (version {ds['version']})
- Target classes: {', '.join(names)}
- Images: train {images['train']} / val {images['val']} / test {images['test']}
  (total {data['image_totals']})
- Instances: {', '.join(f"{name} {totals[name]}" for name in names)}
- The val and test splits are small. Treat the test numbers below as indicative,
  not precise: some classes have only a few dozen test instances (see the table).
- The splits come from the dataset as published. No duplicate or near-duplicate
  audit between splits has been done.

## Model & training

- Architecture: `{eval_m['model']['arch']}` (YOLO11 nano)
- Input size {cfg['model']['imgsz']}px, batch {cfg['model']['batch']},
  {cfg['model']['epochs']} epochs, AMP, workers {cfg['model']['workers']}
  (fits a 4 GB VRAM GPU)

## Evaluation (test split, PyTorch weights, Ultralytics validator)

- Overall: **mAP50 = {_r(eval_m['map50'])}**, mAP50-95 = {_r(eval_m['map50_95'])}
  on {eval_m['images']} test images

| Class | Test instances | mAP50 | mAP50-95 |
|---|---|---|---|
{class_rows}

## ONNX export & benchmark (CPU, onnxruntime)

| Model | Size (MB) | Mean (ms) | Median (ms) | p95 (ms) | mAP@0.5 |
|---|---|---|---|---|---|
{bench_row('fp32')}
{bench_row('int8')}

- INT8 is **{size_ratio:.2f}x smaller** and loses **{map_drop:.4f} mAP@0.5** versus FP32
  (same evaluation code for both, test split).
- This run shows no consistent speed-up on this CPU: INT8 minus FP32 is
  {d_mean:+.2f} ms on the mean and {d_median:+.2f} ms on the median, and the FP32 p95
  is {_r(lat_fp['p95_ms'], 2)} ms. No speed claim should be drawn from a single run.
- Latency method: {iters} timed iterations on random-noise input, `session.run` only
  (no preprocessing, no NMS), one machine. It says nothing about real-video throughput.
- INT8 calibration used {n_calib} validation images (static quantization, MinMax;
  only `Conv` and `MatMul` nodes are quantized).
- In this measurement INT8 buys file size, not speed, and costs accuracy. It may pay
  off on hardware with fast int8 paths; that has not been tested here.

### Why there are two mAP50 numbers

The evaluation section reports **{_r(eval_m['map50'])}** and the ONNX FP32 benchmark
reports **{_r(map_fp)}** (a gap of {_r(map_gap)}), both on the same test split. They
come from different code paths:

- `scripts/eval.py`: PyTorch weights, Ultralytics validator and its AP computation.
- `scripts/benchmark.py`: ONNX model, detections cut at confidence 0.25, a compact
  all-point AP and greedy IoU matching.

Cutting detections at 0.25 caps the recall that the precision-recall curve can reach,
which can lower AP. This is a plausible contributor to the gap, but the cause has
**not** been isolated by an experiment (for example by re-running the benchmark at a
low confidence threshold). Compare FP32 with INT8 only inside the benchmark numbers.

## Violation rules and known limitations

An alert fires when a track shows the same violation for {rules['min_consecutive']}
consecutive frames, then is suppressed for {rules['cooldown_frames']} frames.

- State is kept per `(track_id, violation type)`. If the tracker assigns a new ID to
  the same object, the object can trigger a duplicate alert.
- `max_missing` is {rules['max_missing']}: it sets how many missed frames are tolerated
  before a streak resets. At 0, one missed detection resets the streak, so a flickering
  detector can suppress alerts.
- Tracks are PPE boxes, not people (see top of this file).
- No end-to-end alert precision/recall has been measured on real video.
- `make demo` builds its clip by repeating one validation image, so it is a smoke test
  of the tracking, rules, SQLite and snapshot path. It is not an accuracy measurement.

## Usage

```bash
make setup       # install deps (uv + Python 3.11)
make data        # download + normalize dataset
make train       # train YOLO11n
make eval        # test-set metrics -> results/eval_metrics.json
make export      # FP32 + INT8 ONNX
make bench       # latency + mAP -> results/benchmark.json
make demo        # smoke test of the pipeline on a synthetic clip
make app         # launch the Gradio web app
make check       # ruff + pytest
```

## Project structure

```
app.py                  # Gradio UI
scripts/                # data / train / eval / export / benchmark / readme
src/detector.py         # ONNX Runtime detector (letterbox + NMS), used by export/bench
src/rules.py            # event-level violation rule engine
src/db.py               # SQLite violation logger
src/pipeline.py         # Ultralytics ONNX track -> rules -> persist
configs/default.yaml    # all tunable parameters
results/*.json          # generated metrics (source of truth for this README)
tests/                  # unit tests (rules, DB, letterbox, IoU, AP)
```

## License and data

- Code: AGPL-3.0, see `LICENSE`. Chosen to stay compatible with Ultralytics, which the
  project depends on and which is also AGPL-3.0.
- Dataset: `{ds['workspace']}/{ds['project']}` v{ds['version']} on Roboflow Universe.
  Its license has **not** been verified in this repository. Check the dataset page and
  follow its terms before redistributing the data or weights derived from it.
- Trained weights and the dataset are not stored in this repository.
"""
    (Path(__file__).resolve().parents[1] / "README.md").write_text(readme, encoding="utf-8")
    print("[readme] wrote README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
