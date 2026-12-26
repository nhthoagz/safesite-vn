# SafeSite-VN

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

- Source: `roboflow-universe-projects/construction-site-safety` on Roboflow Universe (version 27)
- Target classes: helmet, no_helmet, vest, no_vest
- Images: train 2439 / val 81 / test 55
  (total 2575)
- Instances: helmet 3551, no_helmet 2428, vest 3258, no_vest 4153
- The val and test splits are small. Treat the test numbers below as indicative,
  not precise: some classes have only a few dozen test instances (see the table).
- The splits come from the dataset as published. No duplicate or near-duplicate
  audit between splits has been done.

## Model & training

- Architecture: `yolo11n` (YOLO11 nano)
- Input size 640px, batch 8,
  150 epochs, AMP, workers 2
  (fits a 4 GB VRAM GPU)

## Evaluation (test split, PyTorch weights, Ultralytics validator)

- Overall: **mAP50 = 0.795**, mAP50-95 = 0.5102
  on 55 test images

| Class | Test instances | mAP50 | mAP50-95 |
|---|---|---|---|
| `helmet` | 110 | 0.8859 | 0.5717 |
| `no_helmet` | 41 | 0.6449 | 0.3724 |
| `vest` | 61 | 0.8326 | 0.5702 |
| `no_vest` | 90 | 0.8165 | 0.5264 |

## ONNX export & benchmark (CPU, onnxruntime)

| Model | Size (MB) | Mean (ms) | Median (ms) | p95 (ms) | mAP@0.5 |
|---|---|---|---|---|---|
| FP32 | 10.61 | 61.8 | 56.32 | 102.05 | 0.7404 |
| INT8 | 3.17 | 60.79 | 59.49 | 72.98 | 0.6269 |

- INT8 is **3.35x smaller** and loses **0.1135 mAP@0.5** versus FP32
  (same evaluation code for both, test split).
- This run shows no consistent speed-up on this CPU: INT8 minus FP32 is
  -1.01 ms on the mean and +3.17 ms on the median, and the FP32 p95
  is 102.05 ms. No speed claim should be drawn from a single run.
- Latency method: 100 timed iterations on random-noise input, `session.run` only
  (no preprocessing, no NMS), one machine. It says nothing about real-video throughput.
- INT8 calibration used 81 validation images (static quantization, MinMax;
  only `Conv` and `MatMul` nodes are quantized).
- In this measurement INT8 buys file size, not speed, and costs accuracy. It may pay
  off on hardware with fast int8 paths; that has not been tested here.

### Why there are two mAP50 numbers

The evaluation section reports **0.795** and the ONNX FP32 benchmark
reports **0.7404** (a gap of 0.0545), both on the same test split. They
come from different code paths:

- `scripts/eval.py`: PyTorch weights, Ultralytics validator and its AP computation.
- `scripts/benchmark.py`: ONNX model, detections cut at confidence 0.25, a compact
  all-point AP and greedy IoU matching.

Cutting detections at 0.25 caps the recall that the precision-recall curve can reach,
which can lower AP. This is a plausible contributor to the gap, but the cause has
**not** been isolated by an experiment (for example by re-running the benchmark at a
low confidence threshold). Compare FP32 with INT8 only inside the benchmark numbers.

## Violation rules and known limitations

An alert fires when a track shows the same violation for 15
consecutive frames, then is suppressed for 60 frames.

- State is kept per `(track_id, violation type)`. If the tracker assigns a new ID to
  the same object, the object can trigger a duplicate alert.
- `max_missing` is 0: it sets how many missed frames are tolerated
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
- Dataset: `roboflow-universe-projects/construction-site-safety` v27 on Roboflow Universe.
  Its license has **not** been verified in this repository. Check the dataset page and
  follow its terms before redistributing the data or weights derived from it.
- Trained weights and the dataset are not stored in this repository.
