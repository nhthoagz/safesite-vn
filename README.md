# SafeSite-VN

End-to-end Computer Vision system for factory workplace PPE (personal protective
equipment) safety monitoring. Detects **helmet** and **safety vest** compliance,
tracks each individual with ByteTrack, and raises **event-level** violation alerts
(timestamped, with an evidence snapshot and a SQLite record) instead of noisy
frame-by-frame alerts.

> Every metric below is generated programmatically by `scripts/make_readme.py`
> from `results/*.json`. No numbers are edited by hand.

## Dataset

- Source: `roboflow-universe-projects/construction-site-safety` (version 27)
- Target classes: helmet, no_helmet, vest, no_vest
- Images: train 2439 / val 81 / test 55
  (total 2575)
- Instances: helmet 3551, no_helmet 2428, vest 3258, no_vest 4153

## Model & training

- Architecture: `yolo11n` (YOLO11 nano)
- Input size 640px, batch 8,
  150 epochs, AMP, workers 2
  (fits a 4 GB VRAM GPU)

## Evaluation (test split)

- Overall: **mAP50 = 0.795**, mAP50-95 = 0.5102
- `helmet`: mAP50 = 0.8859, mAP50-95 = 0.5717
- `no_helmet`: mAP50 = 0.6449, mAP50-95 = 0.3724
- `vest`: mAP50 = 0.8326, mAP50-95 = 0.5702
- `no_vest`: mAP50 = 0.8165, mAP50-95 = 0.5264

## ONNX export & benchmark (CPU, onnxruntime)

- `fp32`: 10.61 MB, mean latency 61.8 ms, mAP@0.5 = 0.7404
- `int8`: 3.17 MB, mean latency 60.79 ms, mAP@0.5 = 0.6269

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
