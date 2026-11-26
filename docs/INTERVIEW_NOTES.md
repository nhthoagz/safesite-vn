# Interview Notes — SafeSite-VN

Concise, accurate notes on the architecture and the design trade-offs, for
interview preparation. All metrics are generated from `results/*.json`.

## Measured numbers (reference)

- Dataset: Roboflow `construction-site-safety` v27 → 2,575 images
  (train 2,439 / val 81 / test 55), 4 classes: helmet, no_helmet, vest, no_vest.
- Model: **YOLO11n**, 150 epochs, imgsz 640, batch 8, AMP, workers 2 (≈1.9 GB VRAM).
- Test set (ultralytics `val`): **mAP50 = 0.7950**, mAP50-95 = 0.5102.
  Weakest class `no_helmet` (mAP50 0.6449) — small/occluded heads are hardest.
- ONNX: FP32 10.61 MB vs INT8 3.17 MB.
- CPU latency (onnxruntime, 100 iters): FP32 61.80 ms vs INT8 60.79 ms (≈1.7% faster).
- Same-implementation mAP@0.5 (benchmark): FP32 0.7404 → INT8 0.6269 (-0.1135).

## Architectural choices

1. **Event-level violations, not frame-level alerts.** A frame-by-frame flag
   ("no helmet detected") would spam alerts for every frame of an ongoing
   violation. Instead we track each object and emit one event only after a
   *sustained* state: ≥15 consecutive processed frames missing PPE, with a
   60-frame cooldown per `(track_id, violation_type)`. Result: one timestamped,
   actionable alert per incident (plus an evidence snapshot and a SQLite row).

2. **ByteTrack per PPE box.** Because the detector emits separate boxes for
   head (helmet/no_helmet) and torso (vest/no_vest), each box is tracked
   independently — so `no_helmet` and `no_vest` are distinct violation types
   with their own `track_id`. This matches the 4-class dataset without needing
   spatial fusion of helmet+vest into a single "person".

3. **Rule engine = small state machine.** Per `(track_id, violation_type)` we
   keep `streak`, `last_event_frame`, `missing`. A compliant class resets the
   streak; a missing frame resets it too (`max_missing=0`). Emit when
   `streak >= min_consecutive` and the cooldown has elapsed, then reset.

4. **ONNX Runtime + letterbox for deployment.** Training uses PyTorch; serving
   uses a framework-free ONNX model so the app does not need a GPU/torch stack.

## ONNX INT8 quantization trade-offs (measured, not guessed)

Static (QDQ) quantization was calibrated on letterboxed validation images and
restricted to `Conv`/`MatMul` ops (quantizing the whole graph — including the
Sigmoid detection head — drove class scores to exactly 0, which we caught via a
FP32-vs-ultralytics cross-check).

- **Size:** 10.61 MB → 3.17 MB (3.35× smaller).
- **Latency (CPU):** ~no gain (61.8 → 60.8 ms). onnxruntime's x86 int8 Conv
  kernels aren't exploited well for this small conv-heavy model, and QDQ
  quantize/dequantize overhead cancels the gain.
- **Accuracy:** -0.1135 mAP@0.5 (0.7404 → 0.6269).
- **Takeaway:** INT8 wins for storage/bandwidth and on hardware with real int8
  kernels (VNNI/AVX-512, or GPU via TensorRT). On plain CPU it buys size, not
  speed, and costs accuracy — so the app defaults to FP32 for accuracy.

## Letterbox preprocessing

Resize the image to 640×640 *preserving aspect ratio*, pad the remainder with
gray (114,114,114), convert BGR→RGB and normalize to [0,1], then CHW + batch.
Letterboxing avoids geometric distortion (stretching changes object shape and
hurts mAP). Post-processing inverts it with the stored `ratio` and `pad` to map
boxes back to original image coordinates.

## Likely interview questions

1. **Why event-level instead of frame-level alerts?**
   Reduces false-alarm spam; a violation is a *sustained* condition, so we
   require 15 consecutive frames and de-duplicate with a 60-frame cooldown.

2. **How does ByteTrack integrate here?**
   We run ultralytics' `model.track(tracker="bytetrack.yaml")` on the ONNX
   model; ByteTrack associates detections across frames by IoU + Kalman motion,
   yielding stable `track_id`s even under brief occlusion.

3. **What is the rule-engine state machine?**
   Per `(track_id, violation_type)`: increment `streak` when the violating class
   is seen, reset on a compliant class or a missed frame; emit once
   `streak ≥ 15` and cooldown elapsed; reset `streak` after emission.

4. **Why YOLO11n?**
   Nano is the largest variant that trains comfortably in 4 GB VRAM at 640px,
   and its speed/accuracy fits factory CCTV (real-time-ish on CPU ONNX too).

5. **How did you handle the dataset's 10 source classes?**
   Mapped the 4 PPE classes to 0–3 and dropped `Person`, `Mask`, `NO-Mask`,
   `Safety Cone`, `machinery`, `vehicle` (explicit ignore list); the download
   script fails loudly on any *unexpected* class to avoid silent data loss.

6. **What is letterboxing and why?**
   Aspect-ratio-preserving resize + gray pad to 640×640; avoids distortion that
   would degrade mAP. The `ratio`/`pad` are kept to invert the transform.

7. **Why RGB and [0,1] for the ONNX input?**
   ultralytics normalizes BGR→RGB (`im[..., ::-1]`) and `/255` before the model;
   we mirror this exactly, verified by matching FP32 ONNX output to
   `model.predict` box-for-box.

8. **What is static quantization and how did you calibrate it?**
   Inserts Quantize/DeQuantize around `Conv`/`MatMul`, using MinMax ranges
   calibrated on letterboxed val images. Limiting to Conv/MatMul keeps the
   sigmoid head in FP32 (full-graph quantization zeroed the scores).

9. **How do you postprocess the raw [1, 4+nc, 8400] output?**
   Squeeze→transpose→(N,4+nc); boxes cxcywh→xyxy; class argmax + conf; filter
   conf≥0.25; NMS (IoU 0.45); undo letterbox scaling into original pixels.

10. **FP32 vs INT8 — what's the honest trade-off here?**
    INT8 is 3.35× smaller but on CPU is ~no faster (61.8→60.8 ms) and loses
    0.1135 mAP@0.5; it's best on int8-capable hardware (TensorRT/VNNI).

11. **Why SQLite + snapshot files for events?**
    A single append-only table gives durable, queryable incident history; the
    cropped JPEG (named by frame/track/type) is the human-reviewable evidence.

12. **Why does your benchmark mAP differ from `eval_metrics.json`?**
    Two AP implementations (ultralytics' vs a compact VOC all-point AP) and
    slightly different NMS/conf paths. For FP32-vs-INT8 we compare within the
    *same* eval code (0.7404 vs 0.6269), which is the valid A/B.

13. **Why `min_consecutive=15` and `cooldown=60`?**
    SPEC floor is 15 frames / 60 frames; at 30 fps that's a 0.5 s confirmation
    and a 2 s re-alert cadence — fast enough to catch, slow enough to avoid spam.

14. **How do you stay within 4 GB VRAM?**
    YOLO11n + imgsz 640 + batch ≤8 + AMP + workers ≤2; observed ~1.9 GB during
    training (verified via `nvidia-smi` polling).

15. **What happens when a track is lost (occlusion)?**
    `max_missing=0` resets the streak, so the object must be continuously
    visible for 15 frames; this prevents a stale track from firing on old data.

16. **What is C2PSA in YOLO11?**
    A `C2f`-style cross-stage block whose second branch is a **PSABlock**
    (Position-Sensitive Attention) instead of a plain Bottleneck. PSABlock runs
    in parallel a 1×1 conv (channel attention) and a 3×3 depthwise conv (spatial
    attention), adds them, then applies a 2-D attention map (avg+max pool → conv
    → sigmoid) to reweight channels and positions. This is cheaper and more
    expressive than YOLOv8's C2f head, helping multi-scale feature aggregation —
    relevant for small PPE (helmets) that benefit from positional attention.

