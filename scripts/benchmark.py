"""Benchmark FP32 vs INT8 ONNX: size, latency and mAP@0.5 on the test split."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.config import load_config
from src.detector import OnnxDetector

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--iterations", type=int, default=None)
    return parser.parse_args()


def benchmark_latency(model_path: Path, imgsz: int, warmup: int, iters: int) -> dict:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(warmup):
        session.run(None, {name: dummy})
    times = []
    for _ in range(iters):
        start = time.perf_counter()
        session.run(None, {name: dummy})
        times.append((time.perf_counter() - start) * 1000.0)
    arr = np.asarray(times)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "iterations": iters,
    }


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_ap(sorted_tp: list[int], num_gt: int) -> float:
    if num_gt == 0:
        return 0.0
    tp = np.cumsum(np.asarray(sorted_tp, dtype=float))
    n_det = len(sorted_tp)
    fp = np.arange(1, n_det + 1) - tp
    rec = tp / num_gt
    prec = tp / np.maximum(tp + fp, 1e-16)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def find_image(img_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        candidate = img_dir / (stem + ext)
        if candidate.is_file():
            return candidate
    return None


def evaluate_map(detector: OnnxDetector, img_dir: Path, lbl_dir: Path, nc: int) -> dict:
    per_class = {c: {"tp": [], "conf": [], "num_gt": 0} for c in range(nc)}
    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        img_path = find_image(img_dir, lbl_path.stem)
        if img_path is None:
            continue
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        dets = detector.detect(frame, conf_thres=0.25)
        h_img, w_img = frame.shape[:2]

        gts: list[tuple[int, tuple[float, float, float, float]]] = []
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:5])
            gts.append(
                (
                    cls,
                    ((cx - w / 2) * w_img, (cy - h / 2) * h_img,
                     (cx + w / 2) * w_img, (cy + h / 2) * h_img),
                )
            )

        for cls in range(nc):
            class_gts = [g for g in gts if g[0] == cls]
            per_class[cls]["num_gt"] += len(class_gts)
            matched = [False] * len(class_gts)
            class_dets = sorted(
                (d for d in dets if d.cls == cls), key=lambda d: d.conf, reverse=True
            )
            for det in class_dets:
                best_iou, best_j = 0.0, -1
                for j, (_, gbox) in enumerate(class_gts):
                    if matched[j]:
                        continue
                    iou = box_iou(det.bbox, gbox)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                per_class[cls]["tp"].append(1 if best_iou >= 0.5 else 0)
                if best_iou >= 0.5:
                    matched[best_j] = True
                per_class[cls]["conf"].append(det.conf)

    aps = {}
    for cls, data in per_class.items():
        order = np.argsort(-np.asarray(data["conf"])) if data["conf"] else []
        tp_sorted = [data["tp"][i] for i in order]
        aps[cls] = compute_ap(tp_sorted, data["num_gt"])
    aps["mAP@0.5"] = float(np.mean([aps[c] for c in range(nc)]))
    return aps


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    exp = cfg["export"]
    bench = cfg["bench"]
    imgsz = int(cfg["model"]["imgsz"])
    iters = args.iterations or int(bench["iterations"])

    fp32 = Path(os.path.expanduser(exp["fp32_path"]))
    int8 = Path(os.path.expanduser(exp["int8_path"]))
    for path in (fp32, int8):
        if not path.is_file():
            raise SystemExit(f"[bench] missing {path} (run `make export` first)")

    img_dir = Path(paths["processed_dir"]) / "images" / "test"
    lbl_dir = Path(paths["processed_dir"]) / "labels" / "test"

    report = {
        "models": {
            "fp32": {"path": fp32.name, "size_mb": round(fp32.stat().st_size / 1e6, 2)},
            "int8": {"path": int8.name, "size_mb": round(int8.stat().st_size / 1e6, 2)},
        },
        "latency": {},
        "map50": {},
    }
    for label, path in (("fp32", fp32), ("int8", int8)):
        report["latency"][label] = benchmark_latency(path, imgsz, int(bench["warmup"]), iters)
        detector = OnnxDetector(str(path))
        report["map50"][label] = evaluate_map(detector, img_dir, lbl_dir, nc=4)
        print(f"[bench] {label}: mean={report['latency'][label]['mean_ms']:.2f}ms "
              f"mAP50={report['map50'][label]['mAP@0.5']:.4f}")

    out = Path(paths["results_dir"]) / "benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[bench] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())