"""Export the trained model to FP32 and INT8 ONNX and smoke-check both."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantType,
    quantize_static,
)
from ultralytics import YOLO

from src.config import load_config
from src.detector import OnnxDetector, preprocess


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    return parser.parse_args()


class _CalibrationReader(CalibrationDataReader):
    def __init__(self, image_paths, input_name, imgsz):
        self.image_paths = list(image_paths)
        self.input_name = input_name
        self.imgsz = imgsz
        self._iterator = iter(self._generate())

    def _generate(self):
        for path in self.image_paths:
            img = cv2.imread(str(path))
            if img is None:
                continue
            blob, _, _ = preprocess(img, self.imgsz)
            yield {self.input_name: blob}

    def get_next(self):
        return next(self._iterator, None)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    exp = cfg["export"]
    imgsz = int(cfg["model"]["imgsz"])

    weights = Path(paths["weights_dir"]) / "best.pt"
    fp32_path = Path(os.path.expanduser(exp["fp32_path"]))
    int8_path = Path(os.path.expanduser(exp["int8_path"]))
    fp32_path.parent.mkdir(parents=True, exist_ok=True)

    if not weights.is_file():
        raise SystemExit(f"[export] weights not found: {weights}")

    model = YOLO(str(weights))
    exported = Path(
        str(
            model.export(
                format="onnx",
                opset=int(exp["opset"]),
                imgsz=imgsz,
                simplify=True,
                dynamic=False,
            )
        )
    )
    if exported != fp32_path:
        shutil.copy2(exported, fp32_path)
    print(f"[export] fp32 -> {fp32_path} ({fp32_path.stat().st_size / 1e6:.2f} MB)")

    val_dir = Path(paths["processed_dir"]) / "images" / "val"
    calib_images = sorted(val_dir.glob("*"))[: int(exp["calibration_samples"])]
    if not calib_images:
        raise SystemExit(f"[export] no calibration images under {val_dir}")

    session = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    reader = _CalibrationReader(calib_images, input_name, imgsz)
    quantize_static(
        str(fp32_path),
        str(int8_path),
        reader,
        calibrate_method=CalibrationMethod.MinMax,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv", "MatMul"],
        per_channel=True,
    )
    print(f"[export] int8 -> {int8_path} ({int8_path.stat().st_size / 1e6:.2f} MB)")

    for label, path in (("fp32", fp32_path), ("int8", int8_path)):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        print(f"[export] {label} input={s.get_inputs()[0].shape} "
              f"output={s.get_outputs()[0].shape}")

    detector = OnnxDetector(str(int8_path))
    sample = cv2.imread(str(calib_images[0]))
    detections = detector.detect(sample)
    print(f"[export] int8 sample ({calib_images[0].name}): "
          f"{[(d.cls, round(d.conf, 3)) for d in detections[:3]]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())