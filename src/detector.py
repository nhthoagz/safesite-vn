"""ONNX Runtime detector: letterbox preprocessing + NMS postprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Detection:
    cls: int
    conf: float
    bbox: tuple[float, float, float, float]  # xyxy in original-image pixels


def letterbox(img, new_shape=640, color=(114, 114, 114)):
    """Resize+pad ``img`` (BGR) to ``new_shape`` keeping aspect ratio."""
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * ratio)), int(round(shape[0] * ratio)))
    dw, dh = (new_shape[1] - new_unpad[0]) / 2, (new_shape[0] - new_unpad[1]) / 2
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, ratio, (left, top)


def preprocess(img, imgsz=640):
    """BGR image -> (1,3,imgsz,imgsz) float32 RGB tensor in [0,1] + letterbox meta."""
    img, ratio, pad = letterbox(img, imgsz)
    img = img[:, :, ::-1]  # BGR -> RGB
    img = np.ascontiguousarray(img.transpose((2, 0, 1)))
    img = img.astype(np.float32) / 255.0
    return img[None], ratio, pad


def postprocess(output, ratio, pad, orig_shape, conf_thres=0.25, iou_thres=0.45):
    """Raw ONNX output (1, 4+nc, N) -> list[Detection] in original image coords."""
    preds = np.squeeze(output, axis=0)  # (4+nc, N)
    preds = preds.transpose(1, 0)  # (N, 4+nc)
    boxes = preds[:, :4].copy()  # cx, cy, w, h
    scores = preds[:, 4:]
    cls_ids = scores.argmax(axis=1)
    confs = scores.max(axis=1)

    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

    xyxy[:, 0] = (xyxy[:, 0] - pad[0]) / ratio
    xyxy[:, 2] = (xyxy[:, 2] - pad[0]) / ratio
    xyxy[:, 1] = (xyxy[:, 1] - pad[1]) / ratio
    xyxy[:, 3] = (xyxy[:, 3] - pad[1]) / ratio

    h, w = orig_shape
    xyxy[:, 0] = np.clip(xyxy[:, 0], 0, w)
    xyxy[:, 1] = np.clip(xyxy[:, 1], 0, h)
    xyxy[:, 2] = np.clip(xyxy[:, 2], 0, w)
    xyxy[:, 3] = np.clip(xyxy[:, 3], 0, h)

    keep = confs >= conf_thres
    boxes_nms = xyxy[keep]
    scores_nms = confs[keep]
    cls_nms = cls_ids[keep]
    if boxes_nms.shape[0] == 0:
        return []

    nms_boxes = np.column_stack(
        [
            boxes_nms[:, 0],
            boxes_nms[:, 1],
            boxes_nms[:, 2] - boxes_nms[:, 0],
            boxes_nms[:, 3] - boxes_nms[:, 1],
        ]
    )
    indices = cv2.dnn.NMSBoxes(nms_boxes.tolist(), scores_nms.tolist(), conf_thres, iou_thres)
    if len(indices) == 0:
        return []
    indices = np.asarray(indices).flatten()

    detections = []
    for idx in indices:
        detections.append(
            Detection(
                cls=int(cls_nms[idx]),
                conf=float(scores_nms[idx]),
                bbox=tuple(float(v) for v in boxes_nms[idx]),
            )
        )
    return detections


class OnnxDetector:
    """Runs a YOLO ONNX model (FP32 or INT8) with letterbox preprocessing."""

    def __init__(self, model_path, conf_thres=0.25, iou_thres=0.45) -> None:
        self.path = Path(model_path)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        available = ort.get_available_providers()
        providers = ["CUDAExecutionProvider"] if "CUDAExecutionProvider" in available else available
        self._session = ort.InferenceSession(str(self.path), providers=providers)
        self.input_name = self._session.get_inputs()[0].name
        self.output_name = self._session.get_outputs()[0].name
        in_shape = self._session.get_inputs()[0].shape
        out_shape = self._session.get_outputs()[0].shape
        self.imgsz = (
            int(in_shape[2])
            if len(in_shape) >= 3 and isinstance(in_shape[2], int)
            else 640
        )
        self.nc = (out_shape[1] - 4) if out_shape[1] < out_shape[2] else (out_shape[2] - 4)

    def detect(self, img_bgr, conf_thres=None, iou_thres=None):
        """Run inference and return detections in original image coordinates."""
        conf = self.conf_thres if conf_thres is None else conf_thres
        iou = self.iou_thres if iou_thres is None else iou_thres
        orig_shape = img_bgr.shape[:2]
        blob, ratio, pad = preprocess(img_bgr, self.imgsz)
        output = self._session.run([self.output_name], {self.input_name: blob})[0]
        return postprocess(output, ratio, pad, orig_shape, conf, iou)