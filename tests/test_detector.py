"""Unit tests for letterbox / preprocess / postprocess (no model required)."""

from __future__ import annotations

import numpy as np
import pytest

from src.detector import letterbox, postprocess, preprocess


def test_letterbox_squares_image():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    padded, ratio, pad = letterbox(img, 640)
    assert padded.shape[:2] == (640, 640)
    assert ratio == pytest.approx(3.2)
    assert pad == (0, 160)


def test_preprocess_output_shape_and_range():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    blob, ratio, pad = preprocess(img, 640)
    assert blob.shape == (1, 3, 640, 640)
    assert blob.dtype == np.float32
    assert blob.min() >= 0.0 and blob.max() <= 1.0


def test_postprocess_nms_and_scaling():
    # output layout (1, 4+nc, N) with nc=2, N=2 overlapping boxes
    out = np.zeros((1, 6, 2), dtype=np.float32)
    out[0, :, 0] = [320, 320, 100, 100, 0.9, 0.1]  # cx, cy, w, h, p0, p1
    out[0, :, 1] = [320, 320, 100, 100, 0.8, 0.2]  # duplicate, lower conf
    dets = postprocess(out, ratio=0.5, pad=(0, 0), orig_shape=(1000, 1000))
    assert len(dets) == 1
    assert dets[0].cls == 0
    assert dets[0].conf == pytest.approx(0.9)
    assert dets[0].bbox == pytest.approx((540.0, 540.0, 740.0, 740.0))