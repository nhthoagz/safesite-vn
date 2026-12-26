"""Letterbox padding and letterbox -> original-coordinate round trip (no model required)."""

from __future__ import annotations

import numpy as np
import pytest

from src.detector import letterbox, postprocess


def test_letterbox_portrait_pads_horizontally():
    img = np.zeros((200, 100, 3), dtype=np.uint8)
    padded, ratio, pad = letterbox(img, 640)
    assert padded.shape[:2] == (640, 640)
    assert ratio == pytest.approx(3.2)
    assert pad == (160, 0)


def test_letterbox_square_image_needs_no_padding():
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    padded, ratio, pad = letterbox(img, 640)
    assert padded.shape[:2] == (640, 640)
    assert ratio == pytest.approx(1.0)
    assert pad == (0, 0)


def test_letterbox_pad_uses_gray_and_keeps_content():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    padded, _, _ = letterbox(img, 640)
    assert tuple(padded[0, 0]) == (114, 114, 114)  # padding band
    assert tuple(padded[320, 320]) == (0, 0, 0)  # original content


def _letterbox_output(box, ratio, pad, conf, cls=0, nc=4):
    """Build a raw model output (1, 4+nc, 1) for one box given in original pixels."""
    x1, y1, x2, y2 = box
    lx1, lx2 = x1 * ratio + pad[0], x2 * ratio + pad[0]
    ly1, ly2 = y1 * ratio + pad[1], y2 * ratio + pad[1]
    out = np.zeros((1, 4 + nc, 1), dtype=np.float32)
    out[0, :4, 0] = [(lx1 + lx2) / 2, (ly1 + ly2) / 2, lx2 - lx1, ly2 - ly1]
    out[0, 4 + cls, 0] = conf
    return out


def test_postprocess_inverts_letterbox():
    orig_shape = (300, 400)  # (h, w)
    img = np.zeros((*orig_shape, 3), dtype=np.uint8)
    _, ratio, pad = letterbox(img, 640)
    box = (40.0, 30.0, 140.0, 130.0)
    out = _letterbox_output(box, ratio, pad, conf=0.9, cls=2)
    dets = postprocess(out, ratio, pad, orig_shape)
    assert len(dets) == 1
    assert dets[0].cls == 2
    assert dets[0].bbox == pytest.approx(box, abs=1e-2)


def test_postprocess_drops_low_confidence():
    out = _letterbox_output((10.0, 10.0, 60.0, 60.0), 1.0, (0, 0), conf=0.1)
    assert postprocess(out, 1.0, (0, 0), (100, 100), conf_thres=0.25) == []


def test_postprocess_clips_boxes_to_image():
    # box centred on the left edge: x spans [-50, 50] -> clipped to [0, 50]
    out = np.zeros((1, 5, 1), dtype=np.float32)
    out[0, :, 0] = [0, 50, 100, 100, 0.9]
    dets = postprocess(out, 1.0, (0, 0), (100, 100))
    assert len(dets) == 1
    assert dets[0].bbox == pytest.approx((0.0, 0.0, 50.0, 100.0))
