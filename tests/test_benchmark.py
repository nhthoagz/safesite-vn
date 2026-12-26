"""Unit tests for the benchmark helpers (box IoU and all-point AP); no model required."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).resolve().parents[1] / "scripts" / "benchmark.py"
)
benchmark = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(benchmark)

box_iou = benchmark.box_iou
compute_ap = benchmark.compute_ap


# ---------------------------------------------------------------- box_iou
def test_iou_identical_boxes_is_one():
    box = (10.0, 20.0, 50.0, 80.0)
    assert box_iou(box, box) == pytest.approx(1.0)


def test_iou_disjoint_boxes_is_zero():
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_touching_edges_is_zero():
    assert box_iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0


def test_iou_partial_overlap():
    # intersection 5x10 = 50, union 100 + 100 - 50 = 150
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_iou_contained_box():
    # inner 4x4 = 16 inside outer 10x10 = 100 -> IoU = 16 / 100
    assert box_iou((0, 0, 10, 10), (2, 2, 6, 6)) == pytest.approx(0.16)


def test_iou_is_symmetric():
    a, b = (0.0, 0.0, 12.0, 9.0), (4.0, 3.0, 20.0, 15.0)
    assert box_iou(a, b) == pytest.approx(box_iou(b, a))


def test_iou_zero_area_boxes_do_not_divide_by_zero():
    assert box_iou((5, 5, 5, 5), (5, 5, 5, 5)) == 0.0


# ------------------------------------------------------------- compute_ap
def test_ap_no_ground_truth_is_zero():
    assert compute_ap([1, 1], 0) == 0.0


def test_ap_no_detections_is_zero():
    assert compute_ap([], 5) == 0.0


def test_ap_all_false_positives_is_zero():
    assert compute_ap([0, 0, 0], 2) == 0.0


def test_ap_perfect_detections_is_one():
    assert compute_ap([1, 1], 2) == pytest.approx(1.0)


def test_ap_trailing_false_positive_does_not_hurt():
    # precision envelope: the late FP only affects precision after full recall
    assert compute_ap([1, 1, 0], 2) == pytest.approx(1.0)


def test_ap_early_false_positive():
    # envelope is 2/3 over the whole recall range [0, 1]
    assert compute_ap([0, 1, 1], 2) == pytest.approx(2 / 3)


def test_ap_interleaved_detections():
    # recall 0.5 at precision 1, recall 1.0 at precision 2/3 -> 0.5*1 + 0.5*(2/3)
    assert compute_ap([1, 0, 1], 2) == pytest.approx(5 / 6)


def test_ap_is_capped_by_reached_recall():
    # only 1 of 2 GT objects is ever detected (e.g. detections cut by a confidence
    # threshold) -> AP cannot exceed the recall actually reached
    assert compute_ap([1], 2) == pytest.approx(0.5)
