"""Minimal smoke tests to validate the project wiring for Subtask 1."""

from pathlib import Path

import yaml


def test_src_package_importable() -> None:
    import src  # noqa: F401


def test_default_config_loadable_and_within_hardware_limits() -> None:
    cfg_path = Path("configs/default.yaml")
    assert cfg_path.is_file()
    cfg = yaml.safe_load(cfg_path.read_text())
    assert cfg["rules"]["min_consecutive"] == 15
    assert cfg["rules"]["cooldown_frames"] == 60
    assert cfg["model"]["batch"] <= 8
    assert cfg["model"]["imgsz"] == 640
    assert cfg["model"]["amp"] is True
    assert cfg["model"]["workers"] <= 2
