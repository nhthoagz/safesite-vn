"""Validate the processed YOLO dataset and its stats consistency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    processed = Path(cfg["paths"]["processed_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])

    data_yaml = processed / "data.yaml"
    stats_path = results_dir / "data_stats.json"
    if not data_yaml.is_file():
        raise SystemExit(f"[check] missing {data_yaml}")
    if not stats_path.is_file():
        raise SystemExit(f"[check] missing {stats_path}")

    problems: list[str] = []
    meta = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    nc = int(meta["nc"])
    names = meta["names"]
    if nc != 4 or list(names) != ["helmet", "no_helmet", "vest", "no_vest"]:
        problems.append(f"unexpected classes: nc={nc} names={names}")

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    splits = ("train", "val", "test")
    for split in splits:
        img_dir = processed / "images" / split
        lbl_dir = processed / "labels" / split
        if not img_dir.is_dir():
            problems.append(f"missing image split {split}")
            continue
        imgs = {p.stem for p in img_dir.iterdir() if p.is_file()}
        lbls = {p.stem for p in lbl_dir.glob("*.txt")} if lbl_dir.is_dir() else set()
        if imgs != lbls:
            problems.append(f"{split}: image/label mismatch ({len(imgs)} imgs vs {len(lbls)} lbls)")
        for lbl in lbl_dir.glob("*.txt") if lbl_dir.is_dir() else []:
            for line in lbl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cid = int(line.split()[0])
                if not 0 <= cid < nc:
                    problems.append(f"{lbl.name}: class id {cid} out of range 0..{nc - 1}")
                    break
        if stats["images"].get(split, 0) != len(imgs):
            stats_n = stats["images"].get(split, 0)
            problems.append(f"{split}: stats images {stats_n} != files {len(imgs)}")

    if problems:
        print("[check] FAILED:")
        for item in problems:
            print("  -", item)
        return 1

    print("[check] OK: 4 classes, splits:", {s: stats["images"][s] for s in splits})
    print("[check] instance_totals:", stats["instance_totals"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())