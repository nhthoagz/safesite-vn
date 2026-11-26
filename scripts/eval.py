"""Evaluate the fine-tuned model on the held-out test split and save metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

from src.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--weights", default=None, help="path to best.pt (default: from config)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    model_cfg = cfg["model"]

    data_yaml = Path(paths["processed_dir"]) / "data.yaml"
    weights = Path(args.weights) if args.weights else Path(paths["weights_dir"]) / "best.pt"
    if not weights.is_file():
        raise SystemExit(f"[eval] weights not found: {weights} (run `make train` first)")

    test_img_dir = Path(paths["processed_dir"]) / "images" / "test"
    n_images = len(list(test_img_dir.iterdir())) if test_img_dir.is_dir() else 0

    model = YOLO(str(weights))
    results = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=int(model_cfg["imgsz"]),
        batch=int(model_cfg["batch"]),
        device=model_cfg["device"],
        plots=True,
    )

    names = [str(name) for name in results.names.values()]
    metrics = {
        "model": {"arch": model_cfg["arch"], "weights": str(weights)},
        "split": "test",
        "images": n_images,
        "map50": float(results.box.map50),
        "map50_95": float(results.box.map),
        "per_class_map50": {
            name: float(ap) for name, ap in zip(names, results.box.ap50, strict=False)
        },
        "per_class_map50_95": {
            name: float(ap) for name, ap in zip(names, results.box.ap, strict=False)
        },
    }

    results_dir = Path(paths["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / "eval_metrics.json"
    out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[eval] wrote {out}")
    print(f"[eval] map50={metrics['map50']:.4f} map50-95={metrics['map50_95']:.4f}")
    print(f"[eval] per_class_map50={metrics['per_class_map50']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())