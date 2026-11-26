"""Fine-tune a YOLO model on the normalized 4-class PPE dataset.

Hardware-constrained defaults come from the config: ``imgsz=640``, ``batch=8``,
``amp=True``, ``workers=2``. ``--smoke`` runs a short, low-VRAM pass to validate
the setup before a full training run.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from src.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--smoke", action="store_true", help="1-epoch, 5%% subset sanity run")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    paths = cfg["paths"]

    data_yaml = Path(paths["processed_dir"]) / "data.yaml"
    if not data_yaml.is_file():
        raise SystemExit(f"[train] dataset not found: {data_yaml} (run `make data` first)")

    epochs = args.epochs or (1 if args.smoke else int(model_cfg["epochs"]))
    batch = args.batch or int(model_cfg["batch"])
    if batch > 8:
        raise SystemExit(f"[train] batch {batch} exceeds the 4GB VRAM limit of 8")

    arch = str(model_cfg["arch"])
    model = YOLO(f"{arch}.pt")
    project = str(Path(paths["runs_dir"]))
    name = "smoke" if args.smoke else "train"

    print(f"[train] arch={arch} epochs={epochs} batch={batch} smoke={args.smoke}")
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=int(model_cfg["imgsz"]),
        batch=batch,
        workers=int(model_cfg["workers"]),
        amp=bool(model_cfg["amp"]),
        device=model_cfg["device"],
        patience=int(model_cfg["patience"]),
        project=project,
        name=name,
        exist_ok=True,
        fraction=0.05 if args.smoke else 1.0,
        plots=not args.smoke,
        verbose=True,
    )

    best = Path(project) / name / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"[train] expected weights missing: {best}")
    if not args.smoke:
        weights_dir = Path(paths["weights_dir"])
        weights_dir.mkdir(parents=True, exist_ok=True)
        dest = weights_dir / "best.pt"
        shutil.copy2(best, dest)
        print(f"[train] copied best weights to {dest}")
    print(f"[train] done -> {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())