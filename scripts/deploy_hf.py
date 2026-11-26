"""Deploy the Gradio app to Hugging Face Spaces.

Uploads the Space code (app.py + src/ + configs/ + requirements.txt). Model
weights are NOT committed; the Space downloads the ONNX at startup from the
configured HF model repo (set ``SAFESITE_MODEL_REPO``).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

REQUIREMENTS = """\
torch==2.5.1
torchvision==0.20.1
ultralytics>=8.3.0,<8.4.0
onnxruntime>=1.17
opencv-python-headless>=4.9
gradio>=4.44
numpy>=1.26
pyyaml>=6.0
python-dotenv>=1.0
pydantic>=2.7
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--space", required=True, help="Hugging Face Space id, e.g. user/safesite-vn"
    )
    parser.add_argument("--config", default="configs/default.yaml")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("[deploy] HF_TOKEN missing in .env")

    root = Path(__file__).resolve().parents[1]
    (root / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.space, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(
        folder_path=str(root),
        repo_id=args.space,
        repo_type="space",
        ignore_patterns=[".git", ".venv", "logs", "outputs", "results", "*.pt", "*.onnx",
                         "__pycache__", "*.pyc", ".env", "SPEC.md", ".clinerules"],
    )
    print(f"[deploy] uploaded to https://huggingface.co/spaces/{args.space}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())