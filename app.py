"""Gradio web app: upload a video, view annotated output and violation events."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import gradio as gr

from src.config import load_config
from src.pipeline import run_pipeline


def process(video_file, conf_threshold, cooldown_frames):
    if video_file is None:
        return None, "Please upload a video."
    cfg = load_config()
    cfg["rules"]["conf"] = float(conf_threshold)
    cfg["rules"]["cooldown_frames"] = int(cooldown_frames)
    onnx_path = os.path.expanduser(cfg["export"]["int8_path"])
    out_dir = Path(tempfile.mkdtemp(prefix="safesite-"))
    out_video = out_dir / "annotated.mp4"
    summary = run_pipeline(video_file, cfg, onnx_path, fps=30.0, out_video=str(out_video))
    return str(out_video), json.dumps(summary, indent=2)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="SafeSite-VN PPE Monitor") as demo:
        gr.Markdown("# SafeSite-VN PPE Monitor")
        with gr.Row():
            video_in = gr.Video(label="Input video")
            video_out = gr.Video(label="Annotated output")
        with gr.Row():
            conf = gr.Slider(0.05, 0.9, value=0.25, label="Confidence threshold")
            cooldown = gr.Slider(15, 300, value=60, step=15, label="Cooldown frames")
        run_btn = gr.Button("Run")
        out_json = gr.JSON(label="Violation events")
        run_btn.click(
            process,
            inputs=[video_in, conf, cooldown],
            outputs=[video_out, out_json],
        )
    return demo


app = build_app()

if __name__ == "__main__":
    app.launch()