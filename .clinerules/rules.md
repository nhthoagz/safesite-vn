# Roo Code Project Rules (SafeSite-VN)

## 1. Zero Hallucination & Data Integrity
- **NEVER fabricate metrics, file paths, or dataset statistics.** Every number in `README.md` or reports must be generated programmatically from JSON outputs in `results/*.json`.
- If a script fails or produces unexpected metrics, report the exact values and logs. Do not alter or round numbers manually to make them look better.

## 2. Execution & Environment
- **OS & Environment:** Run all commands inside WSL2 Ubuntu using Python 3.11 managed by `uv`.
- **Storage:** Keep all raw and processed datasets on the native Linux filesystem (`~/data/safesite-vn`), NEVER under `/mnt/c` (to prevent severe I/O bottlenecks during training).
- **Hardware Limits:** Target GPU has **4GB VRAM**. Keep training `batch <= 8`, `imgsz = 640`, `amp = True`, and `workers <= 2`.
- **Secrets:** Never hardcode API keys or tokens. Load all secrets from `.env` using `python-dotenv` or environment variables. Ensure `.env`, `~/data`, `*.pt`, and large `*.onnx` weights are in `.gitignore`.

## 3. Long-Running Jobs (Training & Benchmarking)
- Any command taking longer than 60 seconds (such as `make train` or `make export` INT8 calibration) MUST be run in the background using `nohup ... > logs/<task>.log 2>&1 &`.
- After launching a background job, monitor progress by polling `tail -n 30 logs/<task>.log` and checking `ps aux` / `nvidia-smi` periodically until completion.

## 4. Subtask Workflow & Definition of Done
- Work strictly one subtask at a time following `SPEC.md`.
- Every subtask must conclude with a concrete verification command (`make <target>` or `pytest`).
- Do NOT proceed to the next subtask until the verification command exits with code `0` and `ruff check .` passes.
- **Circuit Breaker:** If a subtask fails 3 consecutive times with the same root error, STOP immediately, summarize the error logs, and ask the user for intervention.
- **Git Discipline:** Commit after every passed subtask with a clear, conventional commit message (e.g., `feat(pipeline): implement ByteTrack event-level rule engine`).

## 5. Documentation & Interview Prep
- At the end of the project, generate `docs/INTERVIEW_NOTES.md` explaining architectural choices (event-level tracking vs. frame-level alerts, ONNX INT8 quantization trade-offs, letterbox preprocessing) and 15 likely technical interview questions with concise, accurate answers.