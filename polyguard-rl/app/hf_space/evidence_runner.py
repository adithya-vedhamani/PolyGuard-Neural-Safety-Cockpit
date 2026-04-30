"""Gradio runner for PolyGuard submission evidence generation on Hugging Face Spaces."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any

import gradio as gr
from huggingface_hub import HfApi


ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "outputs" / "logs"
REPORT_DIR = ROOT / "outputs" / "reports"
STATUS_PATH = REPORT_DIR / "hf_evidence_status.json"
LOG_PATH = LOG_DIR / "hf_evidence.log"
LOCK = threading.Lock()

DEFAULT_MODELS = "qwen-qwen2-5-0-5b-instruct,qwen-qwen2-5-1-5b-instruct"
DEFAULT_ARTIFACT_REPO = "TheJackBright/polyguard-openenv-training-full-artifacts"
DEFAULT_TRAINING_SPACE_URL = "https://thejackbright-polyguard-openenv-training-full.hf.space"

STATUS: dict[str, Any] = {
    "status": "idle",
    "started_at": None,
    "finished_at": None,
    "commands": [],
    "artifact_repo_id": os.getenv("POLYGUARD_ARTIFACT_REPO_ID", DEFAULT_ARTIFACT_REPO),
    "models": os.getenv("POLYGUARD_EVIDENCE_MODELS", DEFAULT_MODELS),
    "training_space_url": os.getenv("POLYGUARD_TRAINING_SPACE_URL", DEFAULT_TRAINING_SPACE_URL),
    "mode": "evaluation_only_no_retraining",
}


def _write_status() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(STATUS, ensure_ascii=True, indent=2), encoding="utf-8")


def _append_log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(message.rstrip() + "\n")


def _run_command(args: list[str], env: dict[str, str]) -> None:
    started = time.time()
    _append_log(f"$ {' '.join(args)}")
    proc = subprocess.Popen(
        args,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        _append_log(line)
    proc.wait()
    record = {
        "args": args,
        "returncode": proc.returncode,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    with LOCK:
        STATUS["commands"].append(record)
        _write_status()
    if proc.returncode != 0:
        raise RuntimeError(f"command_failed:{args}:{proc.returncode}")


def _upload_evidence() -> None:
    token = os.getenv("HF_TOKEN")
    repo_id = os.getenv("POLYGUARD_ARTIFACT_REPO_ID", DEFAULT_ARTIFACT_REPO)
    if not token:
        _append_log("HF_TOKEN missing; evidence upload skipped")
        return

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    upload_targets = [
        (ROOT / "outputs" / "reports" / "submission_evidence" / "qwen_0_5b_1_5b", "submission_evidence/qwen_0_5b_1_5b/reports"),
        (ROOT / "outputs" / "plots" / "submission_evidence" / "qwen_0_5b_1_5b", "submission_evidence/qwen_0_5b_1_5b/charts"),
        (ROOT / "docs" / "results" / "submission_evidence_qwen_0_5b_1_5b", "submission_evidence/qwen_0_5b_1_5b/docs"),
    ]
    for local_path, remote_path in upload_targets:
        if local_path.exists():
            api.upload_folder(
                repo_id=repo_id,
                repo_type="model",
                folder_path=str(local_path),
                path_in_repo=remote_path,
                commit_message=f"Upload PolyGuard submission evidence: {remote_path}",
                ignore_patterns=[".DS_Store", "**/.DS_Store"],
            )
    bundle = ROOT / "submission_bundle" / "qwen_0_5b_1_5b_evidence.zip"
    if bundle.exists():
        api.upload_file(
            repo_id=repo_id,
            repo_type="model",
            path_or_fileobj=str(bundle),
            path_in_repo="submission_evidence/qwen_0_5b_1_5b/qwen_0_5b_1_5b_evidence.zip",
            commit_message="Upload PolyGuard Qwen 0.5B/1.5B evidence bundle",
        )


def _run_evidence_job() -> dict[str, Any]:
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    models = os.getenv("POLYGUARD_EVIDENCE_MODELS", DEFAULT_MODELS)
    episodes = os.getenv("POLYGUARD_EVIDENCE_EPISODES", "8")
    artifact_repo = os.getenv("POLYGUARD_ARTIFACT_REPO_ID", DEFAULT_ARTIFACT_REPO)
    training_space_url = os.getenv("POLYGUARD_TRAINING_SPACE_URL", DEFAULT_TRAINING_SPACE_URL)

    with LOCK:
        STATUS.update(
            {
                "status": "running",
                "started_at": time.time(),
                "finished_at": None,
                "commands": [],
                "artifact_repo_id": artifact_repo,
                "models": models,
                "training_space_url": training_space_url,
            }
        )
        _write_status()
    LOG_PATH.unlink(missing_ok=True)

    try:
        _run_command(
            [
                "python",
                "scripts/generate_submission_evidence.py",
                "--models",
                models,
                "--artifact-repo-id",
                artifact_repo,
                "--training-space-url",
                training_space_url,
                "--episodes",
                episodes,
            ],
            env,
        )
        _upload_evidence()
        manifest_path = ROOT / "outputs" / "reports" / "submission_evidence" / "qwen_0_5b_1_5b" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        with LOCK:
            STATUS.update(
                {
                    "status": "ok",
                    "finished_at": time.time(),
                    "manifest_status": manifest.get("status"),
                    "bundle_zip": manifest.get("bundle_zip"),
                    "pending_artifacts": manifest.get("pending_artifacts", []),
                }
            )
            _write_status()
    except Exception as exc:  # noqa: BLE001
        _append_log(str(exc))
        with LOCK:
            STATUS.update({"status": "failed", "finished_at": time.time(), "error": str(exc)})
            _write_status()
    return STATUS


def run_evidence() -> tuple[dict[str, Any], str]:
    with LOCK:
        if STATUS.get("status") == "running":
            return STATUS, LOG_PATH.read_text(encoding="utf-8")[-20000:] if LOG_PATH.exists() else ""
    thread = threading.Thread(target=_run_evidence_job, daemon=True)
    thread.start()
    return STATUS, "evidence generation started"


def read_status() -> tuple[dict[str, Any], str]:
    log = LOG_PATH.read_text(encoding="utf-8") if LOG_PATH.exists() else ""
    return STATUS, log[-20000:]


def build_app() -> gr.Blocks:
    with gr.Blocks(title="PolyGuard Evidence Runner") as demo:
        gr.Markdown("# PolyGuard Evidence Runner")
        gr.Markdown("Evaluation-only bundle generation for Qwen 0.5B and 1.5B. This Space does not retrain models.")
        run_button = gr.Button("Run evidence job", variant="primary")
        refresh_button = gr.Button("Refresh")
        status_box = gr.JSON(label="Status", value=STATUS)
        log_box = gr.Textbox(label="Logs", lines=26)
        run_button.click(fn=run_evidence, outputs=[status_box, log_box])
        refresh_button.click(fn=read_status, outputs=[status_box, log_box])
    return demo


if os.getenv("POLYGUARD_EVIDENCE_AUTORUN", "1").lower() in {"1", "true", "yes", "on"}:
    threading.Thread(target=_run_evidence_job, daemon=True).start()

app = build_app()

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
