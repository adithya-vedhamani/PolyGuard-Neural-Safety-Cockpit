from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import scripts.generate_submission_evidence as evidence
import scripts.build_improvement_evidence_bundle as improvement_bundle
from scripts.generate_submission_evidence import EvidencePaths, safe_run_id


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_safe_run_id_accepts_model_ids_and_run_ids() -> None:
    assert safe_run_id("Qwen/Qwen2.5-0.5B-Instruct") == "qwen-qwen2-5-0-5b-instruct"
    assert safe_run_id("qwen-qwen2-5-1-5b-instruct") == "qwen-qwen2-5-1-5b-instruct"


def test_chart_labels_explicitly_name_bandits(tmp_path: Path, monkeypatch) -> None:
    paths = EvidencePaths(
        report_dir=tmp_path / "reports",
        plot_dir=tmp_path / "plots",
        docs_dir=tmp_path / "docs",
        bundle_zip=tmp_path / "bundle.zip",
    )
    run_id = "qwen-qwen2-5-0-5b-instruct"
    _write_json(paths.run_report_dir / run_id / "sft_history.json", [{"step": 1, "loss": 0.5}])

    line_calls: list[dict[str, object]] = []
    multi_calls: list[dict[str, object]] = []
    bar_calls: list[dict[str, object]] = []

    def fake_plot_line(*_args: object, **kwargs: object) -> str:
        line_calls.append(kwargs)
        return "line.png"

    def fake_plot_multi_line(series: dict[str, object], *_args: object, **kwargs: object) -> str:
        multi_calls.append({"series": series, **kwargs})
        return "multi.png"

    def fake_plot_bar(values: dict[str, float], *_args: object, **kwargs: object) -> str:
        bar_calls.append({"values": values, **kwargs})
        return "bar.png"

    monkeypatch.setattr(evidence, "_plot_line", fake_plot_line)
    monkeypatch.setattr(evidence, "_plot_multi_line", fake_plot_multi_line)
    monkeypatch.setattr(evidence, "_plot_bar", fake_plot_bar)

    run = evidence.RunEvidence(
        run_id=run_id,
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        label="Qwen 0.5B",
        metrics={
            "sft_train_loss": 0.5,
            "sft_avg_env_reward": 0.7,
            "sft_avg_latency_seconds": 0.1,
            "sft_train_runtime": 3.0,
        },
    )
    evidence.generate_training_charts([run], paths)
    evidence.generate_ablation_charts(
        {"ablations": {"llm_only": {"avg_reward": 0.4}, "llm_bandit": {"avg_reward": 0.7}}},
        paths,
    )

    assert line_calls[0]["label"] == "Qwen 0.5B + Bandits"
    assert "Qwen 0.5B + Bandits" in str(line_calls[0]["title"])
    assert "Qwen 0.5B + Bandits" in next(iter(multi_calls[0]["series"]))
    assert "Qwen 0.5B + Bandits" in next(iter(bar_calls[0]["values"]))
    ablation_reward = next(call for call in bar_calls if call["title"] == "Without Bandits vs With Bandits average reward")
    assert "Bandits" in str(ablation_reward["title"])
    assert {"Baseline LLM only", "LLM + Bandits"} <= set(ablation_reward["values"])
    assert evidence.comparison_policy_label("full_polyguard_pipeline") == "Full PolyGuard + Bandits"


def test_fetch_live_status_uses_gradio_token(monkeypatch) -> None:
    calls: dict[str, object] = {}

    class FakeClient:
        def __init__(self, src: str, token: str | None = None, **_kwargs: object) -> None:
            calls["src"] = src
            calls["token"] = token

        def predict(self, *, api_name: str) -> tuple[dict[str, object], str]:
            calls["api_name"] = api_name
            return {"status": "running"}, "log tail"

    monkeypatch.setitem(sys.modules, "gradio_client", SimpleNamespace(Client=FakeClient))
    status = evidence.fetch_live_status("https://private-space.example", token="secret-token", local_only=False)
    assert calls == {"src": "https://private-space.example", "token": "secret-token", "api_name": "/read_status"}
    assert status["status"] == "running"
    assert status["log_tail"] == "log tail"


def test_submission_evidence_marks_missing_grpo_pending_and_emits_bundle(tmp_path: Path, monkeypatch) -> None:
    repo_root = tmp_path / "repo"
    monkeypatch.setattr(evidence, "ROOT", repo_root)
    run_id = "qwen-qwen2-5-0-5b-instruct"
    sweep_dir = repo_root / "outputs" / "reports" / "sweeps" / run_id
    sweep_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        sweep_dir / "sft_trl_run.json",
        {
            "status": "ok",
            "backend": "trl_transformers",
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "examples_used": 4,
            "train_runtime": 3.0,
            "train_loss": 0.2,
        },
    )
    _write_json(
        sweep_dir / "sft_history.json",
        [
            {"step": 1, "loss": 0.8, "mean_token_accuracy": 0.5, "learning_rate": 2e-5},
            {"step": 2, "loss": 0.2, "mean_token_accuracy": 0.8, "learning_rate": 1e-5},
        ],
    )
    _write_json(
        sweep_dir / "postsave_inference_sft.json",
        {"status": "ok", "valid_rate": 1.0, "avg_env_reward": 0.777, "avg_latency_seconds": 0.12},
    )
    status_path = repo_root / "outputs" / "reports" / "hf_training_status.json"
    _write_json(
        status_path,
        {
            "status": "running",
            "commands": [
                {
                    "args": [
                        "python",
                        "scripts/train_grpo_trl.py",
                        "--model-id",
                        "Qwen/Qwen2.5-0.5B-Instruct",
                        "--report-path",
                        f"outputs/reports/sweeps/{run_id}/grpo_trl_run.json",
                    ],
                    "returncode": 0,
                    "elapsed_seconds": 4.5,
                }
            ],
        },
    )

    paths = EvidencePaths(
        report_dir=tmp_path / "reports",
        plot_dir=tmp_path / "plots",
        docs_dir=tmp_path / "docs",
        bundle_zip=tmp_path / "bundle.zip",
    )
    manifest = evidence.generate_evidence(
        models=[run_id],
        artifact_repo_id="local/test-artifacts",
        training_space_url="https://example.invalid",
        paths=paths,
        episodes=2,
        local_only=True,
        replace=True,
    )

    assert manifest["status"] == "ok"
    assert paths.bundle_zip.exists() and paths.bundle_zip.stat().st_size > 0
    assert (paths.docs_dir / "README.md").exists()
    assert (paths.report_dir / "basic_llm_vs_polyguard_report.json").exists()
    assert any("grpo_history.json" in item for item in manifest["pending_artifacts"])
    assert manifest["models"][0]["statuses"]["grpo_training"] == "remote_completed_pending_artifact_upload"


def test_basic_llm_vs_pipeline_rewards_are_clamped_and_seeded(tmp_path: Path, monkeypatch) -> None:
    evidence_root = tmp_path / "repo"
    monkeypatch.setattr(evidence, "ROOT", evidence_root)
    paths = EvidencePaths(
        report_dir=tmp_path / "reports",
        plot_dir=tmp_path / "plots",
        docs_dir=tmp_path / "docs",
        bundle_zip=tmp_path / "bundle.zip",
    )
    manifest = evidence.generate_evidence(
        models=["qwen-qwen2-5-0-5b-instruct"],
        artifact_repo_id="local/test-artifacts",
        training_space_url="https://example.invalid",
        paths=paths,
        episodes=2,
        local_only=True,
        replace=True,
    )
    report = json.loads((paths.report_dir / "basic_llm_vs_polyguard_report.json").read_text(encoding="utf-8"))
    assert len(report["matched_seeds"]) == 2
    assert {item["seed"] for item in report["deltas"]} == set(report["matched_seeds"])
    for summary in report["summaries"].values():
        reward = summary["avg_reward"]
        assert 0.001 <= reward <= 0.999
        assert reward == round(reward, 3)
    assert manifest["reward_validation_errors"] == []


def test_improvement_bundle_creates_curated_non_duplicate_evidence(tmp_path: Path) -> None:
    source = tmp_path / "source"
    docs = tmp_path / "docs"
    reports = source / "reports"
    generated = source / "charts" / "generated"
    combined = source / "charts" / "local_available_combined"
    generated.mkdir(parents=True)
    combined.mkdir(parents=True)
    for chart in [
        generated / "qwen_0_5b_sft_training_loss.png",
        generated / "qwen_1_5b_sft_training_loss.png",
        generated / "basic_llm_vs_full_pipeline_reward.png",
        combined / "sft_vs_grpo_reward.png",
        combined / "reward_component_bars.png",
    ]:
        chart.write_bytes(b"fake-png")
    _write_json(
        source / "manifest.json",
        {
            "models": [
                {
                    "label": "Qwen 0.5B",
                    "statuses": {"sft_training": "artifact_available", "grpo_training": "remote_completed_pending_artifact_upload"},
                    "metrics": {"sft_first_loss": 1.0, "sft_last_loss": 0.5, "sft_avg_env_reward": 0.7},
                }
            ],
            "pending_artifacts": ["Qwen 0.5B grpo_history.json: pending_artifact_upload"],
        },
    )
    _write_json(
        reports / "basic_llm_vs_polyguard_report.json",
        {
            "judge": "PolyGuard verifier/reward system",
            "pipeline_minus_basic_reward_delta": 0.123,
            "matched_seeds": [8000],
            "summaries": {
                "basic_llm": {"avg_reward": 0.4, "legality_rate": 0.5, "avg_latency_seconds": 0.01},
                "sft_policy": {"avg_reward": 0.5, "legality_rate": 1.0, "avg_latency_seconds": 0.02},
                "full_polyguard_pipeline": {"avg_reward": 0.6, "legality_rate": 1.0, "avg_latency_seconds": 0.03},
            },
            "deltas": [{"seed": 8000, "basic_reward": 0.4, "pipeline_reward": 0.6, "reward_delta": 0.2}],
        },
    )
    _write_json(
        reports / "policy_ablation_report.json",
        {
            "status": "ok",
            "ablations": {
                "llm_only": {"avg_reward": 0.44, "legality_rate": 0.5},
                "llm_bandit": {"avg_reward": 0.66, "legality_rate": 1.0},
            },
        },
    )
    (reports / "action_traces.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "seed": 8000,
                        "policy": "basic_llm",
                        "candidate_id": "a",
                        "action_type": "add",
                        "reward": 0.4,
                        "legal": False,
                        "failure_reasons": ["unsafe"],
                        "primary_reward_channels": {"safety_legality": 0.2},
                    }
                ),
                json.dumps(
                    {
                        "seed": 8000,
                        "policy": "sft_policy",
                        "candidate_id": "b",
                        "action_type": "substitute",
                        "reward": 0.5,
                        "legal": True,
                        "failure_reasons": [],
                        "primary_reward_channels": {"safety_legality": 0.8},
                    }
                ),
                json.dumps(
                    {
                        "seed": 8000,
                        "policy": "full_polyguard_pipeline",
                        "candidate_id": "c",
                        "action_type": "deprescribe",
                        "reward": 0.6,
                        "legal": True,
                        "failure_reasons": [],
                        "primary_reward_channels": {"safety_legality": 0.9},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = improvement_bundle.build_improvement_bundle(
        source_docs_dir=source,
        docs_dir=docs,
        report_dir=tmp_path / "out_reports",
        bundle_zip=tmp_path / "bundle.zip",
        replace=True,
    )

    chart_destinations = [item["path"] for item in manifest["chart_index"]]
    assert len(chart_destinations) == len(set(chart_destinations))
    assert (docs / "README.md").exists()
    assert (docs / "reports" / "model_improvement_report.json").exists()
    assert (docs / "reports" / "baseline_vs_trained_cases.md").exists()
    assert manifest["training_commands_run"] is False
    assert manifest["bundle_zip"] == str(tmp_path / "bundle.zip")
