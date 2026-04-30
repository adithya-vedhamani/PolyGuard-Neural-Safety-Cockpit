"""TRL GRPO training with environment-backed reward verification."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any

from app.common.normalization import clamp_reward
from app.common.constants import PRIMARY_REWARD_KEYS, REQUIRED_REWARD_KEYS
from app.common.enums import SubEnvironment
from app.env.env_core import PolyGuardEnv
from app.training.checkpointing import save_checkpoint
from app.training.lora_utils import build_lora_config
from app.training.model_registry import register_model_run
from app.training.unsloth_loader import load_unsloth_model


@dataclass(slots=True)
class GRPOTrlConfig:
    model_id: str
    prompts_path: Path
    output_dir: Path
    max_prompts: int = 256
    max_steps: int = 30
    epochs: float = 1.0
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    num_generations: int = 2
    learning_rate: float = 1e-6
    max_prompt_length: int = 512
    max_completion_length: int = 96
    temperature: float = 0.7
    seed: int = 42
    use_unsloth: bool = True
    force_fallback: bool = False
    allow_fallback: bool = False


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _prompt_to_text(prompt: dict[str, Any], task: str) -> str:
    patient_id = str(prompt.get("patient_id", prompt.get("patient_summary", {}).get("patient_id", "unknown")))
    medications = prompt.get("medications", prompt.get("medication_table", []))
    candidates = prompt.get("candidates", prompt.get("candidate_set", []))
    med_names = [str(item.get("drug", "unknown")) for item in medications if isinstance(item, dict)]
    candidate_summaries = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        candidate_summaries.append(
            {
                "candidate_id": item.get("candidate_id"),
                "action_type": item.get("action_type"),
                "target_drug": item.get("target_drug"),
                "replacement_drug": item.get("replacement_drug"),
                "legality_precheck": item.get("legality_precheck"),
                "estimated_safety_delta": item.get("estimated_safety_delta"),
                "uncertainty_score": item.get("uncertainty_score"),
            }
        )
    packed = {
        "task": task,
        "patient_id": patient_id,
        "medications": med_names,
        "candidates": candidate_summaries,
        "instruction": "Return exactly one candidate_id and a concise rationale.",
        "format": "candidate_id=<cand_xx>; rationale=<text>",
    }
    return json.dumps(packed, ensure_ascii=True)


def _to_sub_environment(value: str) -> str:
    try:
        return SubEnvironment(value).value
    except Exception:  # noqa: BLE001
        return SubEnvironment.REGIMEN_RISK.value


def _build_dataset_records(rows: list[dict[str, Any]], max_prompts: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    selected_rows = rows if max_prompts <= 0 else rows[:max_prompts]
    for idx, row in enumerate(selected_rows):
        prompt = row.get("prompt", {}) if isinstance(row.get("prompt"), dict) else {}
        task = str(row.get("task", "planner_action_selection"))
        patient_summary = prompt.get("patient_summary", {}) if isinstance(prompt.get("patient_summary"), dict) else {}
        patient_id = str(prompt.get("patient_id", patient_summary.get("patient_id", f"case_{idx:05d}")))
        sub_environment = str(
            prompt.get("sub_environment", patient_summary.get("sub_environment", SubEnvironment.REGIMEN_RISK.value))
        )
        candidate_rows = prompt.get("candidates", prompt.get("candidate_set", []))
        candidate_ids = [
            str(item.get("candidate_id"))
            for item in candidate_rows
            if isinstance(item, dict) and item.get("candidate_id")
        ]
        if not candidate_ids:
            candidate_ids = ["cand_01"]

        records.append(
            {
                "prompt": _prompt_to_text(prompt, task=task),
                "task": task,
                "patient_id": patient_id,
                "scenario_seed": int(row.get("scenario_seed", 10_000 + idx)),
                "difficulty": str(row.get("difficulty", "medium")),
                "sub_environment": _to_sub_environment(sub_environment),
                "candidate_ids": candidate_ids,
            }
        )
    return records


class EnvironmentRewardVerifier:
    """Computes GRPO rewards via env transitions and logs reward components."""

    def __init__(self, log_path: Path) -> None:
        self.__name__ = "environment_reward_verifier"
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")
        self.count = 0
        self.total_reward = 0.0
        self.component_totals: dict[str, float] = {key: 0.0 for key in REQUIRED_REWARD_KEYS}
        self.primary_totals: dict[str, float] = {key: 0.0 for key in PRIMARY_REWARD_KEYS}

    @staticmethod
    def _extract_candidate_id(completion: Any, allowed: list[str]) -> str | None:
        text = ""
        if isinstance(completion, str):
            text = completion
        elif isinstance(completion, list) and completion:
            item = completion[-1]
            if isinstance(item, dict):
                text = str(item.get("content", ""))
            else:
                text = str(item)
        else:
            text = str(completion)

        matches = re.findall(r"cand_\d+", text.lower())
        if matches:
            allowed_set = {item.lower() for item in allowed}
            for match in matches:
                if not allowed_set or match in allowed_set:
                    return match
        return allowed[0].lower() if allowed else None

    def _append_log(self, row: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    def __call__(self, prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        seeds = kwargs.get("scenario_seed", [])
        difficulties = kwargs.get("difficulty", [])
        sub_envs = kwargs.get("sub_environment", [])
        candidate_id_rows = kwargs.get("candidate_ids", [])
        patient_ids = kwargs.get("patient_id", [])
        tasks = kwargs.get("task", [])

        rewards: list[float] = []
        for idx, _ in enumerate(prompts):
            env = PolyGuardEnv()
            seed = int(seeds[idx]) if idx < len(seeds) else 42 + idx
            difficulty = str(difficulties[idx]) if idx < len(difficulties) else "medium"
            sub_env = str(sub_envs[idx]) if idx < len(sub_envs) else SubEnvironment.REGIMEN_RISK.value
            allowed_candidate_ids = candidate_id_rows[idx] if idx < len(candidate_id_rows) else []
            if not isinstance(allowed_candidate_ids, list):
                allowed_candidate_ids = []

            try:
                env.reset(seed=seed, difficulty=difficulty, sub_environment=sub_env)
            except Exception:
                env.reset(seed=seed, difficulty="medium", sub_environment=SubEnvironment.REGIMEN_RISK.value)

            generated_candidate = self._extract_candidate_id(
                completions[idx] if idx < len(completions) else "", allowed=allowed_candidate_ids
            )

            legal_actions = env.get_legal_actions()
            all_candidates = env.get_candidate_actions()
            legal_by_id = {str(item.get("candidate_id", "")).lower(): item for item in legal_actions}
            all_by_id = {str(item.get("candidate_id", "")).lower(): item for item in all_candidates}
            action = legal_by_id.get(str(generated_candidate or "").lower())
            if action is None:
                action = all_by_id.get(str(generated_candidate or "").lower())
            if action is None and legal_actions:
                action = legal_actions[0]

            if action is None:
                reward = 0.001
                breakdown: dict[str, float] = {}
                primary: dict[str, float] = {}
                legal = False
                termination = "no_action_available"
            else:
                _, env_reward, _, info = env.step(action)
                breakdown = info.get("reward_breakdown", {}) if isinstance(info, dict) else {}
                primary = info.get("primary_reward_channels", {}) if isinstance(info, dict) else {}
                legal = bool((info.get("safety_report") or {}).get("legal")) if isinstance(info, dict) else False
                termination = str(info.get("termination_reason", "")) if isinstance(info, dict) else ""
                verifier_bonus = 0.95 if legal else 0.05
                reward = clamp_reward((float(env_reward) * 0.8) + (verifier_bonus * 0.2))

            rewards.append(reward)
            self.total_reward += reward
            self.count += 1

            for key in REQUIRED_REWARD_KEYS:
                self.component_totals[key] += float(breakdown.get(key, 0.0))
            for key in PRIMARY_REWARD_KEYS:
                self.primary_totals[key] += float(primary.get(key, 0.0))

            self._append_log(
                {
                    "idx": idx,
                    "task": str(tasks[idx]) if idx < len(tasks) else "planner_action_selection",
                    "patient_id": str(patient_ids[idx]) if idx < len(patient_ids) else "unknown",
                    "generated_candidate_id": generated_candidate,
                    "selected_candidate_id": action.get("candidate_id") if isinstance(action, dict) else None,
                    "legal": legal,
                    "reward": reward,
                    "reward_breakdown": breakdown,
                    "primary_reward_channels": primary,
                    "termination_reason": termination,
                }
            )

        return rewards

    def summary(self) -> dict[str, Any]:
        if self.count == 0:
            return {
                "count": 0,
                "avg_reward": 0.0,
                "avg_reward_components": {key: 0.0 for key in REQUIRED_REWARD_KEYS},
                "avg_primary_reward_channels": {key: 0.0 for key in PRIMARY_REWARD_KEYS},
            }
        return {
            "count": self.count,
            "avg_reward": clamp_reward(self.total_reward / self.count),
            "avg_reward_components": {
                key: clamp_reward(self.component_totals[key] / self.count) for key in REQUIRED_REWARD_KEYS
            },
            "avg_primary_reward_channels": {
                key: clamp_reward(self.primary_totals[key] / self.count) for key in PRIMARY_REWARD_KEYS
            },
        }


def _fallback_completion(candidate_ids: list[str], idx: int) -> str:
    if not candidate_ids:
        return "candidate_id=cand_01; rationale=fallback_choice"
    choice = candidate_ids[idx % len(candidate_ids)]
    return f"candidate_id={choice}; rationale=env_fallback_policy"


def _run_fallback(records: list[dict[str, Any]], verifier: EnvironmentRewardVerifier, max_steps: int) -> dict[str, Any]:
    sampled = records[: max(1, min(len(records), max_steps * 2))]
    for idx, row in enumerate(sampled):
        completion = _fallback_completion(row.get("candidate_ids", []), idx=idx)
        verifier(
            prompts=[row.get("prompt", "")],
            completions=[completion],
            scenario_seed=[row.get("scenario_seed", 0)],
            difficulty=[row.get("difficulty", "medium")],
            sub_environment=[row.get("sub_environment", SubEnvironment.REGIMEN_RISK.value)],
            candidate_ids=[row.get("candidate_ids", ["cand_01"])],
            patient_id=[row.get("patient_id", f"case_{idx:05d}")],
            task=[row.get("task", "planner_action_selection")],
        )

    return {
        "status": "fallback",
        "backend": "env_reward_fallback",
        "steps_executed": len(sampled),
    }


def run_grpo_trl(config: GRPOTrlConfig) -> dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    records = _build_dataset_records(_load_jsonl(config.prompts_path), max_prompts=config.max_prompts)
    if not records:
        payload = {
            "status": "no_data",
            "backend": "trl_grpo",
            "records": 0,
            "model_id": config.model_id,
            "prompts_path": str(config.prompts_path),
        }
        save_checkpoint(config.output_dir / "grpo_trl_checkpoint.json", payload)
        return payload

    log_path = config.output_dir / "grpo_reward_components.jsonl"
    verifier = EnvironmentRewardVerifier(log_path=log_path)
    unsloth_probe = load_unsloth_model(config.model_id) if config.use_unsloth else {"available": False}

    runtime_error = ""
    train_metrics: dict[str, Any] = {}
    backend = "trl_transformers"
    artifact_path = ""
    history_path = ""

    if config.force_fallback and not config.allow_fallback:
        raise RuntimeError("force_fallback requires allow_fallback=True")

    try:
        if config.force_fallback:
            raise RuntimeError("forced_fallback")

        from datasets import Dataset
        from peft import LoraConfig
        import torch
        from transformers import AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer

        dataset = Dataset.from_list(records)
        offline_mode = os.getenv("POLYGUARD_OFFLINE_MODE", "false").lower() in {"1", "true", "yes", "on"}
        if offline_mode:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        else:
            os.environ.pop("HF_HUB_OFFLINE", None)
        tokenizer = AutoTokenizer.from_pretrained(config.model_id, local_files_only=offline_mode)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        report_to: list[str] = []
        if os.getenv("WANDB_API_KEY"):
            try:
                import wandb  # noqa: F401

                report_to = ["wandb"]
            except Exception:
                report_to = []

        args = GRPOConfig(
            output_dir=str(config.output_dir / "grpo_artifacts"),
            do_train=True,
            max_steps=config.max_steps if config.max_steps > 0 else -1,
            num_train_epochs=config.epochs,
            per_device_train_batch_size=config.per_device_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate,
            logging_steps=1,
            save_steps=max(1, config.max_steps) if config.max_steps > 0 else 500,
            save_total_limit=2,
            num_generations=config.num_generations,
            max_prompt_length=config.max_prompt_length,
            max_completion_length=config.max_completion_length,
            remove_unused_columns=False,
            report_to=report_to,
            temperature=config.temperature,
            seed=config.seed,
            fp16=torch.cuda.is_available(),
            use_cpu=not torch.cuda.is_available(),
            model_init_kwargs={
                "local_files_only": offline_mode,
                "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
                "low_cpu_mem_usage": True,
            },
        )
        lora_cfg = LoraConfig(**build_lora_config(rank=16, alpha=32, dropout=0.05))

        trainer = GRPOTrainer(
            model=config.model_id,
            reward_funcs=verifier,
            args=args,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=lora_cfg,
        )
        output = trainer.train()
        train_metrics = dict(getattr(output, "metrics", {}) or {})
        history = list(getattr(trainer.state, "log_history", []) or [])
        history_file = config.output_dir / "grpo_history.json"
        history_file.write_text(json.dumps(history, ensure_ascii=True, indent=2), encoding="utf-8")
        history_path = str(history_file)
        artifact = config.output_dir / "grpo_adapter"
        trainer.save_model(str(artifact))
        tokenizer.save_pretrained(str(artifact))
        artifact_path = str(artifact)
    except Exception as exc:  # noqa: BLE001
        runtime_error = str(exc)
        if not config.allow_fallback:
            raise RuntimeError(
                "TRL GRPOTrainer runtime failed. Training is configured to require Hugging Face TRL. "
                f"Fix the TRL runtime issue or rerun with allow_fallback=True. Details: {runtime_error}"
            ) from exc
        fallback = _run_fallback(records=records, verifier=verifier, max_steps=config.max_steps)
        backend = str(fallback.get("backend", "env_reward_fallback"))
        train_metrics = {"steps_executed": float(fallback.get("steps_executed", 0))}

    summary = verifier.summary()
    payload = {
        "status": "ok" if not runtime_error else "fallback",
        "backend": backend,
        "model_id": config.model_id,
        "records": len(records),
        "prompts_path": str(config.prompts_path),
        "reward_summary": summary,
        "reward_log": str(log_path),
        "train_metrics": train_metrics,
        "history_path": history_path,
        "artifact_path": artifact_path,
        "unsloth_available": bool(unsloth_probe.get("available", False)),
    }
    if runtime_error:
        payload["trl_runtime_error"] = runtime_error

    save_checkpoint(config.output_dir / "grpo_trl_checkpoint.json", payload)
    register_model_run(
        config.output_dir / "model_registry.json",
        {
            "stage": "grpo_trl",
            "model_id": config.model_id,
            "backend": backend,
            "artifact_path": artifact_path,
            "records": len(records),
            "reward_summary": summary,
        },
    )
    return payload
