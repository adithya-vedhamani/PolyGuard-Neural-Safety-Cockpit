# PolyGuard Model Improvement Evidence: Qwen 0.5B + Bandits and 1.5B + Bandits

This folder is a curated, no-retraining submission bundle. It organizes existing HF/local evidence and deterministic verifier rollouts into one place.

## Refresh Commands

These commands refresh evidence only; they do not retrain model weights.

```bash
uv run python scripts/generate_submission_evidence.py \
  --models qwen-qwen2-5-0-5b-instruct,qwen-qwen2-5-1-5b-instruct \
  --docs-dir docs/results/submission_evidence_qwen_0_5b_1_5b

uv run python scripts/build_improvement_evidence_bundle.py \
  --source-docs-dir docs/results/submission_evidence_qwen_0_5b_1_5b \
  --docs-dir docs/results/model_improvement_evidence_qwen_0_5b_1_5b
```

## Model Status

| Model | SFT | GRPO | SFT loss delta | SFT verifier reward |
| --- | --- | --- | ---: | ---: |
| Qwen 0.5B | artifact_available | not_seen_in_status | 3.023 | 0.726 |
| Qwen 1.5B | artifact_available | not_seen_in_status | 2.9005 | 0.726 |

## Product-over-LLM Result

- Judge: `PolyGuard verifier/reward system`.
- Pipeline minus basic LLM reward delta: `0.043`.
- Detailed examples are in [baseline_vs_trained_cases.md](reports/baseline_vs_trained_cases.md).

## Evidence Matrix

- `loss_curves`: `True`
- `training_curves`: `True`
- `sft_vs_grpo_comparison`: `True`
- `qwen_model_comparison`: `True`
- `without_bandit_vs_with_bandit`: `True`
- `reward_function_charts`: `True`
- `action_traces`: `True`
- `basic_llm_vs_full_pipeline`: `True`
- `anti_hacking_overfit`: `True`
- `manifests`: `True`

## Charts

- [Qwen 0.5B + Bandits SFT Training Loss](charts/training_loss/qwen_0_5b_sft_training_loss.png) - `training_loss`
- [Qwen 1.5B + Bandits SFT Training Loss](charts/training_loss/qwen_1_5b_sft_training_loss.png) - `training_loss`
- [Qwen 0.5B + Bandits vs 1.5B + Bandits SFT Loss](charts/training_loss/qwen_0_5b_vs_1_5b_sft_loss_comparison.png) - `training_loss`
- [Qwen 0.5B + Bandits vs 1.5B + Bandits Token Accuracy](charts/training_accuracy/qwen_0_5b_vs_1_5b_sft_token_accuracy_comparison.png) - `training_accuracy`
- [Qwen + Bandits SFT Runtime](charts/training_runtime/qwen_0_5b_1_5b_sft_runtime.png) - `training_runtime`
- [SFT Baseline vs GRPO + Bandits Reward](charts/sft_vs_grpo/sft_vs_grpo_reward.png) - `sft_vs_grpo`
- [GRPO + Bandits Reward Curves](charts/grpo_training/grpo_reward_curves.png) - `grpo_training`
- [Qwen + Bandits Model SFT Loss Comparison](charts/model_comparison/qwen_model_sft_loss.png) - `model_comparison`
- [Qwen + Bandits Model SFT Reward Comparison](charts/model_comparison/qwen_model_sft_reward.png) - `model_comparison`
- [Qwen + Bandits Model GRPO Reward Comparison](charts/model_comparison/qwen_model_grpo_reward.png) - `model_comparison`
- [Without Bandits vs With Bandits Reward](charts/policy_ablation/policy_ablation_avg_reward.png) - `policy_ablation`
- [Policy Ablation Legality](charts/policy_ablation/policy_ablation_legality.png) - `policy_ablation`
- [Without Bandits vs With Bandits Policy Stack Reward](charts/policy_ablation/policy_stack_avg_reward.png) - `policy_ablation`
- [Basic LLM vs Full PolyGuard + Bandits Reward](charts/product_over_basic_llm/basic_llm_vs_full_pipeline_reward.png) - `product_over_basic_llm`
- [Basic LLM vs Full PolyGuard + Bandits Legality](charts/product_over_basic_llm/basic_llm_vs_full_pipeline_legality.png) - `product_over_basic_llm`
- [PolyGuard + Bandits Minus Basic Reward By Seed](charts/product_over_basic_llm/basic_llm_vs_full_pipeline_reward_delta_by_seed.png) - `product_over_basic_llm`
- [Reward Function Component Bars](charts/reward_function/reward_component_bars.png) - `reward_function`
- [Primary Reward Channels](charts/reward_function/primary_reward_channel_bars.png) - `reward_function`
- [Train vs Holdout Reward Gap](charts/overfit_checks/train_holdout_gap.png) - `overfit_checks`
- [Anti-Cheat Failure Rates](charts/safeguards/anti_cheat_failure_rates.png) - `safeguards`
- [Inference Latency and Validity](charts/inference/inference_latency_validity.png) - `inference`

## Honesty Note

This bundle does not retrain models. If a remote GRPO stage was observed but its files were not uploaded, the status remains `remote_completed_pending_artifact_upload` or `pending_artifact_upload`.
