# PolyGuard Submission Evidence: Qwen 0.5B + Bandits, Qwen 1.5B + Bandits, and Qwen 3B + Bandits

This folder is generated without retraining. It uses already completed HF Space status, local mirrored sweep artifacts, and deterministic PolyGuard verifier rollouts.

## Run Status

| Model | SFT training | GRPO training | SFT loss | SFT verifier reward | SFT latency |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen 0.5B | artifact_available | not_seen_in_status | 0.1923 | 0.726 | 1.839s |
| Qwen 1.5B | artifact_available | not_seen_in_status | 0.1152 | 0.726 | 2.158s |
| Qwen 3B | artifact_available | artifact_available | 0.1569 | 0.781 | 2.863s |

## Basic LLM vs Full PolyGuard + Bandits Pipeline

- Judge: `PolyGuard verifier/reward system`.
- Matched seeds: `8`.
- PolyGuard + Bandits minus basic average reward delta: `0.043`.
- LLM-as-judge is optional and disabled unless `POLYGUARD_ENABLE_LLM_JUDGE=true`.

## Pending Items

- Qwen 0.5B grpo_history.json: pending_artifact_upload
- Qwen 0.5B grpo_postsave_inference: not_seen_in_status
- Qwen 0.5B grpo_training: not_seen_in_status
- Qwen 0.5B policy_ablation: not_seen_in_status
- Qwen 0.5B postsave_inference_grpo.json: pending_artifact_upload
- Qwen 1.5B grpo_history.json: pending_artifact_upload
- Qwen 1.5B grpo_postsave_inference: not_seen_in_status
- Qwen 1.5B grpo_training: not_seen_in_status
- Qwen 1.5B policy_ablation: not_seen_in_status
- Qwen 1.5B postsave_inference_grpo.json: pending_artifact_upload

## Generated Charts

- `qwen_0_5b_sft_training_loss.png`
- `qwen_0_5b_sft_token_accuracy.png`
- `qwen_0_5b_sft_learning_rate.png`
- `qwen_1_5b_sft_training_loss.png`
- `qwen_1_5b_sft_token_accuracy.png`
- `qwen_1_5b_sft_learning_rate.png`
- `qwen-qwen2-5-3b-instruct_sft_training_loss.png`
- `qwen-qwen2-5-3b-instruct_sft_token_accuracy.png`
- `qwen-qwen2-5-3b-instruct_sft_learning_rate.png`
- `qwen_0_5b_vs_1_5b_sft_loss_comparison.png`
- `qwen_0_5b_vs_1_5b_sft_token_accuracy_comparison.png`
- `qwen_0_5b_1_5b_final_sft_train_loss.png`
- `qwen_0_5b_1_5b_postsave_reward.png`
- `qwen_0_5b_1_5b_postsave_latency.png`
- `qwen_0_5b_1_5b_sft_runtime.png`
- `qwen_0_5b_1_5b_remote_completed_stage_durations.png`
- `policy_ablation_avg_reward.png`
- `policy_ablation_legality.png`
- `policy_ablation_exploit_detection.png`
- `reward_component_bars.png`
- `primary_reward_channel_bars.png`
- `basic_llm_vs_full_pipeline_reward.png`
- `basic_llm_vs_full_pipeline_legality.png`
- `basic_llm_vs_full_pipeline_latency.png`
- `basic_llm_vs_full_pipeline_reward_delta_by_seed.png`

## Important Honesty Note

Remote-completed stages and uploaded artifact files are tracked separately. If a GRPO run completed on the HF Space but the per-run GRPO history file has not been uploaded yet, this bundle labels it as `remote_completed_pending_artifact_upload` instead of inventing a curve.
