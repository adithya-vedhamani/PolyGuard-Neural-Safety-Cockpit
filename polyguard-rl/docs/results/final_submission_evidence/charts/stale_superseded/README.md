# Stale Or Superseded Charts

These files are not deleted because older docs, acceptance checks, and audit
history may still reference them. They are de-emphasized because newer final
charts include Qwen 3B and the full PolyGuard pipeline comparison.

## Qwen 0 5B 1 5B Only

- `all/qwen_0_5b_vs_1_5b_sft_loss_comparison.png` - Superseded by model_comparison/sft_loss_by_qwen_size.png.
- `all/qwen_0_5b_vs_1_5b_sft_token_accuracy_comparison.png` - Kept for audit, but final story uses the 3-model SFT/loss comparison.
- `all/qwen_0_5b_1_5b_final_sft_train_loss.png` - Superseded by model_comparison/sft_loss_by_qwen_size.png.
- `all/qwen_0_5b_1_5b_postsave_reward.png` - Superseded by model_comparison and inference curated charts.
- `all/qwen_0_5b_1_5b_postsave_latency.png` - Superseded by inference/inference_latency_validity.png.
- `all/qwen_0_5b_1_5b_remote_completed_stage_durations.png` - Useful run log, but not a frontpage submission chart.
- `all/qwen_0_5b_1_5b_sft_runtime.png` - Useful audit chart, not a primary result chart.

## Individual Model Curves

- `all/qwen_0_5b_sft_training_loss.png` - Individual 0.5B curve; final view prefers all-model SFT curves.
- `all/qwen_1_5b_sft_training_loss.png` - Individual 1.5B curve; final view prefers all-model SFT curves.
- `all/qwen_0_5b_sft_learning_rate.png` - Individual learning-rate curve retained for audit.
- `all/qwen_1_5b_sft_learning_rate.png` - Individual learning-rate curve retained for audit.
- `all/qwen_0_5b_sft_token_accuracy.png` - Individual token-accuracy curve retained for audit.
- `all/qwen_1_5b_sft_token_accuracy.png` - Individual token-accuracy curve retained for audit.

## Smoke Or Legacy Root Charts

- `../avg_reward.png` - Older smoke/evaluation mirror required by acceptance checks.
- `../policy_stack_avg_reward.png` - Older smoke/evaluation mirror required by acceptance checks.
- `../sft_vs_grpo_reward.png` - Older root mirror; curated model comparison now lives under final_submission_evidence.
- `../grpo_reward_curves.png` - Older root mirror; curated GRPO reward/loss charts now live under final_submission_evidence.
