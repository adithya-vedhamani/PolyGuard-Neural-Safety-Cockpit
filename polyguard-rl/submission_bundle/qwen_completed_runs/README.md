# Qwen Completed Runs Bundle

Created: 2026-04-26T03:28:38.201754+00:00

## Provenance

- The HF artifact repository currently contains only `.gitattributes`, so final uploaded remote JSON/plots are not available yet.
- The live Space status proves Qwen 0.5B and Qwen 1.5B completed SFT, GRPO, post-save inference, and ablations where listed in `reports/remote_status/`.
- The SFT histories, post-save SFT inference JSON, and generated SFT charts are from locally available mirrored sweep files under `outputs/reports/sweeps/`.
- The combined GRPO/reward charts copied into `charts/local_available_combined/` are the currently available local chart artifacts and should be replaced by the final uploaded sweep charts after the Space completes.

## Summary

| Model | Remote SFT | Remote GRPO | Local SFT loss | Local post-save reward | Local valid rate |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen 0.5B | True | True | 0.1923 | 0.726 | 1.000 |
| Qwen 1.5B | True | True | 0.1152 | 0.726 | 1.000 |

## Key Generated Charts

- `charts/generated/qwen_0_5b_sft_training_loss.png`
- `charts/generated/qwen_1_5b_sft_training_loss.png`
- `charts/generated/qwen_0_5b_vs_1_5b_sft_loss_comparison.png`
- `charts/generated/qwen_0_5b_vs_1_5b_sft_token_accuracy_comparison.png`
- `charts/generated/qwen_0_5b_1_5b_remote_completed_stage_durations.png`
- `charts/generated/qwen_0_5b_1_5b_postsave_reward.png`

## Folders

- `reports/local_available_sft/qwen_0_5b/` and `reports/local_available_sft/qwen_1_5b/`: SFT JSON, history, metadata, post-save inference.
- `reports/remote_status/`: live HF status snapshot and completed command records for remote SFT/GRPO stages.
- `charts/generated/`: newly generated model-specific and comparison charts.
- `charts/local_available_combined/`: existing broader evaluation/reward charts available locally now.
