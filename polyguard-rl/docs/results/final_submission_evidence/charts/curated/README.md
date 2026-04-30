# Curated Result Charts

This is the visually reviewed, non-redundant viewing layer for submission. It
keeps the strongest charts by topic while older 0.5B/1.5B-only and smoke-run
mirrors remain available under `charts/all/` or the root `docs/results/`
folder.

Recommended README/frontpage order:

1. `training/sft_loss_curves_all_models.png`
2. `training/qwen_3b_grpo_reward_curve.png`
3. `training/qwen_3b_grpo_loss_curve.png`
4. `model_comparison/sft_vs_grpo_reward_by_model.png`
5. `model_comparison/qwen_model_sft_reward.png`
6. `model_comparison/qwen_model_grpo_reward.png`
7. `product_over_basic_llm/basic_llm_vs_full_pipeline_reward.png`
8. `product_over_basic_llm/reward_delta_by_seed.png`
9. `reward_and_safety/reward_component_bars.png`
10. `inference/inference_validity_reward.png`

Supplemental charts are kept here for transparency but are not recommended as
README hero images when a clearer three-model or product-level chart exists.
For example, `reward_and_safety/train_holdout_gap.png` is effectively a
zero-gap/blank overfitting check, and the policy-ablation reward chart is a
diagnostic comparison rather than the strongest improvement chart.

## Inference

- [Inference Validity And Reward](inference/inference_validity_reward.png) - Best inference chart: valid action rate plus verifier reward across Qwen sizes.
- [Inference Latency And Validity](inference/inference_latency_validity.png) - Supplemental product-readiness chart for latency and valid action output.

## Model Comparison

- [SFT Baseline vs GRPO Verifier Reward](model_comparison/sft_vs_grpo_reward_by_model.png) - Transparent SFT-vs-GRPO comparison; it also marks missing 0.5B/1.5B GRPO adapters as pending.
- [Qwen SFT Reward Comparison](model_comparison/qwen_model_sft_reward.png) - Compares SFT baseline reward across model sizes.
- [Qwen GRPO Reward Comparison](model_comparison/qwen_model_grpo_reward.png) - Compares available GRPO reward evidence across Qwen runs.
- [SFT Loss By Qwen Size](model_comparison/sft_loss_by_qwen_size.png) - Compact 0.5B/1.5B/3B final SFT loss comparison.

## Policy Ablation

- [Policy Ablation Legality](policy_ablation/policy_ablation_legality.png) - Supplemental check showing legal/safe action output remains intact.
- [Policy Ablation Reward](policy_ablation/policy_ablation_reward.png) - Supplemental diagnostic comparison between bandit-only, LLM-only, and LLM+bandit variants.

## Product Over Basic Llm

- [Basic LLM vs Full PolyGuard Pipeline](product_over_basic_llm/basic_llm_vs_full_pipeline_reward.png) - Best product-over-basic-LLM chart: verifier-scored workflow lift over a plain LLM-style policy.
- [Reward Delta By Matched Seed](product_over_basic_llm/reward_delta_by_seed.png) - Shows per-episode improvement rather than only an aggregate average.

## Reward And Safety

- [Reward Component Bars](reward_and_safety/reward_component_bars.png) - Shows the verifier is multi-component, not a single opaque score.
- [Primary Reward Channels](reward_and_safety/primary_reward_channel_bars.png) - Summarizes safety, clinical improvement, dosing quality, and process integrity.
- [Train vs Holdout Reward Gap](reward_and_safety/train_holdout_gap.png) - Supplemental overfitting check; visually zero-gap/blank, so it is not used as a README hero.
- [Anti-Cheat Failure Rates](reward_and_safety/anti_cheat_failure_rates.png) - Supplemental safeguard/failure-visibility chart; kept for audit but not frontpage.

## Training

- [SFT Loss Curves Across Qwen Runs](training/sft_loss_curves_all_models.png) - Shows supervised baseline training happened and loss was tracked.
- [Qwen 3B GRPO Reward Curve](training/qwen_3b_grpo_reward_curve.png) - Environment-backed reward during GRPO training.
- [Qwen 3B GRPO Training Loss](training/qwen_3b_grpo_loss_curve.png) - Rendered from tracked GRPO history to show RL training loss without retraining.
- [Qwen 3B SFT Training Loss](training/qwen_3b_sft_training_loss.png) - Per-step SFT loss curve for the strongest available model.
- [Qwen 3B GRPO KL During Training](training/qwen_3b_grpo_kl_curve.png) - Supplemental policy regularization behavior from tracked GRPO history.
