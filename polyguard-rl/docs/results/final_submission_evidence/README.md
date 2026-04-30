# PolyGuard Final Submission Evidence

This folder is the current curated evidence set for the final submission. It
replaces the earlier Qwen 0.5B/1.5B-only view with a single location for the
best charts, reports, action traces, and model-artifact availability.

## Hugging Face Artifact Space

- Space: [adithya9903/polyguard-openenv-final-artifacts](https://huggingface.co/spaces/adithya9903/polyguard-openenv-final-artifacts)
- The root repository README is the primary public narrative. This folder is the
  supporting local mirror for charts, reports, traces, and artifact availability.

## Shared Environment, Logs, And Scripts

The full index for shared environment files, training scripts, notebooks, and
training logs is [Submission Artifact Index](../../submission_artifacts.md).

- Environment/runtime: `openenv.yaml`, `pyproject.toml`, `uv.lock`, `requirements*.txt`, `Dockerfile*`, `app/env/`, `server/app.py`, and `app/hf_space/Dockerfile`.
- Training scripts/notebooks: `PolyGuard_SFT_GRPO_One_Run_Runner.ipynb`, `notebooks/09_training_loop.ipynb`, `scripts/train_sft_trl.py`, `scripts/train_grpo_trl.py`, `scripts/deploy_training_space.py`, and `app/hf_space/training_runner.py`.
- Training logs/results: this folder's `reports/`, `docs/results/sweeps/`, and `docs/results/submission_evidence_qwen_0_5b_1_5b_3b/reports/`.

## Artifact Availability

| Model | SFT adapter | GRPO adapter | Checkpoints | Reports | Status |
| --- | --- | --- | --- | --- | --- |
| Qwen 0.5B | missing | missing | missing | yes | reports_only_or_partial |
| Qwen 1.5B | missing | missing | missing | yes | reports_only_or_partial |
| Qwen 3B | yes | yes | yes | yes | complete |

Qwen 0.5B and 1.5B currently have SFT histories/reports and post-save SFT
evidence in this repository, but no downloadable SFT/GRPO adapter directories
were present in the local checkout or authenticated artifact repos at packaging
time. Qwen 3B has both SFT and GRPO adapters, checkpoint metadata/intermediate
checkpoints, GRPO history, post-save GRPO inference, and policy ablation
evidence.

## Chart Organization

- `charts/curated/` is the visually reviewed, non-redundant submission view.
- `charts/all/` is the full chart pool, including individual run curves and diagnostics.
- `charts/frontpage/` is kept as the earlier compact compatibility set.
- `charts/stale_superseded/` documents older 0.5B/1.5B-only charts and smoke-run mirrors.

Recommended README charts:

- `charts/curated/training/sft_loss_curves_all_models.png`
- `charts/curated/training/qwen_3b_grpo_reward_curve.png`
- `charts/curated/training/qwen_3b_grpo_loss_curve.png`
- `charts/curated/model_comparison/sft_vs_grpo_reward_by_model.png`
- `charts/curated/model_comparison/qwen_model_grpo_reward.png`
- `charts/curated/product_over_basic_llm/basic_llm_vs_full_pipeline_reward.png`
- `charts/curated/product_over_basic_llm/reward_delta_by_seed.png`
- `charts/curated/reward_and_safety/reward_component_bars.png`
- `charts/curated/inference/inference_validity_reward.png`

## Improvement Evidence

- Basic LLM proxy vs full PolyGuard pipeline reward delta:
  `0.043` average reward.
- Full pipeline legality rate: `1.0`.
- Basic LLM failure/exploit rate: `0.25`.
- Full pipeline failure/exploit rate: `0.0`.

Reward values in the tracked API/reports remain numeric and clamped to
`[0.001, 0.999]` at three decimal precision.

## Visual Review Notes

The README uses the clearest training, comparison, and product-lift charts. A
few diagnostics are intentionally kept out of the top-level README: the
train-vs-holdout gap plot is effectively zero-gap/blank, the anti-cheat chart
is audit-oriented, and policy-ablation reward is supplemental because the
product-over-basic-LLM charts communicate the improvement more directly.

See `charts/curated/README.md` for the full curated index and
`charts/stale_superseded/README.md` for superseded 0.5B/1.5B-only charts and
smoke mirrors.
