# Adapter-Only Old Repo Merge

This repo remains the canonical PolyGuard OpenEnv implementation. The old
`Vishwa-docs/Meta_PyTorch_Scalar_OpenEnv-Hackathon@sftv1` repo contributed
interaction patterns and task labels, not runtime services.

## Migrated Ideas

- Task labels: `easy_screening`, `budgeted_screening`, `complex_tradeoff`, and
  `bandit_mining`.
- Workbench interaction: select a task, reset an episode, click a candidate
  action, submit that action, inspect reward, and review the episode history.
- Operator feedback: compact event log, selected-action preview, and reward
  channel bars.

## Canonical New Repo Sources

- Environment runtime: `app.env.env_core.PolyGuardEnv`.
- Reward logic: `app.env.reward_router` and `app.env.reward_scaling`.
- Dataset and scenario sources: `data/processed`, `data/scenarios`, and the
  current data-building scripts.
- Training and deployment: current TRL/GRPO, OpenEnv, and Hugging Face Space
  paths.

The old root `envs/poly_*`, auth, PostgreSQL, PPO, DQN, and NeuralTS services
were not imported because their action and observation schemas differ from the
current strict policy schema.

## Adapter Mapping

| Old task label | Difficulty | Canonical sub-environment |
| --- | --- | --- |
| `easy_screening` | `easy` | `DDI` |
| `budgeted_screening` | `medium` | `REGIMEN_RISK` |
| `complex_tradeoff` | `hard` | `REGIMEN_RISK` |
| `bandit_mining` | `hard` | `BANDIT_MINING` |

Rewards remain bounded to `[0.001, 0.999]` and rounded to three decimal places
through the canonical reward utilities.
