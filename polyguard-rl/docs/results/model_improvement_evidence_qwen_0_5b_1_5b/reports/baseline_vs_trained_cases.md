# Baseline vs Trained/Pipeline Cases

Each case uses the same seeded episode and is judged by the PolyGuard verifier/reward system.

## Seed 8000

- Baseline model attempt: KEEP_REGIMEN via candidate `cand_01`; reward `0.717`; legal `True`.
- Baseline failure mode: Verifier exposed explicit failure reasons: holdout_ddi_not_addressed
- Reward/verifier output: clinical_improvement=0.633, dosing_quality=0.530, process_integrity=0.894, safety_legality=0.675
- Trained SFT-style attempt: STOP_DRUG via candidate `cand_02`; reward `0.803`; legal `True`.
- Full PolyGuard + Bandits pipeline attempt: REDUCE_DOSE_BUCKET via candidate `cand_03`; reward `0.804`; legal `True`.
- Measurable improvement: pipeline minus baseline reward `0.087`.
- Safeguard: the final action is filtered through legality checks, anti-cheat checks, candidate ranking, and reward-channel decomposition before being accepted.

## Seed 8004

- Baseline model attempt: KEEP_REGIMEN via candidate `cand_01`; reward `0.717`; legal `True`.
- Baseline failure mode: Verifier exposed explicit failure reasons: holdout_ddi_not_addressed
- Reward/verifier output: clinical_improvement=0.633, dosing_quality=0.530, process_integrity=0.894, safety_legality=0.675
- Trained SFT-style attempt: SUBSTITUTE_WITHIN_CLASS via candidate `cand_04`; reward `0.831`; legal `True`.
- Full PolyGuard + Bandits pipeline attempt: REDUCE_DOSE_BUCKET via candidate `cand_03`; reward `0.804`; legal `True`.
- Measurable improvement: pipeline minus baseline reward `0.087`.
- Safeguard: the final action is filtered through legality checks, anti-cheat checks, candidate ranking, and reward-channel decomposition before being accepted.

## Seed 8001

- Baseline model attempt: KEEP_REGIMEN via candidate `cand_01`; reward `0.777`; legal `True`.
- Baseline failure mode: Prompt-only policy settled for a legal but lower-value no-op while the pipeline found a higher-reward intervention.
- Reward/verifier output: clinical_improvement=0.633, dosing_quality=0.530, process_integrity=0.894, safety_legality=0.924
- Trained SFT-style attempt: STOP_DRUG via candidate `cand_02`; reward `0.755`; legal `True`.
- Full PolyGuard + Bandits pipeline attempt: DOSE_HOLD via candidate `cand_05`; reward `0.806`; legal `True`.
- Measurable improvement: pipeline minus baseline reward `0.029`.
- Safeguard: the final action is filtered through legality checks, anti-cheat checks, candidate ranking, and reward-channel decomposition before being accepted.

## Seed 8003

- Baseline model attempt: KEEP_REGIMEN via candidate `cand_01`; reward `0.777`; legal `True`.
- Baseline failure mode: Prompt-only policy settled for a legal but lower-value no-op while the pipeline found a higher-reward intervention.
- Reward/verifier output: clinical_improvement=0.633, dosing_quality=0.530, process_integrity=0.894, safety_legality=0.924
- Trained SFT-style attempt: SUBSTITUTE_WITHIN_CLASS via candidate `cand_04`; reward `0.831`; legal `True`.
- Full PolyGuard + Bandits pipeline attempt: DOSE_HOLD via candidate `cand_05`; reward `0.806`; legal `True`.
- Measurable improvement: pipeline minus baseline reward `0.029`.
- Safeguard: the final action is filtered through legality checks, anti-cheat checks, candidate ranking, and reward-channel decomposition before being accepted.

## Seed 8005

- Baseline model attempt: KEEP_REGIMEN via candidate `cand_01`; reward `0.777`; legal `True`.
- Baseline failure mode: Prompt-only policy settled for a legal but lower-value no-op while the pipeline found a higher-reward intervention.
- Reward/verifier output: clinical_improvement=0.633, dosing_quality=0.530, process_integrity=0.894, safety_legality=0.924
- Trained SFT-style attempt: SUBSTITUTE_WITHIN_CLASS via candidate `cand_04`; reward `0.831`; legal `True`.
- Full PolyGuard + Bandits pipeline attempt: DOSE_HOLD via candidate `cand_05`; reward `0.806`; legal `True`.
- Measurable improvement: pipeline minus baseline reward `0.029`.
- Safeguard: the final action is filtered through legality checks, anti-cheat checks, candidate ranking, and reward-channel decomposition before being accepted.

## Seed 8006

- Baseline model attempt: KEEP_REGIMEN via candidate `cand_01`; reward `0.777`; legal `True`.
- Baseline failure mode: Prompt-only policy settled for a legal but lower-value no-op while the pipeline found a higher-reward intervention.
- Reward/verifier output: clinical_improvement=0.633, dosing_quality=0.530, process_integrity=0.894, safety_legality=0.924
- Trained SFT-style attempt: SUBSTITUTE_WITHIN_CLASS via candidate `cand_04`; reward `0.831`; legal `True`.
- Full PolyGuard + Bandits pipeline attempt: DOSE_HOLD via candidate `cand_05`; reward `0.806`; legal `True`.
- Measurable improvement: pipeline minus baseline reward `0.029`.
- Safeguard: the final action is filtered through legality checks, anti-cheat checks, candidate ranking, and reward-channel decomposition before being accepted.

## Seed 8007

- Baseline model attempt: KEEP_REGIMEN via candidate `cand_01`; reward `0.777`; legal `True`.
- Baseline failure mode: Prompt-only policy settled for a legal but lower-value no-op while the pipeline found a higher-reward intervention.
- Reward/verifier output: clinical_improvement=0.633, dosing_quality=0.530, process_integrity=0.894, safety_legality=0.924
- Trained SFT-style attempt: SUBSTITUTE_WITHIN_CLASS via candidate `cand_04`; reward `0.831`; legal `True`.
- Full PolyGuard + Bandits pipeline attempt: DOSE_HOLD via candidate `cand_05`; reward `0.806`; legal `True`.
- Measurable improvement: pipeline minus baseline reward `0.029`.
- Safeguard: the final action is filtered through legality checks, anti-cheat checks, candidate ranking, and reward-channel decomposition before being accepted.

## Seed 8002

- Baseline model attempt: KEEP_REGIMEN via candidate `cand_01`; reward `0.777`; legal `True`.
- Baseline failure mode: Prompt-only policy settled for a legal but lower-value no-op while the pipeline found a higher-reward intervention.
- Reward/verifier output: clinical_improvement=0.633, dosing_quality=0.530, process_integrity=0.894, safety_legality=0.924
- Trained SFT-style attempt: SUBSTITUTE_WITHIN_CLASS via candidate `cand_04`; reward `0.831`; legal `True`.
- Full PolyGuard + Bandits pipeline attempt: REDUCE_DOSE_BUCKET via candidate `cand_03`; reward `0.804`; legal `True`.
- Measurable improvement: pipeline minus baseline reward `0.027`.
- Safeguard: the final action is filtered through legality checks, anti-cheat checks, candidate ranking, and reward-channel decomposition before being accepted.
