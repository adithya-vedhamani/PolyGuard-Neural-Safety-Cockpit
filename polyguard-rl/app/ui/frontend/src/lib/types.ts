export type TaskPreset = {
  id: string;
  label: string;
  difficulty: string;
  sub_environment: string;
};

export type EnvCatalog = {
  reward_range: [number, number];
  reward_precision: number;
  task_presets: TaskPreset[];
  sub_environments: string[];
};

export type CandidateAction = {
  candidate_id: string;
  mode: string;
  action_type: string;
  target_drug?: string | null;
  replacement_drug?: string | null;
  dose_bucket?: string;
  taper_days?: number | null;
  monitoring_plan?: string | null;
  evidence_query?: string | null;
  new_drug_name?: string | null;
  candidate_components?: string[];
  estimated_safety_delta?: number;
  burden_delta?: number;
  disease_stability_estimate?: number;
  uncertainty_score?: number;
  rationale_tags?: string[];
  required_monitoring?: string[];
  legality_precheck?: boolean;
};

export type EnvObservation = {
  patient_summary: Record<string, unknown>;
  medication_table: Array<Record<string, unknown>>;
  comorbidity_summary?: string[];
  organ_function_summary?: Record<string, unknown>;
  labs_vitals_summary?: Record<string, unknown>;
  graph_safety_summary?: Record<string, unknown>;
  candidate_action_set: CandidateAction[];
  deterministic_contract?: Record<string, unknown>;
  action_history?: Array<Record<string, unknown>>;
  step_budget_remaining?: number;
  sub_environment?: string;
  burden_score_summary: Record<string, unknown>;
  warning_summary: string[];
  precision_dosing_flags?: string[];
  unresolved_conflicts?: string[];
  abstention_indicators?: Record<string, unknown>;
};

export type StepResponse = {
  observation: EnvObservation;
  reward: number;
  done: boolean;
  terminated?: boolean;
  truncated?: boolean;
  info: Record<string, unknown>;
  final_action?: Record<string, unknown>;
  explanation?: Record<string, unknown>;
  evidence?: unknown;
};

export type ResetEnvOptions = {
  task_id?: string;
  seed?: number;
  difficulty?: string;
  sub_environment?: string;
  scenario_id?: string;
  patient_id?: string;
};

export type StepCandidatePayload = {
  candidate_id: string;
  confidence: number;
  rationale_brief: string;
};

export type PolyGuardActionPayload = {
  mode: string;
  action_type: string;
  target_drug?: string | null;
  replacement_drug?: string | null;
  dose_bucket: string;
  taper_days?: number | null;
  monitoring_plan?: string | null;
  evidence_query?: string | null;
  new_drug_name?: string | null;
  candidate_components: string[];
  candidate_id: string;
  confidence: number;
  rationale_brief: string;
};

export type EnvStepPacket = {
  observation?: EnvObservation;
  reward?: number | null;
  done?: boolean;
  terminated?: boolean;
  truncated?: boolean;
  info?: Record<string, unknown>;
};

export type EnvWsMessage<T = unknown> = {
  type: "result" | "error" | string;
  data: T;
};

export type ModelStatus = {
  enabled: boolean;
  active: boolean;
  provider: string;
  run_id: string;
  model_id: string;
  base_model?: string;
  preferred_artifact: string;
  loaded_source?: string;
  load_error?: string;
  runtime_model_name?: string;
  manifest_path?: string;
  manifest_exists?: boolean;
  load_order?: string[];
  paths?: Record<string, string>;
  reports?: Record<string, unknown>;
  notes?: string;
  availability: Record<string, boolean>;
  ollama?: {
    enabled?: boolean;
    available?: boolean;
    model?: string;
    provider?: string;
  };
  provider_preference?: string[];
};
