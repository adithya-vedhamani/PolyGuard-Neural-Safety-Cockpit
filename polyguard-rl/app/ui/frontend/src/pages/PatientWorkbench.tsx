import { useEffect, useMemo, useState } from "react";
import ConstraintWarnings from "../components/ConstraintWarnings";
import DecisionPanel from "../components/DecisionPanel";
import EvidenceDrawer from "../components/EvidenceDrawer";
import ExplanationPanel from "../components/ExplanationPanel";
import MedicationTable from "../components/MedicationTable";
import PatientSummaryCard from "../components/PatientSummaryCard";
import RiskDeltaPanel from "../components/RiskDeltaPanel";
import { fetchCatalog, fetchModelStatus, fetchRewardBreakdown, orchestrateStep, resetEnv, stepCandidate } from "../lib/api";
import type { CandidateAction, EnvCatalog, EnvObservation, ModelStatus, StepResponse, TaskPreset } from "../lib/types";

const FALLBACK_CATALOG: EnvCatalog = {
  reward_range: [0.001, 0.999],
  reward_precision: 3,
  task_presets: [
    { id: "easy_screening", label: "Easy Screening", difficulty: "easy", sub_environment: "DDI" },
    { id: "budgeted_screening", label: "Budgeted Screening", difficulty: "medium", sub_environment: "REGIMEN_RISK" },
    { id: "complex_tradeoff", label: "Complex Tradeoff", difficulty: "hard", sub_environment: "REGIMEN_RISK" },
    { id: "bandit_mining", label: "Bandit Mining", difficulty: "hard", sub_environment: "BANDIT_MINING" },
  ],
  sub_environments: [
    "DDI",
    "BANDIT_MINING",
    "REGIMEN_RISK",
    "PRECISION_DOSING",
    "LONGITUDINAL_DEPRESCRIBING",
    "WEB_SEARCH_MISSING_DATA",
    "ALTERNATIVE_SUGGESTION",
    "NEW_DRUG_DECOMPOSITION",
  ],
};

const COMPONENT_REWARDS = [
  "format_compliance_score",
  "candidate_alignment_score",
  "legality_score",
  "safety_delta_score",
  "burden_improvement_score",
  "disease_stability_score",
  "dosing_quality_score",
  "abstention_quality_score",
  "efficiency_score",
  "process_fidelity_score",
  "explanation_grounding_score",
  "anti_cheat_score",
  "uncertainty_calibration_score",
];

const PRIMARY_REWARDS = [
  "primary_safety_legality",
  "primary_clinical_improvement",
  "primary_dosing_quality",
  "primary_process_integrity",
];

function toNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function formatReward(value: unknown): string {
  const num = toNumber(value);
  return num === null ? "-" : num.toFixed(3);
}

function formatLabel(value: string): string {
  return value
    .replace(/^primary_/, "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function taskLabel(taskId: string, presets: TaskPreset[]): string {
  return presets.find((item) => item.id === taskId)?.label ?? "Advanced";
}

function RewardBars({ breakdown }: { breakdown: Record<string, unknown> | null }) {
  const rows = [...PRIMARY_REWARDS, ...COMPONENT_REWARDS];
  return (
    <section className="panel reward-panel panel-tall">
      <div className="panel-heading">
        <h3>Reward Channels</h3>
        <span>{formatReward(breakdown?.total_reward)}</span>
      </div>
      <div className="reward-bars">
        {rows.map((key) => {
          const value = toNumber(breakdown?.[key]) ?? 0;
          return (
            <div className="reward-row" key={key}>
              <span>{formatLabel(key)}</span>
              <div className="reward-track">
                <div className="reward-fill" style={{ width: `${Math.max(0.1, Math.min(value, 0.999)) * 100}%` }} />
              </div>
              <strong>{formatReward(breakdown?.[key])}</strong>
            </div>
          );
        })}
      </div>
    </section>
  );
}

function EpisodeOverview({
  observation,
  reward,
  taskId,
  presets,
}: {
  observation: EnvObservation | null;
  reward: number | null;
  taskId: string;
  presets: TaskPreset[];
}) {
  const contract = observation?.deterministic_contract ?? {};
  return (
    <section className="panel panel-wide episode-overview">
      <div className="panel-heading">
        <h3>Episode Overview</h3>
        <span>{observation ? "Live" : "Ready"}</span>
      </div>
      <div className="kpi-grid">
        <div>
          <span>Task</span>
          <strong>{taskLabel(taskId, presets)}</strong>
        </div>
        <div>
          <span>Difficulty</span>
          <strong>{String(contract.difficulty ?? "-")}</strong>
        </div>
        <div>
          <span>Environment</span>
          <strong>{String(contract.sub_environment ?? observation?.sub_environment ?? "-")}</strong>
        </div>
        <div>
          <span>Step Budget</span>
          <strong>{observation?.step_budget_remaining ?? "-"}</strong>
        </div>
        <div>
          <span>Last Reward</span>
          <strong>{formatReward(reward)}</strong>
        </div>
        <div>
          <span>Scenario</span>
          <strong>{String(contract.scenario_id ?? "-")}</strong>
        </div>
      </div>
    </section>
  );
}

function CandidateWorkbench({
  candidates,
  selected,
  onSelect,
}: {
  candidates: CandidateAction[];
  selected: CandidateAction | null;
  onSelect: (candidate: CandidateAction) => void;
}) {
  return (
    <section className="panel panel-tall">
      <div className="panel-heading">
        <h3>Candidate Actions</h3>
        <span>{candidates.length}</span>
      </div>
      <div className="candidate-list">
        {candidates.map((item) => {
          const isSelected = item.candidate_id === selected?.candidate_id;
          return (
            <button
              className={`candidate-row ${isSelected ? "selected" : ""}`}
              key={item.candidate_id}
              onClick={() => onSelect(item)}
            >
              <span>
                <strong>{item.candidate_id}</strong>
                {item.action_type.replace(/_/g, " ")}
              </span>
              <span>{item.target_drug ?? item.replacement_drug ?? item.mode}</span>
              <span>{formatReward(item.estimated_safety_delta)}</span>
            </button>
          );
        })}
        {candidates.length === 0 && <p className="muted">No candidates loaded.</p>}
      </div>
    </section>
  );
}

function ActionPreview({
  selected,
  confidence,
  rationale,
  onConfidence,
  onRationale,
  onStep,
  onOrchestrate,
  disabled,
}: {
  selected: CandidateAction | null;
  confidence: number;
  rationale: string;
  onConfidence: (value: number) => void;
  onRationale: (value: string) => void;
  onStep: () => void;
  onOrchestrate: () => void;
  disabled: boolean;
}) {
  return (
    <section className="panel action-console">
      <div className="panel-heading">
        <h3>Selected Action</h3>
        <span>{selected?.candidate_id ?? "-"}</span>
      </div>
      <div className="selected-action">
        <div>
          <span>Type</span>
          <strong>{selected?.action_type.replace(/_/g, " ") ?? "-"}</strong>
        </div>
        <div>
          <span>Mode</span>
          <strong>{selected?.mode ?? "-"}</strong>
        </div>
        <div>
          <span>Target</span>
          <strong>{selected?.target_drug ?? "-"}</strong>
        </div>
        <div>
          <span>Replacement</span>
          <strong>{selected?.replacement_drug ?? "-"}</strong>
        </div>
      </div>
      <label className="field">
        <span>Confidence</span>
        <input
          type="number"
          min="0.001"
          max="0.999"
          step="0.001"
          value={confidence.toFixed(3)}
          onChange={(event) => onConfidence(Number(event.target.value))}
        />
      </label>
      <label className="field">
        <span>Rationale</span>
        <input value={rationale} onChange={(event) => onRationale(event.target.value)} />
      </label>
      <div className="button-row">
        <button onClick={onStep} disabled={!selected || disabled}>
          Submit Candidate
        </button>
        <button className="secondary" onClick={onOrchestrate} disabled={disabled}>
          Run Orchestrator
        </button>
      </div>
    </section>
  );
}

function ActionHistory({ items }: { items: Array<Record<string, unknown>> }) {
  return (
    <section className="panel panel-tall">
      <div className="panel-heading">
        <h3>Action History</h3>
        <span>{items.length}</span>
      </div>
      <div className="history-list">
        {items.map((item, index) => {
          const action = (item.action ?? {}) as Record<string, unknown>;
          return (
            <div className="history-item" key={`${index}-${String(item.step ?? index)}`}>
              <strong>
                Step {String(item.step ?? index)} - {String(action.action_type ?? "action")}
              </strong>
              <span>{String(action.candidate_id ?? "-")}</span>
            </div>
          );
        })}
        {items.length === 0 && <p className="muted">No actions yet.</p>}
      </div>
    </section>
  );
}

function EventLog({ lines }: { lines: string[] }) {
  return (
    <section className="panel panel-wide">
      <div className="panel-heading">
        <h3>Event Log</h3>
        <span>{lines.length}</span>
      </div>
      <div className="event-log">
        {lines.map((line, index) => (
          <div key={`${index}-${line}`}>{line}</div>
        ))}
        {lines.length === 0 && <p className="muted">Awaiting first reset.</p>}
      </div>
    </section>
  );
}

export default function PatientWorkbench() {
  const [catalog, setCatalog] = useState<EnvCatalog>(FALLBACK_CATALOG);
  const [taskId, setTaskId] = useState("budgeted_screening");
  const [difficulty, setDifficulty] = useState("medium");
  const [subEnvironment, setSubEnvironment] = useState("REGIMEN_RISK");
  const [observation, setObservation] = useState<EnvObservation | null>(null);
  const [selected, setSelected] = useState<CandidateAction | null>(null);
  const [decision, setDecision] = useState<Record<string, unknown> | null>(null);
  const [reward, setReward] = useState<number | null>(null);
  const [explanation, setExplanation] = useState<Record<string, unknown> | null>(null);
  const [evidence, setEvidence] = useState<unknown>(null);
  const [rewardBreakdown, setRewardBreakdown] = useState<Record<string, unknown> | null>(null);
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);
  const [confidence, setConfidence] = useState(0.75);
  const [rationale, setRationale] = useState("Selected from the interactive workbench.");
  const [events, setEvents] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchCatalog().then(setCatalog).catch(() => setCatalog(FALLBACK_CATALOG));
    fetchModelStatus().then(setModelStatus).catch(() => setModelStatus(null));
  }, []);

  const candidates = observation?.candidate_action_set ?? [];
  const history = observation?.action_history ?? [];

  const selectedPreset = useMemo(
    () => catalog.task_presets.find((item) => item.id === taskId),
    [catalog.task_presets, taskId],
  );

  const appendEvent = (message: string) => {
    setEvents((prev) => [`${new Date().toLocaleTimeString()}  ${message}`, ...prev].slice(0, 12));
  };

  const handleTaskChange = (nextTaskId: string) => {
    setTaskId(nextTaskId);
    const preset = catalog.task_presets.find((item) => item.id === nextTaskId);
    if (preset) {
      setDifficulty(preset.difficulty);
      setSubEnvironment(preset.sub_environment);
    }
  };

  const updateFromStep = async (payload: StepResponse | Record<string, unknown>, source: string) => {
    const nextObservation = payload.observation as EnvObservation | undefined;
    setObservation(nextObservation ?? null);
    setReward(toNumber(payload.reward));
    setDecision((payload.final_action as Record<string, unknown> | undefined) ?? null);
    setExplanation((payload.explanation as Record<string, unknown> | undefined) ?? null);
    setEvidence(payload.evidence);
    const info = (payload.info ?? {}) as Record<string, unknown>;
    const breakdown =
      (info.reward_breakdown as Record<string, unknown> | undefined) ??
      ((await fetchRewardBreakdown().catch(() => null)) as Record<string, unknown> | null);
    setRewardBreakdown(breakdown ?? null);
    setSelected(null);
    appendEvent(`${source} reward ${formatReward(payload.reward)}`);
  };

  const doReset = async () => {
    setLoading(true);
    setError(null);
    try {
      const options =
        selectedPreset && selectedPreset.id === taskId
          ? { task_id: selectedPreset.id }
          : { difficulty, sub_environment: subEnvironment };
      const obs = await resetEnv(options);
      setObservation(obs);
      setSelected(obs.candidate_action_set[0] ?? null);
      setDecision(null);
      setReward(null);
      setExplanation(null);
      setEvidence(null);
      setRewardBreakdown(null);
      appendEvent(`Reset ${taskLabel(taskId, catalog.task_presets)}`);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Reset failed";
      setError(message);
      appendEvent(message);
    } finally {
      setLoading(false);
    }
  };

  const runCandidateStep = async () => {
    if (!selected) return;
    setLoading(true);
    setError(null);
    try {
      const result = await stepCandidate({
        candidate_id: selected.candidate_id,
        confidence,
        rationale_brief: rationale,
      });
      await updateFromStep(result, selected.action_type.replace(/_/g, " "));
    } catch (err) {
      const message = err instanceof Error ? err.message : "Candidate step failed";
      setError(message);
      appendEvent(message);
    } finally {
      setLoading(false);
    }
  };

  const runStep = async () => {
    setLoading(true);
    setError(null);
    try {
      const out = await orchestrateStep();
      await updateFromStep(out, "Orchestrator");
      fetchModelStatus().then(setModelStatus).catch(() => undefined);
    } catch (err) {
      const message = err instanceof Error ? err.message : "Orchestrator failed";
      setError(message);
      appendEvent(message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="page workbench-page">
      <div className="workbench-header">
        <div>
          <h1>Patient Workbench</h1>
          <p className="muted">Interactive task selection, candidate stepping, and reward inspection.</p>
        </div>
        <div className="header-chips">
          <div className="range-chip">
            Reward {catalog.reward_range[0].toFixed(3)}-{catalog.reward_range[1].toFixed(3)}
          </div>
          <div className={`range-chip ${modelStatus?.active && modelStatus.enabled ? "model-live" : "model-idle"}`}>
            {modelStatus?.active && modelStatus.enabled
              ? `${modelStatus.preferred_artifact} ${modelStatus.run_id}`
              : "ranker fallback"}
          </div>
        </div>
      </div>

      <section className="panel control-strip">
        <label className="field">
          <span>Task</span>
          <select value={taskId} onChange={(event) => handleTaskChange(event.target.value)}>
            {catalog.task_presets.map((item) => (
              <option key={item.id} value={item.id}>
                {item.label}
              </option>
            ))}
            <option value="advanced">Advanced</option>
          </select>
        </label>
        <label className="field">
          <span>Difficulty</span>
          <select
            value={difficulty}
            onChange={(event) => {
              setTaskId("advanced");
              setDifficulty(event.target.value);
            }}
          >
            <option value="easy">easy</option>
            <option value="medium">medium</option>
            <option value="hard">hard</option>
          </select>
        </label>
        <label className="field field-wide">
          <span>Environment</span>
          <select
            value={subEnvironment}
            onChange={(event) => {
              setTaskId("advanced");
              setSubEnvironment(event.target.value);
            }}
          >
            {catalog.sub_environments.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </label>
        <button onClick={doReset} disabled={loading}>
          Reset Episode
        </button>
      </section>

      {error && <div className="error-banner">{error}</div>}

      <div className="workbench-grid">
        <EpisodeOverview observation={observation} reward={reward} taskId={taskId} presets={catalog.task_presets} />
        <ActionPreview
          selected={selected}
          confidence={confidence}
          rationale={rationale}
          onConfidence={setConfidence}
          onRationale={setRationale}
          onStep={runCandidateStep}
          onOrchestrate={runStep}
          disabled={loading || !observation}
        />
        <CandidateWorkbench candidates={candidates} selected={selected} onSelect={setSelected} />
        <RewardBars breakdown={rewardBreakdown} />
        <PatientSummaryCard summary={observation?.patient_summary ?? {}} />
        <MedicationTable meds={observation?.medication_table ?? []} />
        <RiskDeltaPanel data={observation?.burden_score_summary ?? {}} />
        <ConstraintWarnings warnings={observation?.warning_summary ?? []} />
        <DecisionPanel decision={decision} />
        <ExplanationPanel explanation={explanation} />
        <EvidenceDrawer evidence={evidence} />
        <ActionHistory items={history} />
        <EventLog lines={events} />
      </div>
    </section>
  );
}
