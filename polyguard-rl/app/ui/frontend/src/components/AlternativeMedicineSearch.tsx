import { useCallback, useEffect, useState } from "react";
import { API_BASE } from "../lib/constants";

type Suggestion = {
  display_name: string;
  generic_names?: string[];
  brand_names?: string[];
  routes?: string[];
  adverse_reactions_snippet?: string | null;
  label_link?: string | null;
  source_detail?: string;
};

type AlternativesResponse = {
  focus_drug: string;
  therapeutic_class: string | null;
  therapeutic_class_field?: string | null;
  suggestions: Suggestion[];
  source: string;
  disclaimer: string;
  errors: string[];
};

type Props = {
  regimenDrugNames: string[];
};

export default function AlternativeMedicineSearch({ regimenDrugNames }: Props) {
  const [query, setQuery] = useState("");
  /** Which row in the current episode regimen drives the FDA "focus" drug (not always the first). */
  const [regimenFocusIndex, setRegimenFocusIndex] = useState(0);
  /** False after user types in the box; true when select/load sets query so regimen row wins on submit. */
  const [focusFromRegimenSelect, setFocusFromRegimenSelect] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AlternativesResponse | null>(null);

  useEffect(() => {
    if (regimenDrugNames.length === 0) {
      setRegimenFocusIndex(0);
      return;
    }
    setRegimenFocusIndex((prev) => (prev >= regimenDrugNames.length ? 0 : prev));
  }, [regimenDrugNames]);

  const runSearch = useCallback(
    async (queryDrug: string | undefined, regimen: string[]) => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(`${API_BASE}/tools/medication_alternatives`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query_drug: queryDrug?.trim() || null,
            regimen_drugs: regimen,
            max_suggestions: 7,
          }),
        });
        if (!res.ok) {
          const t = await res.text();
          throw new Error(t.slice(0, 200) || `HTTP ${res.status}`);
        }
        setResult((await res.json()) as AlternativesResponse);
      } catch (e) {
        setResult(null);
        setError(e instanceof Error ? e.message : "Request failed");
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  const safeRegimenIndex =
    regimenDrugNames.length > 0
      ? Math.min(Math.max(regimenFocusIndex, 0), regimenDrugNames.length - 1)
      : 0;

  /** Never send null focus when a regimen exists — avoids API defaulting to regimen[0] (always benzo if first). */
  const resolvedFocusDrug = (): string | undefined => {
    const typed = query.trim();
    const fromList = regimenDrugNames[safeRegimenIndex]?.trim() ?? "";
    if (focusFromRegimenSelect && regimenDrugNames.length > 0) {
      return fromList || typed || undefined;
    }
    return typed || fromList || undefined;
  };

  const onSubmit = () => {
    void runSearch(resolvedFocusDrug(), regimenDrugNames);
  };

  const onLoadRegimen = () => {
    const names = regimenDrugNames.length ? regimenDrugNames : [];
    if (!names.length) {
      setError("Reset an episode first so the regimen list is available.");
      return;
    }
    const idx = Math.min(Math.max(regimenFocusIndex, 0), names.length - 1);
    const focus = names[idx] ?? "";
    setRegimenFocusIndex(idx);
    setQuery(focus);
    setFocusFromRegimenSelect(true);
    void runSearch(focus, names);
  };

  const onRegimenSelectChange = (index: number) => {
    setRegimenFocusIndex(index);
    const name = regimenDrugNames[index]?.trim() ?? "";
    setQuery(name);
    setFocusFromRegimenSelect(true);
  };

  return (
    <section
      className="panel-surface alt-med-tool panel-wide"
      aria-label="FDA alternatives: openFDA class neighbors"
    >
      <div className="panel-heading">
        <h2>FDA alternatives</h2>
        <span>Tool</span>
      </div>
      {regimenDrugNames.length > 0 ? (
        <label className="field alt-med-tool-regimen-select">
          <span>Focus drug from current regimen</span>
          <select
            aria-label="Select regimen drug for alternatives search"
            value={safeRegimenIndex}
            onChange={(e) => onRegimenSelectChange(Number(e.target.value))}
          >
            {regimenDrugNames.map((name, i) => (
              <option key={`${name}-${i}`} value={i}>
                {name}
              </option>
            ))}
          </select>
        </label>
      ) : null}
      <div className="alt-med-tool-row">
        <label className="field alt-med-tool-field">
          <span>Drug name (focus)</span>
          <input
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setFocusFromRegimenSelect(false);
            }}
            placeholder="e.g. diazepam, ibuprofen, benzodiazepine (or simulator token like benzodiazepine_like)"
            autoComplete="off"
          />
        </label>
        <div className="alt-med-tool-actions">
          <button type="button" className="secondary" onClick={onLoadRegimen} disabled={loading}>
            Load from episode
          </button>
          <button type="button" onClick={onSubmit} disabled={loading}>
            {loading ? "Searching…" : "Suggest alternatives"}
          </button>
        </div>
      </div>
      <p className="muted small-print alt-med-tool-hint">
        Pick a regimen row, then search. Up to 7 results — scroll the list below.
      </p>
      {error && <div className="error-banner">{error}</div>}
      {result && (
        <div className="alt-med-tool-results">
          {result.errors?.length ? (
            <ul className="alt-med-tool-errors">
              {result.errors.map((msg) => (
                <li key={msg}>{msg}</li>
              ))}
            </ul>
          ) : null}
          <p className="muted">
            <strong>Focus:</strong> {result.focus_drug || "—"} · <strong>Class:</strong>{" "}
            {result.therapeutic_class ?? "—"}{" "}
            {result.therapeutic_class_field ? <span>({result.therapeutic_class_field})</span> : null} ·{" "}
            <strong>Source:</strong> {result.source}
          </p>
          <div className="alt-med-suggestions-scroll" role="region" aria-label="FDA alternative suggestions, scrollable">
            <ul className="alt-med-suggestion-list">
            {result.suggestions?.length ? (
              result.suggestions.map((s, idx) => (
                <li key={`${s.display_name}-${idx}`} className="alt-med-suggestion">
                  <div>
                    <strong>{s.display_name}</strong>
                    <span className="muted"> · {s.source_detail ?? "openfda"}</span>
                  </div>
                  {s.routes?.length ? (
                    <div className="muted small-print">Route: {s.routes.join(", ")}</div>
                  ) : null}
                  {s.generic_names?.length ? (
                    <div className="muted small-print">Generic: {s.generic_names.join(", ")}</div>
                  ) : null}
                  {s.adverse_reactions_snippet ? (
                    <div className="alt-med-ar">ADR label excerpt: {s.adverse_reactions_snippet}</div>
                  ) : null}
                  {s.label_link ? (
                    <a className="alt-med-link" href={s.label_link} target="_blank" rel="noreferrer">
                      DailyMed / label
                    </a>
                  ) : null}
                </li>
              ))
            ) : (
              <li className="muted">No suggestions yet — try another spelling or load from episode.</li>
            )}
            </ul>
          </div>
        </div>
      )}
    </section>
  );
}
