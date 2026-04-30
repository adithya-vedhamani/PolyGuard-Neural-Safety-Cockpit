import { useEffect, useState } from "react";
import { fetchLegalActions, fetchRewardBreakdown, fetchUncertainty } from "../lib/api";

export default function SafetyInspector() {
  const [breakdown, setBreakdown] = useState<Record<string, unknown>>({});
  const [legalActions, setLegalActions] = useState<Array<Record<string, unknown>>>([]);
  const [uncertainty, setUncertainty] = useState<Record<string, unknown>>({});

  useEffect(() => {
    fetchRewardBreakdown().then(setBreakdown).catch(() => setBreakdown({}));
    fetchLegalActions().then(setLegalActions).catch(() => setLegalActions([]));
    fetchUncertainty().then(setUncertainty).catch(() => setUncertainty({}));
  }, []);

  return (
    <section className="page">
      <h1>Safety Inspector</h1>
      <p className="muted">
        Review legality checks, critic veto reasoning, anti-cheat triggers, and uncertainty-linked abstention behavior.
      </p>
      <section className="panel">
        <h3>Latest Reward Safety Columns</h3>
        <pre>{JSON.stringify(breakdown, null, 2)}</pre>
      </section>
      <section className="panel">
        <h3>Legal Action Surface</h3>
        <pre>{JSON.stringify(legalActions, null, 2)}</pre>
      </section>
      <section className="panel">
        <h3>Uncertainty</h3>
        <pre>{JSON.stringify(uncertainty, null, 2)}</pre>
      </section>
    </section>
  );
}
