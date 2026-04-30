import { useEffect, useState } from "react";
import { fetchBaselines } from "../lib/api";

export default function PolicyCompare() {
  const [baseline, setBaseline] = useState<Record<string, unknown>>({});

  useEffect(() => {
    fetchBaselines().then(setBaseline).catch(() => setBaseline({ error: "unable to load baselines" }));
  }, []);

  return (
    <section className="page">
      <h1>Policy Compare</h1>
      <p className="muted">Compare constrained candidate-selection baselines against policy behavior.</p>
      <section className="panel">
        <h3>Baseline Comparison</h3>
        <pre>{JSON.stringify(baseline, null, 2)}</pre>
      </section>
    </section>
  );
}
