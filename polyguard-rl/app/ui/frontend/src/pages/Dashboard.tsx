import { useEffect, useState } from "react";
import TrainingCharts from "../components/TrainingCharts";
import { fetchBaselines, fetchTrainingMetrics } from "../lib/api";

export default function Dashboard() {
  const [metrics, setMetrics] = useState<Record<string, unknown>>({});
  const [baselines, setBaselines] = useState<Record<string, unknown>>({});

  useEffect(() => {
    fetchTrainingMetrics().then(setMetrics).catch(() => setMetrics({ status: "metrics unavailable" }));
    fetchBaselines().then(setBaselines).catch(() => setBaselines({ status: "baseline unavailable" }));
  }, []);

  return (
    <section className="page">
      <h1>Dashboard</h1>
      <p className="muted">
        Curriculum stage, safety reward profile, and baseline comparison in one view.
      </p>
      <TrainingCharts metrics={metrics} />
      <section className="panel">
        <h3>Baseline vs Policy</h3>
        <pre>{JSON.stringify(baselines, null, 2)}</pre>
      </section>
    </section>
  );
}
