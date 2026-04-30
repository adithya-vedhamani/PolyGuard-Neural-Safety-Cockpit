export default function Home() {
  return (
    <section className="page">
      <h1>Clinical Command Workbench</h1>
      <p>
        POLYGUARD-OPENENV combines constrained RL, safety critic veto, evidence retrieval, and replay-ready audit
        traces for polypharmacy optimization.
      </p>
      <div className="hero-line" />
      <p className="muted">
        Start from Dashboard or PatientWorkbench to run episodes and inspect decisions.
      </p>
    </section>
  );
}
