export default function DecisionPanel({ decision }: { decision: Record<string, unknown> | null }) {
  return (
    <section className="panel">
      <h3>Decision</h3>
      <pre>{JSON.stringify(decision, null, 2)}</pre>
    </section>
  );
}
