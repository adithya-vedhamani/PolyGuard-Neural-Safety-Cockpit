export default function RiskDeltaPanel({ data }: { data: Record<string, unknown> }) {
  return (
    <section className="panel">
      <h3>Risk Delta</h3>
      <pre>{JSON.stringify(data, null, 2)}</pre>
    </section>
  );
}
