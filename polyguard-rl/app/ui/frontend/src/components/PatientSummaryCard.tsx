export default function PatientSummaryCard({ summary }: { summary: Record<string, unknown> }) {
  return (
    <section className="panel">
      <h3>Patient Summary</h3>
      <pre>{JSON.stringify(summary, null, 2)}</pre>
    </section>
  );
}
