export default function EvidenceDrawer({ evidence }: { evidence: unknown }) {
  return (
    <section className="panel">
      <h3>Evidence</h3>
      <pre>{JSON.stringify(evidence, null, 2)}</pre>
    </section>
  );
}
