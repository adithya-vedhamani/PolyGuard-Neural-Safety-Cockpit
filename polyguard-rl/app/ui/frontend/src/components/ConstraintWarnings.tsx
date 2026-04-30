export default function ConstraintWarnings({ warnings }: { warnings: string[] }) {
  return (
    <section className="panel">
      <h3>Constraint Warnings</h3>
      <ul className="list">
        {warnings.map((w, idx) => (
          <li key={idx}>{w}</li>
        ))}
      </ul>
    </section>
  );
}
