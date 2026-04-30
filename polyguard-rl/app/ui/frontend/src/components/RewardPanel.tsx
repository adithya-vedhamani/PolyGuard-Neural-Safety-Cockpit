export default function RewardPanel({ reward }: { reward: number | null }) {
  return (
    <section className="panel">
      <h3>Reward</h3>
      <p className="kpi">{reward ?? "-"}</p>
    </section>
  );
}
