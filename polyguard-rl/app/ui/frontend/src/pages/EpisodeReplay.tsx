import { useEffect, useState } from "react";
import EpisodeTrace from "../components/EpisodeTrace";
import { fetchTrace } from "../lib/api";

export default function EpisodeReplay() {
  const [trace, setTrace] = useState<Array<Record<string, unknown>>>([]);

  useEffect(() => {
    fetchTrace().then(setTrace).catch(() => setTrace([]));
  }, []);

  return (
    <section className="page">
      <h1>Episode Replay</h1>
      <EpisodeTrace trace={trace} />
    </section>
  );
}
