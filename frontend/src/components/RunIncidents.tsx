import { api, type ApiSettings } from "../api";
import { clock, ruleLabel, STATUS_LABEL } from "../format";
import { useInterval, useLoad } from "../hooks";
import type { AnalysisJob } from "../types";
import { jobIsActive } from "../format";

/** The violations found in one analysed video. Refreshes while the analysis is still running. */
export function RunIncidents({ job, settings }: { job: AnalysisJob; settings: ApiSettings }) {
  const found = useLoad(() => api.incidentsForRun(settings, job.id), [settings, job.id, job.status]);
  const active = jobIsActive(job);
  useInterval(found.reload, active ? 3000 : null);

  if (found.error && !found.data) return <p className="error" role="alert">{found.error.message}</p>;
  if (!found.data) return <p className="muted">Loading violations</p>;
  const items = found.data.items;
  return (
    <section className="run" aria-label={`Violations in ${job.original_name}`}>
      <h3>Violations in this video</h3>
      {items.length === 0 ? (
        <p className="muted">
          {active
            ? "None yet. A violation is raised only after it has lasted long enough, so the list fills as the video plays."
            : "No violations were found. Nobody was seen without a helmet or vest for long enough to raise one."}
        </p>
      ) : (
        <ul className="run__list">
          {items.map((i) => (
            <li key={i.id}>
              <a href={`#/incidents/${i.id}`}>
                <strong>{ruleLabel(i.rule_id)}</strong> - person {i.track_id}, from {clock(i.started_s)}
              </a>
              <span className="muted small"> {STATUS_LABEL[i.status]}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
