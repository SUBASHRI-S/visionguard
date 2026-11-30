import { useEffect, useRef } from "react";
import { api, type ApiSettings } from "../api";
import { clock, reasonText, ruleLabel, STATUS_LABEL } from "../format";
import { useInterval, useLoad } from "../hooks";
import type { AnalysisJob } from "../types";
import { jobIsActive } from "../format";

/** The violations found in one analysed video. Refreshes while the analysis is still running. */
export function RunIncidents({ job, settings }: { job: AnalysisJob; settings: ApiSettings }) {
  const found = useLoad(() => api.incidentsForRun(settings, job.id), [settings, job.id, job.status]);
  const active = jobIsActive(job);
  const top = useRef<HTMLElement>(null);
  useEffect(() => {
    top.current?.scrollIntoView?.({ block: "nearest", behavior: "smooth" }); // jsdom has no scrollIntoView
  }, [job.id]);
  useInterval(found.reload, active ? 3000 : null);

  if (found.error && !found.data) return <p className="error" role="alert">{found.error.message}</p>;
  if (!found.data) return <p className="muted">Loading violations</p>;
  const items = found.data.items;
  return (
    <section className="run" ref={top} aria-label={`Violations in ${job.original_name}`}>
      <h3>Violations in this video</h3>
      {items.length === 0 ? (
        <p className="muted">
          {active
            ? "None yet. A violation is raised only after it has lasted long enough, so the list fills as the video plays."
            : "No violations were raised. A violation needs someone to be seen clearly without a helmet or vest for several seconds."}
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
      {!active && <CoverageDetails job={job} />}
    </section>
  );
}

function CoverageDetails({ job }: { job: AnalysisJob }) {
  const c = job.summary?.coverage;
  if (!c || c.people === 0) return null;
  const reasons = Object.entries(c.reasons).sort((a, b) => b[1] - a[1]);
  return (
    <div className="coverage">
      <h4>What could be checked</h4>
      <p>
        {c.people_judged} of {c.people} people were close and clear enough to be judged for a helmet at least once.
        {c.people_unjudged > 0 && ` ${c.people_unjudged} never were.`}
      </p>
      <p className="muted small">
        Helmet answers across all frames: {c.helmet.yes} wearing, {c.helmet.no} not wearing, {c.helmet.unknown} could not tell.
        Vest: {c.vest.yes} wearing, {c.vest.no} not wearing, {c.vest.unknown} could not tell.
      </p>
      {reasons.length > 0 && (
        <ul className="muted small">
          {reasons.map(([reason, n]) => (
            <li key={reason}>{n} person-frames could not be judged: {reasonText(reason)}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
