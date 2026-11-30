import { useState, type ReactNode } from "react";
import { api, ApiError, type ApiSettings } from "../api";
import { coverageWarning, JOB_LABEL, jobIsActive, percent, resultSentence, when } from "../format";
import type { AnalysisJob } from "../types";

interface Props {
  job: AnalysisJob;
  settings: ApiSettings;
  selected: boolean;
  onChanged: () => void;
  children?: ReactNode;
}

export function JobCard({ job, settings, selected, onChanged, children }: Props) {
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const active = jobIsActive(job);

  async function cancel() {
    setBusy(true);
    setError(null);
    try {
      await api.cancelAnalysis(settings, job.id);
      onChanged();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not stop it.");
    } finally {
      setBusy(false);
    }
  }

  async function download() {
    if (!job.video_url) return;
    setBusy(true);
    setError(null);
    try {
      const blob = await api.videoBlob(settings, job.video_url);
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = `${job.camera_id}-annotated.mp4`;
      link.click();
      URL.revokeObjectURL(link.href);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not download the video.");
    } finally {
      setBusy(false);
    }
  }

  const label = job.status === "running" && job.cancel_requested ? "Stopping" : JOB_LABEL[job.status];
  return (
    <li className={`job job--${job.status}${selected ? " job--selected" : ""}`}>
      <div className="job__head">
        <a className="job__title" href={`#/analyze/${job.id}`} aria-current={selected ? "page" : undefined}>{job.original_name}</a>
        <span className={`badge badge--${job.status}`}>{label}</span>
      </div>
      <p className="muted small job__meta">
        Camera {job.camera_id} - started {when(job.created_at)}
      </p>

      {active && (
        <div className="job__progress">
          <progress
            value={job.progress ?? undefined}
            max={1}
            aria-label={`Progress for ${job.original_name}`}
          />
          <span className="small">
            {job.status === "queued"
              ? "Waiting for the analysis in front of it to finish."
              : job.progress === null
                ? "Starting"
                : `${percent(job.progress)} - frame ${job.frames_done} of ${job.frames_total}`}
          </span>
        </div>
      )}
      {job.status === "succeeded" && <p className="job__result">{resultSentence(job)}</p>}
      {job.status === "succeeded" && coverageWarning(job) && <p className="job__warning" role="note">{coverageWarning(job)}</p>}
      {(job.status === "failed" || job.status === "cancelled") && job.error && <p className="muted">{job.error}</p>}
      {job.status === "cancelled" && job.frames_done > 0 && (
        <p className="muted small">Violations found before it stopped are kept in the list.</p>
      )}
      {error && <p className="error" role="alert">{error}</p>}

      <div className="job__actions">
        {job.status !== "queued" && job.status !== "failed" && (
          <a className="btn btn--quiet" href={selected ? "#/analyze" : `#/analyze/${job.id}`} aria-expanded={selected}>
            {selected ? "Hide violations" : "See violations"}
          </a>
        )}
        {job.video_url && (
          <button type="button" className="btn btn--quiet" onClick={download} disabled={busy}>Download annotated video</button>
        )}
        {active && (
          <button type="button" className="btn btn--quiet" onClick={cancel} disabled={busy || job.cancel_requested}>
            {job.cancel_requested ? "Stopping" : "Cancel analysis"}
          </button>
        )}
      </div>
      {children}
    </li>
  );
}
