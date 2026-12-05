import { useCallback } from "react";
import { api, type ApiSettings } from "../api";
import { jobIsActive } from "../format";
import { useInterval, useLoad } from "../hooks";
import { JobCard } from "./JobCard";
import { RunIncidents } from "./RunIncidents";
import { UploadForm } from "./UploadForm";

const POLL_MS = 1500;

export function AnalyzePage({ settings, jobId, onIncidentsChanged }: { settings: ApiSettings; jobId: string | null; onIncidentsChanged: () => void }) {
  const model = useLoad(() => api.modelInfo(settings), [settings]);
  const jobs = useLoad(() => api.listAnalyses(settings, 20), [settings]);
  const anyActive = (jobs.data?.items ?? []).some(jobIsActive);

  const refresh = useCallback(() => {
    jobs.reload();
    onIncidentsChanged();
  }, [jobs, onIncidentsChanged]);
  useInterval(refresh, anyActive ? POLL_MS : null);

  if (model.error && !model.data) {
    return <div className="detail" role="alert"><h2>Check a video</h2><p>{model.error.message}</p></div>;
  }
  if (!model.data) return <div className="detail"><p className="muted">Loading</p></div>;

  if (!model.data.enabled) {
    return (
      <div className="detail">
        <h2>Check a video</h2>
        <p className="lead">Video analysis is switched off on this server.</p>
        <p>
          The server needs to know which detection model to use. Stop it, set <code>VG_WEIGHTS</code> to the model file, then start it again:
        </p>
        <pre className="code">{"$env:VG_WEIGHTS = \"runs/n_core_imgsz960/weights/best.pt\"\npython -m uvicorn backend.main:create_app --factory --port 8000"}</pre>
        <p className="muted small">Incidents that are already stored can still be reviewed.</p>
      </div>
    );
  }

  const items = jobs.data?.items ?? [];
  const selected = items.find((j) => j.id === jobId) ?? null;
  return (
    <div className="detail">
      <h2>Check a video</h2>
      <p className="muted">
        {model.data.weights_name ? (
          <>Model <strong>{model.data.weights_name}</strong> at {model.data.imgsz} px, on {model.data.device}.</>
        ) : (
          "A detection model is ready."
        )}{" "}
        One video is analysed at a time; the next waits its turn.
      </p>
      <p className="muted">
        Choose a clip and press Analyse video. The system looks at it frame by frame and lists every person it saw
        without a helmet or vest. Longer or higher-resolution videos take longer. Open a result to see the pictures.
      </p>
      <UploadForm
        settings={settings}
        model={model.data}
        onCreated={(job) => {
          window.location.hash = `#/analyze/${job.id}`;
          refresh();
        }}
      />

      <h3>Recent analyses</h3>
      {jobs.error && !jobs.data && <p className="error" role="alert">{jobs.error.message}</p>}
      {jobs.data && items.length === 0 && <p className="muted">No videos have been checked yet. Choose one above to start.</p>}
      <ul className="jobs">
        {items.map((job) => (
          <JobCard key={job.id} job={job} settings={settings} selected={job.id === jobId} onChanged={refresh}>
            {job.id === jobId && <RunIncidents job={job} settings={settings} />}
          </JobCard>
        ))}
      </ul>
      {jobId && !selected && jobs.data && <p className="muted">That analysis is not in the recent list.</p>}
    </div>
  );
}