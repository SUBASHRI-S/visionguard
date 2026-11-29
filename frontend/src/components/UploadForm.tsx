import { useRef, useState } from "react";
import { ApiError, uploadAnalysis, type ApiSettings } from "../api";
import { fileProblem, formatBytes, percent } from "../format";
import type { AnalysisJob, AnalysisOptions, ModelInfo } from "../types";

interface Props {
  settings: ApiSettings;
  model: ModelInfo;
  onCreated: (job: AnalysisJob) => void;
}

const DEFAULTS = { stride: "1", open: "3", close: "2", memory: "5" };

/** Reads one number field; returns an error sentence if it is outside the range the API accepts. */
function numberIn(label: string, text: string, min: number, max: number, integer = false): { value: number } | { error: string } {
  const value = Number(text);
  if (text.trim() === "" || Number.isNaN(value) || (integer && !Number.isInteger(value))) {
    return { error: `${label} must be ${integer ? "a whole number" : "a number"}.` };
  }
  if (value < min || value > max) return { error: `${label} must be between ${min} and ${max}.` };
  return { value };
}

export function UploadForm({ settings, model, onCreated }: Props) {
  const [file, setFile] = useState<File | null>(null);
  const [camera, setCamera] = useState("");
  const [stride, setStride] = useState(DEFAULTS.stride);
  const [openAfter, setOpenAfter] = useState(DEFAULTS.open);
  const [closeAfter, setCloseAfter] = useState(DEFAULTS.close);
  const [memory, setMemory] = useState(DEFAULTS.memory);
  const [error, setError] = useState<string | null>(null);
  const [sent, setSent] = useState<number | null>(null);
  const [dragging, setDragging] = useState(false);
  const abort = useRef<AbortController | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const uploading = sent !== null;

  function choose(next: File | undefined) {
    if (!next) return;
    const problem = fileProblem(next, model);
    setError(problem);
    setFile(problem ? null : next);
    if (!problem) setCamera((c) => c || next.name.replace(/\.[^.]+$/, "").slice(0, 120));
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!file || uploading) return;
    const checks = [
      numberIn("Check every nth frame", stride, 1, 10, true),
      numberIn("Raise a violation after", openAfter, 0.5, 60),
      numberIn("End a violation after", closeAfter, 0.5, 60),
      numberIn("Remember equipment for", memory, 0, 30),
    ];
    const bad = checks.find((c): c is { error: string } => "error" in c);
    if (bad) return setError(bad.error);
    if (!camera.trim()) return setError("Give the camera a name so the incidents can be told apart.");
    const [s, o, c, m] = checks.map((x) => (x as { value: number }).value);
    const options: AnalysisOptions = { camera_id: camera.trim(), stride: s, open_after_seconds: o, close_after_seconds: c, memory_seconds: m };

    setError(null);
    setSent(0);
    abort.current = new AbortController();
    try {
      const job = await uploadAnalysis(settings, file, options, setSent, abort.current.signal);
      setFile(null);
      setCamera("");
      if (input.current) input.current.value = "";
      onCreated(job);
    } catch (e) {
      if (!(e instanceof ApiError && e.kind === "aborted")) setError(e instanceof ApiError ? e.message : "The upload failed.");
    } finally {
      setSent(null);
      abort.current = null;
    }
  }

  return (
    <form className="upload" onSubmit={submit} aria-label="Analyse a video">
      <div
        className={`drop${dragging ? " drop--over" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          choose(e.dataTransfer.files[0]);
        }}
      >
        <p className="drop__text">
          {file ? <><strong>{file.name}</strong> ({formatBytes(file.size)})</> : "Drop a video here, or"}
        </p>
        <label className="btn btn--quiet drop__pick">
          {file ? "Choose a different video" : "Choose a video"}
          <input
            ref={input}
            type="file"
            accept={(model.allowed_extensions ?? []).join(",") || "video/*"}
            disabled={uploading}
            onChange={(e) => choose(e.target.files?.[0])}
          />
        </label>
        <p className="hint">
          {model.max_upload_mb && model.max_video_seconds
            ? `Up to ${model.max_upload_mb} MB and ${Math.max(1, Math.round(model.max_video_seconds / 60))} minutes. `
            : ""}
          The original video is deleted from the server once it has been analysed.
        </p>
      </div>

      <div className="field">
        <label htmlFor="camera">Camera name</label>
        <input id="camera" value={camera} maxLength={120} onChange={(e) => setCamera(e.target.value)} disabled={uploading} />
      </div>

      <details className="advanced">
        <summary>Timing settings</summary>
        <div className="grid">
          <div className="field">
            <label htmlFor="stride">Check every nth frame</label>
            <input id="stride" inputMode="numeric" value={stride} onChange={(e) => setStride(e.target.value)} disabled={uploading} />
            <p className="hint">1 checks every frame. Higher is faster but can miss short events.</p>
          </div>
          <div className="field">
            <label htmlFor="open">Raise a violation after (seconds)</label>
            <input id="open" inputMode="decimal" value={openAfter} onChange={(e) => setOpenAfter(e.target.value)} disabled={uploading} />
            <p className="hint">How long someone must be seen without equipment.</p>
          </div>
          <div className="field">
            <label htmlFor="close">End a violation after (seconds)</label>
            <input id="close" inputMode="decimal" value={closeAfter} onChange={(e) => setCloseAfter(e.target.value)} disabled={uploading} />
            <p className="hint">How long the person must be clear before it ends.</p>
          </div>
          <div className="field">
            <label htmlFor="memory">Remember equipment for (seconds)</label>
            <input id="memory" inputMode="decimal" value={memory} onChange={(e) => setMemory(e.target.value)} disabled={uploading} />
            <p className="hint">Stops a briefly missed helmet or vest from counting. 0 turns it off.</p>
          </div>
        </div>
      </details>

      {error && <p className="error" role="alert">{error}</p>}

      <div className="upload__actions">
        <button type="submit" className="btn" disabled={!file || uploading}>
          {uploading ? "Uploading" : "Analyse video"}
        </button>
        {uploading && (
          <>
            <progress value={sent ?? 0} max={1} aria-label="Upload progress" />
            <span className="muted small">{percent(sent)}</span>
            <button type="button" className="btn btn--quiet" onClick={() => abort.current?.abort()}>Stop upload</button>
          </>
        )}
      </div>
    </form>
  );
}
