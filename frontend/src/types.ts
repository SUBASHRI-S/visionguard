export type Status = "open" | "acknowledged" | "resolved" | "false_positive";

export type CameraSource = string | null;

export interface CameraOut {
  id: string;
  name: string;
  enabled: boolean;
  source: CameraSource;
  work_area: any[] | null;
  zones: any[];
  safety_config: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface IncidentSummary {
  id: number;
  run_id: string;
  camera_id: string;
  rule_id: string;
  track_id: number;
  episode: number;
  severity: string;
  tier: string | null;
  status: Status;
  active: boolean;
  started_s: number;
  opened_s: number | null;
  last_violation_s: number | null;
  ended_s: number | null;
  end_reason: string | null;
  violating_frames: number;
  uncertain_frames: number;
  created_at: string;
  updated_at: string;
  continues_incident_id?: number | null;
  continued_by_incident_id?: number | null;
}

export interface HistoryEntry {
  kind: string;
  from_status: string | null;
  to_status: string | null;
  actor: string;
  note: string;
  at: string;
}

export interface EvidenceLink {
  kind: string;
  url: string;
}

export interface IncidentDetail extends IncidentSummary {
  details: Record<string, unknown>;
  history: HistoryEntry[];
  evidence: EvidenceLink[];
  /** ID of the incident this one continues (for duplicate tracking). */
  continues_incident_id?: number | null;
  /** ID of the incident that continues this one. */
  continued_by_incident_id?: number | null;
}

export interface IncidentPage {
  items: IncidentSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface Stats {
  total: number;
  active: number;
  by_rule: Record<string, number>;
  by_status: Record<string, number>;
  by_severity: Record<string, number>;
  by_camera: Record<string, number>;
  by_day: Record<string, number>;
}

export interface Filters {
  status: Status | "";
  rule_id: string;
  camera_id: string;
  active: "" | "true" | "false";
}

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

export interface AnalysisSummary {
  frames_processed: number;
  source_frames: number;
  fps: number;
  frame_size: [number, number];
  wall_seconds: number;
  incidents: number;
  tracks: number;
  timing_ms: Record<string, number>;
  /** How much could actually be judged; absent on analyses made before this was recorded. */
  coverage?: Coverage | null;
}

export interface Coverage {
  people: number;
  people_judged: number;
  people_unjudged: number;
  helmet: { yes: number; no: number; unknown: number };
  vest: { yes: number; no: number; unknown: number };
  reasons: Record<string, number>;
}

export interface AnalysisJob {
  id: string;
  original_name: string;
  camera_id: string;
  status: JobStatus;
  progress: number | null;
  frames_done: number;
  frames_total: number;
  error: string | null;
  options: {
    stride?: number;
    max_seconds?: number | null;
    open_after_seconds?: number;
    close_after_seconds?: number;
    memory_seconds?: number;
    zones: number;
    work_area: boolean;
  };
  summary: AnalysisSummary | null;
  cancel_requested: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  incidents_url: string;
  video_url: string | null;
}

export interface AnalysisPage {
  items: AnalysisJob[];
  total: number;
  limit: number;
  offset: number;
}

export interface ModelInfo {
  enabled: boolean;
  weights_name?: string | null;
  weights_sha256?: string | null;
  imgsz?: number | null;
  conf?: number | null;
  device?: string | null;
  classes?: string[] | null;
  max_upload_mb?: number | null;
  max_video_seconds?: number | null;
  allowed_extensions?: string[] | null;
}

/** What the person can choose when starting an analysis. */
export interface AnalysisOptions {
  camera_id: string;
  stride: number;
  open_after_seconds: number;
  close_after_seconds: number;
  memory_seconds: number;
}