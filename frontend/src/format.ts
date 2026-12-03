import transitions from "./statusTransitions.json";
import type { AnalysisJob, IncidentSummary, JobStatus, ModelInfo, Status } from "./types";

/** What a reviewer can do next from each state. The API checks the same table (see the contract test). */
export const NEXT_STATUSES = transitions as Record<Status, Status[]>;

export const STATUS_LABEL: Record<Status, string> = {
  open: "Needs review",
  acknowledged: "Acknowledged",
  resolved: "Resolved",
  false_positive: "False alarm",
};

/** The button for each change names the action; the toast afterwards names the result. */
export const ACTION_LABEL: Record<Status, string> = {
  open: "Reopen",
  acknowledged: "Acknowledge",
  resolved: "Mark resolved",
  false_positive: "Mark as false alarm",
};

export const RULE_LABEL: Record<string, string> = {
  no_helmet: "No helmet",
  no_vest: "No vest",
  zone_intrusion: "Restricted zone",
  forklift_proximity: "Close to forklift",
};

export const END_REASON_LABEL: Record<string, string> = {
  cleared: "violation stopped",
  track_lost: "person left the view",
  stream_end: "video ended",
};

export function ruleLabel(rule: string): string {
  return RULE_LABEL[rule] ?? rule;
}

/** Video seconds as m:ss.s, e.g. 7.4 -> "0:07.4". */
export function clock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return "-";
  const total = Math.max(0, seconds);
  const minutes = Math.floor(total / 60);
  const rest = total - minutes * 60;
  return `${minutes}:${rest.toFixed(1).padStart(4, "0")}`;
}

export function duration(seconds: number): string {
  return seconds < 60 ? `${seconds.toFixed(1)} s` : `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s`;
}

export function when(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

/** How long the violation lasted, in video seconds (to the last violation, not to when we gave up waiting). */
export function violationSpan(i: Pick<IncidentSummary, "started_s" | "last_violation_s" | "ended_s" | "opened_s">): number | null {
  const end = i.last_violation_s ?? i.ended_s ?? i.opened_s;
  return end === null ? null : Math.max(0, end - i.started_s);
}

export function queueSentence(active: number, needsReview: number): string {
  const now = active === 0 ? "No violations happening now." : active === 1 ? "1 violation happening now." : `${active} violations happening now.`;
  const waiting = needsReview === 0 ? "Nothing is waiting for review." : needsReview === 1 ? "1 incident is waiting for review." : `${needsReview} incidents are waiting for review.`;
  return `${now} ${waiting}`;
}

export const JOB_LABEL: Record<JobStatus, string> = {
  queued: "Waiting",
  running: "Analysing",
  succeeded: "Done",
  failed: "Failed",
  cancelled: "Cancelled",
};

export function jobIsActive(job: Pick<AnalysisJob, "status">): boolean {
  return job.status === "queued" || job.status === "running";
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** Why this file cannot be uploaded, or null if it looks fine. The API checks again; this saves a wasted upload. */
export function fileProblem(file: { name: string; size: number }, model: ModelInfo): string | null {
  const allowed = model.allowed_extensions ?? [];
  const dot = file.name.lastIndexOf(".");
  const extension = dot >= 0 ? file.name.slice(dot).toLowerCase() : "";
  if (allowed.length > 0 && !allowed.includes(extension)) return `Use a video file (${allowed.join(", ")}).`;
  if (file.size === 0) return "That file is empty.";
  const limit = (model.max_upload_mb ?? 0) * 1024 * 1024;
  if (limit > 0 && file.size > limit) return `That file is ${formatBytes(file.size)}. The limit is ${model.max_upload_mb} MB.`;
  return null;
}

export function percent(progress: number | null): string {
  return progress === null ? "" : `${Math.round(progress * 100)}%`;
}

/** One sentence about a finished analysis. */
export function resultSentence(job: AnalysisJob): string {
  const s = job.summary;
  if (!s) return "";
  const incidents = s.incidents === 0 ? "No violations found" : s.incidents === 1 ? "1 violation found" : `${s.incidents} violations found`;
  const people = s.tracks === 1 ? "1 person followed" : `${s.tracks} people followed`;
  const rate = s.wall_seconds > 0 ? ` (${(s.frames_processed / s.wall_seconds).toFixed(1)} frames per second)` : "";
  return `${incidents}, ${people}. ${s.frames_processed} frames analysed in ${duration(s.wall_seconds)}${rate}.`;
}

const REASON_TEXT: Record<string, string> = {
  "person too small to judge": "too small in the picture",
  "person confidence too low": "not clearly detected as a person",
  "person mostly hidden by another person": "hidden behind someone else",
  "head may be cut off by the top of the frame": "head cut off by the top of the frame",
  "torso may be cut off by the side of the frame": "torso cut off by the side of the frame",
  "only a fragment is visible at the top edge": "only a fragment at the top edge of the picture (not a whole person)",
  "helmet detection weak": "helmet seen but too faintly",
  "vest detection weak": "vest seen but too faintly",
  "vest not detected now but seen a moment ago": "vest missed this frame but seen just before (not counted as missing)",
  "helmet not detected now but seen a moment ago": "helmet missed this frame but seen just before (not counted as missing)",
};

export function reasonText(reason: string): string {
  return REASON_TEXT[reason] ?? reason;
}

/**
 * A warning when a result says little because most people could not be judged. Returns null when
 * there is nothing to warn about (or nothing recorded). "No violations" alone would be misleading
 * if nobody was close enough to check.
 */
export function coverageWarning(job: AnalysisJob): string | null {
  const c = job.summary?.coverage;
  if (!c || c.people === 0 || job.summary?.incidents) return null;
  if (c.people_unjudged * 2 < c.people) return null;
  const top = Object.entries(c.reasons).sort((a, b) => b[1] - a[1])[0];
  const why = top ? ` Most common reason: ${reasonText(top[0])}.` : "";
  return `Only ${c.people_judged} of ${c.people} people could be checked for a helmet, so "no violations" is weak evidence here.${why}`;
}
