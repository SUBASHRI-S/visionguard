import type {
  AnalysisJob,
  AnalysisOptions,
  AnalysisPage,
  Filters,
  IncidentDetail,
  IncidentPage,
  ModelInfo,
  Stats,
  Status,
} from "./types";

export interface ApiSettings {
  baseUrl: string;
  apiKey: string;
}

export interface CameraSourceInfo {
  id: string;
  source: string | null;
}

export interface LiveFrameEvent {
  type: "frame";
  frame_index: number;
  timestamp: number;
  detections: Array<{class: string; confidence: number; box: [number, number, number, number]}>;
  persons: Array<{person_index: number; track_id?: number; helmet: string; vest: string; is_operator: boolean}>;
  violations: Array<{rule_id: string; outcome: string; severity: string; person_index: number; details: Record<string, unknown>}>;
  timings_ms: Record<string, number>;
}

export interface LiveDataEvent {
  type: "frame" | "done" | "error";
  error?: string;
  frames_processed?: number;
  frame_index?: number;
  timestamp?: number;
  detections?: LiveFrameEvent["detections"];
  persons?: LiveFrameEvent["persons"];
  violations?: LiveFrameEvent["violations"];
  timings_ms?: LiveFrameEvent["timings_ms"];
}

export const DEFAULT_BASE_URL = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8001";
const STORAGE_KEY = "visionguard.api";

export class ApiError extends Error {
  constructor(
    public kind:
      | "network"
      | "unauthorized"
      | "not_found"
      | "conflict"
      | "invalid"
      | "unavailable"
      | "too_large"
      | "unsupported"
      | "aborted"
      | "server",
    message: string,
    public status = 0,
  ) {
    super(message);
  }
}

export function loadSettings(): ApiSettings {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}");
    return { baseUrl: saved.baseUrl || DEFAULT_BASE_URL, apiKey: saved.apiKey || "" };
  } catch {
    return { baseUrl: DEFAULT_BASE_URL, apiKey: "" };
  }
}

export function saveSettings(settings: ApiSettings): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    /* storage can be blocked; the settings then last until the page is closed */
  }
}

function headers(settings: ApiSettings, json = false): HeadersInit {
  const h: Record<string, string> = {};
  if (settings.apiKey) h["Authorization"] = `Bearer ${settings.apiKey}`;
  if (json) h["Content-Type"] = "application/json";
  return h;
}

function url(settings: ApiSettings, path: string, query: Record<string, string | number | undefined> = {}): string {
  const u = new URL(path, settings.baseUrl.endsWith("/") ? settings.baseUrl : settings.baseUrl + "/");
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== "") u.searchParams.set(key, String(value));
  }
  return u.toString();
}

async function request<T>(settings: ApiSettings, target: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(target, init);
  } catch {
    throw new ApiError("network", `Can't reach the API at ${settings.baseUrl}.`);
  }
  if (response.ok) return (await response.json()) as T;
  let detail = "";
  try {
    const body = await response.json();
    detail = typeof body.detail === "string" ? body.detail : "";
  } catch {
    /* not JSON */
  }
  throw errorFor(response.status, detail);
}

/** One place that turns an HTTP status into a message a person can act on. */
export function errorFor(status: number, detail: string): ApiError {
  if (status === 401) return new ApiError("unauthorized", "The API needs a key. Add it in Settings.", 401);
  if (status === 404) return new ApiError("not_found", detail || "Not found.", 404);
  if (status === 409) return new ApiError("conflict", detail || "That change isn't allowed.", 409);
  if (status === 413) return new ApiError("too_large", detail || "That file is too large.", 413);
  if (status === 415) return new ApiError("unsupported", detail || "That file type isn't supported.", 415);
  if (status === 422 || status === 400) return new ApiError("invalid", detail || "The request was not valid.", status);
  if (status === 503) return new ApiError("unavailable", detail || "That feature isn't available on this server.", 503);
  return new ApiError("server", "The API reported a problem. Check its log.", status);
}

/**
 * Upload a video with progress. `fetch` cannot report upload progress, so this uses XMLHttpRequest.
 * `onProgress` gets 0 to 1. Aborting the signal cancels the upload and rejects with kind "aborted".
 */
export function uploadAnalysis(
  settings: ApiSettings,
  file: File,
  options: AnalysisOptions,
  onProgress: (fraction: number) => void,
  signal?: AbortSignal,
): Promise<AnalysisJob> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url(settings, "/api/v1/analyses"));
    if (settings.apiKey) xhr.setRequestHeader("Authorization", `Bearer ${settings.apiKey}`);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) onProgress(Math.min(1, event.loaded / event.total));
    };
    xhr.onload = () => {
      let body: { detail?: unknown } & Partial<AnalysisJob> = {};
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* not JSON */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as AnalysisJob);
      else reject(errorFor(xhr.status, typeof body.detail === "string" ? body.detail : ""));
    };
    xhr.onerror = () => reject(new ApiError("network", `Can't reach the API at ${settings.baseUrl}.`));
    xhr.onabort = () => reject(new ApiError("aborted", "Upload cancelled."));
    if (signal) {
      if (signal.aborted) return reject(new ApiError("aborted", "Upload cancelled."));
      signal.addEventListener("abort", () => xhr.abort(), { once: true });
    }
    const form = new FormData();
    form.append("file", file);
    form.append("camera_id", options.camera_id);
    form.append("stride", String(options.stride));
    form.append("open_after_seconds", String(options.open_after_seconds));
    form.append("close_after_seconds", String(options.close_after_seconds));
    form.append("memory_seconds", String(options.memory_seconds));
    xhr.send(form);
  });
}

export const api = {
  listIncidents(settings: ApiSettings, filters: Filters, limit: number, offset: number): Promise<IncidentPage> {
    return request(
      settings,
      url(settings, "/api/v1/incidents", { ...filters, limit, offset }),
      { headers: headers(settings) },
    );
  },
  getIncident(settings: ApiSettings, id: number): Promise<IncidentDetail> {
    return request(settings, url(settings, `/api/v1/incidents/${id}`), { headers: headers(settings) });
  },
  review(settings: ApiSettings, id: number, status: Status, actor: string, note: string): Promise<IncidentDetail> {
    return request(settings, url(settings, `/api/v1/incidents/${id}`), {
      method: "PATCH",
      headers: headers(settings, true),
      body: JSON.stringify({ status, actor, note }),
    });
  },
  stats(settings: ApiSettings, days = 14): Promise<Stats> {
    return request(settings, url(settings, "/api/v1/stats", { days }), { headers: headers(settings) });
  },
  modelInfo(settings: ApiSettings): Promise<ModelInfo> {
    return request(settings, url(settings, "/api/v1/model"), { headers: headers(settings) });
  },
  listAnalyses(settings: ApiSettings, limit = 20): Promise<AnalysisPage> {
    return request(settings, url(settings, "/api/v1/analyses", { limit }), { headers: headers(settings) });
  },
  cancelAnalysis(settings: ApiSettings, id: string): Promise<AnalysisJob> {
    return request(settings, url(settings, `/api/v1/analyses/${id}/cancel`), { method: "POST", headers: headers(settings) });
  },
  incidentsForRun(settings: ApiSettings, runId: string, limit = 100): Promise<IncidentPage> {
    return request(settings, url(settings, "/api/v1/incidents", { run_id: runId, limit }), { headers: headers(settings) });
  },
  /** The annotated video also needs the key, so it is fetched as data and saved from the page. */
  async videoBlob(settings: ApiSettings, videoUrl: string): Promise<Blob> {
    let response: Response;
    try {
      response = await fetch(url(settings, videoUrl), { headers: headers(settings) });
    } catch {
      throw new ApiError("network", `Can't reach the API at ${settings.baseUrl}.`);
    }
    if (!response.ok) throw new ApiError(response.status === 401 ? "unauthorized" : "not_found", "Video not available.", response.status);
    return response.blob();
  },
  /** Pictures need the token too, and an <img> tag cannot send headers, so fetch them as data. */
  async evidenceBlob(settings: ApiSettings, evidenceUrl: string): Promise<Blob> {
    let response: Response;
    try {
      response = await fetch(url(settings, evidenceUrl), { headers: headers(settings) });
    } catch {
      throw new ApiError("network", `Can't reach the API at ${settings.baseUrl}.`);
    }
    if (!response.ok) throw new ApiError(response.status === 401 ? "unauthorized" : "not_found", "Picture not available.", response.status);
    return response.blob();
  },
  /** Connect to live camera WebSocket. Returns the WebSocket instance for event handling. */
  liveCamera(
    settings: ApiSettings,
    cameraId: string,
    onEvent: (event: LiveDataEvent) => void,
    onError: (error: Error) => void,
  ): WebSocket {
    const wsUrl = url(settings, `/api/v1/ws/cameras/${cameraId}`, { token: settings.apiKey });
    const ws = new WebSocket(wsUrl);
    ws.onmessage = (msg) => {
      try {
        const event = JSON.parse(msg.data) as LiveDataEvent;
        onEvent(event);
      } catch {
        /* ignore malformed messages */
      }
    };
    ws.onerror = (_e) => onError(new Error("WebSocket error"));
    return ws;
  },
};
