import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { ApiError, errorFor, uploadAnalysis } from "../api";
import { AnalyzePage } from "../components/AnalyzePage";
import { JobCard } from "../components/JobCard";
import { UploadForm } from "../components/UploadForm";
import { coverageWarning, fileProblem, formatBytes, jobIsActive, percent, reasonText, resultSentence } from "../format";
import { parseHash } from "../hooks";
import type { AnalysisJob, ModelInfo } from "../types";

const settings = { baseUrl: "http://api.test", apiKey: "k" };
const model: ModelInfo = {
  enabled: true, weights_name: "best.pt", imgsz: 960, device: "cpu", max_upload_mb: 200, max_video_seconds: 600,
  allowed_extensions: [".mp4", ".mov"], classes: ["person", "helmet", "vest", "forklift"],
};

function job(over: Partial<AnalysisJob> = {}): AnalysisJob {
  return {
    id: "aaaaaaaaaaaa", original_name: "site.mp4", camera_id: "gate", status: "running", progress: 0.4, frames_done: 40,
    frames_total: 100, error: null, options: { stride: 1, zones: 0, work_area: false }, summary: null, cancel_requested: false,
    created_at: "2026-11-29T10:00:00Z", started_at: "2026-11-29T10:00:01Z", finished_at: null,
    incidents_url: "/api/v1/incidents?run_id=aaaaaaaaaaaa", video_url: null, ...over,
  };
}
const done = (over: Partial<AnalysisJob> = {}) =>
  job({
    status: "succeeded", progress: 1, finished_at: "2026-11-29T10:01:00Z", video_url: "/api/v1/analyses/aaaaaaaaaaaa/video",
    summary: { frames_processed: 60, source_frames: 60, fps: 10, frame_size: [640, 360], wall_seconds: 3, incidents: 1, tracks: 2, timing_ms: {} },
    ...over,
  });

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

class FakeXHR {
  static last: FakeXHR;
  upload: { onprogress: ((e: { lengthComputable: boolean; loaded: number; total: number }) => void) | null } = { onprogress: null };
  headers: Record<string, string> = {};
  method = ""; url = ""; body: FormData | null = null; status = 0; responseText = "";
  onload: (() => void) | null = null; onerror: (() => void) | null = null; onabort: (() => void) | null = null;
  open(method: string, url: string) { this.method = method; this.url = url; }
  setRequestHeader(k: string, v: string) { this.headers[k] = v; }
  send(body: FormData) { this.body = body; FakeXHR.last = this; }
  abort() { this.onabort?.(); }
  respond(status: number, body: unknown) { this.status = status; this.responseText = JSON.stringify(body); this.onload?.(); }
}

beforeEach(() => vi.stubGlobal("XMLHttpRequest", FakeXHR));
afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
  window.location.hash = "";
});

const options = { camera_id: "gate", stride: 2, open_after_seconds: 3, close_after_seconds: 2, memory_seconds: 5 };
const video = () => new File(["abc"], "site.mp4", { type: "video/mp4" });

describe("formatting helpers", () => {
  it("explains why a file cannot be used", () => {
    expect(fileProblem({ name: "a.MP4", size: 10 }, model)).toBeNull();
    expect(fileProblem({ name: "a.exe", size: 10 }, model)).toMatch(/Use a video file \(\.mp4, \.mov\)/);
    expect(fileProblem({ name: "noextension", size: 10 }, model)).toMatch(/Use a video file/);
    expect(fileProblem({ name: "a.mp4", size: 0 }, model)).toBe("That file is empty.");
    expect(fileProblem({ name: "a.mp4", size: 300 * 1024 * 1024 }, model)).toBe("That file is 300.0 MB. The limit is 200 MB.");
  });
  it("formats sizes, progress and results", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2 KB");
    expect(percent(0.456)).toBe("46%");
    expect(percent(null)).toBe("");
    expect(jobIsActive({ status: "queued" })).toBe(true);
    expect(jobIsActive({ status: "succeeded" })).toBe(false);
    expect(resultSentence(done())).toBe("1 violation found, 2 people followed. 60 frames analysed in 3.0 s (20.0 frames per second).");
    expect(resultSentence(done({ summary: { ...done().summary!, incidents: 0, tracks: 1 } }))).toMatch(/^No violations found, 1 person followed/);
    expect(resultSentence(job())).toBe("");
  });
  it("only warns about coverage when it matters", () => {
    const cov = (people: number, judged: number, incidents = 0) =>
      done({ summary: { ...done().summary!, incidents, coverage: { people, people_judged: judged, people_unjudged: people - judged, helmet: { yes: 0, no: 0, unknown: 0 }, vest: { yes: 0, no: 0, unknown: 0 }, reasons: {} } } });
    expect(coverageWarning(cov(10, 2))).toMatch(/Only 2 of 10/);
    expect(coverageWarning(cov(10, 8))).toBeNull(); // most people were judged
    expect(coverageWarning(cov(10, 2, 3))).toBeNull(); // violations were found, no warning needed
    expect(coverageWarning(cov(0, 0))).toBeNull();
    expect(coverageWarning(done())).toBeNull(); // older analyses have no coverage
    expect(reasonText("something new")).toBe("something new");
  });
  it("reads the analyse routes", () => {
    expect(parseHash("#/analyze")).toEqual({ page: "analyze", jobId: null });
    expect(parseHash("#/analyze/0123456789ab")).toEqual({ page: "analyze", jobId: "0123456789ab" });
    expect(parseHash("#/analyze/not-an-id")).toEqual({ page: "home" });
  });
});

describe("upload client", () => {
  it("sends the file, the options and the key, and reports progress", async () => {
    const seen: number[] = [];
    const promise = uploadAnalysis(settings, video(), options, (f) => seen.push(f));
    const xhr = FakeXHR.last;
    expect(xhr.method).toBe("POST");
    expect(xhr.url).toBe("http://api.test/api/v1/analyses");
    expect(xhr.headers["Authorization"]).toBe("Bearer k");
    expect((xhr.body!.get("file") as File).name).toBe("site.mp4");
    expect(Object.fromEntries([...xhr.body!.entries()].filter(([k]) => k !== "file"))).toEqual({
      camera_id: "gate", stride: "2", open_after_seconds: "3", close_after_seconds: "2", memory_seconds: "5",
    });
    xhr.upload.onprogress!({ lengthComputable: true, loaded: 1, total: 4 });
    xhr.upload.onprogress!({ lengthComputable: false, loaded: 0, total: 0 });
    xhr.respond(202, job({ status: "queued" }));
    expect((await promise).status).toBe("queued");
    expect(seen).toEqual([0.25]);
  });
  it("omits the key header when none is set", () => {
    void uploadAnalysis({ ...settings, apiKey: "" }, video(), options, () => {}).catch(() => {});
    expect(FakeXHR.last.headers).not.toHaveProperty("Authorization");
  });
  it.each([
    [413, "too_large", "That video is too big."],
    [415, "unsupported", "Wrong type."],
    [422, "invalid", "Not a video."],
    [503, "unavailable", "not enabled"],
    [401, "unauthorized", "needs a key"],
    [500, "server", "reported a problem"],
  ])("maps status %i to %s", async (status, kind, text) => {
    const promise = uploadAnalysis(settings, video(), options, () => {});
    FakeXHR.last.respond(status, { detail: text });
    const error = (await promise.catch((e) => e)) as ApiError;
    expect(error.kind).toBe(kind);
    expect(error.message).toContain(status === 401 || status === 500 ? text : text);
  });
  it("reports a network failure and an abort", async () => {
    const failing = uploadAnalysis(settings, video(), options, () => {});
    FakeXHR.last.onerror!();
    expect(((await failing.catch((e) => e)) as ApiError).kind).toBe("network");

    const controller = new AbortController();
    const aborted = uploadAnalysis(settings, video(), options, () => {}, controller.signal);
    controller.abort();
    expect(((await aborted.catch((e) => e)) as ApiError).kind).toBe("aborted");

    const already = new AbortController();
    already.abort();
    expect(((await uploadAnalysis(settings, video(), options, () => {}, already.signal).catch((e) => e)) as ApiError).kind).toBe("aborted");
  });
  it("copes with a reply that is not JSON", async () => {
    const promise = uploadAnalysis(settings, video(), options, () => {});
    Object.assign(FakeXHR.last, { status: 502, responseText: "<html>bad gateway</html>" });
    FakeXHR.last.onload!();
    expect(((await promise.catch((e) => e)) as ApiError).kind).toBe("server");
  });
  it("gives readable fallbacks when the server sends no detail", () => {
    expect(errorFor(413, "").message).toMatch(/too large/);
    expect(errorFor(415, "").message).toMatch(/isn't supported/);
    expect(errorFor(503, "").message).toMatch(/isn't available/);
  });
});

describe("UploadForm", () => {
  const onCreated = vi.fn();
  const setup = () => userEvent.setup({ applyAccept: false });

  it("refuses a wrong file type before uploading", async () => {
    const user = setup();
    render(<UploadForm settings={settings} model={model} onCreated={onCreated} />);
    await user.upload(screen.getByLabelText(/Choose a video/), new File(["x"], "run.exe"));
    expect(screen.getByRole("alert")).toHaveTextContent(/Use a video file/);
    expect(screen.getByRole("button", { name: "Analyse video" })).toBeDisabled();
  });

  it("names the camera after the file and uploads with the chosen options", async () => {
    const user = setup();
    onCreated.mockClear();
    render(<UploadForm settings={settings} model={model} onCreated={onCreated} />);
    await user.upload(screen.getByLabelText(/Choose a video/), new File(["abc"], "north.gate.mp4"));
    expect(screen.getByLabelText("Camera name")).toHaveValue("north.gate");  // only the extension is removed
    await user.click(screen.getByText("Timing settings"));
    await user.clear(screen.getByLabelText(/Check every nth frame/));
    await user.type(screen.getByLabelText(/Check every nth frame/), "2");
    await user.click(screen.getByRole("button", { name: "Analyse video" }));

    expect(screen.getByRole("button", { name: "Uploading" })).toBeDisabled();
    const xhr = FakeXHR.last;
    expect(xhr.body!.get("camera_id")).toBe("north.gate");
    expect(xhr.body!.get("stride")).toBe("2");
    act(() => xhr.upload.onprogress!({ lengthComputable: true, loaded: 1, total: 2 }));
    expect(screen.getByLabelText("Upload progress")).toHaveValue(0.5);
    act(() => xhr.respond(202, job({ status: "queued" })));
    await waitFor(() => expect(onCreated).toHaveBeenCalledWith(expect.objectContaining({ id: "aaaaaaaaaaaa" })));
    expect(screen.getByRole("button", { name: "Analyse video" })).toBeDisabled();  // the form is cleared
  });

  it.each([
    ["Check every nth frame", "0", /between 1 and 10/],
    ["Check every nth frame", "1.5", /whole number/],
    ["Raise a violation after", "0.1", /between 0.5 and 60/],
    ["Remember equipment for", "abc", /must be a number/],
    ["End a violation after", "", /must be a number/],
  ])("checks %s = %s before sending anything", async (label, value, message) => {
    const user = setup();
    render(<UploadForm settings={settings} model={model} onCreated={onCreated} />);
    await user.upload(screen.getByLabelText(/Choose a video/), video());
    await user.click(screen.getByText("Timing settings"));
    const field = screen.getByLabelText(new RegExp(label));
    await user.clear(field);
    if (value) await user.type(field, value);
    FakeXHR.last = undefined as unknown as FakeXHR;
    await user.click(screen.getByRole("button", { name: "Analyse video" }));
    expect(screen.getByRole("alert")).toHaveTextContent(message);
    expect(FakeXHR.last).toBeUndefined();
  });

  it("needs a camera name", async () => {
    const user = setup();
    render(<UploadForm settings={settings} model={model} onCreated={onCreated} />);
    await user.upload(screen.getByLabelText(/Choose a video/), video());
    await user.clear(screen.getByLabelText("Camera name"));
    await user.click(screen.getByRole("button", { name: "Analyse video" }));
    expect(screen.getByRole("alert")).toHaveTextContent(/Give the camera a name/);
  });

  it("shows the server's reason and lets the person try again", async () => {
    const user = setup();
    render(<UploadForm settings={settings} model={model} onCreated={onCreated} />);
    await user.upload(screen.getByLabelText(/Choose a video/), video());
    await user.click(screen.getByRole("button", { name: "Analyse video" }));
    act(() => FakeXHR.last.respond(422, { detail: "the video is longer than 600 seconds" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("longer than 600 seconds");
    expect(screen.getByRole("button", { name: "Analyse video" })).toBeEnabled();
  });

  it("stops an upload without showing an error", async () => {
    const user = setup();
    render(<UploadForm settings={settings} model={model} onCreated={onCreated} />);
    await user.upload(screen.getByLabelText(/Choose a video/), video());
    await user.click(screen.getByRole("button", { name: "Analyse video" }));
    await user.click(screen.getByRole("button", { name: "Stop upload" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Analyse video" })).toBeEnabled());
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});

describe("JobCard", () => {
  it("shows progress and cancels a running analysis", async () => {
    const onChanged = vi.fn();
    const fetchMock = vi.fn(async () => json(job({ cancel_requested: true })));
    vi.stubGlobal("fetch", fetchMock);
    render(<ul><JobCard job={job()} settings={settings} selected={false} onChanged={onChanged} /></ul>);
    expect(screen.getByText("Analysing")).toBeInTheDocument();
    expect(screen.getByText("40% - frame 40 of 100")).toBeInTheDocument();
    expect(screen.getByLabelText("Progress for site.mp4")).toHaveValue(0.4);
    await userEvent.click(screen.getByRole("button", { name: "Cancel analysis" }));
    const [target, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(target).toBe("http://api.test/api/v1/analyses/aaaaaaaaaaaa/cancel");
    expect(init.method).toBe("POST");
    await waitFor(() => expect(onChanged).toHaveBeenCalled());
  });
  it("says a queued job is waiting and a stopping job is stopping", () => {
    const { rerender } = render(<ul><JobCard job={job({ status: "queued", progress: null })} settings={settings} selected={false} onChanged={() => {}} /></ul>);
    expect(screen.getByText(/Waiting for the analysis in front of it/)).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "See violations" })).not.toBeInTheDocument();
    rerender(<ul><JobCard job={job({ cancel_requested: true })} settings={settings} selected={false} onChanged={() => {}} /></ul>);
    expect(screen.getByRole("button", { name: "Stopping" })).toBeDisabled();
    expect(screen.getAllByText("Stopping").length).toBeGreaterThan(0);
  });
  it("shows the result and downloads the annotated video with the key", async () => {
    const fetchMock = vi.fn(async () => new Response("mp4", { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:x"), revokeObjectURL: vi.fn() }));
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    render(<ul><JobCard job={done()} settings={settings} selected onChanged={() => {}} /></ul>);
    expect(screen.getByText(/1 violation found, 2 people followed/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Download annotated video" }));
    await waitFor(() => expect(click).toHaveBeenCalled());
    const [target, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(target).toBe("http://api.test/api/v1/analyses/aaaaaaaaaaaa/video");
    expect(init.headers).toMatchObject({ "Authorization": "Bearer k" });
    click.mockRestore();
  });
  it("shows a failure reason and a note about kept violations after a cancel", () => {
    const { rerender } = render(<ul><JobCard job={job({ status: "failed", progress: null, error: "the video could not be read (unsupported or damaged file)" })} settings={settings} selected={false} onChanged={() => {}} /></ul>);
    expect(screen.getByText("Failed")).toBeInTheDocument();
    expect(screen.getByText(/could not be read/)).toBeInTheDocument();
    rerender(<ul><JobCard job={job({ status: "cancelled", error: "cancelled by a user" })} settings={settings} selected={false} onChanged={() => {}} /></ul>);
    expect(screen.getByText(/found before it stopped are kept/)).toBeInTheDocument();
  });
  it("shows an error when the cancel fails", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ detail: "job x is already succeeded" }, 409)));
    render(<ul><JobCard job={job()} settings={settings} selected={false} onChanged={() => {}} /></ul>);
    await userEvent.click(screen.getByRole("button", { name: "Cancel analysis" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("already succeeded");
  });
});

describe("AnalyzePage", () => {
  function route(handlers: Record<string, () => Response>) {
    const fetchMock = vi.fn(async (target: string) => {
      const path = new URL(target).pathname;
      return handlers[path]?.() ?? json({}, 404);
    });
    vi.stubGlobal("fetch", fetchMock);
    return fetchMock;
  }

  it("explains how to switch analysis on when the server has no model", async () => {
    route({ "/api/v1/model": () => json({ enabled: false }), "/api/v1/analyses": () => json({ detail: "x" }, 503) });
    render(<AnalyzePage settings={settings} jobId={null} onIncidentsChanged={() => {}} />);
    expect(await screen.findByText("Video analysis is switched off on this server.")).toBeInTheDocument();
    expect(screen.getByText(/VG_WEIGHTS/, { selector: "code" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Analyse video" })).not.toBeInTheDocument();
  });

  it("says what to do when there are no analyses yet", async () => {
    route({ "/api/v1/model": () => json(model), "/api/v1/analyses": () => json({ items: [], total: 0, limit: 20, offset: 0 }) });
    render(<AnalyzePage settings={settings} jobId={null} onIncidentsChanged={() => {}} />);
    expect(await screen.findByText(/No videos have been checked yet/)).toBeInTheDocument();
    expect(screen.getByText(/best.pt/)).toBeInTheDocument();
  });

  it("does not print half-empty text when the server gives no model details", async () => {
    route({
      "/api/v1/model": () => json({ enabled: true, allowed_extensions: [".mp4"] }),
      "/api/v1/analyses": () => json({ items: [], total: 0, limit: 20, offset: 0 }),
    });
    render(<AnalyzePage settings={settings} jobId={null} onIncidentsChanged={() => {}} />);
    expect(await screen.findByText(/A detection model is ready\./)).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/at\s+px|Up to\s+MB|\?\s*minutes|undefined|null/);
  });

  it("refreshes while a job is active, then stops", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let state: AnalysisJob = job();
    const onIncidentsChanged = vi.fn();
    const fetchMock = route({
      "/api/v1/model": () => json(model),
      "/api/v1/analyses": () => json({ items: [state], total: 1, limit: 20, offset: 0 }),
    });
    render(<AnalyzePage settings={settings} jobId={null} onIncidentsChanged={onIncidentsChanged} />);
    expect(await screen.findByText("Analysing")).toBeInTheDocument();

    state = done();
    await act(() => vi.advanceTimersByTimeAsync(1600));
    expect(await screen.findByText("Done")).toBeInTheDocument();
    expect(onIncidentsChanged).toHaveBeenCalled();

    const listCalls = () => fetchMock.mock.calls.filter(([t]) => new URL(t as string).pathname === "/api/v1/analyses").length;
    const after = listCalls();
    await act(() => vi.advanceTimersByTimeAsync(10000));
    expect(listCalls()).toBe(after);  // nothing is running, so it stopped asking
  });

  it("lists the violations of the selected analysis", async () => {
    route({
      "/api/v1/model": () => json(model),
      "/api/v1/analyses": () => json({ items: [done()], total: 1, limit: 20, offset: 0 }),
      "/api/v1/incidents": () => json({
        items: [{ id: 9, run_id: "aaaaaaaaaaaa", camera_id: "gate", rule_id: "no_helmet", track_id: 2, episode: 1, severity: "high", status: "open",
          active: false, started_s: 3.2, opened_s: 6.2, last_violation_s: 9, ended_s: 9.9, end_reason: "stream_end", violating_frames: 60,
          uncertain_frames: 0, created_at: "2026-11-29T10:00:00Z", updated_at: "2026-11-29T10:00:00Z" }],
        total: 1, limit: 100, offset: 0,
      }),
    });
    render(<AnalyzePage settings={settings} jobId="aaaaaaaaaaaa" onIncidentsChanged={() => {}} />);
    const section = await screen.findByRole("region", { name: "Violations in site.mp4" });
    const link = await within(section).findByRole("link", { name: /No helmet - person 2, from 0:03.2/ });
    expect(link).toHaveAttribute("href", "#/incidents/9");
  });

  it("says plainly when a finished video had no violations", async () => {
    route({
      "/api/v1/model": () => json(model),
      "/api/v1/analyses": () => json({ items: [done()], total: 1, limit: 20, offset: 0 }),
      "/api/v1/incidents": () => json({ items: [], total: 0, limit: 100, offset: 0 }),
    });
    render(<AnalyzePage settings={settings} jobId="aaaaaaaaaaaa" onIncidentsChanged={() => {}} />);
    expect(await screen.findByText(/No violations were raised\. A violation needs someone/)).toBeInTheDocument();
  });

  it("warns that 'no violations' is weak evidence when most people could not be judged, and explains why", async () => {
    const coverage = {
      people: 42, people_judged: 3, people_unjudged: 39,
      helmet: { yes: 10, no: 5, unknown: 900 }, vest: { yes: 0, no: 0, unknown: 915 },
      reasons: { "person too small to judge": 800, "head may be cut off by the top of the frame": 20 },
    };
    const j = done({ summary: { ...done().summary!, incidents: 0, tracks: 42, coverage } });
    route({
      "/api/v1/model": () => json(model),
      "/api/v1/analyses": () => json({ items: [j], total: 1, limit: 20, offset: 0 }),
      "/api/v1/incidents": () => json({ items: [], total: 0, limit: 100, offset: 0 }),
    });
    render(<AnalyzePage settings={settings} jobId="aaaaaaaaaaaa" onIncidentsChanged={() => {}} />);
    expect(await screen.findByRole("note")).toHaveTextContent(/Only 3 of 42 people could be checked.*too small in the picture/);
    expect(await screen.findByText(/800 person-frames could not be judged: too small in the picture/)).toBeInTheDocument();
    expect(screen.getByText(/39 never were/)).toBeInTheDocument();
  });

  it("shows the violations under the card that was opened, and the button toggles", async () => {
    route({
      "/api/v1/model": () => json(model),
      "/api/v1/analyses": () => json({ items: [done()], total: 1, limit: 20, offset: 0 }),
      "/api/v1/incidents": () => json({ items: [], total: 0, limit: 100, offset: 0 }),
    });
    const { container } = render(<AnalyzePage settings={settings} jobId="aaaaaaaaaaaa" onIncidentsChanged={() => {}} />);
    await screen.findByText(/Violations in this video/);
    expect(container.querySelector("li.job .run")).not.toBeNull(); // inside the card, not at the page bottom
    expect(screen.getByRole("link", { name: "Hide violations" })).toHaveAttribute("href", "#/analyze");
  });

  it("shows the API's message when the model cannot be queried", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ detail: "no" }, 401)));
    render(<AnalyzePage settings={settings} jobId={null} onIncidentsChanged={() => {}} />);
    expect(await screen.findByRole("alert")).toHaveTextContent(/needs a key/);
  });
});

describe("App navigation", () => {
  it("opens the analyse page from the top bar", async () => {
    vi.stubGlobal("fetch", vi.fn(async (target: string) => {
      const path = new URL(target).pathname;
      if (path === "/api/v1/model") return json(model);
      if (path === "/api/v1/analyses") return json({ items: [], total: 0, limit: 20, offset: 0 });
      return json({ items: [], total: 0, limit: 25, offset: 0 });
    }));
    render(<App />);
    await userEvent.click(within(screen.getByRole("navigation", { name: "Pages" })).getByRole("link", { name: "Check a video" }));
    expect(await screen.findByRole("heading", { name: "Check a video", level: 2 })).toBeInTheDocument();
    expect(within(screen.getByRole("navigation", { name: "Pages" })).getByRole("link", { name: "Check a video" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("link", { name: "Review" })).not.toHaveAttribute("aria-current");
  });
});
