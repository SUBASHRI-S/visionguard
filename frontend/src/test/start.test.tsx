import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { StartPanel, waitingSentence } from "../components/StartPanel";
import { StatsView } from "../components/StatsView";

const settings = { baseUrl: "http://x", apiKey: "" };

function stats(over: Record<string, unknown> = {}) {
  return { total: 3, active: 1, by_status: { open: 2, resolved: 1 }, by_rule: { no_helmet: 3 }, by_camera: { clip: 3 }, by_day: { "2026-12-03": 3 }, ...over };
}

function mockFetch(body: unknown) {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } })));
}

afterEach(() => vi.unstubAllGlobals());

describe("waitingSentence", () => {
  it("tells a new user what to do first", () => {
    expect(waitingSentence(0, 0)).toBe("No cases yet. Start by checking a video.");
  });
  it("uses singular and plural", () => {
    expect(waitingSentence(5, 1)).toBe("1 case is waiting for review.");
    expect(waitingSentence(5, 4)).toBe("4 cases are waiting for review.");
    expect(waitingSentence(5, 0)).toBe("Nothing is waiting for review.");
  });
});

describe("StartPanel", () => {
  it("explains the purpose, the three steps and every status label", async () => {
    mockFetch(stats());
    render(<StartPanel settings={settings} />);
    expect(screen.getByRole("heading", { name: "Find missing helmets and vests in site video", level: 2 })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Check a video" })).toHaveAttribute("href", "#/analyze");
    expect(screen.getByRole("link", { name: "See the overview" })).toHaveAttribute("href", "#/stats");
    for (const label of ["Needs review", "Acknowledged", "Resolved", "False alarm"]) {
      expect(screen.getByText(label)).toBeInTheDocument();
    }
    expect(await screen.findByRole("status")).toHaveTextContent("2 cases are waiting for review.");
  });
});

describe("StatsView", () => {
  it("names each chart in plain words and says what it shows", async () => {
    mockFetch(stats());
    render(<StatsView settings={settings} />);
    expect(await screen.findByRole("heading", { name: "Overview", level: 2 })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Cases by type" })).toBeInTheDocument();
    expect(screen.getByText("What kind of problem was found.")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Cases by camera" })).toBeInTheDocument();
  });
});