import { api, type ApiSettings } from "../api";
import { STATUS_LABEL } from "../format";
import { useLoad } from "../hooks";
import type { Status } from "../types";

const MEANING: Record<Status, string> = {
  open: "Nobody has looked at it yet.",
  acknowledged: "Someone has seen it and is dealing with it.",
  resolved: "The problem was fixed.",
  false_positive: "The system was wrong: nothing was actually broken.",
};

export function waitingSentence(total: number, waiting: number): string {
  if (total === 0) return "No cases yet. Start by checking a video.";
  if (waiting === 0) return "Nothing is waiting for review.";
  return waiting === 1 ? "1 case is waiting for review." : `${waiting} cases are waiting for review.`;
}

export function StartPanel({ settings }: { settings: ApiSettings }) {
  const stats = useLoad(() => api.stats(settings, 14), [settings]);
  const s = stats.data;
  return (
    <div className="detail start">
      <h2>Find missing helmets and vests in site video</h2>
      <p className="lead">
        VisionGuard checks a video for people without a helmet or safety vest, and for people too close to a forklift.
        Every case it finds is saved with pictures, so a person can confirm it.
      </p>
      {s && <p className="start__status" role="status">{waitingSentence(s.total, s.by_status?.["open"] ?? 0)}</p>}

      <ol className="steps">
        <li>
          <h3><a href="#/analyze">Check a video</a></h3>
          <p>Choose a clip from a site camera. The VisionGuard server you are connected to analyses it and lists what it found.</p>
        </li>
        <li>
          <h3>Review the cases</h3>
          <p>Pick a case from the list on the left. Look at the pictures, then mark it as a real problem or a false alarm. The system suggests; a person decides.</p>
        </li>
        <li>
          <h3><a href="#/stats">See the overview</a></h3>
          <p>Counts by type, camera and day, to spot where problems keep happening.</p>
        </li>
      </ol>

      <h3>What the labels mean</h3>
      <dl className="meanings">
        {(Object.keys(STATUS_LABEL) as Status[]).map((k) => (
          <div key={k}>
            <dt>{STATUS_LABEL[k]}</dt>
            <dd>{MEANING[k]}</dd>
          </div>
        ))}
      </dl>
      <p className="muted small">
        The system can be wrong. It can miss a helmet that is hidden or far away, so when it cannot tell, it says
        &ldquo;could not tell&rdquo; instead of guessing. Each analysed video shows how many people could be checked.
      </p>
    </div>
  );
}