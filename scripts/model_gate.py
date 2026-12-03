"""Decide whether a new model may replace the current one, using the same labelled clips for both.

    python -m scripts.model_gate --old outputs/recordings --new outputs/recordings_neg --set open_after_seconds=3

The rule is fixed BEFORE looking at results (docs/REPLAY_EVALUATION.md):
  primary   the new model must catch at least as many labelled episodes AND raise no more false alarms;
  secondary duplicates and mean delay are reported and flagged, they do not block;
  verdict   REJECT if a primary check fails; ACCEPT if both pass and it gained more episodes than it lost;
            TIE if both pass and gains equal losses (keep the current model).
Only clips that BOTH models have recorded are compared, and the verdict lists every episode that moved.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import yaml

from pipeline.episodes import Score, TruthError, load_truth, score
from pipeline.factory import PipelineOptions
from pipeline.replay import RecordingError, load_recording, replay
from scripts.replay_eval import label, parse_sets


@dataclass
class Verdict:
    decision: str
    gains: list[str]
    losses: list[str]
    caught: tuple[int, int]
    total: int
    false_alarms: tuple[int, int]
    duplicates: tuple[int, int]
    delay: tuple[float | None, float | None]
    reasons: list[str]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def compare(old: list[Score], new: list[Score]) -> Verdict:
    """old and new: scores for the same clips in the same order."""
    caught_old = {(s.clip, o.episode.id): o.caught for s in old for o in s.scored}
    caught_new = {(s.clip, o.episode.id): o.caught for s in new for o in s.scored}
    keys = sorted(set(caught_old) & set(caught_new))
    gains = [f"{c}/{e}" for c, e in keys if caught_new[(c, e)] and not caught_old[(c, e)]]
    losses = [f"{c}/{e}" for c, e in keys if caught_old[(c, e)] and not caught_new[(c, e)]]
    n_old, n_new = sum(caught_old[k] for k in keys), sum(caught_new[k] for k in keys)
    fa = (sum(len(s.false_alarms) for s in old), sum(len(s.false_alarms) for s in new))
    dup = (sum(s.duplicates for s in old), sum(s.duplicates for s in new))
    delay = (_mean([o.delay for s in old for o in s.scored if o.delay is not None]),
             _mean([o.delay for s in new for o in s.scored if o.delay is not None]))
    reasons = []
    if n_new < n_old:
        reasons.append(f"catches fewer episodes ({n_new} < {n_old})")
    if fa[1] > fa[0]:
        reasons.append(f"raises more false alarms ({fa[1]} > {fa[0]})")
    if reasons:
        decision = "REJECT"
    elif len(gains) > len(losses):
        decision = "ACCEPT"
    else:
        decision = "TIE"
    if dup[1] > dup[0]:
        reasons.append(f"note: more duplicate incidents ({dup[1]} vs {dup[0]})")
    if delay[0] is not None and delay[1] is not None and delay[1] > delay[0] + 0.25:
        reasons.append(f"note: alerts later on average ({delay[1]:.1f} s vs {delay[0]:.1f} s)")
    return Verdict(decision, gains, losses, (n_old, n_new), len(keys), fa, dup, delay, reasons)


def _score_dir(directory: Path, truths, safety, setting) -> dict[str, Score]:
    scores = {}
    for path in sorted(directory.glob("*.jsonl.gz")):
        try:
            rec = load_recording(path)
        except RecordingError as exc:
            print(f"skipped: {exc}")
            continue
        stem = Path(rec.video).stem
        if stem not in truths:
            continue
        options = PipelineOptions(camera_id=stem, open_after_seconds=setting.get("open_after_seconds", 3.0),
                                  close_after_seconds=setting.get("close_after_seconds", 2.0),
                                  memory_seconds=setting.get("memory_seconds", 5.0), safety_config=safety,
                                  min_confidence=setting.get("min_confidence", 0.35))
        res = replay(rec, options)
        scores[stem] = score(stem, truths[stem], res, rec.width, rec.height, res.temporal.open_after_frames, rec.fps)
    return scores


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--truth", type=Path, default=Path("truth"))
    ap.add_argument("--safety-config", type=Path, default=Path("experiments/safety/chosen.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="NAME=V1,V2")
    ap.add_argument("--out", type=Path, default=Path("outputs/model_gate.md"))
    args = ap.parse_args(argv)
    safety = yaml.safe_load(args.safety_config.read_text(encoding="utf-8")) if args.safety_config.is_file() else None
    try:
        truths = {t.clip: t for t in (load_truth(p) for p in sorted(args.truth.glob("*.yaml")))}
    except TruthError as exc:
        print(f"failed: {exc}")
        return 1
    setting = parse_sets(args.set)[0]
    old, new = _score_dir(args.old, truths, safety, setting), _score_dir(args.new, truths, safety, setting)
    clips = sorted(set(old) & set(new))
    if not clips:
        print("no labelled clip has been recorded by both models")
        return 1
    v = compare([old[c] for c in clips], [new[c] for c in clips])
    d = lambda x: "-" if x is None else f"{x:.1f}"  # noqa: E731
    lines = [f"# Model gate ({label(setting)})", "", f"Clips compared: {', '.join(clips)}", "",
             "| | current | candidate |", "|---|---|---|",
             f"| episodes caught (of {v.total}) | {v.caught[0]} | {v.caught[1]} |",
             f"| false alarms | {v.false_alarms[0]} | {v.false_alarms[1]} |",
             f"| duplicate incidents | {v.duplicates[0]} | {v.duplicates[1]} |",
             f"| mean delay (s) | {d(v.delay[0])} | {d(v.delay[1])} |", "",
             f"**Verdict: {v.decision}**", ""]
    lines += [f"- {r}" for r in v.reasons]
    lines += [f"- gained: {g}" for g in v.gains] + [f"- lost: {x}" for x in v.losses]
    lines += ["", f"Small sample: {v.total} episodes, so a difference of one or two is weak evidence."]
    text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
