"""Replay recorded detections against hand-labelled truth and report what is right and wrong.

    python -m scripts.replay_eval                         # all recordings that have a truth file
    python -m scripts.replay_eval --set open_after_seconds=1,1.5,2,3

Prints, for every setting: caught violations, missed ones, false alarms, duplicates and the mean
delay. For the FIRST setting it also lists every miss with the reason, and every false alarm. It
writes outputs/replay_eval/report.md and mistakes.json (the system's own error record: what was
missed or wrongly raised, where, and why), which is the input for the next round of improvement.
Settings that can be swept: open_after_seconds, close_after_seconds, memory_seconds, min_confidence.
"""
import argparse
import itertools
import json
from pathlib import Path

import yaml

from pipeline.episodes import Score, TruthError, load_truth, score
from pipeline.factory import PipelineOptions
from pipeline.replay import RecordingError, load_recording, replay

SWEEPABLE = ("open_after_seconds", "close_after_seconds", "memory_seconds", "min_confidence")


def parse_sets(items: list[str]) -> list[dict[str, float]]:
    """['open_after_seconds=1,3'] -> [{'open_after_seconds': 1.0}, {'open_after_seconds': 3.0}]"""
    axes: list[list[tuple[str, float]]] = []
    for item in items:
        name, _, values = item.partition("=")
        if name not in SWEEPABLE or not values:
            raise SystemExit(f"--set needs name=v1,v2 with name one of {', '.join(SWEEPABLE)}; got {item!r}")
        try:
            axes.append([(name, float(v)) for v in values.split(",")])
        except ValueError:
            raise SystemExit(f"--set {name}: values must be numbers, got {values!r}") from None
    return [dict(combo) for combo in itertools.product(*axes)] if axes else [{}]


def label(setting: dict[str, float]) -> str:
    return ", ".join(f"{k}={v:g}" for k, v in setting.items()) or "defaults"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recordings", type=Path, default=Path("outputs/recordings"))
    ap.add_argument("--truth", type=Path, default=Path("truth"))
    ap.add_argument("--safety-config", type=Path, default=Path("experiments/safety/chosen.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="NAME=V1,V2")
    ap.add_argument("--out", type=Path, default=Path("outputs/replay_eval"))
    args = ap.parse_args(argv)

    safety = yaml.safe_load(args.safety_config.read_text(encoding="utf-8")) if args.safety_config.is_file() else None
    try:
        truths = {t.clip: t for t in (load_truth(p) for p in sorted(args.truth.glob("*.yaml")))}
    except TruthError as exc:
        print(f"failed: {exc}")
        return 1
    recs, unlabelled = [], []
    for path in sorted(args.recordings.glob("*.jsonl.gz")):
        try:
            rec = load_recording(path)
        except RecordingError as exc:
            print(f"skipped: {exc}")
            continue
        stem = Path(rec.video).stem
        if stem in truths:
            recs.append((stem, rec))
        else:
            unlabelled.append((stem, rec))
    if not recs and not unlabelled:
        print("nothing to evaluate: record clips first (scripts.record_detections) and label them in truth/")
        return 1

    settings = parse_sets(args.set)
    summary, details = [], {}
    if not recs:
        print("(no labelled clips; showing incidents only)\n")
    for setting in settings:
        scores: list[Score] = []
        for stem, rec in recs:
            options = PipelineOptions(camera_id=stem, open_after_seconds=setting.get("open_after_seconds", 3.0),
                                      close_after_seconds=setting.get("close_after_seconds", 2.0),
                                      memory_seconds=setting.get("memory_seconds", 5.0), safety_config=safety,
                                      min_confidence=setting.get("min_confidence", 0.35))
            res = replay(rec, options)
            scores.append(score(stem, truths[stem], res, rec.width, rec.height, res.temporal.open_after_frames, rec.fps))
        details[label(setting)] = scores
        total = sum(len(s.scored) for s in scores)
        caught = sum(s.caught for s in scores)
        fa = sum(len(s.false_alarms) for s in scores)
        dup = sum(s.duplicates for s in scores)
        delays = [o.delay for s in scores for o in s.scored if o.delay is not None]
        summary.append((label(setting), caught, total, fa, dup, sum(delays) / len(delays) if delays else None))

    lines = ["# Replay evaluation", "", f"Labelled clips: {', '.join(stem for stem, _ in recs) or 'none'}", ""]
    if recs:
        lines += ["| setting | caught | missed | false alarms | duplicates | mean delay (s) |", "|---|---|---|---|---|---|"]
    for name, caught, total, fa, dup, delay in summary:
        lines.append(f"| {name} | {caught}/{total} | {total - caught} | {fa} | {dup} | "
                     f"{'-' if delay is None else f'{delay:.1f}'} |")
    first = label(settings[0])
    if recs:
        lines += ["", f"## Mistakes with setting: {first}", ""]
    mistakes = []
    for s in details.get(first, []):
        lines.append(f"### {s.clip}")
        if not s.missed and not s.false_alarms:
            lines.append("- no mistakes against the labelled episodes")
        for o in s.missed:
            lines.append(f"- MISSED {o.episode.id} ({o.episode.rule}, {o.episode.start:.1f}-{o.episode.end:.1f} s)"
                         + (f" - {o.episode.note}" if o.episode.note else ""))
            lines += [f"    - {d}" for d in o.diagnosis]
            mistakes.append({"clip": s.clip, "kind": "missed", "episode": o.episode.id, "rule": o.episode.rule,
                             "start": o.episode.start, "end": o.episode.end, "why": o.diagnosis})
        for inc in s.false_alarms:
            lines.append(f"- FALSE ALARM {inc['rule']} on track {inc['track']} at {inc['started']:.1f} s")
            mistakes.append({"clip": s.clip, "kind": "false_alarm", "rule": inc["rule"], "track": inc["track"],
                             "start": inc["started"], "boxes": inc["boxes"]})
        if s.duplicates:
            lines.append(f"- {s.duplicates} duplicate incident(s): the same violation reported again")
    if unlabelled:
        lines += ["", "## Clips without a truth file (incidents only: nobody has said which are right)", "",
                  "| clip | setting | incidents |", "|---|---|---|"]
        listing: list[str] = []
        for stem, rec in unlabelled:
            for setting in settings:
                options = PipelineOptions(camera_id=stem, open_after_seconds=setting.get("open_after_seconds", 3.0),
                                          close_after_seconds=setting.get("close_after_seconds", 2.0),
                                          memory_seconds=setting.get("memory_seconds", 5.0), safety_config=safety,
                                          min_confidence=setting.get("min_confidence", 0.35))
                found = replay(rec, options).incidents()
                lines.append(f"| {stem} | {label(setting)} | {len(found)} |")
                listing.append(f"- {stem} / {label(setting)}: " + (
                    "; ".join(f"{i['rule']} track {i['track']} {i['started']:.1f}-{(i['ended'] or i['opened_at']):.1f} s"
                              for i in found) or "none"))
        lines += ["", *listing]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / "mistakes.json").write_text(json.dumps(mistakes, indent=2), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {args.out / 'report.md'} and {args.out / 'mistakes.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
