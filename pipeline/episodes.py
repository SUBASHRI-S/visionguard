"""Score a replay against hand-labelled episodes, and explain every miss.

A *truth episode* says: "between ``start`` and ``end`` seconds, somebody in this part of the
picture breaks this rule". It is written by a person who watched the clip (truth/*.yaml). The
replay's incidents are then matched to the episodes, which gives the numbers that matter:

* recall      - how many real violations were reported
* precision   - how many reported incidents were real
* delay       - how long after the violation began the alert came
* duplicates  - the same violation reported more than once (e.g. after a track id change)

For every episode that was NOT reported, ``diagnose`` looks at what the system saw in that part
of the picture and says why: no person found, person found but the helmet could not be judged,
the person was in view for less time than the rule needs, or the same person was split across
several track ids. That list of reasons is the record of the system's own mistakes.

Matching rule: an incident belongs to an episode when it has the same rule, its time span
overlaps the episode's, and the person's box (at opening or at closing) has its centre inside the
episode's region. Episodes marked ``unclear`` (someone is only partly visible, even a human cannot
say) are neither rewarded nor punished.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yaml

from pipeline.replay import ReplayResult


class TruthError(ValueError):
    """The truth file is malformed."""


@dataclass(frozen=True)
class Episode:
    id: str
    rule: str
    start: float
    end: float
    region: tuple[float, float, float, float]  # x1, y1, x2, y2 as fractions of the frame
    unclear: bool = False
    note: str = ""

    def contains(self, cx: float, cy: float, width: float, height: float) -> bool:
        x1, y1, x2, y2 = self.region
        return x1 * width <= cx <= x2 * width and y1 * height <= cy <= y2 * height

    def overlaps(self, start: float, end: float) -> bool:
        return start <= self.end and end >= self.start


@dataclass(frozen=True)
class Truth:
    clip: str
    episodes: tuple[Episode, ...]


def load_truth(path: Path) -> Truth:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise TruthError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("clip"), str) or not isinstance(data.get("episodes"), list):
        raise TruthError(f"{path}: needs 'clip' (text) and 'episodes' (list)")
    seen, out = set(), []
    for item in data["episodes"]:
        try:
            ep = Episode(str(item["id"]), str(item["rule"]), float(item["start"]), float(item["end"]),
                         tuple(float(v) for v in item["region"]), bool(item.get("unclear", False)),
                         str(item.get("note", "")))
        except (KeyError, TypeError, ValueError) as exc:
            raise TruthError(f"{path}: bad episode {item!r}: {exc}") from exc
        if ep.id in seen:
            raise TruthError(f"{path}: duplicate episode id {ep.id!r}")
        seen.add(ep.id)
        if not ep.start < ep.end:
            raise TruthError(f"{path}: episode {ep.id!r} must have start < end")
        if len(ep.region) != 4 or not all(0.0 <= v <= 1.0 for v in ep.region) or not (
                ep.region[0] < ep.region[2] and ep.region[1] < ep.region[3]):
            raise TruthError(f"{path}: episode {ep.id!r} region must be x1,y1,x2,y2 fractions with x1<x2, y1<y2")
        out.append(ep)
    return Truth(data["clip"], tuple(out))


@dataclass
class EpisodeOutcome:
    episode: Episode
    incidents: list[dict] = field(default_factory=list)
    delay: float | None = None  # seconds from the start of the violation to the alert
    diagnosis: list[str] = field(default_factory=list)  # why it was missed (empty when caught)

    @property
    def caught(self) -> bool:
        return bool(self.incidents)


@dataclass
class Score:
    clip: str
    outcomes: list[EpisodeOutcome]
    false_alarms: list[dict]
    duplicates: int
    ignored: int  # incidents that fell on 'unclear' episodes

    @property
    def scored(self) -> list[EpisodeOutcome]:
        return [o for o in self.outcomes if not o.episode.unclear]

    @property
    def caught(self) -> int:
        return sum(o.caught for o in self.scored)

    @property
    def missed(self) -> list[EpisodeOutcome]:
        return [o for o in self.scored if not o.caught]

    @property
    def true_incidents(self) -> int:
        return sum(len(o.incidents) for o in self.scored)

    @property
    def recall(self) -> float | None:
        return self.caught / len(self.scored) if self.scored else None

    @property
    def precision(self) -> float | None:
        total = self.true_incidents + len(self.false_alarms)
        return self.true_incidents / total if total else None


def _centre(box: Sequence[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _belongs(incident: dict, ep: Episode, width: float, height: float) -> bool:
    if incident["rule"] != ep.rule:
        return False
    end = incident["ended"] if incident["ended"] is not None else incident["opened_at"]
    if not ep.overlaps(incident["started"], end):
        return False
    return any(ep.contains(*_centre(b), width, height) for b in incident["boxes"])


def score(clip: str, truth: Truth, result: ReplayResult, width: int, height: int,
          open_after_frames: int, fps: float) -> Score:
    incidents = result.incidents()
    outcomes = [EpisodeOutcome(ep) for ep in truth.episodes]
    false_alarms: list[dict] = []
    duplicates = ignored = 0
    for inc in incidents:
        owners = [o for o in outcomes if _belongs(inc, o.episode, width, height)]
        if not owners:
            false_alarms.append(inc)
            continue
        real = [o for o in owners if not o.episode.unclear]
        if not real:
            ignored += 1
            continue
        target = min(real, key=lambda o: abs(inc["started"] - o.episode.start))
        if target.incidents:
            duplicates += 1
        target.incidents.append(inc)
    for o in outcomes:
        if o.incidents:
            o.delay = min(i["opened_at"] for i in o.incidents) - o.episode.start
        elif not o.episode.unclear:
            o.diagnosis = diagnose(o.episode, result, width, height, open_after_frames, fps)
    return Score(clip, outcomes, false_alarms, duplicates, ignored)


def diagnose(ep: Episode, result: ReplayResult, width: int, height: int, open_after_frames: int,
             fps: float) -> list[str]:
    """Why was this real violation not reported? Reads what the pipeline saw in the episode's region."""
    rule_item = {"no_helmet": "helmet", "no_vest": "vest"}.get(ep.rule)
    frames = [f for f in result.frames if ep.start <= f.timestamp <= ep.end]
    if not frames:
        return ["the recording has no frames in this time window"]
    seen_frames = 0
    per_track_violating: Counter = Counter()
    answers: Counter = Counter()
    reasons: Counter = Counter()
    for f in frames:
        in_region = [(i, s) for i, s in enumerate(f.statuses)
                     if ep.contains(*_centre((s.person.box.x1, s.person.box.y1, s.person.box.x2, s.person.box.y2)),
                                    width, height)]
        if not in_region:
            continue
        seen_frames += 1
        for i, s in in_region:
            answer = getattr(s, rule_item) if rule_item else "n/a"
            answers[answer] += 1
            reasons.update(s.reasons)
            if answer == "no" and i in f.track_ids:
                per_track_violating[f.track_ids[i]] += 1
    out: list[str] = []
    if seen_frames == 0:
        return ["no person was judged in this part of the picture: the detector found no confident person here "
                "(too small, too weak, or cut off by the edge)"]
    share = seen_frames / len(frames)
    out.append(f"a person was judged in {share:.0%} of the {ep.end - ep.start:.1f} s episode "
               f"({seen_frames / fps:.1f} s of footage)")
    total_no = answers.get("no", 0)
    if rule_item:
        out.append(f"{rule_item} answers there: no={total_no}, yes={answers.get('yes', 0)}, "
                   f"unknown={answers.get('unknown', 0)}")
    if reasons:
        top = ", ".join(f"{r.split(' (')[0]} x{n}" for r, n in reasons.most_common(2))
        out.append(f"most common reason for 'unknown': {top}")
    need = open_after_frames
    if total_no < need:
        out.append(f"only {total_no} violating frames ({total_no / fps:.1f} s) but the rule needs {need} "
                   f"({need / fps:.1f} s) on one person: the exposure is shorter than the rule")
    else:
        best = max(per_track_violating.values(), default=0)
        if best < need:
            out.append(f"{total_no} violating frames in total but the longest single track has {best}: "
                       f"the person was split across {len(per_track_violating)} track ids")
        else:
            out.append("enough violating frames on one track; the streak was probably interrupted by "
                       "'clear' frames (helmet seen) or by a long unknown stretch")
    return out
