"""Replay evaluation: recording round trip, scoring against truth episodes, miss diagnosis."""
import pytest

from pipeline.episodes import Episode, Truth, TruthError, load_truth, score
from pipeline.factory import PipelineOptions
from pipeline.replay import Recording, RecordingError, load_recording, replay, save_recording
from safety.contracts import Box, Detection

W, H, FPS = 640, 360, 30.0
PERSON = Detection("person", 0.9, Box(300, 60, 380, 300))
VEST = Detection("vest", 0.9, Box(310, 120, 370, 220))
HELMET = Detection("helmet", 0.9, Box(320, 60, 360, 95))


def recording(spans, *, seconds=10.0):
    """spans: list of (start_s, end_s, [detections]) - frames outside every span are empty."""
    frames = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        dets = ()
        for a, b, d in spans:
            if a <= t < b:
                dets = tuple(d)
        frames.append((i, t, dets))
    return Recording("clip.mp4", W, H, FPS, 1, {"test": True}, tuple(frames))


def options(open_after=3.0):
    return PipelineOptions(camera_id="c", open_after_seconds=open_after, close_after_seconds=1.0, memory_seconds=0.0)


def run(rec, truth, open_after=3.0):
    res = replay(rec, options(open_after))
    return score("clip", truth, res, W, H, res.temporal.open_after_frames, FPS), res


def episode(**kw):
    base = dict(id="e1", rule="no_helmet", start=2.0, end=6.0, region=(0.3, 0.0, 0.9, 1.0))
    base.update(kw)
    return Episode(**base)


def test_long_violation_is_caught_with_a_delay():
    rec = recording([(2.0, 6.0, [PERSON, VEST])])
    s, _ = run(rec, Truth("clip", (episode(),)))
    assert s.recall == 1.0 and s.precision == 1.0 and not s.false_alarms
    assert s.outcomes[0].delay == pytest.approx(3.0, abs=0.1)  # the rule waits 3 s


def test_short_exposure_is_missed_and_diagnosed_as_shorter_than_the_rule():
    rec = recording([(2.0, 4.0, [PERSON, VEST])])  # 2 s in view, the rule needs 3 s
    s, _ = run(rec, Truth("clip", (episode(end=4.0),)))
    assert s.recall == 0.0
    why = " ".join(s.missed[0].diagnosis)
    assert "shorter than the rule" in why and "needs 90" in why


def test_the_same_short_exposure_is_caught_when_the_rule_is_faster():
    rec = recording([(2.0, 4.0, [PERSON, VEST])])
    s, _ = run(rec, Truth("clip", (episode(end=4.0),)), open_after=1.0)
    assert s.recall == 1.0


def test_no_person_detected_is_diagnosed_as_a_detector_problem():
    rec = recording([(2.0, 6.0, [VEST])])  # vest seen, nobody
    s, _ = run(rec, Truth("clip", (episode(),)))
    assert "no person was judged" in s.missed[0].diagnosis[0]


def test_a_person_wearing_a_helmet_is_not_a_violation_and_the_incident_would_be_false():
    rec = recording([(2.0, 8.0, [PERSON, VEST, HELMET])])
    s, res = run(rec, Truth("clip", ()))
    assert res.incidents() == [] and s.precision is None and s.recall is None


def test_incident_with_no_matching_episode_is_a_false_alarm():
    rec = recording([(1.0, 8.0, [PERSON, VEST])])
    s, _ = run(rec, Truth("clip", (episode(id="elsewhere", region=(0.0, 0.0, 0.1, 0.1)),)))
    assert len(s.false_alarms) == 1 and s.precision == 0.0 and s.recall == 0.0


def test_unclear_episodes_are_neither_rewarded_nor_punished():
    rec = recording([(1.0, 8.0, [PERSON, VEST])])
    s, _ = run(rec, Truth("clip", (episode(start=1.0, end=8.0, unclear=True),)))
    assert s.ignored == 1 and not s.false_alarms and s.recall is None


def test_a_second_incident_on_one_episode_counts_as_a_duplicate_not_a_false_alarm():
    gone = [(0.5, 4.5, [PERSON, VEST]), (9.0, 13.0, [PERSON, VEST])]  # away 4.5 s: longer than the 3 s patience
    rec = recording(gone, seconds=13.5)
    s, res = run(rec, Truth("clip", (episode(start=0.5, end=13.0),)))
    assert len(res.incidents()) == 2 and s.duplicates == 1 and not s.false_alarms
    assert s.recall == 1.0 and s.precision == 1.0


def test_wrong_rule_does_not_match():
    rec = recording([(1.0, 8.0, [PERSON, VEST])])
    s, _ = run(rec, Truth("clip", (episode(rule="no_vest", start=1.0, end=8.0),)))
    assert s.recall == 0.0 and len(s.false_alarms) == 1


def test_recording_round_trip_and_damage(tmp_path):
    rec = recording([(0.0, 1.0, [PERSON, VEST, HELMET])], seconds=2.0)
    path = tmp_path / "r.jsonl.gz"
    save_recording(rec, path)
    back = load_recording(path)
    assert back.fps == FPS and len(back.frames) == 60 and back.frames[0][2][0].class_name == "person"
    assert back.frames[0][2][0].box.x1 == 300.0
    with pytest.raises(RecordingError):
        load_recording(tmp_path / "missing.gz")
    bad = tmp_path / "bad.gz"
    bad.write_bytes(b"not gzip")
    with pytest.raises(RecordingError):
        load_recording(bad)


def test_truth_file_validation(tmp_path):
    good = tmp_path / "t.yaml"
    good.write_text("clip: a\nepisodes:\n  - {id: x, rule: no_helmet, start: 1, end: 2, region: [0, 0, 1, 1]}\n")
    assert load_truth(good).episodes[0].id == "x"
    for text in (
        "clip: a\nepisodes: 3\n",
        "clip: a\nepisodes:\n  - {id: x, rule: r, start: 2, end: 1, region: [0, 0, 1, 1]}\n",
        "clip: a\nepisodes:\n  - {id: x, rule: r, start: 1, end: 2, region: [0, 0, 2, 1]}\n",
        "clip: a\nepisodes:\n  - {id: x, rule: r, start: 1, end: 2, region: [0.5, 0, 0.2, 1]}\n",
        "clip: a\nepisodes:\n  - {id: x, rule: r, start: 1, end: 2, region: [0, 0, 1, 1]}\n  - {id: x, rule: r, start: 1, end: 2, region: [0, 0, 1, 1]}\n",
        "clip: a\nepisodes:\n  - {rule: r}\n",
    ):
        bad = tmp_path / "b.yaml"
        bad.write_text(text)
        with pytest.raises(TruthError):
            load_truth(bad)


# ---- recording from a real (tiny) video file, and the two command-line tools
def _tiny_video(path, frames=12, fps=10):
    import cv2
    import numpy as np

    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for _ in range(frames):
        out.write(np.zeros((48, 64, 3), dtype=np.uint8))
    out.release()


class _Counting:
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return [Detection("person", 0.8, Box(10, 5, 30, 40))]


def test_record_video_keeps_every_stride_th_frame(tmp_path):
    from pipeline.replay import record_video

    video = tmp_path / "v.mp4"
    _tiny_video(video)
    detector = _Counting()
    rec = record_video(video, detector, stride=3, detector_info={"x": 1})
    assert (rec.width, rec.height, rec.stride) == (64, 48, 3)
    assert [f[0] for f in rec.frames] == [0, 3, 6, 9] and detector.calls == 4
    assert rec.frames[1][1] == pytest.approx(0.3, abs=0.01)
    with pytest.raises(RecordingError):
        record_video(tmp_path / "nope.mp4", detector)
    with pytest.raises(ValueError):
        record_video(video, detector, stride=0)


def test_replay_eval_cli_writes_the_report_and_the_mistake_record(tmp_path):
    import json

    import scripts.replay_eval as cli

    rec = recording([(2.0, 4.0, [PERSON, VEST])])
    rec = Recording("cam.mp4", *[getattr(rec, k) for k in ("width", "height", "fps", "stride", "detector", "frames")])
    save_recording(rec, tmp_path / "rec" / "cam.jsonl.gz")
    (tmp_path / "truth").mkdir()
    (tmp_path / "truth" / "cam.yaml").write_text(
        "clip: cam\nepisodes:\n  - {id: e1, rule: no_helmet, start: 2.0, end: 4.0, region: [0.3, 0, 0.9, 1]}\n")
    code = cli.main(["--recordings", str(tmp_path / "rec"), "--truth", str(tmp_path / "truth"),
                     "--safety-config", str(tmp_path / "none.yaml"), "--set", "open_after_seconds=3,1",
                     "--out", str(tmp_path / "out")])
    assert code == 0
    report = (tmp_path / "out" / "report.md").read_text()
    assert "| open_after_seconds=3 | 0/1 |" in report and "| open_after_seconds=1 | 1/1 |" in report
    mistakes = json.loads((tmp_path / "out" / "mistakes.json").read_text())  # the FIRST setting's errors
    assert mistakes[0]["kind"] == "missed" and mistakes[0]["episode"] == "e1" and mistakes[0]["why"]


def test_replay_eval_cli_rejects_bad_sweeps_and_empty_input(tmp_path):
    import scripts.replay_eval as cli

    with pytest.raises(SystemExit):
        cli.parse_sets(["colour=1"])
    with pytest.raises(SystemExit):
        cli.parse_sets(["open_after_seconds=abc"])
    assert cli.parse_sets(["open_after_seconds=1,2", "memory_seconds=0,5"]).__len__() == 4
    assert cli.main(["--recordings", str(tmp_path), "--truth", str(tmp_path)]) == 1


def test_replay_eval_lists_incidents_for_clips_without_truth(tmp_path):
    import scripts.replay_eval as cli

    rec = recording([(1.0, 8.0, [PERSON, VEST])])
    rec = Recording("free.mp4", *[getattr(rec, k) for k in ("width", "height", "fps", "stride", "detector", "frames")])
    save_recording(rec, tmp_path / "rec" / "free.jsonl.gz")
    (tmp_path / "truth").mkdir()
    code = cli.main(["--recordings", str(tmp_path / "rec"), "--truth", str(tmp_path / "truth"),
                     "--set", "open_after_seconds=3,10", "--out", str(tmp_path / "out"),
                     "--safety-config", str(tmp_path / "none.yaml")])
    assert code == 0
    report = (tmp_path / "out" / "report.md").read_text()
    assert "| free | open_after_seconds=3 | 1 |" in report and "| free | open_after_seconds=10 | 0 |" in report
    assert "no_helmet track 1" in report
