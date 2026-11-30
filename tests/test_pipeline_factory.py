import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_analyses import Scripted, make_video  # noqa: E402

from incidents.store import IncidentStore
from incidents.temporal import TemporalConfig
from pipeline.factory import PipelineOptions, build_pipeline
from safety.zones import Zone


def test_options_are_validated():
    with pytest.raises(ValueError):
        PipelineOptions(camera_id="")
    with pytest.raises(ValueError):
        PipelineOptions(camera_id="c", stride=0)
    with pytest.raises(ValueError):
        PipelineOptions(camera_id="c", memory_seconds=-1)


def test_seconds_become_frames_using_the_video_fps_and_stride():
    pipeline = build_pipeline(Scripted(), fps=20.0, options=PipelineOptions(
        camera_id="c", stride=2, open_after_seconds=3.0, close_after_seconds=2.0))
    # 3 s at 20 fps with every 2nd frame processed = 30 processed frames
    assert pipeline.incidents.config.open_after_frames == 30
    assert pipeline.incidents.config.close_after_frames == 20


def test_fps_is_needed_unless_timing_is_given_in_frames():
    options = PipelineOptions(camera_id="c")
    with pytest.raises(ValueError):
        build_pipeline(Scripted(), options=options)
    explicit = TemporalConfig(open_after_frames=5, close_after_frames=4, track_lost_seconds=1.0)
    assert build_pipeline(Scripted(), options=options, temporal=explicit).incidents.config is explicit


def test_memory_zones_and_work_area_are_wired_in():
    square = Zone.from_dict({"name": "area", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]})
    on = build_pipeline(Scripted(), fps=10, options=PipelineOptions(camera_id="c", zones=[square], work_area=square))
    assert on.memory is not None and on.work_area is square and on.zones == (square,)
    off = build_pipeline(Scripted(), fps=10, options=PipelineOptions(camera_id="c", memory_seconds=0))
    assert off.memory is None


def test_safety_config_reaches_the_engine():
    pipeline = build_pipeline(Scripted(), fps=10, options=PipelineOptions(
        camera_id="c", safety_config={"ppe": {"helmet_min_confidence": 0.7, "reference_height_px": 360}}))
    assert pipeline.engine.ppe_config.helmet_min_confidence == 0.7
    assert pipeline.engine.ppe_config.reference_height_px == 360


def test_close_run_ends_only_active_incidents_of_that_run(tmp_path):
    from test_api import transition

    store = IncidentStore(f"sqlite:///{tmp_path / 's.db'}")
    store.create_schema()
    a = store.record_transition(transition(track=1), run_id="r1")
    b = store.record_transition(transition(rule="no_vest", track=2), run_id="r1")
    store.record_transition(transition("closed", rule="no_vest", track=2, ts=8, reason="cleared"), run_id="r1")
    other = store.record_transition(transition(track=3), run_id="r2")
    assert store.close_run("r1", reason="analysis_cancelled") == 1  # only incident a was still active
    first, second, third = store.get(a), store.get(b), store.get(other)
    assert (first.active, first.end_reason) == (False, "analysis_cancelled")
    assert second.end_reason == "cleared"  # an incident that ended normally is left alone
    assert third.active is True
    assert store.close_run("r1", reason="again") == 0
    with pytest.raises(ValueError):
        store.close_run("", reason="x")


def test_command_line_script_still_runs_through_the_factory(tmp_path, monkeypatch):
    import scripts.run_video as cli

    monkeypatch.setattr(cli, "YoloDetector", lambda weights, imgsz, conf, device: Scripted())
    video = make_video(tmp_path / "clip.mp4")
    out, db = tmp_path / "out", f"sqlite:///{tmp_path / 'cli.db'}"
    code = cli.main([str(video), "--imgsz", "960", "--person-weights", "none", "--out", str(out), "--no-video", "--db", db,
                     "--run-id", "cli-run", "--camera-id", "gate"])
    assert code in (0, None)
    summary = json.loads((out / "clip" / "summary.json").read_text())
    assert len(summary["incidents"]) == 1 and summary["incidents"][0]["rule_id"] == "no_helmet"
    assert summary["safety_config"]["ppe"]["reference_height_px"] == 360
    stored, total = IncidentStore(db).list_incidents(run_id="cli-run")
    assert total == 1 and stored[0].camera_id == "gate"


def test_command_line_script_reports_bad_settings_cleanly(tmp_path, monkeypatch):
    import scripts.run_video as cli

    monkeypatch.setattr(cli, "YoloDetector", lambda weights, imgsz, conf, device: Scripted())
    video = make_video(tmp_path / "clip.mp4", frames=10)
    with pytest.raises(SystemExit) as caught:
        cli.main([str(video), "--imgsz", "960", "--person-weights", "none", "--out", str(tmp_path / "o"), "--stride", "0"])
    assert "cannot start" in str(caught.value)


def test_detector_floor_is_the_trackers_low_threshold_but_never_above_conf():
    from pipeline.factory import detector_floor

    assert detector_floor(0.35) == 0.1
    assert detector_floor(0.05) == 0.05
    assert detector_floor(0.35, {"track_low_thresh": 0.2}) == 0.2


def test_factory_passes_min_confidence_to_the_pipeline():
    options = PipelineOptions(camera_id="c", min_confidence=0.4)
    assert build_pipeline(object(), options=options, fps=30).min_confidence == 0.4


# ---- people from a general model, PPE from the trained one
def test_combined_detector_takes_people_from_the_person_model_only():
    from pipeline.detector import CombinedDetector
    from safety.contracts import Box, Detection

    class Fixed:
        def __init__(self, items):
            self.items = items

        def detect(self, frame):
            return list(self.items)

    ppe = Fixed([Detection("person", 0.9, Box(0, 0, 10, 10)), Detection("helmet", 0.8, Box(1, 1, 3, 3)),
                 Detection("vest", 0.7, Box(2, 2, 8, 8))])
    people = Fixed([Detection("person", 0.6, Box(0, 0, 50, 90)), Detection("helmet", 0.9, Box(5, 5, 6, 6))])
    got = CombinedDetector(ppe, people).detect(None)
    assert sorted((d.class_name, d.confidence) for d in got) == [("helmet", 0.8), ("person", 0.6), ("vest", 0.7)]


def test_person_model_reference_rules():
    from pipeline.detector import is_person_model_ref

    assert is_person_model_ref("yolo11s.pt") and is_person_model_ref("yolov8n.pt")
    assert not is_person_model_ref("yolo11.pt") and not is_person_model_ref("evil.pt")
    assert not is_person_model_ref("http://example.com/yolo11s.pt")


def test_person_weights_setting_is_validated(tmp_path):
    from backend.core.config import Settings, SettingsError

    assert Settings.from_env({"VG_PERSON_WEIGHTS": "yolo11s.pt"}).person_weights == "yolo11s.pt"
    weights = tmp_path / "p.pt"
    weights.write_bytes(b"x")
    assert Settings.from_env({"VG_PERSON_WEIGHTS": str(weights)}).person_weights == str(weights)
    with pytest.raises(SettingsError):
        Settings.from_env({"VG_PERSON_WEIGHTS": "downloads/unknown.pt"})
    assert Settings().person_weights == "yolo11s.pt"  # on by default (Finding 5)
    for off in ("off", "NONE", "same"):
        assert Settings.from_env({"VG_PERSON_WEIGHTS": off}).person_weights is None
    assert Settings.from_env({}).person_weights == "yolo11s.pt"


def test_cli_builds_a_combined_detector_by_default(tmp_path, monkeypatch):
    """Without --person-weights the people come from the general model (Finding 5)."""
    import scripts.run_video as cli
    from pipeline.detector import CombinedDetector

    built = {}

    class Fake:
        def __init__(self, *a, **k):
            built.setdefault("made", []).append((type(self).__name__, a, k))

        def detect(self, frame):
            return []

    class FakePerson(Fake):
        pass

    monkeypatch.setattr(cli, "YoloDetector", Fake)
    monkeypatch.setattr(cli, "YoloPersonDetector", FakePerson)
    seen = {}
    monkeypatch.setattr(cli, "build_pipeline", lambda detector, **k: seen.setdefault("detector", detector) and (_ for _ in ()).throw(SystemExit(0)))
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"x")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    monkeypatch.setattr(cli, "probe_fps", lambda p: 30.0)
    with pytest.raises(SystemExit):
        cli.main([str(video), "--weights", str(weights), "--imgsz", "960", "--out", str(tmp_path / "o")])
    assert isinstance(seen["detector"], CombinedDetector)
    person_args = [m for m in built["made"] if m[0] == "FakePerson"][0]
    assert person_args[1][0] == "yolo11s.pt"
