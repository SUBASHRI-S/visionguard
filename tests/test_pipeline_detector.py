"""Unit tests for the pure parts of pipeline/detector.py.

results_to_detections and is_person_model_ref never touch a model or the filesystem's model
weights, so they are tested directly here instead of only indirectly through a loaded YOLO model
(which test_detector.py used to do, against unrelated dead code -- see docs/ROADMAP.md item 6).
"""
from pathlib import Path

from pipeline.detector import is_person_model_ref, results_to_detections
from safety.contracts import FORKLIFT, HELMET, PERSON, VEST

NAMES = {0: PERSON, 1: HELMET, 2: VEST, 3: FORKLIFT, 4: "bicycle"}


def test_converts_raw_arrays_into_detections():
    out = results_to_detections(NAMES, [[1.0, 2.0, 3.0, 4.0]], [0.9], [0])
    assert len(out) == 1
    d = out[0]
    assert d.class_name == PERSON and d.confidence == 0.9
    assert (d.box.x1, d.box.y1, d.box.x2, d.box.y2) == (1.0, 2.0, 3.0, 4.0)


def test_classes_outside_this_project_are_dropped():
    out = results_to_detections(NAMES, [[0, 0, 1, 1]], [0.9], [4])  # "bicycle"
    assert out == []


def test_an_unknown_class_id_is_dropped_not_a_crash():
    out = results_to_detections(NAMES, [[0, 0, 1, 1]], [0.9], [99])
    assert out == []


def test_an_empty_or_inverted_box_is_dropped():
    out = results_to_detections(NAMES, [[5, 5, 5, 5], [5, 5, 4, 4]], [0.9, 0.9], [0, 0])
    assert out == []


def test_keeps_every_known_class():
    xyxy = [[0, 0, 1, 1]] * 4
    conf = [0.5] * 4
    cls = [0, 1, 2, 3]
    out = results_to_detections(NAMES, xyxy, conf, cls)
    assert {d.class_name for d in out} == {PERSON, HELMET, VEST, FORKLIFT}


def test_is_person_model_ref_accepts_official_yolo_names():
    assert is_person_model_ref("yolo11n.pt")
    assert is_person_model_ref("yolov8s.pt")
    assert not is_person_model_ref("yolo11n.onnx")
    assert not is_person_model_ref("not_a_real_file.pt")


def test_is_person_model_ref_accepts_an_existing_file(tmp_path: Path):
    weights = tmp_path / "custom_weights.pt"
    weights.write_bytes(b"not a real model, just needs to exist")
    assert is_person_model_ref(str(weights))
