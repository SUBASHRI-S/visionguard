from pipeline.frame_report import box_shape, describe_frame, summarise
from safety.contracts import Box, Detection


def det(name, conf, x1=0, y1=0, x2=100, y2=200):
    return Detection(name, conf, Box(x1, y1, x2, y2))


def test_summary_separates_strong_and_weak_per_class():
    got = {s.name: s for s in summarise([det("person", 0.9), det("person", 0.2), det("vest", 0.5)])}
    assert (got["person"].strong, got["person"].weak, got["person"].best) == (1, 1, 0.9)
    assert (got["vest"].strong, got["vest"].weak) == (1, 0)
    assert got["helmet"].best is None and got["forklift"].strong == 0


def test_box_shape_is_a_share_of_the_frame():
    assert box_shape(det("person", 0.9, 0, 0, 100, 400), 1000, 800) == "10% wide x 50% tall"


def test_describe_marks_weak_detections_and_flags_an_invisible_worker():
    text = describe_frame("t=3s", [det("vest", 0.8), det("person", 0.2)], 1000, 1000)
    assert "~person" in text and " vest " in text
    assert "NOTE: a vest is detected but no person is confident enough" in text


def test_no_note_when_the_person_is_confident():
    assert "NOTE" not in describe_frame("t", [det("vest", 0.8), det("person", 0.9)], 1000, 1000)
    assert "NOTE" not in describe_frame("t", [], 1000, 1000)
