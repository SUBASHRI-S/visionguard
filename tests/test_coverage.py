"""A run with no violations must still say how much it could actually judge."""
from pipeline.report import TrackLog, to_markdown
from safety.contracts import Box, Detection, PPEStatus


class _Result:
    def __init__(self, frame, statuses, tracks):
        self.frame_index, self.timestamp = frame, frame / 10
        self.statuses, self.track_ids = statuses, tracks


def status(index, helmet, vest, reasons=()):
    person = Detection("person", 0.9, Box(0, 0, 10, 20))
    return PPEStatus(person_index=index, person=person, helmet=helmet, vest=vest, is_operator=False,
                     helmet_detection=None, vest_detection=None, reasons=tuple(reasons))


def test_coverage_counts_judged_and_unjudged_people_and_reasons():
    log = TrackLog()
    for frame in range(4):
        log.add(_Result(frame, [
            status(0, "yes", "yes"),
            status(1, "unknown", "unknown", ["person too small to judge"]),
            status(2, "unknown", "unknown", ["helmet detection weak (0.41)"]),
        ], {0: 1, 1: 2, 2: 3}))
    cov = log.coverage()
    assert (cov["people"], cov["people_judged"], cov["people_unjudged"]) == (3, 1, 2)
    assert cov["helmet"] == {"yes": 4, "no": 0, "unknown": 8}
    assert cov["reasons"]["person too small to judge"] == 4  # once per person-frame
    assert cov["reasons"]["helmet detection weak"] == 4


def test_a_person_seen_once_without_a_helmet_counts_as_judged():
    log = TrackLog()
    log.add(_Result(0, [status(0, "no", "unknown", ["x"])], {0: 7}))
    assert log.coverage()["people_judged"] == 1


def test_empty_run_has_zero_coverage():
    cov = TrackLog().coverage()
    assert cov["people"] == 0 and cov["people_unjudged"] == 0 and cov["reasons"] == {}


def test_remembered_equipment_reasons_are_grouped_whatever_the_time():
    log = TrackLog()
    for i, seconds in enumerate(("0.1", "0.4", "0.9")):
        log.add(_Result(i, [status(0, "yes", "unknown", [f"vest not detected now but seen {seconds}s ago"])], {0: 1}))
    assert log.coverage()["reasons"] == {"vest not detected now but seen a moment ago": 3}
