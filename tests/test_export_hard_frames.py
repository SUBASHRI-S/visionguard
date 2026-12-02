from safety.contracts import Box
from scripts.export_hard_frames import yolo_line


def test_yolo_line_is_normalised_and_clipped():
    assert yolo_line(2, Box(100, 50, 300, 250), 400, 500) == "2 0.500000 0.300000 0.500000 0.400000"
    assert yolo_line(0, Box(-20, 0, 40, 100), 200, 100) == "0 0.100000 0.500000 0.200000 1.000000"
