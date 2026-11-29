"""The same scene must give the same answer at any resolution (when a reference height is set)."""
import pytest

from safety.association import associate
from safety.config import (
    PPEConfig,
    ProximityConfig,
    SafetyConfigError,
    ZoneConfig,
    scaled_px,
)
from safety.contracts import Box, Detection
from safety.engine import SafetyEngine
from safety.proximity import check_proximity
from safety.zones import Zone, person_in_zone


def det(name, x1, y1, x2, y2, conf=0.9):
    return Detection(name, conf, Box(x1, y1, x2, y2))


def scene(scale: float):
    """One person without a helmet, wearing a vest, in a 640 x 360 frame multiplied by ``scale``."""
    boxes = [
        ("person", 300, 100, 380, 250),  # 150 px tall at scale 1: well above the 80 px limit
        ("vest", 310, 140, 370, 200),
    ]
    return [det(n, x1 * scale, y1 * scale, x2 * scale, y2 * scale) for n, x1, y1, x2, y2 in boxes]


def small_scene(scale: float):
    """A person only 60 px tall at scale 1: too small to judge in a 360 p frame."""
    return [det("person", 300 * scale, 100 * scale, 330 * scale, 160 * scale)]


@pytest.mark.parametrize("scale", [1, 2, 3, 0.5])
def test_same_scene_same_answer_at_any_size_with_reference(scale):
    cfg = PPEConfig(reference_height_px=360)
    status = associate(scene(scale), 640 * scale, 360 * scale, cfg)[0]
    assert (status.helmet, status.vest) == ("no", "yes")


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_small_person_is_unknown_at_every_size_with_reference(scale):
    cfg = PPEConfig(reference_height_px=360)
    status = associate(small_scene(scale), 640 * scale, 360 * scale, cfg)[0]
    assert status.helmet == "unknown"
    assert "person too small to judge" in status.reasons


def test_without_reference_pixels_are_plain_pixels_as_before():
    # 60 px person scaled 3x is 180 px: judged when the limit is a fixed 80 px.
    status = associate(small_scene(3), 1920, 1080, PPEConfig())[0]
    assert status.helmet == "no"
    # the same scaled person is correctly 'too small' once the limit follows the frame size
    status = associate(small_scene(3), 1920, 1080, PPEConfig(reference_height_px=360))[0]
    assert status.helmet == "unknown"


def test_scaled_px_arithmetic():
    assert scaled_px(80, 1080, 360) == 240
    assert scaled_px(80, 360, 360) == 80
    assert scaled_px(80, 720, None) == 80
    assert scaled_px(5, 180, 360) == 2.5


def test_edge_margin_scales_too():
    # head 12 px below the top edge of a 1080 frame: cut off at the 360 p margin (5 -> 15 px)
    person = [det("person", 800, 12, 1000, 500)]
    flagged = associate(person, 1920, 1080, PPEConfig(reference_height_px=360))[0]
    assert any("cut off by the top" in r for r in flagged.reasons)
    plain = associate(person, 1920, 1080, PPEConfig())[0]
    assert not any("cut off by the top" in r for r in plain.reasons)


def test_zone_edge_margin_scales():
    zone = Zone.from_dict(
        {"name": "z", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}
    )
    person = det("person", 800, 600, 900, 1070)  # feet 10 px above the bottom of a 1080 frame
    assert person_in_zone(person, zone, 1920, 1080, ZoneConfig(reference_height_px=360)).answer == "unknown"
    assert person_in_zone(person, zone, 1920, 1080, ZoneConfig()).answer == "yes"


def test_proximity_min_height_scales():
    from safety.contracts import PPEStatus

    person = det("person", 100, 300, 140, 420)  # 120 px tall in a 1080 frame: small there
    status = PPEStatus(0, person, "yes", "yes")
    forklift = [det("forklift", 150, 300, 300, 420)]
    cfg_ref = ProximityConfig(reference_height_px=360)
    assert check_proximity([status], forklift, 1080, cfg_ref)[0].near == "unknown"
    assert check_proximity([status], forklift, 1080, ProximityConfig())[0].near == "yes"


@pytest.mark.parametrize("bad", [0, 5, -3, 100000, True, "360"])
def test_bad_reference_is_rejected(bad):
    for cls in (PPEConfig, ZoneConfig, ProximityConfig):
        with pytest.raises(SafetyConfigError):
            cls(reference_height_px=bad)


def test_engine_reads_reference_from_config_and_chosen_file():
    import yaml
    from pathlib import Path

    data = yaml.safe_load(Path("experiments/safety/chosen.yaml").read_text())
    engine = SafetyEngine.from_config(data)
    assert engine.ppe_config.reference_height_px == 360
    assert engine.ppe_config.helmet_min_confidence == 0.60
