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


# --- portrait video: scale by the long side, not the height -------------------------------------
from safety.config import scale_height  # noqa: E402


def test_scale_height_is_the_height_for_16_9_landscape():
    assert scale_height(640, 360) == 360
    assert scale_height(1920, 1080) == 1080
    assert scale_height(None, 720) == 720


def test_portrait_frame_scales_like_its_landscape_twin():
    # a 2160 x 3840 phone video holds the same picture as a 3840 x 2160 landscape one
    assert scale_height(2160, 3840) == scale_height(3840, 2160) == 2160


def test_person_in_a_portrait_4k_frame_is_judged():
    """600 px tall in a 2160 x 3840 frame. Judging by frame height (3840) would demand 853 px and
    call this person 'unknown'; by the long side the limit is 480 px and the helmet is judged."""
    person = det("person", 800, 1000, 1000, 1600)
    status = associate([person], 2160, 3840, PPEConfig(reference_height_px=360))[0]
    assert status.helmet == "no"
    assert "person too small to judge" not in status.reasons


def test_a_really_small_person_in_a_portrait_frame_is_still_unknown():
    person = det("person", 800, 1000, 900, 1300)  # 300 px tall, limit is 480
    status = associate([person], 2160, 3840, PPEConfig(reference_height_px=360))[0]
    assert status.helmet == "unknown"
    assert "person too small to judge" in status.reasons
