"""Thresholds for PPE association, validated at load time.

Defaults are PLACEHOLDERS chosen from the structure of the problem, not tuned on data. Real
values must be chosen on validation detections and recorded with the experiment that chose them.
"""
from dataclasses import dataclass, fields
from typing import Any


def scaled_px(value: float, frame_height: int, reference_height_px: float | None) -> float:
    """Scale a pixel threshold to the size of the frame being judged.

    Pixel thresholds only mean something at one resolution. If ``reference_height_px`` is given,
    ``value`` is read as "this many pixels in a frame that tall" and is scaled by
    ``frame_height / reference_height_px``. ``None`` keeps the value as plain pixels.
    """
    if reference_height_px is None:
        return value
    return value * frame_height / reference_height_px


def scale_height(frame_width: int | None, frame_height: int) -> float:
    """The height a 16:9 landscape frame with the same long side would have.

    Thresholds are tuned on 16:9 landscape frames, where "height / 360" is also "long side / 640".
    What matters to a detector is how big a person is compared with the long side of its input
    (the image is shrunk until the long side fits). Using the long side keeps a 2160 x 3840
    portrait phone video comparable to a 3840 x 2160 landscape one. For 16:9 landscape frames the
    result equals ``frame_height``, so earlier settings keep their meaning.
    """
    if frame_width is None:
        return float(frame_height)
    return max(frame_width, frame_height) * 9 / 16


def _check_reference(reference_height_px: Any, errors: list[str]) -> None:
    if reference_height_px is None:
        return
    if isinstance(reference_height_px, bool) or not isinstance(reference_height_px, (int, float)):
        errors.append("reference_height_px must be a number or null")
    elif not 16 <= reference_height_px <= 10000:
        errors.append("reference_height_px must be between 16 and 10000")


class SafetyConfigError(ValueError):
    """Raised when a safety configuration is invalid. ``errors`` lists every problem."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class PPEConfig:
    head_region_fraction: float = 0.25   # top share of the person box that counts as the head
    torso_top_fraction: float = 0.20     # torso region runs from here ...
    torso_bottom_fraction: float = 0.65  # ... to here, as shares of the person box height
    vest_overlap_threshold: float = 0.5  # share of the vest box that must lie in the torso region
    helmet_min_width_ratio: float = 0.10  # helmet width / person width: sanity bounds
    helmet_max_width_ratio: float = 0.80
    min_person_confidence: float = 0.40  # below this the person is too uncertain to judge
    min_person_height_px: float = 80.0   # smaller people are 'unknown' (small objects are our weak spot)
    edge_margin_px: float = 5.0          # a box this close to an edge may be cut off
    max_occlusion: float = 0.5           # share of a person covered by another person
    operator_containment: float = 0.7    # share of a person inside a forklift box to call them operator
    helmet_min_confidence: float = 0.0   # matched helmet weaker than this -> 'unknown' (0 = off)
    vest_min_confidence: float = 0.0     # same for vests
    # A "person" box that touches the top of the frame, is shorter than this share of the frame height AND
    # narrower than this share of the frame width is only a sliver of something (a jacket on a hook): not judged.
    # 0 = off. The width limit keeps real upper bodies behind a wall (wide and short) judged.
    fragment_max_height_fraction: float = 0.0
    fragment_max_width_fraction: float = 0.08
    fragment_edge_fraction: float = 0.05  # "touches the top" = starts within this share of the frame height
    # None: the *_px values are plain pixels. A number: they were set for a frame this tall and are
    # scaled to the frame being judged, so the same video gives the same answer at any resolution.
    reference_height_px: float | None = None

    def __post_init__(self) -> None:
        errors: list[str] = []

        def unit(name: str, low: float = 0.0, high: float = 1.0) -> None:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(f"{name} must be a number")
            elif not low <= value <= high:
                errors.append(f"{name} must be between {low} and {high}")

        for name in (
            "head_region_fraction", "torso_top_fraction", "torso_bottom_fraction",
            "vest_overlap_threshold", "helmet_min_width_ratio", "helmet_max_width_ratio",
            "min_person_confidence", "max_occlusion", "operator_containment",
            "helmet_min_confidence", "vest_min_confidence",
            "fragment_max_height_fraction", "fragment_max_width_fraction", "fragment_edge_fraction",
        ):
            unit(name)
        unit("min_person_height_px", 0.0, 10000.0)
        unit("edge_margin_px", 0.0, 1000.0)
        _check_reference(self.reference_height_px, errors)
        if not errors:
            if self.head_region_fraction <= 0:
                errors.append("head_region_fraction must be above 0")
            if self.torso_top_fraction >= self.torso_bottom_fraction:
                errors.append("torso_top_fraction must be below torso_bottom_fraction")
            if self.helmet_min_width_ratio >= self.helmet_max_width_ratio:
                errors.append("helmet_min_width_ratio must be below helmet_max_width_ratio")
        if errors:
            raise SafetyConfigError(errors)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PPEConfig":
        """Build from a mapping, rejecting unknown keys so typos cannot pass silently."""
        data = data or {}
        if not isinstance(data, dict):
            raise SafetyConfigError(["ppe config must be a mapping"])
        known = {f.name for f in fields(cls)}
        extra = sorted(set(data) - known)
        if extra:
            raise SafetyConfigError([f"unknown ppe key(s) {extra}"])
        return cls(**data)


def _check_reference_or_raise(reference_height_px: Any) -> None:
    errors: list[str] = []
    _check_reference(reference_height_px, errors)
    if errors:
        raise SafetyConfigError(errors)


def _check_ranges(obj: object, ranges: dict[str, tuple[float, float]]) -> None:
    errors: list[str] = []
    for name, (low, high) in ranges.items():
        value = getattr(obj, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{name} must be a number")
        elif not low <= value <= high:
            errors.append(f"{name} must be between {low} and {high}")
    if errors:
        raise SafetyConfigError(errors)


def _from_mapping(cls: type, data: dict[str, Any] | None, label: str) -> Any:
    data = data or {}
    if not isinstance(data, dict):
        raise SafetyConfigError([f"{label} config must be a mapping"])
    extra = sorted(set(data) - {f.name for f in fields(cls)})
    if extra:
        raise SafetyConfigError([f"unknown {label} key(s) {extra}"])
    return cls(**data)


@dataclass(frozen=True)
class ZoneConfig:
    """When is a person's foot point trustworthy enough to decide 'inside' or 'outside'?"""

    min_person_confidence: float = 0.40
    edge_margin_px: float = 5.0  # feet this close to the bottom edge may be cut off
    reference_height_px: float | None = None  # see PPEConfig

    def __post_init__(self) -> None:
        _check_ranges(self, {"min_person_confidence": (0, 1), "edge_margin_px": (0, 1000)})
        _check_reference_or_raise(self.reference_height_px)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ZoneConfig":
        return _from_mapping(cls, data, "zone")


@dataclass(frozen=True)
class ProximityConfig:
    """Image-space person-to-forklift screening. PLACEHOLDER values, to be tuned on real clips."""

    warn_ratio: float = 1.0  # warn when distance is below this many person-heights
    min_person_confidence: float = 0.40
    min_person_height_px: float = 80.0  # dividing by a tiny height makes the ratio noise
    edge_margin_px: float = 5.0
    reference_height_px: float | None = None  # see PPEConfig

    def __post_init__(self) -> None:
        _check_reference_or_raise(self.reference_height_px)
        _check_ranges(
            self,
            {
                "warn_ratio": (0.01, 20),
                "min_person_confidence": (0, 1),
                "min_person_height_px": (0, 10000),
                "edge_margin_px": (0, 1000),
            },
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ProximityConfig":
        return _from_mapping(cls, data, "proximity")
