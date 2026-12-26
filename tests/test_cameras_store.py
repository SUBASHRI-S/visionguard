import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from cameras.store import CameraAlreadyExists, CameraNotFound, CameraStore


@pytest.fixture
def store():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    s = CameraStore(engine)
    s.create_schema()
    return s


def test_create_and_get(store):
    created = store.create("dock_1", name="Loading dock 1")
    assert created.id == "dock_1" and created.name == "Loading dock 1" and created.enabled is True
    assert created.source is None
    assert created.work_area is None and created.zones == [] and created.safety_config is None
    fetched = store.get("dock_1")
    assert fetched == created


def test_create_defaults_enabled_true_but_can_be_disabled(store):
    camera = store.create("dock_2", name="Loading dock 2", enabled=False)
    assert camera.enabled is False


def test_create_rejects_a_duplicate_id(store):
    store.create("dock_1", name="Loading dock 1")
    with pytest.raises(CameraAlreadyExists):
        store.create("dock_1", name="Another name")


def test_get_raises_for_an_unknown_id(store):
    with pytest.raises(CameraNotFound):
        store.get("missing")


def test_list_is_ordered_by_id(store):
    store.create("b_cam", name="B")
    store.create("a_cam", name="A")
    assert [c.id for c in store.list()] == ["a_cam", "b_cam"]


def test_update_changes_only_the_given_fields(store):
    store.create("dock_1", name="Loading dock 1")
    updated = store.update("dock_1", name="Renamed")
    assert updated.name == "Renamed" and updated.enabled is True and updated.source is None
    updated = store.update("dock_1", enabled=False)
    assert updated.name == "Renamed" and updated.enabled is False and updated.source is None


def test_update_raises_for_an_unknown_id(store):
    with pytest.raises(CameraNotFound):
        store.update("missing", name="x")


def test_delete_removes_the_camera(store):
    store.create("dock_1", name="Loading dock 1")
    store.delete("dock_1")
    with pytest.raises(CameraNotFound):
        store.get("dock_1")


def test_delete_raises_for_an_unknown_id(store):
    with pytest.raises(CameraNotFound):
        store.delete("missing")


def test_set_zones_stores_the_work_area_and_zone_list(store):
    store.create("dock_1", name="Loading dock 1")
    work_area = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
    zones = [{"name": "forbidden", "polygon": [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2]]}]
    updated = store.set_zones("dock_1", work_area=work_area, zones=zones)
    assert updated.work_area == work_area and updated.zones == zones
    assert store.get("dock_1").zones == zones


def test_set_zones_can_clear_back_to_none_and_empty(store):
    work_area = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
    store.create("dock_1", name="Loading dock 1")
    store.set_zones("dock_1", work_area=work_area, zones=[{"name": "z", "polygon": work_area}])
    cleared = store.set_zones("dock_1", work_area=None, zones=[])
    assert cleared.work_area is None and cleared.zones == []


def test_set_zones_raises_for_an_unknown_id(store):
    with pytest.raises(CameraNotFound):
        store.set_zones("missing", work_area=None, zones=[])


def test_set_rules_stores_and_clears_the_safety_config(store):
    store.create("dock_1", name="Loading dock 1")
    config = {"enabled_rules": ["no_helmet"], "ppe": {"helmet_min_confidence": 0.7}}
    updated = store.set_rules("dock_1", safety_config=config)
    assert updated.safety_config == config
    cleared = store.set_rules("dock_1", safety_config=None)
    assert cleared.safety_config is None


def test_set_rules_raises_for_an_unknown_id(store):
    with pytest.raises(CameraNotFound):
        store.set_rules("missing", safety_config=None)


# -- source (live camera) --

def test_set_source_stores_and_clears_it(store):
    store.create("dock_1", name="Loading dock 1")
    updated = store.set_source("dock_1", source="0")
    assert updated.source == "0"
    cleared = store.set_source("dock_1", source=None)
    assert cleared.source is None

def test_set_source_raises_for_an_unknown_id(store):
    with pytest.raises(CameraNotFound):
        store.set_source("missing", source="rtsp://example.com/stream")


def test_create_with_source(store):
    created = store.create("dock_1", name="Dock 1", source="0")
    assert created.source == "0"


def test_create_schema_is_idempotent(store):
    store.create_schema()
    store.create("dock_1", name="Loading dock 1")
    assert [c.id for c in store.list()] == ["dock_1"]
