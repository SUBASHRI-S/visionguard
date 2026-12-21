"""Tests for POST /api/v1/detect: judging a single image through the same detector and safety
rules the video pipeline uses for one frame, without tracking or multi-frame incidents."""
import cv2
import numpy as np
import pytest

from tests.test_analyses import W, H, ROOT, Scripted, make_client, person_no_helmet


def encode_image(width=W, height=H, color=(128, 128, 128)) -> bytes:
    frame = np.full((height, width, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


def post_image(client, data=None, name="site.jpg", content_type="image/jpeg", body=None, **fields):
    body = encode_image() if body is None else body
    return client.post("/api/v1/detect", files={"file": (name, body, content_type)}, data=fields)


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path, lambda: Scripted()) as c:
        yield c


def test_detects_a_violation_in_a_single_image(client):
    r = post_image(client)
    assert r.status_code == 200
    body = r.json()
    assert body["frame_width"] == W and body["frame_height"] == H
    assert body["camera_id"] == "site"  # derived from the file name, like the video endpoint
    assert len(body["people"]) == 1
    person = body["people"][0]
    assert person["helmet"] == "no" and person["vest"] == "yes"
    assert any(v["rule_id"] == "no_helmet" for v in body["violations"])
    assert body["outside_work_area"] == []
    assert "detect" in body["timings_ms"]


def test_an_empty_scene_has_no_people_or_violations(tmp_path):
    with make_client(tmp_path, lambda: Scripted(frames=0)) as c:
        body = post_image(c).json()
    assert body["people"] == [] and body["violations"] == [] and body["detections"] == []


def test_camera_id_can_be_set_explicitly(client):
    body = post_image(client, camera_id="loading-dock").json()
    assert body["camera_id"] == "loading-dock"


@pytest.mark.parametrize("name", ["scene.txt", "scene.mp4", "scene"])
def test_non_image_extensions_are_rejected(client, name):
    r = post_image(client, name=name)
    assert r.status_code == 415


def test_unreadable_image_data_is_rejected(client):
    r = post_image(client, body=b"not actually an image")
    assert r.status_code == 422


def test_an_empty_file_is_rejected(client):
    r = post_image(client, body=b"")
    assert r.status_code == 400


def test_an_oversized_image_is_rejected(tmp_path):
    with make_client(tmp_path, lambda: Scripted(), max_upload_mb=1) as c:
        r = post_image(c, body=b"x" * (2 * 1024 * 1024))
        assert r.status_code == 413


def test_a_work_area_that_excludes_the_person_hides_them_from_judgement(client):
    # same "far corner" polygon used by the equivalent video test: it does not contain the
    # person's feet, so they must not be judged at all -- only listed as outside the area
    far = '[[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1]]'
    body = post_image(client, work_area=far).json()
    assert body["people"] == [] and body["violations"] == []
    assert len(body["outside_work_area"]) == 1


def test_a_work_area_that_includes_the_person_still_judges_them(client):
    whole_frame = '[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]'
    body = post_image(client, work_area=whole_frame).json()
    assert len(body["people"]) == 1 and body["outside_work_area"] == []


@pytest.mark.parametrize("fields", [{"work_area": "not json"}, {"work_area": "[[0,0],[1,1]]"},
                                    {"zones": '[{"name": "z"}]'}])
def test_bad_zone_data_is_refused(client, fields):
    assert post_image(client, **fields).status_code == 422


def test_detect_image_requires_analysis_to_be_enabled(tmp_path):
    from backend.main import create_app
    from backend.core.config import Settings
    from fastapi.testclient import TestClient

    settings = Settings(db_url=f"sqlite:///{tmp_path / 'a.db'}", evidence_root=tmp_path / "outputs",
                        safety_config=ROOT / "experiments/safety/chosen.yaml")  # no weights: disabled
    (tmp_path / "outputs").mkdir()
    with TestClient(create_app(settings)) as c:
        r = post_image(c)
    assert r.status_code == 503


def test_the_shared_detector_is_loaded_only_once_across_requests(tmp_path):
    loads = []

    def factory():
        loads.append(1)
        return Scripted()

    with make_client(tmp_path, factory) as c:
        assert post_image(c).status_code == 200
        assert post_image(c).status_code == 200
    assert len(loads) == 1, "the model should be loaded lazily once and reused, not per request"


def test_detect_image_endpoint_requires_a_token(tmp_path):
    from backend.main import create_app
    from backend.core.config import Settings
    from fastapi.testclient import TestClient
    from backend.core.auth import hash_password

    settings = Settings(
        db_url=f"sqlite:///{tmp_path / 'a.db'}", evidence_root=tmp_path / "outputs",
        safety_config=ROOT / "experiments/safety/chosen.yaml",
        admin_password_hash=hash_password("a-real-password"), jwt_secret="z" * 32)
    (tmp_path / "outputs").mkdir()
    with TestClient(create_app(settings, detector_factory=lambda: Scripted())) as c:
        r = post_image(c)
    assert r.status_code == 401
