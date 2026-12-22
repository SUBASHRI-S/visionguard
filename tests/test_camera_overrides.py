"""Checks that a registered camera's saved zones and safety-rule override actually reach the video
and image analysis endpoints -- not just that the plumbing exists, but that it changes what the
pipeline judges, through the real SafetyEngine, not a mock."""
import time

import pytest

from tests.test_analyses import W, H, Scripted, make_client, make_video, post_video


def create_camera(client, camera_id, **fields):
    assert client.post("/api/v1/cameras", json={"id": camera_id, "name": camera_id, **fields}).status_code == 201


def post_image(client, path=None, name="site.jpg", **fields):
    import cv2
    import numpy as np
    import io

    ok, buf = cv2.imencode(".jpg", np.full((H, W, 3), 128, dtype="uint8"))
    assert ok
    return client.post("/api/v1/detect", files={"file": (name, io.BytesIO(buf.tobytes()), "image/jpeg")}, data=fields)


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path, lambda: Scripted()) as c:
        yield c


# ------------------------------------------------------------------ zones: request vs. registry

def test_a_camera_with_no_saved_zones_behaves_exactly_as_before(client):
    create_camera(client, "dock_1")
    r = post_image(client, camera_id="dock_1")
    assert r.status_code == 200 and r.json()["outside_work_area"] == []


def test_registered_camera_zones_apply_when_the_request_supplies_none(client):
    create_camera(client, "dock_1")
    # the person is at x in [300, 380]; a work area that excludes that region hides them
    work_area = [[0.0, 0.0], [0.3, 0.0], [0.3, 1.0], [0.0, 1.0]]
    client.put("/api/v1/cameras/dock_1/zones", json={"work_area": work_area, "zones": []})
    r = post_image(client, camera_id="dock_1")
    assert r.status_code == 200
    assert r.json()["people"] == []
    assert len(r.json()["outside_work_area"]) == 1


def test_a_request_supplied_work_area_wins_over_the_registered_one(client):
    import json

    create_camera(client, "dock_1")
    excluding = [[0.0, 0.0], [0.3, 0.0], [0.3, 1.0], [0.0, 1.0]]
    client.put("/api/v1/cameras/dock_1/zones", json={"work_area": excluding, "zones": []})
    including = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    r = post_image(client, camera_id="dock_1", work_area=json.dumps(including))
    assert r.status_code == 200
    assert len(r.json()["people"]) == 1
    assert r.json()["outside_work_area"] == []


def test_an_unregistered_camera_id_behaves_exactly_as_before(client):
    r = post_image(client, camera_id="not_registered")
    assert r.status_code == 200 and len(r.json()["people"]) == 1


# ------------------------------------------------------------------ rules: the override is a real SafetyEngine

def test_registered_camera_rule_override_applies_to_a_single_image(client):
    create_camera(client, "dock_1")
    r = post_image(client, camera_id="dock_1")
    assert any(v["rule_id"] == "no_helmet" for v in r.json()["violations"])

    client.put("/api/v1/cameras/dock_1/rules", json={"safety_config": {"enabled_rules": ["no_vest"]}})
    r = post_image(client, camera_id="dock_1")
    assert not any(v["rule_id"] == "no_helmet" for v in r.json()["violations"])


def test_rules_override_can_be_cleared_back_to_the_server_default(client):
    create_camera(client, "dock_1")
    client.put("/api/v1/cameras/dock_1/rules", json={"safety_config": {"enabled_rules": ["no_vest"]}})
    client.put("/api/v1/cameras/dock_1/rules", json={"safety_config": None})
    r = post_image(client, camera_id="dock_1")
    assert any(v["rule_id"] == "no_helmet" for v in r.json()["violations"])


def test_registered_camera_rule_override_applies_to_a_video_job(client, tmp_path):
    create_camera(client, "dock_1")
    client.put("/api/v1/cameras/dock_1/rules", json={"safety_config": {"enabled_rules": ["no_vest"]}})
    video = make_video(tmp_path / "clip.mp4", frames=20)
    r = post_video(client, video, camera_id="dock_1")
    assert r.status_code == 202
    job_id = r.json()["id"]
    assert r.json()["options"]["safety_config_override"] is True
    for _ in range(100):
        job = client.get(f"/api/v1/analyses/{job_id}").json()
        if job["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.05)
    assert job["status"] == "succeeded"
    incidents = client.get(f"/api/v1/incidents?run_id={job_id}").json()["items"]
    assert not any(i["rule_id"] == "no_helmet" for i in incidents)


def test_a_video_job_without_a_rule_override_reports_it_as_false(client, tmp_path):
    create_camera(client, "dock_1")
    video = make_video(tmp_path / "clip.mp4", frames=5)
    r = post_video(client, video, camera_id="dock_1")
    assert r.json()["options"]["safety_config_override"] is False
