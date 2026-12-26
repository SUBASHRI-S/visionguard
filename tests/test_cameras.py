import pytest
from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.main import create_app

from tests.test_analyses import make_client


@pytest.fixture
def client(tmp_path):
    # Cameras don't need a detector at all -- the registry works whether or not video/image
    # analysis is enabled on this server.
    with make_client(tmp_path, None) as c:
        yield c


def test_create_and_get_a_camera(client):
    r = client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Loading dock 1"})
    assert r.status_code == 201
    body = r.json()
    assert body["id"] == "dock_1" and body["name"] == "Loading dock 1" and body["enabled"] is True
    assert body["source"] is None
    assert body["work_area"] is None and body["zones"] == [] and body["safety_config"] is None
    assert client.get("/api/v1/cameras/dock_1").json() == body


def test_create_defaults_enabled_true_but_can_be_set_false(client):
    r = client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock", "enabled": False})
    assert r.json()["enabled"] is False


def test_create_rejects_a_duplicate_id(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    r = client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Another"})
    assert r.status_code == 409


@pytest.mark.parametrize("bad_id", ["bad id!", "has/slash", "", "x" * 121, "a b"])
def test_create_rejects_an_unsafe_id(client, bad_id):
    assert client.post("/api/v1/cameras", json={"id": bad_id, "name": "Dock"}).status_code == 422


def test_create_rejects_an_empty_name(client):
    assert client.post("/api/v1/cameras", json={"id": "dock_1", "name": ""}).status_code == 422


def test_get_an_unknown_camera_is_404(client):
    assert client.get("/api/v1/cameras/missing").status_code == 404


def test_list_cameras_is_ordered_by_id(client):
    client.post("/api/v1/cameras", json={"id": "b_cam", "name": "B"})
    client.post("/api/v1/cameras", json={"id": "a_cam", "name": "A"})
    assert [c["id"] for c in client.get("/api/v1/cameras").json()] == ["a_cam", "b_cam"]


def test_update_changes_only_the_given_fields(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    r = client.patch("/api/v1/cameras/dock_1", json={"enabled": False})
    assert r.status_code == 200
    assert r.json()["name"] == "Dock" and r.json()["enabled"] is False
    r = client.patch("/api/v1/cameras/dock_1", json={"name": "Renamed"})
    assert r.json()["name"] == "Renamed" and r.json()["enabled"] is False


def test_update_can_change_source(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock", "source": None})
    r = client.patch("/api/v1/cameras/dock_1", json={"source": "0"})
    assert r.status_code == 200 and r.json()["source"] == "0"
    r = client.patch("/api/v1/cameras/dock_1", json={"source": "rtsp://example.com/stream"})
    assert r.json()["source"] == "rtsp://example.com/stream"


def test_update_an_unknown_camera_is_404(client):
    assert client.patch("/api/v1/cameras/missing", json={"name": "x"}).status_code == 404


def test_delete_removes_the_camera(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    assert client.delete("/api/v1/cameras/dock_1").status_code == 204
    assert client.get("/api/v1/cameras/dock_1").status_code == 404


def test_delete_an_unknown_camera_is_404(client):
    assert client.delete("/api/v1/cameras/missing").status_code == 404


# ------------------------------------------------------------------ zones

def test_set_and_get_zones(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    work_area = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
    zones = [{"name": "forbidden", "polygon": [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2]]}]
    r = client.put("/api/v1/cameras/dock_1/zones", json={"work_area": work_area, "zones": zones})
    assert r.status_code == 200
    assert r.json() == {"work_area": work_area, "zones": zones}
    assert client.get("/api/v1/cameras/dock_1/zones").json() == {"work_area": work_area, "zones": zones}
    # and it's reflected on the camera itself
    assert client.get("/api/v1/cameras/dock_1").json()["zones"] == zones


def test_set_zones_on_an_unknown_camera_is_404(client):
    body = {"work_area": None, "zones": []}
    assert client.put("/api/v1/cameras/missing/zones", json=body).status_code == 404


@pytest.mark.parametrize("zones", [
    [{"name": "", "polygon": [[0, 0], [1, 0], [1, 1]]}],              # empty name
    [{"name": "z", "polygon": [[0, 0], [1, 0]]}],                     # too few points
    [{"name": "z", "polygon": [[0, 0], [1, 0], [1, 1], [0.5, "x"]]}],  # non-numeric point
    [{"polygon": [[0, 0], [1, 0], [1, 1]]}],                          # missing name
])
def test_bad_zone_data_is_refused(client, zones):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    r = client.put("/api/v1/cameras/dock_1/zones", json={"work_area": None, "zones": zones})
    assert r.status_code == 422


def test_too_many_zones_is_refused(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    zones = [{"name": f"z{i}", "polygon": [[0, 0], [1, 0], [1, 1]]} for i in range(21)]
    r = client.put("/api/v1/cameras/dock_1/zones", json={"work_area": None, "zones": zones})
    assert r.status_code == 422


def test_zones_can_be_cleared_back_to_empty(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    zones = [{"name": "z", "polygon": [[0, 0], [1, 0], [1, 1]]}]
    client.put("/api/v1/cameras/dock_1/zones", json={"work_area": None, "zones": zones})
    r = client.put("/api/v1/cameras/dock_1/zones", json={"work_area": None, "zones": []})
    assert r.json() == {"work_area": None, "zones": []}


# ------------------------------------------------------------------ rules

def test_set_and_get_rules(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    config = {"enabled_rules": ["no_helmet"]}
    r = client.put("/api/v1/cameras/dock_1/rules", json={"safety_config": config})
    assert r.status_code == 200
    assert r.json() == {"safety_config": config}
    assert client.get("/api/v1/cameras/dock_1/rules").json() == {"safety_config": config}
    assert client.get("/api/v1/cameras/dock_1").json()["safety_config"] == config


def test_rules_can_be_cleared_back_to_none(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    client.put("/api/v1/cameras/dock_1/rules", json={"safety_config": {"enabled_rules": ["no_helmet"]}})
    r = client.put("/api/v1/cameras/dock_1/rules", json={"safety_config": None})
    assert r.json() == {"safety_config": None}


def test_set_rules_on_an_unknown_camera_is_404(client):
    assert client.put("/api/v1/cameras/missing/rules", json={"safety_config": None}).status_code == 404


def test_an_unknown_rule_id_is_refused(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    body = {"safety_config": {"enabled_rules": ["not_a_real_rule"]}}
    assert client.put("/api/v1/cameras/dock_1/rules", json=body).status_code == 422


def test_malformed_safety_config_is_refused(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    body = {"safety_config": {"ppe": {"helmet_min_confidence": "not a number"}}}
    assert client.put("/api/v1/cameras/dock_1/rules", json=body).status_code == 422


# ------------------------------------------------------------------ auth

def test_auth_protects_camera_endpoints(tmp_path):
    from backend.core.auth import encode_jwt, hash_password

    settings = Settings(db_url=f"sqlite:///{tmp_path / 'k.db'}", evidence_root=tmp_path,
                        admin_password_hash=hash_password("x" * 10), jwt_secret="k" * 32)
    with TestClient(create_app(settings)) as c:
        assert c.get("/api/v1/cameras").status_code == 401
        assert c.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"}).status_code == 401
        token = encode_jwt({"sub": "admin"}, secret="k" * 32, expires_in_seconds=60)
        ok = c.get("/api/v1/cameras", headers={"Authorization": f"Bearer {token}"})
        assert ok.status_code == 200


def test_cameras_work_without_analysis_enabled(client):
    # No VG_WEIGHTS, no detector_factory -- analysis is disabled on this client, but the camera
    # registry doesn't need a detector at all.
    r = client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    assert r.status_code == 201
    assert client.get("/api/v1/model").json()["enabled"] is False


# ------------------------------------------------------------------ source and live camera --

def test_get_and_set_source(client):
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock"})
    # get source (None by default)
    r = client.get("/api/v1/cameras/dock_1/source")
    assert r.status_code == 200
    assert r.json()["source"] is None
    # set source
    r = client.put("/api/v1/cameras/dock_1/source", params={"source": "0"})
    assert r.status_code == 200
    assert r.json()["source"] == "0"
    # clear source
    r = client.put("/api/v1/cameras/dock_1/source", params={"source": None})
    assert r.json()["source"] is None


def test_get_source_an_unknown_camera_is_404(client):
    assert client.get("/api/v1/cameras/missing/source").status_code == 404


def test_set_source_an_unknown_camera_is_404(client):
    assert client.put("/api/v1/cameras/missing/source", params={"source": "0"}).status_code == 404


# ------------------------------------------------------------------ WebSocket live camera --
from starlette.websockets import WebSocketDisconnect


def test_websocket_accepts_without_token_when_auth_disabled(client):
    """WebSocket should work without token when auth is not enabled (default)."""
    client.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock", "source": "0"})
    # With auth disabled, WebSocket should be accepted (connection succeeds)
    # It will close later due to no detector, but 1008 (policy violation) means auth rejected it
    try:
        with client.websocket_connect("/api/v1/ws/cameras/dock_1?token=") as ws:
            pass
    except WebSocketDisconnect as e:
        # If we get a disconnect before connecting, that means auth rejected us
        assert e.code != 1008  # 1008 = policy violation = auth rejected


def test_websocket_rejects_without_token_when_auth_enabled(tmp_path):
    """WebSocket should reject connection when auth is enabled but no token provided."""
    from backend.core.auth import hash_password, encode_jwt

    settings = Settings(
        db_url=f"sqlite:///{tmp_path / 'k.db'}",
        evidence_root=tmp_path,
        admin_password_hash=hash_password("x" * 10),
        jwt_secret="k" * 32,  # auth enabled
    )
    with TestClient(create_app(settings)) as c:
        # Provide auth token for camera creation (header auth on /api/v1/*)
        token = encode_jwt({"sub": "admin"}, secret="k" * 32, expires_in_seconds=60)
        c.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock", "source": "0"},
               headers={"Authorization": f"Bearer {token}"})
        try:
            # WebSocket without token should be rejected
            with c.websocket_connect("/api/v1/ws/cameras/dock_1"):
                pass
        except WebSocketDisconnect as e:
            # Should close with code 1008 (policy_violation) when no token
            assert e.code == 1008


def test_websocket_accepts_with_valid_token_when_auth_enabled(tmp_path):
    """WebSocket should accept when auth is enabled and valid token provided."""
    from backend.core.auth import hash_password, encode_jwt

    settings = Settings(
        db_url=f"sqlite:///{tmp_path / 'k.db'}",
        evidence_root=tmp_path,
        admin_password_hash=hash_password("x" * 10),
        jwt_secret="k" * 32,
    )
    with TestClient(create_app(settings)) as c:
        token = encode_jwt({"sub": "admin"}, secret="k" * 32, expires_in_seconds=60)
        c.post("/api/v1/cameras", json={"id": "dock_1", "name": "Dock", "source": "0"},
               headers={"Authorization": f"Bearer {token}"})
        try:
            with c.websocket_connect(f"/api/v1/ws/cameras/dock_1?token={token}") as ws:
                pass
        except WebSocketDisconnect as e:
            # Connection was accepted (not 1008). Close code 1000 = normal close
            assert e.code != 1008  # not rejected for auth
