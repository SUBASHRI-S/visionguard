import io
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.core.auth import hash_password
from backend.core.config import Settings, SettingsError
from backend.main import create_app
from incidents.store import IncidentStore
from incidents.temporal import Transition
from safety.events import Event

PASSWORD = "correct horse battery staple"
PASSWORD_HASH = hash_password(PASSWORD)
JWT_SECRET = "s" * 32


def event(rule="no_helmet", camera="cam", track=1, ts=1.0):
    return Event(rule_id=rule, camera_id=camera, frame_index=int(ts * 10), timestamp=ts, outcome="violation",
                 severity="high", person_index=0, track_id=track, details={"box": (1.0, 2.0, 3.0, 4.0)})


def transition(kind="opened", rule="no_helmet", camera="cam", track=1, episode=1, ts=4.0, reason=None):
    return Transition(kind=kind, camera_id=camera, rule_id=rule, track_id=track, episode=episode,
                      frame_index=int(ts * 10), timestamp=ts, started_frame=10, started_timestamp=1.0,
                      severity="high", event=event(rule, camera, track, ts), violating_frames=30,
                      uncertain_frames=2, reason=reason)


@pytest.fixture
def evidence_root(tmp_path):
    root = tmp_path / "outputs"
    root.mkdir()
    return root


@pytest.fixture
def settings(tmp_path, evidence_root):
    return Settings(db_url=f"sqlite:///{tmp_path / 'api.db'}", evidence_root=evidence_root)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def seed(client, evidence_root=None):
    """Three incidents; incident 1 has a real picture on disk."""
    store: IncidentStore = client.app.state.store
    picture = None
    if evidence_root is not None:
        picture = evidence_root / "open.jpg"
        picture.write_bytes(b"\xff\xd8\xff fake jpeg")
    store.record_transition(transition(), run_id="rA", evidence_path=str(picture) if picture else None)
    store.record_transition(transition(rule="no_vest", track=2), run_id="rA")
    store.record_transition(transition("closed", rule="no_vest", track=2, ts=8, reason="cleared"), run_id="rA")
    store.record_transition(transition(camera="cam2", track=3), run_id="rB")
    return store


# ---------------------------------------------------------------- settings

def test_settings_defaults_and_env():
    s = Settings.from_env({})
    assert s.db_url.startswith("sqlite") and s.auth_enabled is False
    assert s.login_rate_limit == 5 and s.login_rate_limit_window_seconds == 60.0
    s = Settings.from_env({"VG_DB_URL": "sqlite:///x.db", "VG_EVIDENCE_ROOT": "ev",
                           "VG_ADMIN_PASSWORD_HASH": PASSWORD_HASH, "VG_JWT_SECRET": "z" * 32,
                           "VG_CORS_ORIGINS": "http://a.example, https://b.example",
                           "VG_LOGIN_RATE_LIMIT": "3", "VG_LOGIN_RATE_LIMIT_WINDOW_SECONDS": "30"})
    assert s.evidence_root == Path("ev") and s.cors_origins == ("http://a.example", "https://b.example")
    assert s.auth_enabled is True
    assert s.login_rate_limit == 3 and s.login_rate_limit_window_seconds == 30.0


def test_login_rate_limit_env_vars_must_be_valid_numbers():
    with pytest.raises(SettingsError, match="VG_LOGIN_RATE_LIMIT must be a whole number"):
        Settings.from_env({"VG_LOGIN_RATE_LIMIT": "soon"})
    with pytest.raises(SettingsError, match="VG_LOGIN_RATE_LIMIT_WINDOW_SECONDS must be a number"):
        Settings.from_env({"VG_LOGIN_RATE_LIMIT_WINDOW_SECONDS": "a bit"})


def test_from_env_loads_a_dot_env_file(tmp_path, monkeypatch):
    """A real deployment keeps its secrets in .env, not in variables the shell already has set, so
    this has to actually work, not just leave the explicit-dict path (used everywhere else in this
    test file) alone."""
    (tmp_path / ".env").write_text("VG_JWT_SECRET=from-dot-env-file-32-characters!\nVG_ADMIN_USERNAME=fromdotenv\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VG_JWT_SECRET", raising=False)
    monkeypatch.delenv("VG_ADMIN_USERNAME", raising=False)
    monkeypatch.setenv("VG_ADMIN_PASSWORD_HASH", PASSWORD_HASH)  # still needs to come from somewhere
    try:
        s = Settings.from_env()  # no explicit dict: reads the real process environment, loading .env first
        assert s.jwt_secret == "from-dot-env-file-32-characters!"
        assert s.admin_username == "fromdotenv"
    finally:
        # load_dotenv() writes straight into the real os.environ, bypassing monkeypatch entirely, so
        # it has to be cleaned up with plain os.environ.pop -- NOT monkeypatch.delenv. monkeypatch.delenv
        # would look clean here but is wrong: for a variable monkeypatch never set itself, delenv still
        # records monkeypatch's *current* value (the one load_dotenv just injected) as the value to
        # restore when this fixture tears down after the test returns, which would put it right back.
        os.environ.pop("VG_JWT_SECRET", None)
        os.environ.pop("VG_ADMIN_USERNAME", None)


def test_from_env_prefers_a_real_environment_variable_over_dot_env(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("VG_ADMIN_USERNAME=fromdotenv\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VG_ADMIN_USERNAME", "fromtheshell")
    s = Settings.from_env()
    assert s.admin_username == "fromtheshell"


@pytest.mark.parametrize("kw", [dict(jwt_secret="short", admin_password_hash=PASSWORD_HASH),
                                dict(jwt_secret="s" * 32), dict(admin_password_hash=PASSWORD_HASH),
                                dict(jwt_expires_minutes=0, jwt_secret="s" * 32, admin_password_hash=PASSWORD_HASH),
                                dict(admin_username="  "), dict(db_url="  "), dict(cors_origins=("*",)),
                                dict(cors_origins=("localhost:5173",)), dict(login_rate_limit=0),
                                dict(login_rate_limit_window_seconds=0), dict(login_rate_limit_window_seconds=-1)])
def test_unsafe_settings_rejected(kw):
    with pytest.raises(SettingsError):
        Settings(**kw)


# ---------------------------------------------------------------- health

def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "version": "0.1.0", "database": "ok"}


def test_health_reports_a_broken_database(client, monkeypatch):
    def boom(**_):
        raise RuntimeError("db gone")
    monkeypatch.setattr(client.app.state.store, "list_incidents", boom)
    r = client.get("/health")
    assert r.status_code == 503 and "db gone" not in r.text


# ---------------------------------------------------------------- listing

def test_empty_list(client):
    assert client.get("/api/v1/incidents").json() == {"items": [], "total": 0, "limit": 50, "offset": 0}


def test_list_filters_and_order(client):
    seed(client)
    body = client.get("/api/v1/incidents").json()
    assert body["total"] == 3 and [i["id"] for i in body["items"]] == [3, 2, 1]
    assert [i["id"] for i in client.get("/api/v1/incidents?camera_id=cam2").json()["items"]] == [3]
    assert [i["id"] for i in client.get("/api/v1/incidents?rule_id=no_vest").json()["items"]] == [2]
    assert [i["id"] for i in client.get("/api/v1/incidents?active=false").json()["items"]] == [2]
    assert client.get("/api/v1/incidents?run_id=rB").json()["total"] == 1


def test_pagination(client):
    seed(client)
    body = client.get("/api/v1/incidents?limit=2&offset=2").json()
    assert body["total"] == 3 and [i["id"] for i in body["items"]] == [1] and body["limit"] == 2


def test_time_filters_accept_naive_and_aware_dates(client):
    seed(client)
    assert client.get("/api/v1/incidents?since=2000-01-01T00:00:00").json()["total"] == 3
    assert client.get("/api/v1/incidents?since=2000-01-01T00:00:00%2B00:00").json()["total"] == 3
    assert client.get("/api/v1/incidents?since=2999-01-01T00:00:00").json()["total"] == 0


@pytest.mark.parametrize("query", ["limit=0", "limit=501", "offset=-1", "status=banana", "since=junk", "active=maybe"])
def test_bad_query_is_422(client, query):
    assert client.get(f"/api/v1/incidents?{query}").status_code == 422


# ---------------------------------------------------------------- detail

def test_detail_has_history_and_evidence_links_but_no_server_paths(client, evidence_root):
    seed(client, evidence_root)
    r = client.get("/api/v1/incidents/1")
    body = r.json()
    assert body["history"][0]["kind"] == "opened"
    assert body["evidence"] == [{"kind": "opened", "url": "/api/v1/incidents/1/evidence/opened"}]
    assert body["details"] == {"box": [1.0, 2.0, 3.0, 4.0]}
    assert str(evidence_root) not in r.text and "open.jpg" not in r.text


def test_unknown_incident_is_404(client):
    assert client.get("/api/v1/incidents/99").status_code == 404
    assert client.get("/api/v1/incidents/abc").status_code == 422


# ---------------------------------------------------------------- review

def test_patch_changes_status_and_records_who(client):
    seed(client)
    r = client.patch("/api/v1/incidents/1", json={"status": "acknowledged", "actor": "asha", "note": "on it"})
    assert r.status_code == 200 and r.json()["status"] == "acknowledged"
    last = r.json()["history"][-1]
    assert (last["actor"], last["from_status"], last["to_status"], last["note"]) == ("asha", "open", "acknowledged", "on it")
    assert client.get("/api/v1/incidents?status=acknowledged").json()["total"] == 1


def test_disallowed_change_is_409_and_nothing_changes(client):
    seed(client)
    client.patch("/api/v1/incidents/1", json={"status": "resolved", "actor": "a"})
    r = client.patch("/api/v1/incidents/1", json={"status": "acknowledged", "actor": "a"})
    assert r.status_code == 409
    assert client.get("/api/v1/incidents/1").json()["status"] == "resolved"


@pytest.mark.parametrize("body", [
    {"status": "banana", "actor": "a"}, {"status": "resolved"}, {"actor": "a"}, {"status": "resolved", "actor": ""},
    {"status": "resolved", "actor": "   "}, {"status": "resolved", "actor": "a", "note": "n" * 501},
    {"status": "resolved", "actor": "a", "id": 5},
])
def test_bad_patch_bodies_are_422(client, body):
    seed(client)
    assert client.patch("/api/v1/incidents/1", json=body).status_code == 422
    assert client.get("/api/v1/incidents/1").json()["status"] == "open"


def test_patch_unknown_incident_is_404(client):
    assert client.patch("/api/v1/incidents/9", json={"status": "resolved", "actor": "a"}).status_code == 404


# ---------------------------------------------------------------- evidence

def test_evidence_is_served_as_an_image(client, evidence_root):
    seed(client, evidence_root)
    r = client.get("/api/v1/incidents/1/evidence/opened")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content.startswith(b"\xff\xd8")


def test_evidence_outside_the_root_is_not_served(client, tmp_path, evidence_root):
    secret = tmp_path / "secret.jpg"
    secret.write_bytes(b"top secret")
    client.app.state.store.record_transition(transition(), run_id="r", evidence_path=str(secret))
    assert client.get("/api/v1/incidents/1/evidence/opened").status_code == 404


def test_path_tricks_do_not_escape_the_root(client, tmp_path, evidence_root):
    (tmp_path / "secret.jpg").write_bytes(b"top secret")
    sneaky = str(evidence_root / ".." / "secret.jpg")
    client.app.state.store.record_transition(transition(), run_id="r", evidence_path=sneaky)
    assert client.get("/api/v1/incidents/1/evidence/opened").status_code == 404


def test_only_pictures_are_served(client, evidence_root):
    notes = evidence_root / "notes.txt"
    notes.write_text("not a picture")
    client.app.state.store.record_transition(transition(), run_id="r", evidence_path=str(notes))
    assert client.get("/api/v1/incidents/1/evidence/opened").status_code == 404


def test_missing_evidence_cases_are_404(client, evidence_root):
    client.app.state.store.record_transition(transition(), run_id="r", evidence_path=str(evidence_root / "gone.jpg"))
    assert client.get("/api/v1/incidents/1/evidence/opened").status_code == 404     # file deleted
    assert client.get("/api/v1/incidents/1/evidence/closed").status_code == 404     # never recorded
    assert client.get("/api/v1/incidents/42/evidence/opened").status_code == 404    # no such incident


# ---------------------------------------------------------------- stats

def test_stats(client):
    seed(client)
    body = client.get("/api/v1/stats").json()
    assert body["total"] == 3 and body["active"] == 2 and body["by_rule"] == {"no_helmet": 2, "no_vest": 1}
    assert client.get("/api/v1/stats?days=0").status_code == 422


# ---------------------------------------------------------------- login and the bearer token

@pytest.fixture
def secured(tmp_path, evidence_root):
    s = Settings(db_url=f"sqlite:///{tmp_path / 's.db'}", evidence_root=evidence_root,
                admin_password_hash=PASSWORD_HASH, jwt_secret=JWT_SECRET)
    with TestClient(create_app(s)) as c:
        yield c


def login(client, password=PASSWORD, username="admin"):
    return client.post("/api/v1/auth/token", json={"username": username, "password": password})


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_login_with_the_right_password_issues_a_token(secured):
    r = login(secured)
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "bearer" and body["expires_in"] == 30 * 60
    assert len(body["access_token"].split(".")) == 3


def test_login_with_the_wrong_password_is_rejected(secured):
    assert login(secured, password="wrong").status_code == 401
    assert login(secured, username="nope").status_code == 401


def test_login_is_not_available_when_auth_is_not_configured(client):
    assert login(client).status_code == 503


def test_the_token_from_login_works_on_a_protected_endpoint(secured):
    token = login(secured).json()["access_token"]
    assert secured.get("/api/v1/incidents", headers=bearer(token)).status_code == 200


def test_api_requires_a_token_when_auth_is_enabled(secured):
    assert secured.get("/api/v1/incidents").status_code == 401
    assert secured.get("/api/v1/incidents", headers={"Authorization": "Bearer not-a-real-token"}).status_code == 401
    assert secured.get("/api/v1/incidents", headers={"Authorization": "garbage"}).status_code == 401
    assert secured.get("/api/v1/stats").status_code == 401
    assert secured.patch("/api/v1/incidents/1", json={"status": "resolved", "actor": "a"}).status_code == 401
    assert secured.get("/api/v1/incidents/1/evidence/opened").status_code == 401


def test_a_token_signed_with_the_wrong_secret_is_rejected(secured):
    from backend.core.auth import encode_jwt

    forged = encode_jwt({"sub": "admin"}, secret="wrong" * 7, expires_in_seconds=60)
    assert secured.get("/api/v1/incidents", headers=bearer(forged)).status_code == 401


def test_health_stays_open_so_monitors_can_reach_it(secured):
    assert secured.get("/health").status_code == 200


def test_error_for_a_bad_token_does_not_echo_the_password_or_secret(secured):
    r = secured.get("/api/v1/incidents", headers={"Authorization": "Bearer nope"})
    assert PASSWORD not in r.text and JWT_SECRET not in r.text


# ---------------------------------------------------------------- login rate limiting

@pytest.fixture
def rate_limited(tmp_path, evidence_root):
    """Only 2 login attempts per minute -- low enough to hit the limit in a couple of calls."""
    s = Settings(db_url=f"sqlite:///{tmp_path / 'r.db'}", evidence_root=evidence_root,
                admin_password_hash=PASSWORD_HASH, jwt_secret=JWT_SECRET,
                login_rate_limit=2, login_rate_limit_window_seconds=60)
    with TestClient(create_app(s)) as c:
        yield c


def test_login_is_blocked_after_too_many_attempts(rate_limited):
    assert login(rate_limited, password="wrong").status_code == 401
    assert login(rate_limited, password="wrong").status_code == 401
    r = login(rate_limited, password="wrong")
    assert r.status_code == 429
    assert "Retry-After" in r.headers
    assert int(r.headers["Retry-After"]) > 0


def test_a_blocked_caller_is_rejected_even_with_the_right_password(rate_limited):
    """The limit is checked before the password, on purpose: a brute-force attempt shouldn't get
    to keep trying passwords just because it eventually typed the real one."""
    login(rate_limited, password="wrong")
    login(rate_limited, password="wrong")
    assert login(rate_limited, password=PASSWORD).status_code == 429


def test_a_successful_login_resets_the_rate_limit(rate_limited):
    login(rate_limited, password="wrong")  # 1 of 2 used
    assert login(rate_limited, password=PASSWORD).status_code == 200  # 2 of 2 used, but succeeds
    # if the limit had not reset, this next attempt would be the 3rd and get a 429
    assert login(rate_limited, password="wrong").status_code == 401


def test_rate_limit_is_independent_per_app_instance(rate_limited, secured):
    """Regression check for the exact bug class found in the .env work this week: state that
    leaks across app instances (or test runs) rather than living fresh on each one."""
    login(rate_limited, password="wrong")
    login(rate_limited, password="wrong")
    assert login(rate_limited, password="wrong").status_code == 429
    # `secured` is a separate app (default login_rate_limit=5) and must not be affected at all
    assert login(secured, password="wrong").status_code == 401


# ---------------------------------------------------------------- cors

def test_cors_only_for_allowed_origins(client):
    ok = client.options("/api/v1/incidents", headers={"Origin": "http://localhost:5173",
                                                      "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = client.options("/api/v1/incidents", headers={"Origin": "http://evil.example",
                                                       "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in bad.headers
