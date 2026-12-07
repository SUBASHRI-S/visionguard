import hashlib
import io
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.api.analyses import clean_name, save_upload
from backend.core.config import Settings, SettingsError
from backend.main import create_app
from jobs.store import JobAlreadyFinished, JobNotFound, JobStore
from safety.contracts import Box, Detection

ROOT = Path(__file__).resolve().parents[1]
W, H = 640, 360


def person_no_helmet():
    """A tracked person in a vest with no helmet: the no_helmet rule must fire."""
    return [Detection("person", 0.9, Box(300, 100, 380, 250)), Detection("vest", 0.9, Box(310, 140, 370, 200))]


class Scripted:
    def __init__(self, frames=None, delay=0.0):
        self.frames, self.delay, self.calls = frames, delay, 0

    def detect(self, frame):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        return person_no_helmet() if self.frames is None or self.calls <= self.frames else []


def make_video(path: Path, frames=60, fps=10, size=(W, H)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), (i * 3) % 255, dtype=np.uint8))
    writer.release()
    return path


@pytest.fixture
def video(tmp_path):
    return make_video(tmp_path / "site.mp4")


def make_client(tmp_path, factory, **overrides):
    settings = Settings(
        db_url=f"sqlite:///{tmp_path / 'a.db'}", evidence_root=tmp_path / "outputs",
        upload_root=tmp_path / "uploads", safety_config=ROOT / "experiments/safety/chosen.yaml", **overrides)
    (tmp_path / "outputs").mkdir(exist_ok=True)
    return TestClient(create_app(settings, detector_factory=factory))


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path, lambda: Scripted()) as c:
        yield c


def post_video(client, path: Path, name="site.mp4", **fields):
    with path.open("rb") as handle:
        return client.post("/api/v1/analyses", files={"file": (name, handle, "video/mp4")}, data=fields)


def wait_for(client, job_id, states=("succeeded", "failed", "cancelled"), timeout=180.0):
    end = time.time() + timeout
    while time.time() < end:
        body = client.get(f"/api/v1/analyses/{job_id}").json()
        if body["status"] in states:
            return body
        time.sleep(0.05)
    raise AssertionError(f"job did not reach {states}: {body}")


# ------------------------------------------------------------------ settings
def test_settings_read_analysis_variables(tmp_path):
    s = Settings.from_env({"VG_WEIGHTS": "w/best.pt", "VG_IMGSZ": "640", "VG_CONF": "0.5", "VG_DEVICE": "0",
                           "VG_MAX_UPLOAD_MB": "50", "VG_MAX_VIDEO_SECONDS": "120", "VG_KEEP_UPLOADS": "true"})
    assert s.analysis_enabled and s.weights == Path("w/best.pt")
    assert (s.imgsz, s.conf, s.device, s.max_upload_mb, s.max_video_seconds, s.keep_uploads) == (
        640, 0.5, "0", 50, 120.0, True)
    assert not Settings().analysis_enabled


@pytest.mark.parametrize("env", [{"VG_IMGSZ": "abc"}, {"VG_IMGSZ": "8"}, {"VG_CONF": "1.5"}, {"VG_CONF": "0"},
                                 {"VG_MAX_UPLOAD_MB": "0"}, {"VG_MAX_VIDEO_SECONDS": "99999"},
                                 {"VG_KEEP_UPLOADS": "maybe"}])
def test_settings_reject_bad_analysis_values(env):
    with pytest.raises(SettingsError):
        Settings.from_env(env)


def test_missing_weights_file_stops_start_up(tmp_path):
    with pytest.raises(SettingsError):
        create_app(Settings(db_url=f"sqlite:///{tmp_path / 'x.db'}", weights=tmp_path / "nope.pt"))


# ------------------------------------------------------------------ job store
@pytest.fixture
def jobs(tmp_path):
    from incidents.store import IncidentStore

    store = IncidentStore(f"sqlite:///{tmp_path / 'j.db'}")
    j = JobStore(store.engine)
    j.create_schema()
    return j


def new_job(jobs, job_id="aaaaaaaaaaaa"):
    return jobs.create(job_id, original_name="a.mp4", camera_id="cam", options={"source_name": "source.mp4"})


def test_job_lifecycle_and_progress(jobs):
    job = new_job(jobs)
    assert (job.status, job.progress) == ("queued", None)
    assert jobs.mark_running(job.id).status == "running"
    assert jobs.set_progress(job.id, 25, 100) is False
    assert jobs.get(job.id).progress == 0.25
    done = jobs.finish_ok(job.id, {"frames_processed": 100})
    assert (done.status, done.progress, done.frames_done) == ("succeeded", 1.0, 100)


def test_finished_jobs_never_change(jobs):
    job = new_job(jobs)
    jobs.mark_running(job.id)
    jobs.finish_failed(job.id, "boom")
    jobs.finish_ok(job.id, {"frames_processed": 5})  # a late call must not rewrite history
    jobs.set_progress(job.id, 9, 9)
    after = jobs.get(job.id)
    assert (after.status, after.error, after.summary) == ("failed", "boom", None)
    with pytest.raises(JobAlreadyFinished):
        jobs.request_cancel(job.id)
    with pytest.raises(JobAlreadyFinished):
        jobs.mark_running(job.id)


def test_cancel_queued_is_immediate_and_running_is_flagged(jobs):
    queued = new_job(jobs, "bbbbbbbbbbbb")
    assert jobs.request_cancel(queued.id).status == "cancelled"
    running = new_job(jobs, "cccccccccccc")
    jobs.mark_running(running.id)
    flagged = jobs.request_cancel(running.id)
    assert flagged.status == "running" and flagged.cancel_requested
    assert jobs.set_progress(running.id, 1, 10) is True


def test_unknown_job_and_recovery(jobs):
    with pytest.raises(JobNotFound):
        jobs.get("zzzzzzzzzzzz")
    a, b, c = new_job(jobs, "111111111111"), new_job(jobs, "222222222222"), new_job(jobs, "333333333333")
    jobs.mark_running(a.id)
    jobs.mark_running(b.id)
    jobs.finish_ok(b.id, {"frames_processed": 1})
    assert jobs.recover() == [c.id]
    assert jobs.get(a.id).status == "failed" and "restarted" in jobs.get(a.id).error
    assert jobs.get(b.id).status == "succeeded"


# ------------------------------------------------------------------ end to end
def test_upload_runs_the_pipeline_and_stores_incidents(client, video, tmp_path):
    response = post_video(client, video, camera_id="gate-1")
    assert response.status_code == 202
    created = response.json()
    assert created["status"] in {"queued", "running"} and created["camera_id"] == "gate-1"
    assert "source_name" not in created["options"] and "uploads" not in str(created)

    done = wait_for(client, created["id"])
    assert done["status"] == "succeeded", done
    assert done["progress"] == 1.0 and done["summary"]["frames_processed"] == 60
    assert done["summary"]["incidents"] == 1
    coverage = done["summary"]["coverage"]  # what could be judged travels with the result
    assert coverage["people"] == done["summary"]["tracks"] and set(coverage["helmet"]) == {"yes", "no", "unknown"}

    incidents = client.get(done["incidents_url"]).json()
    assert incidents["total"] == 1
    item = incidents["items"][0]
    assert (item["rule_id"], item["camera_id"], item["run_id"]) == ("no_helmet", "gate-1", created["id"])

    # the annotated video can be downloaded, and the source upload is gone
    video_response = client.get(done["video_url"])
    assert video_response.status_code == 200 and video_response.headers["content-type"] == "video/mp4"
    assert len(video_response.content) > 1000
    assert not (tmp_path / "uploads" / created["id"]).exists()
    # the incident's evidence picture is served through the existing evidence endpoint
    detail = client.get(f"/api/v1/incidents/{item['id']}").json()
    assert detail["evidence"] and client.get(detail["evidence"][0]["url"]).status_code == 200


def test_list_and_get_jobs(client, video):
    ids = [post_video(client, video).json()["id"] for _ in range(2)]
    for job_id in ids:
        wait_for(client, job_id)
    page = client.get("/api/v1/analyses").json()
    assert page["total"] == 2 and {i["id"] for i in page["items"]} == set(ids)
    assert client.get("/api/v1/analyses?status=failed").json()["total"] == 0
    assert client.get("/api/v1/analyses?status=bogus").status_code == 422


def test_keep_uploads_setting(tmp_path, video):
    with make_client(tmp_path, lambda: Scripted(), keep_uploads=True) as c:
        job_id = post_video(c, video).json()["id"]
        wait_for(c, job_id)
        assert (tmp_path / "uploads" / job_id / "source.mp4").is_file()


def test_zones_are_passed_to_the_pipeline(client, video):
    # a work area that does not contain the person's feet: nobody is checked, so no incident
    far = '[[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1]]'
    job_id = post_video(client, video, work_area=far).json()["id"]
    done = wait_for(client, job_id)
    assert done["status"] == "succeeded" and done["summary"]["incidents"] == 0
    assert done["options"]["work_area"] is True


def test_cancel_a_running_job_ends_its_incidents(tmp_path):
    video = make_video(tmp_path / "long.mp4", frames=400)
    with make_client(tmp_path, lambda: Scripted(delay=0.01)) as c:
        job_id = post_video(c, video).json()["id"]
        wait_for(c, job_id, states=("running",))
        # wait until it has done some work, then ask it to stop
        end = time.time() + 20
        while c.get(f"/api/v1/analyses/{job_id}").json()["frames_done"] == 0 and time.time() < end:
            time.sleep(0.05)
        assert c.post(f"/api/v1/analyses/{job_id}/cancel").status_code == 200
        done = wait_for(c, job_id)
        assert done["status"] == "cancelled" and done["frames_done"] < 400
        assert c.post(f"/api/v1/analyses/{job_id}/cancel").status_code == 409
        for item in c.get(f"/api/v1/incidents?run_id={job_id}").json()["items"]:
            assert item["active"] is False and item["end_reason"] == "analysis_cancelled"
        assert not (tmp_path / "uploads" / job_id).exists()


def test_cancel_a_queued_job_never_runs_it(tmp_path):
    slow = make_video(tmp_path / "slow.mp4", frames=300)
    quick = make_video(tmp_path / "quick.mp4", frames=30)
    detector = Scripted(delay=0.01)
    with make_client(tmp_path, lambda: detector) as c:
        first = post_video(c, slow).json()["id"]
        second = post_video(c, quick).json()["id"]
        cancelled = c.post(f"/api/v1/analyses/{second}/cancel").json()
        assert cancelled["status"] == "cancelled"
        c.post(f"/api/v1/analyses/{first}/cancel")
        wait_for(c, first)
        c.app.state.worker.join()
        assert c.get(f"/api/v1/analyses/{second}").json()["status"] == "cancelled"
        assert not (tmp_path / "uploads" / second).exists()


def test_failed_model_load_gives_a_clean_error_and_the_worker_recovers(tmp_path, video):
    state = {"calls": 0}

    def factory():
        state["calls"] += 1
        if state["calls"] == 1:
            raise RuntimeError("cannot read /secret/server/path/best.pt")
        return Scripted()

    with make_client(tmp_path, factory) as c:
        first = post_video(c, video).json()["id"]
        failed = wait_for(c, first)
        assert failed["status"] == "failed"
        assert "/secret" not in failed["error"] and "RuntimeError" in failed["error"]
        second = post_video(c, video).json()["id"]
        assert wait_for(c, second)["status"] == "succeeded"  # the next job loads the model again


def test_server_restart_marks_running_jobs_failed(tmp_path, video):
    from incidents.store import IncidentStore

    store = IncidentStore(f"sqlite:///{tmp_path / 'a.db'}")
    jobs = JobStore(store.engine)
    jobs.create_schema()
    jobs.create("deadbeef0001", original_name="x.mp4", camera_id="c", options={"source_name": "source.mp4"})
    jobs.mark_running("deadbeef0001")
    store.dispose()
    with make_client(tmp_path, lambda: Scripted()) as c:
        body = c.get("/api/v1/analyses/deadbeef0001").json()
        assert body["status"] == "failed" and "restarted" in body["error"]


# ------------------------------------------------------------------ what is refused
def test_wrong_file_type_is_refused(client, tmp_path):
    exe = tmp_path / "run.exe"
    exe.write_bytes(b"MZ" + b"0" * 100)
    response = post_video(client, exe, name="run.exe")
    assert response.status_code == 415
    assert client.get("/api/v1/analyses").json()["total"] == 0


def test_text_renamed_to_mp4_is_refused_and_leaves_nothing(client, tmp_path):
    fake = tmp_path / "fake.mp4"
    fake.write_text("this is not a video " * 50)
    assert post_video(client, fake).status_code == 422
    assert client.get("/api/v1/analyses").json()["total"] == 0
    assert not any((tmp_path / "uploads").glob("*")) if (tmp_path / "uploads").exists() else True


def test_empty_file_is_refused(client, tmp_path):
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    assert post_video(client, empty).status_code == 400


def test_too_long_video_is_refused(tmp_path, video):
    with make_client(tmp_path, lambda: Scripted(), max_video_seconds=2) as c:  # the clip is 6 s
        response = post_video(c, video)
        assert response.status_code == 422 and "longer than" in response.json()["detail"]
        assert not any((tmp_path / "uploads").glob("*"))


def test_oversized_upload_is_refused_before_copying(tmp_path):
    big = tmp_path / "big.mp4"
    big.write_bytes(b"\0" * (2 * 1024 * 1024))
    with make_client(tmp_path, lambda: Scripted(), max_upload_mb=1) as c:
        response = post_video(c, big)
        assert response.status_code == 413
        assert not any((tmp_path / "uploads").glob("*"))


def test_save_upload_enforces_the_limit_itself(tmp_path):
    with pytest.raises(HTTPException) as caught:
        save_upload(io.BytesIO(b"x" * 2048), tmp_path / "t" / "f.bin", 1000)
    assert caught.value.status_code == 413


@pytest.mark.parametrize("fields", [
    {"stride": "0"}, {"stride": "11"}, {"open_after_seconds": "0.1"}, {"memory_seconds": "-1"},
    {"max_seconds": "0"}, {"camera_id": "   "},
    {"work_area": "not json"}, {"work_area": "[[0,0],[1,1]]"},  # a polygon needs three points
    {"zones": '[{"name": "z"}]'},
])
def test_bad_options_are_refused(client, video, fields):
    assert post_video(client, video, **fields).status_code == 422
    assert client.get("/api/v1/analyses").json()["total"] == 0


def test_too_many_zones_are_refused(client, video):
    zone = '{"name": "z", "polygon": [[0,0],[1,0],[1,1]]}'
    assert post_video(client, video, zones="[" + ",".join([zone] * 21) + "]").status_code == 422


def test_file_names_are_only_for_display():
    assert clean_name("../../etc/passwd.mp4") == "passwd.mp4"
    assert clean_name("C:\\videos\\site.mp4") == "site.mp4"
    assert clean_name("a\x00b\x07.mp4") == "ab.mp4"
    assert clean_name(None) == "video" and len(clean_name("x" * 500)) == 120


def test_upload_path_never_uses_the_user_file_name(tmp_path, video):
    with make_client(tmp_path, lambda: Scripted(), keep_uploads=True) as c:
        job_id = post_video(c, video, name="../../evil.mp4").json()["id"]
        wait_for(c, job_id)
        files = [p.relative_to(tmp_path) for p in tmp_path.rglob("*evil*")]
        assert files == []
        assert (tmp_path / "uploads" / job_id / "source.mp4").is_file()


@pytest.mark.parametrize("job_id", ["..%2F..%2Fetc", "ABCDEF123456", "short", "zzzzzzzzzzzz", "a" * 40])
def test_bad_job_ids_are_not_found(client, job_id):
    for path in ("", "/video", "/cancel"):
        method = client.post if path == "/cancel" else client.get
        assert method(f"/api/v1/analyses/{job_id}{path}").status_code == 404


def test_video_not_available_until_succeeded(tmp_path):
    video = make_video(tmp_path / "long.mp4", frames=300)
    with make_client(tmp_path, lambda: Scripted(delay=0.01)) as c:
        job_id = post_video(c, video).json()["id"]
        assert c.get(f"/api/v1/analyses/{job_id}/video").status_code == 404
        c.post(f"/api/v1/analyses/{job_id}/cancel")
        wait_for(c, job_id)


# ------------------------------------------------------------------ off by default, key, model info
def test_analysis_disabled_without_weights(tmp_path, video):
    with TestClient(create_app(Settings(db_url=f"sqlite:///{tmp_path / 'n.db'}", evidence_root=tmp_path))) as c:
        assert post_video(c, video).status_code == 503
        assert c.get("/api/v1/analyses").status_code == 503
        assert c.get("/api/v1/model").json() == {k: None for k in c.get("/api/v1/model").json()} | {"enabled": False}
        assert c.get("/health").status_code == 200


def test_auth_protects_analysis_endpoints(tmp_path, video):
    from backend.core.auth import encode_jwt, hash_password

    settings = Settings(db_url=f"sqlite:///{tmp_path / 'k.db'}", evidence_root=tmp_path,
                        admin_password_hash=hash_password("x" * 10), jwt_secret="k" * 32,
                        upload_root=tmp_path / "u")
    with TestClient(create_app(settings, detector_factory=lambda: Scripted())) as c:
        assert post_video(c, video).status_code == 401
        assert c.get("/api/v1/analyses").status_code == 401
        assert c.get("/api/v1/model").status_code == 401
        token = encode_jwt({"sub": "admin"}, secret="k" * 32, expires_in_seconds=60)
        ok = c.get("/api/v1/analyses", headers={"Authorization": f"Bearer {token}"})
        assert ok.status_code == 200


def test_model_info_reports_the_weights_fingerprint(tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"not really weights" * 100)
    settings = Settings(db_url=f"sqlite:///{tmp_path / 'm.db'}", evidence_root=tmp_path, weights=weights,
                        safety_config=ROOT / "experiments/safety/chosen.yaml")
    with TestClient(create_app(settings)) as c:  # the model itself is only loaded on the first job
        info = c.get("/api/v1/model").json()
    assert info["enabled"] and info["weights_name"] == "best.pt" and info["imgsz"] == 960
    assert info["weights_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    assert info["classes"] == ["person", "helmet", "vest", "forklift"]
    assert str(tmp_path) not in str(info)


def test_job_id_pattern_is_checked_even_when_the_row_exists(client):
    # Defence in depth: the id is validated before any lookup or file path, so a malformed id that
    # somehow exists in the database is still refused. Only the pattern check can stop this one.
    client.app.state.jobs.create("not-hex-id", original_name="x.mp4", camera_id="c", options={})
    assert client.get("/api/v1/analyses/not-hex-id").status_code == 404


def test_model_info_reports_limits_even_without_a_weights_file(client):
    # a detector supplied by code has no weights file, but a client still needs the limits
    info = client.get("/api/v1/model").json()
    assert info["enabled"] is True
    assert info["weights_name"] is None and info["weights_sha256"] is None
    assert info["max_upload_mb"] == 200 and info["max_video_seconds"] == 600
    assert ".mp4" in info["allowed_extensions"] and info["classes"] == ["person", "helmet", "vest", "forklift"]
