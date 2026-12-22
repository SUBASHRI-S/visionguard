# VisionGuard

[![CI](https://github.com/SUBASHRI-S/visionguard/actions/workflows/ci.yml/badge.svg)](https://github.com/SUBASHRI-S/visionguard/actions/workflows/ci.yml)

VisionGuard is a computer vision system for workplace safety. It detects people, helmets, vests and vehicles in camera feeds, tracks people over time, and raises reviewable incidents when someone is missing protective equipment, enters a restricted zone, or comes close to a vehicle. Every incident keeps evidence, and the system's accuracy is measured and reported honestly.

> **Project status: in development.** See the status table in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). This README only describes what is actually built and tested.

## What works today

- Pretrained YOLO detector wrapper with input validation (`inference/detector.py`), covered by automated tests
- Dataset validator for YOLO-format data (`datasets/validate.py`)
- Dataset tooling: analysis, leakage-safe train/val/test split, class profiles and a versioned manifest (`datasets/`), tested on synthetic data
- Schema and validation for hand-labelled real-footage clips (`evaluation/clip_labels.py`)
- Training pipeline: YAML configs, dataset-version check, MLflow logging, dataset rebuild for cloud notebooks (`training/`, `scripts/train.py`). Plumbing verified on a tiny synthetic dataset; real baseline results are not available yet

## Planned capabilities

- Fine-tuned PPE detection model with tracked experiments (MLflow)
- Person tracking with persistent IDs (ByteTrack)
- Rule engine: no helmet, no vest, restricted-zone intrusion, person-vehicle proximity
- Incident history with evidence images, status management and alerts
- FastAPI backend and React dashboard
- Docker deployment and CI/CD

## Setup (Windows, PowerShell)

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-lock.txt
python -m pip install -r requirements-train.txt
python -m pip install -r requirements-tracking.txt
python -m pytest -q
```

## Preparing the dataset

```
python -m scripts.analyze_dataset
python -m scripts.make_split --profile core --source-sha256 $hash
```

Full steps, licence and attribution: [datasets/README.md](datasets/README.md).

## Run on a video

```powershell
python -m scripts.run_video data/clips/small/my_clip.mp4 --run runs/n_core_imgsz960
```

Add `--db sqlite:///outputs/visionguard.db` to also save every incident (with its status history and evidence paths) to a database; this needs `python -m pip install -r requirements-backend.txt`. Outputs go to `outputs/video_runs/<clip name>/`: an annotated video, `incidents.jsonl`, evidence frames, `per_frame.csv`, `summary.json` and a `report.md` that states what the run is and is not. Inference runs at the size the model was trained at (960). Timing is in seconds (`--open-after-seconds 3`, `--close-after-seconds 2`), and `--memory-seconds 5` stops a vest or helmet that was seen on a person moments ago from being reported missing when the detector briefly misses it. Add `--zones file.yaml` to say where PPE is required (`work_area`) and to define restricted zones; see `experiments/video/work_area_67460.yaml`. Results on one clip illustrate behaviour; they are not an accuracy measurement.

## Run the API

```powershell
python -m pip install -r requirements-backend.txt
python -m uvicorn backend.main:create_app --factory --port 8000
```

Open http://127.0.0.1:8000/docs for the interactive API page. Settings are environment variables:
`VG_DB_URL` (default `sqlite:///outputs/visionguard.db`), `VG_EVIDENCE_ROOT` (default `outputs`),
`VG_CORS_ORIGINS` (browser addresses allowed to call the API), and login:
`VG_ADMIN_PASSWORD_HASH` + `VG_JWT_SECRET` (optional together; if set, `POST /api/v1/auth/token`
with the admin username/password returns a bearer token, and every other `/api` call then needs
`Authorization: Bearer <token>`). Generate the hash with `python -m scripts.hash_password`. Instead
of setting these in your shell every time, you can put them in a `.env` file in this folder
(`VG_ADMIN_PASSWORD_HASH=...` etc., one per line) and the app loads it automatically; a real
environment variable of the same name always wins over `.env`. Login attempts are rate-limited per
caller IP (`VG_LOGIN_RATE_LIMIT`, default 5 per `VG_LOGIN_RATE_LIMIT_WINDOW_SECONDS`, default 60) so
the password hash can't just be brute-forced over the network; a caller over the limit gets `429`
with a `Retry-After` header.

### Using PostgreSQL instead of SQLite

SQLite (the default) is a single file and needs nothing else running, which is fine for one laptop
and one admin. For a real deployment, point `VG_DB_URL` at PostgreSQL instead
(`postgresql://user:password@host:5432/visionguard`) and create the schema with Alembic rather than
letting the app create it:

```powershell
python -m pip install -r requirements-backend.txt
$env:VG_DB_URL = "postgresql://user:password@host:5432/visionguard"
alembic upgrade head
python -m uvicorn backend.main:create_app --factory --port 8000
```

`alembic upgrade head` reads `VG_DB_URL` the same way the app does (including from a `.env` file),
so nothing needs to be typed twice. Internally this uses `psycopg` (v3), which is what SQLAlchemy
resolves a plain `postgresql://` URL to by default — passing `postgresql+psycopg2://` would need
`psycopg2` installed separately and is not what this project ships.

Why a migration tool instead of just letting the app create the tables: `create_schema()` (which
the app still calls on every start-up, SQLite or not) uses SQLAlchemy's `create_all()`, which can
create a table that doesn't exist yet but can't alter one that already does. That's fine for SQLite,
where every test and every local run starts from an empty file anyway. It is not fine for a
PostgreSQL database that has real incidents in it: the day a column gets added to `IncidentRow`,
`create_all()` would silently do nothing on that database, and the app would start up seemingly
fine and then fail the first time it touched the new column. Alembic revisions
(`migrations/versions/`) are how schema changes reach an existing database from here on;
`migrations/versions/0001_initial_schema.py` is the starting point, and
`tests/test_migrations.py` checks that it still matches the ORM models exactly, on every test run.

### Analyse a video through the API

Set `VG_WEIGHTS` to turn on video analysis (it needs the full environment: `requirements.txt`, not only the backend file):

```powershell
$env:VG_WEIGHTS = "runs/n_core_imgsz960/weights/best.pt"
python -m uvicorn backend.main:create_app --factory --port 8000
```

`POST /api/v1/analyses` takes a video file (`.mp4 .m4v .mov .avi .mkv .webm`, 200 MB and 10 minutes by default) and returns a job id at once. One job runs at a time in the background; `GET /api/v1/analyses/{id}` shows progress, `POST /api/v1/analyses/{id}/cancel` stops it, and when it succeeds the incidents are listed at `GET /api/v1/incidents?run_id={id}` and the annotated video is at `/api/v1/analyses/{id}/video`. The uploaded source video is deleted when the job ends (`VG_KEEP_UPLOADS=true` keeps it). Optional form fields: `camera_id`, `stride`, `max_seconds`, `open_after_seconds`, `close_after_seconds`, `memory_seconds`, `work_area` and `zones` (polygons as fractions of the frame). `GET /api/v1/model` shows the weights fingerprint and limits. Without `VG_WEIGHTS` these endpoints answer 503 and the rest of the API works as before.
Other settings: `VG_PERSON_WEIGHTS` (default `yolo11s.pt`, downloaded on the first run so it needs internet; people come from this general model and helmets and vests from `VG_WEIGHTS`; `off` uses the trained model for people too; see "Finding 5" in `docs/EXPERIMENTS.md`), `VG_IMGSZ` (960), `VG_CONF` (0.35), `VG_DEVICE` (cpu), `VG_SAFETY_CONFIG`, `VG_UPLOAD_ROOT`, `VG_MAX_UPLOAD_MB`, `VG_MAX_VIDEO_SECONDS`.

### Analyse a single image through the API

`POST /api/v1/detect` takes one image (`.jpg .jpeg .png`) and returns the result straight away, in the same request -- there is only one frame to look at, so unlike video analysis there is no job to poll. It needs `VG_WEIGHTS` set, the same as video analysis, and answers 503 without it. It accepts the same optional form fields as video analysis that make sense for a single frame -- `camera_id`, `work_area`, `zones` -- and is judged by the exact same detector, safety-rule configuration and work-area/zone handling as one frame of video, so the two can never disagree about what counts as a violation. The response lists every detection, a per-person helmet/vest/operator judgement, anyone outside the work area, and any violations raised.

### Camera registry

`/api/v1/cameras` saves a camera's work area, zones and safety-rule overrides once, in a small database table, instead of resending them on every video or image request:

- `POST /api/v1/cameras {"id": "dock_1", "name": "Loading dock 1"}` -- `id` is a URL-safe slug (letters, digits, `_`, `-`), unique, and used everywhere else a camera is referenced.
- `GET /api/v1/cameras`, `GET /api/v1/cameras/{id}` -- list or fetch one.
- `PATCH /api/v1/cameras/{id}` -- rename, or enable/disable.
- `DELETE /api/v1/cameras/{id}`.
- `GET`/`PUT /api/v1/cameras/{id}/zones` -- read or replace the work area and zones, validated the same way (and with the same `.from_dict` checks) as the video and image endpoints.
- `GET`/`PUT /api/v1/cameras/{id}/rules` -- read or replace a `safety_config` override, validated with the exact `SafetyEngine.from_config` the server itself uses to build its rules, so a camera can never be saved with rules the app couldn't actually run. `null` clears the override back to the server's default.

A registered camera is a convenience, not a requirement: `/api/v1/analyses` and `/api/v1/detect` still take `work_area`/`zones` directly on every request, and a request with its own `work_area`/`zones` always wins -- a camera's saved zones only apply when the request supplies neither. A camera's saved rule override, if any, always applies (there is no per-request way to supply one directly); `null` on `/api/v1/cameras/{id}/rules` falls back to the server's own default safety configuration. An unregistered `camera_id` behaves exactly as if the registry didn't exist.

## Run the dashboard

Needs Node 20.19+ or 22.12+. With the API running (previous section), in a second terminal:

```powershell
cd frontend
npm install
npm test
npm run dev
```

Open http://localhost:5173. The list on the left is the review queue; pick an incident to see where it sits on the video timeline, its saved pictures and its history, and to acknowledge it, resolve it or mark it as a false alarm (your name is recorded). **Connection** sets the API address and key. Start the API from the repository root: saved picture paths are relative to where the video run was started.

To see what the model really outputs at a moment of a video (why a person was missed, whether a helmet was ever seen), run `python -m scripts.inspect_video --video clip.mp4 --weights runs/n_core_imgsz960/weights/best.pt --times 3.2 5.5`. It lists every detection down to confidence 0.05 and saves the pictures under `outputs/inspect`.

To measure instead of guess, record a clip once and replay it against hand-labelled violations: `python -m scripts.record_detections clip.mp4`, then `python -m scripts.replay_eval --set open_after_seconds=1,1.5,2,3`. It reports caught, missed, false alarms and duplicates, and says why each miss happened. See `docs/REPLAY_EVALUATION.md`.

The **Analyse** page uploads a video to the API, shows the analysis progress, lets you cancel it, lists the violations it found (each links to the normal review page) and downloads the annotated video. It needs the API started with `VG_WEIGHTS` (see above); without it the page says how to switch analysis on.

## Run everything with Docker

```powershell
docker compose up --build
```

Dashboard: http://localhost:8080. API docs: http://localhost:8000/docs. The database and pictures are kept in `./outputs` on your machine. To process a video and see its incidents in the dashboard, run it as before with `--db sqlite:///outputs/visionguard.db`; the API container reads the same folder. The API image does not include PyTorch (the API only serves stored incidents), so it is small. To require login, generate a password hash with `python -m scripts.hash_password` and uncomment `VG_ADMIN_PASSWORD_HASH` and `VG_JWT_SECRET` in `docker-compose.yml`.

## Continuous integration

`.github/workflows/ci.yml` runs on every push: the Python test suite (Python 3.13, CPU-only PyTorch, versions pinned in `requirements-ci.txt`), the dashboard's type check, tests and build, and a build of both Docker images.

## Documentation

- [Architecture and engineering plan](docs/ARCHITECTURE.md)
- [Roadmap: what is done, what is next](docs/ROADMAP.md)
- [Dataset card](datasets/README.md)
- [Real-footage protocol](docs/REAL_FOOTAGE_PROTOCOL.md)

## Limitations

- Image-space proximity is an approximation, not physical distance or collision prediction.
- No performance numbers are published yet. They will appear only after they are measured.
- The training dataset is small and partly generated, so dataset scores may overstate real-world performance. A hand-labelled set of real clips is used as the honest check.
- Only forklifts are covered as vehicles.

## Dataset and licensing

- Dataset: Ultralytics Construction-PPE (November 2026 release), licensed CC BY 4.0.
- Attribution: Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026, CC BY 4.0. https://docs.ultralytics.com/datasets/detect/construction-ppe
- Changes made here: new train/val/test splits, removal of near-duplicate images from train, and optional class remapping (see the dataset card).
- Software: the Ultralytics library is AGPL-3.0. That is fine for this portfolio project; commercial use would need a licence review.
