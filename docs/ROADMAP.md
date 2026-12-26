# VisionGuard roadmap

Last updated 2026-12-22. "Done" means built **and** tested as described in `docs/ARCHITECTURE.md`; it does not mean accurate on real footage. Accuracy claims are in `docs/EXPERIMENTS.md`.

## Done

| Area | What exists | How it was checked |
|---|---|---|
| Dataset | Versioned PPE dataset (person, helmet, vest, forklift), licence and provenance notes, validation and leakage checks | Unit tests, manifest hashes |
| Training | Config-driven training, MLflow logging, Kaggle workflow, four accepted runs plus two rejected experiments, all written up | Test split evaluated per run; see the table below |
| Continuous evaluation | Record a video's detections once, replay instantly against different settings, score against hand-labelled truth clips, diagnose every miss automatically, a fixed-in-advance gate (`scripts/model_gate.py`) that blocks a new model unless it catches at least as much and alarms no more | 7 labelled real clips, 23 hand-labelled episodes, used to accept 2 models and reject 2 (`docs/EXPERIMENTS.md`, `docs/REPLAY_EVALUATION.md`) |
| Error analysis | Per-class/per-size breakdown on validation; real-footage failure analysis with root causes, not just guesses (general person model, resolution scaling, weak-detection handling, hard negatives, fragment boxes) | Real validation data; real clips; each fix measured before and after on the replay gate |
| Safety rules | PPE association, helmet / vest / zone / forklift-proximity rules, unknown handling, weak detections treated as "unsure" not "absent", sliver boxes at the frame edge excluded | Unit tests with deliberate-bug checks; validated on real clips via the replay gate |
| Incident logic | Open after N frames, close after M, uncertain frames hold state, timing in seconds, equipment memory | Unit tests; behaviour checked on real clips |
| Tracking | ByteTrack adapter, buffer sized in frames of the real stream fps, person-index to track-id map | Unit tests on fabricated motion; real clips |
| Video pipeline | Detect, track, work-area filter, rules, incidents; annotated video, evidence, per-run coverage report ("what could be checked") | Real clips across 7 cameras/resolutions, portrait and landscape, 360p to 4K |
| Incident store | SQLAlchemy store with status history and evidence | Unit tests, database-level checks |
| API | Incidents list/detail/review/evidence/stats, video analysis jobs (upload, progress, cancel, annotated video, model info), optional key, CORS allow-list | Unit tests and real server runs |
| Dashboard | Review queue with filters, incident page with duration bar and pictures, Analyse page (upload/progress/cancel/violations/download), Overview page, a plain-language start page that explains what the tool does and what each status means | 70 Vitest tests, headless browser run, your own runs on real uploads |
| Docker and CI | Two images, compose file, GitHub Actions (Python, dashboard, image build) | CI run #1 green |

### Training and evaluation runs so far

| Run | Change from the last one | Test mAP50-95 | Replay gate | Decision |
|---|---|---|---|---|
| `n_core_baseline` | First trained model | 0.676 | not built yet | kept |
| `n_core_imgsz960` | Larger input size (960) | 0.704 | — | kept, current default |
| `n_core_imgsz960_s` (Experiment 3) | YOLO11s instead of YOLO11n | no clear gain | — | rejected (2.3x slower, no benefit) |
| `n_core_sh17` (Experiment 4) | SH17 photos added to train | no gain | — | rejected |
| `n_core_sh17_hard` (Experiment 5) | 28 hand-corrected frames from 3 of our own clips | 0.700 (same) | caught dropped 6/11 → 4/11; gained nothing on unseen clips; started reading hats as helmets | **rejected** |
| `n_core_sh17_neg` (Experiment 6) | SH17 photos with a visible head and no helmet/vest, added as hard negatives (no frames from our own clips) | 0.702 (same) | caught rose 12/19 → 14/19, false alarms unchanged | **accepted**, current candidate default |

The two rejected runs are kept in the record on purpose: a worse model scored the same as a better one on the ordinary
test split, and only the replay gate on real video told them apart.

## Done this week (2026-12-06)

- **Admin login replaces the shared API key.** `POST /api/v1/auth/token` checks a username/password against
  `VG_ADMIN_USERNAME`/`VG_ADMIN_PASSWORD_HASH` and issues a short-lived (`VG_JWT_EXPIRES_MINUTES`, default 30) signed
  bearer token; every other `/api` call now needs `Authorization: Bearer <token>` instead of `X-API-Key`. The JWT
  (`backend/core/auth.py`) is hand-rolled HS256 rather than a PyJWT/python-jose dependency — deliberately: it only
  accepts `"alg": "HS256"` and rejects `"alg": "none"` and any other algorithm outright (the classic JWT forgery),
  with tests for that, for a tampered payload, for a wrong secret, and for expiry. Passwords are hashed with
  PBKDF2-HMAC-SHA256 (390,000 iterations, OWASP's 2023 minimum) via the standard library, not bcrypt/argon2, to avoid
  a C-extension dependency that is occasionally painful on Windows. Generate a hash with `python -m scripts.hash_password`.
  Leaving `VG_JWT_SECRET` unset disables the check entirely, same opt-in behaviour the old key had. 28 new tests in
  `tests/test_auth.py`, plus the existing API-key tests rewritten for the new scheme.
  The dashboard's "Connection" dialog now sends whatever you paste into it as `Authorization: Bearer <value>` (it was
  sending `X-API-Key` before, which the backend no longer checks). **Still open:** that dialog's field is still a plain
  text box labelled "Login token", not a real login screen — turning auth on today still means calling
  `/api/v1/auth/token` yourself (curl, or the `/docs` page) and pasting the returned token in, with no sign-in form and
  no handling of the token expiring after `VG_JWT_EXPIRES_MINUTES` (the dashboard will just start getting 401s and the
  person has to fetch a new token by hand). A real login screen is "Dashboard completion" item 7 below.
- **Tiered alert for brief exposures.** `incidents/temporal.py` gained an optional `warn_after_frames` /
  `warn_after_seconds` threshold below `open_after_frames`. A violation too short to become a full incident now fires a
  "warned" transition (tier `"warning"`) instead of leaving no trace at all. It is **off by default** and is logged to
  `incidents.jsonl` and exposed via `ReplayResult.warnings()` for measurement, but is deliberately **not yet** written to
  the incident store/API/dashboard — doing that without first measuring false alarms across all 7 labelled clips would
  risk an incident that shows as "closed" but was never properly "opened." 14 new tests in `tests/test_incident_temporal.py`.
  **Still open:** run it against the real clips, measure false alarms, then decide the default and wire it into the store.
- **Duplicate incidents after a track-id change.** `incidents/store.py` now links a reappearing track to the incident it
  probably continues: when a new incident's camera+rule matches one that closed with `end_reason="track_lost"` within
  `merge_gap_seconds` (default 2.0 s, tunable per `IncidentStore`), the new row's `details["continues_incident_id"]` and
  the old row's `details["continued_by_incident_id"]` are set. Both rows still exist and are still independently
  reviewable — this does not merge them into one row or hide either from the list. 7 new tests in `tests/test_incident_store.py`.
  **Still open:** surface the link in the API/dashboard so a reviewer actually sees "continues case #42" instead of only
  finding it in `details`.
- **Reconciled the two detector wrappers.** `inference/detector.py` turned out to be dead code from before the PPE
  pipeline existed — a generic Ultralytics wrapper used by nothing except its own test (which needed network access and a
  `bus.jpg` not even committed to the repo). Deleted it and `tests/test_detector.py`, and added
  `tests/test_pipeline_detector.py` covering the real detector's pure logic (`results_to_detections`, `is_person_model_ref`),
  which had no direct unit tests before.

## Done this week (2026-12-07)

- **Settings can load from a `.env` file, and actually do.** `backend/core/config.py` now calls
  `python-dotenv` so secrets (the JWT secret, the admin password hash) don't have to be set by hand
  in every shell. Caught and fixed one real bug before it shipped: plain `load_dotenv()` searches
  upward from `backend/core/`'s own location on disk, not from the directory the app is actually run
  from, so it would have silently missed a `.env` sitting in the repo root — fixed by searching from
  the current working directory instead (`find_dotenv(usecwd=True)`). A real environment variable of
  the same name still always wins over `.env`. 2 new tests in `tests/test_api.py`; one of them
  exposed a second, unrelated bug in the test suite itself (`load_dotenv` writes straight into the
  real process environment, which `pytest`'s `monkeypatch` doesn't know how to undo, so a value could
  leak from one test into the next) — fixed in the test, not the app, since the app's behaviour was
  correct.
- **Login attempts are rate-limited.** `backend/core/ratelimit.py` is a small in-memory fixed-window
  limiter; `POST /api/v1/auth/token` now allows `VG_LOGIN_RATE_LIMIT` attempts (default 5) per
  `VG_LOGIN_RATE_LIMIT_WINDOW_SECONDS` (default 60) per caller IP, checked *before* the password is
  even looked at, and returns `429` with a `Retry-After` header once hit. A correct login resets the
  counter so a legitimate user who mistyped their password isn't then locked out on the next, correct
  attempt. 8 new behavioural tests in `tests/test_api.py` plus 9 unit tests of the limiter itself in
  `tests/test_ratelimit.py`. **Still open (by design, see "Not done yet" below):** it is in-memory and
  per-process, so it does not share state across multiple API replicas, and it only covers the login
  endpoint, not every API route.

## Done this week (2026-12-18)

- **PostgreSQL through real Alembic migrations, not just `create_all`.** SQLite (dev, and every
  test's own throwaway database) still uses `IncidentStore.create_schema()` /
  `JobStore.create_schema()`, which call SQLAlchemy's `create_all()` directly — simple and fast for
  a database nothing depends on yet. A real PostgreSQL deployment is set up with
  `alembic upgrade head` instead: `migrations/versions/0001_initial_schema.py` is a hand-reviewed
  version of what `alembic revision --autogenerate` produced from the ORM models, and
  `tests/test_migrations.py` checks it against the live models on every test run, so the two cannot
  silently drift apart the way `create_all()` vs. a future Alembic revision could. Verified against
  a real local PostgreSQL 16 instance, not only SQLite: ran `alembic upgrade head`, confirmed
  `alembic check` finds zero further diff against the ORM, round-tripped `upgrade head` →
  `downgrade base`, and ran the real `IncidentStore`/`JobStore` read/write path against the
  Alembic-created tables with `create_schema()` never called. Found and fixed one real
  compatibility issue in doing this: SQLAlchemy 2.1.9 resolves a bare `postgresql://` URL to the
  `psycopg` (v3) driver by default, not `psycopg2` — the project ships `psycopg[binary]`
  accordingly, so a standard cloud-Postgres connection string works without editing its scheme.
  Also found and fixed a second, unrelated bug while writing `tests/test_migrations.py`: Alembic's
  boilerplate `fileConfig()` call in `migrations/env.py` disables every other logger already
  configured in the process by default, which is invisible when `alembic upgrade head` runs as its
  own short-lived process in production, but was silencing application loggers (e.g.
  `SafetyEngine`'s) for the rest of the test session once a migration ran through Alembic's Python
  API in-process — breaking an unrelated, pre-existing test
  (`test_rules_engine.py::test_a_crashing_rule_does_not_stop_the_others`) that asserts on captured
  log output. Fixed with `disable_existing_loggers=False` and covered by its own regression test.
  This is the same class of bug as the `python-dotenv`/`os.environ` leak found last week: a global,
  process-wide side effect from a library call that looks completely safe in isolation. **Still
  open:** the Docker image does not run `alembic upgrade head` automatically on start-up — that is
  left a deliberate, visible step rather than hidden in an entrypoint script (see
  `docker-compose.yml`'s comments); and there is no tooling yet to migrate existing SQLite incident
  data into a new PostgreSQL database, so switching is a fresh start, not a data migration.

## Done this week (2026-12-21)

- **Single-image detection endpoint.** `POST /api/v1/detect` judges one uploaded image the same way
  the video pipeline judges one frame of video -- same shared detector (`AnalysisWorker.get_detector()`,
  renamed from the private `_get_detector()` so the image endpoint and video jobs can both use it
  without loading the model weights twice), same safety-rule configuration, same work-area/zone
  handling -- so an image and a video frame of the same scene can never disagree about what counts
  as a violation. It is synchronous rather than job-based: an image is small enough that there is no
  need for the upload-then-poll flow video analysis uses. Checked against the real `ultralytics`
  model-loading path (not only the test double): running it with the sandbox's generic COCO
  `yolo11s.pt` in place of real PPE weights correctly fails fast with a clear "model has no
  class(es) ['helmet', 'vest']" error from the existing weights-validation check in
  `pipeline/detector.py`, rather than silently misbehaving -- confirming the new endpoint's wiring
  through to real model loading is correct, even though a meaningful end-to-end detection result
  needs the real trained weights this sandbox doesn't have. 17 new tests
  (`tests/test_detect_image.py`) cover a found violation, an empty scene, explicit vs. derived
  `camera_id`, rejected file types and unreadable/empty/oversized uploads, work-area inclusion and
  exclusion, bad zone data, the 503-when-disabled case, the shared-detector-instance behaviour, and
  the auth requirement. No real-model smoke test was added to the permanent suite, since the
  existing test suite has no precedent for one either -- every `YoloDetector`/`yolo11s.pt` reference
  elsewhere tests either a config default or a validation error raised before any model is loaded,
  never real inference, and adding one here would need the real trained weights bundled or
  downloaded in CI to mean anything.

- **Camera / zone / rule registry.** `cameras/store.py` adds a `cameras` table (its own SQLAlchemy
  `DeclarativeBase`, same pattern as `incidents/store.py` and `jobs/store.py`, migrated through
  Alembic the same way -- `migrations/versions/0002_cameras.py`) so a camera's work area, zones and
  safety-rule overrides can be saved once instead of resent on every video or image request.
  `backend/api/cameras.py` exposes `GET/POST /api/v1/cameras`, `GET/PATCH/DELETE
  /api/v1/cameras/{id}`, and `GET/PUT /api/v1/cameras/{id}/zones` and `/rules`. Zones are validated
  with the same `Zone.from_dict` the video/image endpoints already use, and a `safety_config`
  override is validated with the same `SafetyEngine.from_config` the server itself uses to build
  its rules -- a camera can never be saved with data either endpoint would actually reject. 30 new
  API tests plus 15 store-level unit tests. **Deliberate simplification, recorded here rather than
  silently departing from the original design sketch:** this is one `cameras` table with JSON
  columns for zones and the rule override, not the three separate tables (`cameras`, `zones`,
  `rule_configs`) first sketched in `docs/ARCHITECTURE.md` -- a camera's zones and rule overrides
  are always read and written as one unit, never queried by their contents, so three normalised
  tables would only add joins with nothing to query them by (see `docs/ARCHITECTURE.md` section 9).
  At the time this was delivered, nothing yet read a camera's saved zones or rules back into the
  analysis endpoints automatically -- see the next entry, which closes that gap.

## Done this week (2026-12-22)

- **The camera registry now actually affects analysis**, closing the gap the previous entry left
  open. `resolve_camera_overrides()` in `backend/api/analyses.py` is the one place both
  `/api/v1/analyses` (video) and `/api/v1/detect` (image) ask "does this camera have saved zones or
  a rule override?" -- a request's own `work_area`/`zones` always win (a camera's saved ones apply
  only when the request supplies neither); a camera's saved rule override, if any, always applies,
  since there is no per-request way to supply one directly; an unregistered `camera_id` (still the
  common case -- registering a camera remains optional) behaves exactly as before this existed. For
  a video job, the resolved values are captured once at job-creation time into `job.options`
  (`jobs/worker.py` then prefers that over the server-wide default, falling back to it for jobs
  created before this existed, so nothing already queued or already run changes behaviour
  retroactively) -- not re-read from the registry while the job runs, so changing a camera's rules
  mid-job cannot change what an in-flight job judges. 8 new tests
  (`tests/test_camera_overrides.py`) check this behaviourally through the real `SafetyEngine` and
  real zone geometry, not a mock: a camera's saved work area actually hides a person outside it; a
  request's own work area actually overrides a camera's saved one; a camera's rule override
  actually removes a violation that fires without it, for both the image endpoint and an
  end-to-end video job (through to the incidents the job records); an unregistered camera changes
  nothing. **Still open:** no dashboard page yet to manage any of this through a browser (see item
  7 below).

## Not done yet, in the order I would do it

1. **Measure the tiered alert on real footage and wire it into the store/API/dashboard** (see above).
2. **Surface the duplicate-incident link in the API/dashboard** (see above).
3. **Small, distant vests (Finding 6).** The vest model is not reliable on workers who are small in the frame; the
   remaining false alarm on clip 12098511 is this. This is a data problem, not a threshold problem: it needs more
   labelled footage of distant workers in vests, then a fine-tune measured the same way as Experiments 5 and 6.
4. **CPU speed benchmarks (M5).** PyTorch against ONNX and OpenVINO on CPU, frames per second at 640 and 960, on a
   stated machine.
5. **Operator and proximity handling.** The operator was recognised on only a minority of frames in the one forklift
   clip we have; a forklift mast can hide the operator. Needs more forklift footage to measure properly.
6. **API completion.** Done: video analysis jobs, model information, shared pipeline factory, admin login, login
   rate limiting, loading settings from `.env`, PostgreSQL through Alembic migrations, single-image detection, the
   camera/zone/rule registry, and having the video/image endpoints actually use a registered camera's saved zones
   and rule overrides (see "Done this week" above). Still to do: running migrations
   automatically as part of the Docker image's start-up, a rate-limit store shared across replicas if this is
   ever run as more than one process.
7. **Dashboard completion.** Done: Analyse page, Review queue, Overview page, a start page explaining the product.
   Still to do: in-browser video playback of the result (needs H.264), live camera view, zone drawing, camera and rules pages,
   a login screen.
8. **Live camera detection.** Done: `source` column on `cameras`, `live/source.py` (FrameSource protocol, OpenCVFrameSource, FakeFrameSource for tests), `live/stream.py` (WebSocket JSON streaming), `/api/v1/ws/cameras/{id}` WebSocket endpoint, `/api/v1/cameras/{id}/source` GET/PUT endpoints. **Tests need to run to verify.** Alembic migration for the `source` column needs to be created and tested.
8. **Alerts.** Notification when an incident opens (e-mail or webhook), with quiet hours and a repeat limit.
9. **Operations.** Evidence retention with automatic deletion, optional face blurring on saved pictures, structured
    logs, a deployment guide, publishing the Docker images.
10. **Project polish.** Repository description, topics and licence file, a short demo video or GIF, a README section
    with the honest results table, `docs/KAGGLE_TRAINING.md` brought up to date.

## Known limits (also in the README)

- Results on a few clips illustrate behaviour; 7 labelled clips and 23 episodes is a real but small evaluation set, not
  a statistically strong one.
- Small, distant safety vests are not reliably detected (Finding 6); this is an open, documented limitation.
- Equipment memory can delay a real removal being reported by up to 5 s.
- CPU only; inference takes roughly 70 to 100 ms per frame on the development laptop (not a benchmark).
- The reviewer name is still typed by the person on the review screen; admin login protects the API, but there is no
  per-reviewer account yet.
- The login rate limiter is in-memory and per-process; it would not catch a brute-force attempt spread across more
  than one API replica, since each process has no idea what the others have seen.
- A short violation (under about 3 s) can be missed by design, pending item 1 above.