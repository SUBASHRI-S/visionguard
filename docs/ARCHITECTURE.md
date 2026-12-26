# VisionGuard: Architecture and Engineering Plan

Status: v1.1 (dataset decisions added). This document is the source of truth for design decisions.
Rule: nothing in this repo claims a metric that was not measured. Measured results live in `experiments/` and `docs/benchmarks.md`.

## 1. Goal and scope

VisionGuard watches workplace camera feeds, detects people, helmets, vests and vehicles, tracks people over time, applies configurable safety rules, and records reviewable incidents with evidence.

### Scope tiers (so the project is finishable)

| Tier | Contents | Rule |
|---|---|---|
| **Core (must ship)** | Fine-tuned PPE model, evaluation, MLflow, tracking, PPE rules, zone intrusion, incident store with dedup, FastAPI, dashboard (live, incidents, zones), Docker, CI, tests | Project is not "done" without all of it |
| **Extended (should ship)** | Proximity rule, alert webhooks, replay evaluation on labelled clips, ONNX/OpenVINO benchmarks, auth | Ship if Core is solid |
| **Stretch (only if time remains)** | Face blurring, `/metrics` endpoint, retention jobs, robustness tests with synthetic degradation | Optional |
| **Excluded on purpose** | Face recognition, worker identification, physical distance or collision prediction | Privacy/ethics risk or needs calibration we do not have |

## 2. Current status (update this table as work lands)

| Component | Status |
|---|---|
| Repo skeleton, venv, pytest, git hygiene | Done |
| `Detector` wrapper (pretrained YOLO) + 5 tests | Done |
| Dataset validator + 8 tests | Done (13 tests passing in the repo) |
| PPE dataset selected and licence checked (Ultralytics Construction-PPE, CC BY 4.0) | Done, see `datasets/README.md` |
| Dataset analysis, leakage-safe split, class profiles, version manifest, replay-clip schema (+ 41 tests) | Done. Run on the real dataset: `core` = `d1dc2ab4d1a9`, `core_missing` = `b1e02ace5049` |
| Real-footage protocol and replay-clip labels | Protocol written; clips not yet collected |
| Training pipeline: validated YAML config, dataset-version check, dataset rebuild from manifest, train script, MLflow logging (+ tests) | Written. Pipeline verified end to end on a **tiny synthetic dataset on CPU** (plumbing only, metrics meaningless). **No real training run yet** |
| Baseline training `n_core_baseline` (YOLO11n, core, dataset `d1dc2ab4d1a9`) on a Kaggle T4, logged to MLflow | Done. Validation split: mAP50 0.921, mAP50-95 0.730 (validation was used to pick `best.pt`, so these are slightly optimistic) |
| Evaluation script with one-time test-split guard (`scripts/evaluate.py`, + tests) | Done. Test split evaluated once for the baseline (mAP50-95 0.676) and once for `n_core_imgsz960` (0.704) |
| Error analysis on the validation split (`scripts/error_analysis.py`, + tests) | Done on the real validation split for both runs; inference uses each run's training image size |
| Experiment `n_core_imgsz960` (imgsz 960 vs 640) | Done; adopted as the working model. See `docs/EXPERIMENTS.md` for numbers and limits (single seed, slower inference not yet benchmarked) |
| PPE association, zones, proximity, four rules and engine (`safety/`, + 82 tests, with deliberate-bug checks) | Done on fabricated detections. **Thresholds are untuned placeholders**; not yet run on real model output or real clips |
| Incident temporal logic (`incidents/temporal.py`, 31 tests, deliberate-bug checks): opens after N violating frames, closes after M clear frames or track loss, uncertain frames hold state | Done on fabricated event streams. **N, M and the timeouts are untuned placeholders** |
| Tracker adapter (`trackers/person_tracker.py`, 26 tests, deliberate-bug checks): ByteTrack behind our own types, validated config, person-index to track-id map | Done on fabricated motion (moving people, gaps, newcomers, ID reuse, end-to-end into the incident logic). **Not yet measured on real video: ID switches and the `track_buffer` value are untested.** A new person is confirmed one frame late by design |
| Video pipeline (`pipeline/`, `scripts/run_video.py`, 24 tests, deliberate-bug checks): detector wrapper at the trained image size, tracker, safety engine and incident logic per frame; writes annotated video, incident log, evidence frames, per-frame CSV, summary and report | Done and tested with a scripted detector and synthetic video. Equipment memory (`incidents/memory.py`, 30 tests with the video-pipeline ones) and timing in seconds (`TemporalConfig.from_seconds`) added after the first compliant clip produced vest false alarms; both are untuned choices. Smoke-tested on two real clips with a generic COCO person detector (wiring only: it has no helmet/vest classes). **Not yet run with the trained model on real clips.** `pipeline/detector.py` is separate from the older `inference/detector.py`; they are to be reconciled when the API is built |
| Incident persistence (`incidents/store.py`, 52 tests, deliberate-bug checks): SQLAlchemy store with incidents, status history and evidence rows; safe to record the same transition twice; connected to the video runner (`--db`) | Done on SQLite and PostgreSQL. SQLite still uses `create_all()` (dev/tests); PostgreSQL is set up through Alembic migrations (`migrations/`, `tests/test_migrations.py` checks the two stay in sync — see `docs/ROADMAP.md`). The camera registry (`cameras/store.py`) is built the same way; alert tables are not built |
| API (`backend/`, tests across `tests/test_api.py`/`test_auth.py`/`test_ratelimit.py`/`test_detect_image.py`/`test_cameras.py`, also run against a real uvicorn server): `/health`, `GET /api/v1/incidents` (filters, paging), `GET /api/v1/incidents/{id}`, `PATCH /api/v1/incidents/{id}` (review status), `GET /api/v1/incidents/{id}/evidence/{kind}`, `GET /api/v1/stats`; admin login (JWT bearer token, rate-limited), CORS allow-list, evidence confined to one folder | Done for incidents. Video analysis jobs were added later (D20): upload, progress, cancel, annotated video, model info. Also done: single-image detection (`POST /api/v1/detect`, judged by the same pipeline as one video frame) and the camera/zone/rule registry (`/api/v1/cameras`, see section 9). Not built: a `/models`/`/experiments` registry, WebSocket live updates, per-reviewer accounts (the reviewer name is still sent in the request body; there is one shared admin login, not per-user) |
| Alerts | Not started. `lap` 0.5.14 installs on the dev machine (Python 3.14) |
| Dashboard (`frontend/`: React 19, Vite, TypeScript, 63 Vitest tests, plus a pytest check that its status table matches the store's rules): review queue with filters and paging, incident page with a duration bar, saved pictures, status history and review actions, summary page, connection settings, and an **Analyse page** (upload with progress, timing settings, job list with live progress and cancel, violations of the selected video, annotated video download) | Done for incidents, stats and analysis; checked in a headless browser against a real API (stand-in detector): upload, progress, result, download, and no sideways scroll at 320, 390 and 768 px. Not built: live video view, zone drawing, cameras/rules pages, authentication beyond the shared key, mobile layout beyond a basic single column. Not tested with real incident data from the trained model |
| Docker and CI (`Dockerfile.api`, `Dockerfile.web`, `docker-compose.yml`, `.github/workflows/ci.yml`, `requirements-ci.txt`) | Done. CI run #1 on GitHub passed all three jobs (Python tests, dashboard, Docker image build), so the images do build. I have not yet read the Python job's test count in the log, and I have not run `docker compose up` myself (no Docker daemon in my environment). CI uses Python 3.13 while local development uses 3.14, so a version-specific problem could show only on one. No model weights or video processing in containers yet; no deployment, image publishing or CD |

## 3. Key decisions (decision log)

| # | Decision | Reason | Trade-off |
|---|---|---|---|
| D1 | Detect `person`, `helmet`, `vest`; infer violations. No "no-helmet" class. | Learning the absence of an object is unreliable; positives are easier to detect and explain | Needs a careful association step |
| D2 | (revised) The vehicle class is `forklift`, detected by the same fine-tuned model as people and PPE. A COCO model for cars and trucks is optional and only considered if time allows | The chosen dataset already contains forklifts, so proximity needs no second model | Only forklifts are covered; other vehicles are a documented limitation |
| D3 | Violations have three outcomes: `compliant`, `violation`, `uncertain` | Avoids unjustified conclusions | Some real violations are not flagged until evidence improves |
| D4 | Rules are pure functions over a `FrameContext` | Unit-testable without models, video or DB | Needs clean data contracts |
| D5 | Incident opens only after N consecutive violating frames on one track; closes after M clear frames | Suppresses flicker and duplicate alerts | Adds detection delay (N frames) |
| D6 | Zone test uses the person's foot point | Feet show ground position | Fails when feet are occluded or cropped, so mark `uncertain` |
| D7 | Proximity = foot-point distance normalised by person height | Rough scale-invariance without calibration | Approximation only; documented as such |
| D8 | Webcam frames come from the browser over WebSocket | A server or container cannot open the user's camera | Network latency |
| D9 | DB-backed job table + worker process for video; Celery/Redis is a documented upgrade | Simplest thing that is reliable | Less throughput than a full queue |
| D10 | SQLAlchemy + Alembic; SQLite locally (via `create_all`), PostgreSQL through migrations | One codebase, two backends | Avoid SQLite-only features; a schema change needs a new Alembic revision, not just an ORM edit |
| D11 | Train on a free cloud GPU; develop and run inference on CPU | Local machine has Intel integrated graphics only | Training is not fully local |
| D12 | All thresholds in validated YAML (Pydantic) | No hardcoded settings; per-camera overrides | Config schema must be maintained |
| D13 | Split policy: official val images become our **test** set; a new val set is carved from official train; near-duplicates are clustered so they never straddle splits; train images duplicating a test image are removed | The dataset has no test split, and leakage would inflate scores | Roughly 640 of the 800 official train images remain for training (exact numbers come from the manifest); perceptual hashing misses near-duplicates that are not re-saved copies |
| D14 | Dataset: Ultralytics Construction-PPE (Nov 2026, CC BY 4.0, 1,000 images, 12 classes). Train with class profiles: `core` (person, helmet, vest, forklift) and `core_missing` (adds no_helmet, no_vest) | Clean licence, YOLO format, has forklift; the profiles give a clean ablation of "detect missing PPE directly" vs "infer from absence" (D1) | Small, partly generated images; scores may overstate real-world performance |
| D15 | Every training run records a `dataset_version` (hash of the manifest: source zip hash, seed, thresholds, profile, file lists) | Reproducibility and MLflow tracking | The source zip hash must be recorded by hand at download time |
| D17 | An incident has two separate states: `active` (is the violation still happening? set only by the temporal logic) and `status` (`open`, `acknowledged`, `resolved`, `false_positive`; set only by a human, with who, when and a note kept in `incident_events`) | The original lifecycle mixed them; a violation can end before anyone looks, and a person can acknowledge one that is still going on | Two fields to explain; the dashboard must show both |
| D18 | The API is created by a factory (`create_app(settings)`), reads settings from environment variables, and serves evidence only as a URL for files inside one configured folder and only if they are pictures. Optional shared API key (constant-time compare); `/health` stays open. The reviewer name comes from the request body until real authentication exists | Importing the module never creates a database; tests build isolated apps; server file paths and arbitrary files never leave the server | A shared key is not per-user identity, so the audit trail trusts the caller to name themselves |
| D19 | Pixel thresholds in the safety configs (`min_person_height_px`, `edge_margin_px`) can carry a `reference_height_px`: they are read as pixels in a frame that tall and scaled by `scale_height(width, height) / reference_height_px`, where `scale_height` is the frame height for 16:9 landscape and `long_side * 9/16` otherwise (so a 2160 x 3840 portrait phone clip is treated like 3840 x 2160; found when a portrait 4K clip judged nobody). `experiments/safety/chosen.yaml` sets 360 because the values were set on clips shrunk to 640 x 360. Default `None` keeps plain pixels | A fixed 80 px is 22 percent of a 360-pixel frame but 7 percent of a 1080-pixel one, so the same video was judged differently at different sizes | The scaling is linear in the frame's long side only; it does not account for camera distance or lens, and values were still tuned at one size. Not yet measured on a real 1080p clip |
| D20 | Video analysis through the API is a background job: `POST /api/v1/analyses` stores the upload and returns a job id; one worker thread runs one job at a time using the same `pipeline/factory.py` as the command line; progress, cancel and failure are rows in `analysis_jobs` with a strict state flow (queued, running, succeeded / failed / cancelled; finished states never change). The feature is off unless `VG_WEIGHTS` is set, so the light API image keeps working without PyTorch or OpenCV. The uploaded source is deleted when the job ends; error text shown to users never contains server paths | A 30-second video takes tens of seconds on a CPU, so the request cannot wait for it; two jobs at once would each take twice as long and the model object is not thread-safe; uploads are untrusted input | One job at a time means a queue (no parallelism, no priorities). A server restart fails the running job rather than resuming it. Progress is polled, not pushed (WebSocket is later). The annotated video is `mp4v`, which many browsers cannot play inline, so the dashboard offers a download for now |
| D21 | The tracker's lost-track buffer is counted in frames of a 30 fps stream and rescaled by the real processing rate (video fps / stride) | ByteTrack counts frames, not seconds: at 60 fps the fixed 30 frames kept a lost person for half a second. A masonry clip with two people produced 42 tracks, so no track lasted the 3 s needed to open a violation | One second is a first choice, not a tuned value. People who leave the picture for longer than that still get a new id. Not yet measured against a labelled clip |
| D22 | Two confidence thresholds: the detector runs at a low floor (the tracker's `track_low_thresh`, 0.10) and every person goes to the tracker; only detections at or above `conf` (0.35) are drawn and judged | ByteTrack is built to use weak detections to keep an id alive. Filtering at 0.35 before tracking removed them. On a masonry clip the person detector dropped below 0.35 for seconds at a time (lower body hidden by a wall) and the worker became about 40 separate tracks, so no violation reached 3 s | A weak frame counts as 'not seen', which holds an open incident but does not close it. The effect on real footage is checked only with scripted sequences and a stand-in detector; it still has to be measured with the trained model on this clip |
| D23 | Second model for people, on by default (`VG_PERSON_WEIGHTS`, default `yolo11s.pt`; `off` disables; CLI `--person-weights`): people from a general model, helmets/vests/forklifts from the trained one; the trained model's person boxes are dropped | The trained model often has no person box for a worker who shows only the upper body (behind a wall), so nothing is judged (Finding 5 in EXPERIMENTS.md) | One extra model run per frame (slower), and a one-time download of `yolo11s.pt` (needs internet; use a file path offline). Measured on the five held-out clips and one masonry clip: 7 clear-cut errors down to 5, no new false alarm seen, one violation raised twice after a track-id change (EXPERIMENTS.md, Finding 5). A general model has different box habits (it boxes only the visible part), so thresholds tuned on the trained model's boxes may need a second look |
| D16 | A small hand-labelled set of real clips (`tune` and `final` subsets) is the honest check of the system | Part of the training data is generated, so dataset metrics alone are not enough | Small sample; results are reported with the sample size |

## 4. System architecture

```
                         +--------------------------+
 Camera / video / image  |   React dashboard        |
        |                |  live | incidents | zones|
        v                +-----+----------+---------+
 +--------------+              | REST     | WebSocket
 | inference/   |              v          v
 | Detector     |        +---------------------------+
 | (PyTorch /   |------->|  FastAPI (backend/)       |
 |  ONNX/OpenVINO)       |  routes -> services       |
 +------+-------+        +-----+-------------+-------+
        | detections           |             |
        v                      v             v
 +--------------+        +-----------+  +-------------+
 | tracking/    |        | Job queue |  | SQL DB      |
 | ByteTrack    |        | + workers |  | + evidence  |
 +------+-------+        +-----------+  |   files     |
        | tracks                        +------^------+
        v                                      |
 +--------------+   events    +----------------+--------+
 | safety/      |------------>| incidents/               |
 | association  |             | dedup, lifecycle,        |
 | zones, rules |             | evidence, alerts         |
 +--------------+             +--------------------------+

 Offline: datasets/ -> training/ (MLflow) -> evaluation/ -> models/ (versioned, ONNX)
```

Dependency rule: arrows only point downward or rightward. `safety/` never imports `backend/`. `inference/` knows nothing about HTTP. `incidents/` is the only module that writes incident rows.

## 5. Module layout

```
datasets/     YAML configs, validate.py, licence and provenance docs
training/     config-driven training, MLflow logging, seeds
evaluation/   detector metrics, error analysis, replay evaluation
models/       registry metadata, export scripts (ONNX, OpenVINO)
inference/    Detector interface, image/video/stream pipelines
trackers/     tracker wrapper (ByteTrack adapter), track state
safety/       association.py, zones.py, rules/{ppe,zone,proximity}.py, engine.py, config.py
incidents/    manager.py (lifecycle + dedup), evidence.py, alerts.py
backend/      api/, services/, db/, workers/, core/ (config, logging, auth)
frontend/     React dashboard
experiments/  experiment configs and reports
tests/        unit, integration, API
pipeline/     per-frame video pipeline, runner, report (built)
Dockerfile.api, Dockerfile.web, docker-compose.yml   at the repository root
docs/         this file, benchmarks, evaluation, limitations
```

## 6. Data contracts

```
Detection   class_name, confidence, box(x1,y1,x2,y2)
Track       track_id, class_name, box, confidence, age, last_seen_frame
PPEStatus   person_track_id, helmet: {yes|no|unknown}, vest: {yes|no|unknown}, reasons
FrameContext camera_id, frame_index, timestamp, tracks, ppe_statuses, zones, config
Event       rule_id, camera_id, track_id|None, frame_index, severity, details
Incident    id, rule_id, camera_id, track_id, status, opened_at, closed_at, evidence
```

Rules take a `FrameContext` and return a list of `Event`. They never touch the DB.

## 7. Safety logic

### 7.1 PPE association (safety/association.py)

For each person box:
1. Head region: top portion of the box (configurable fraction, e.g. top 25%). Torso region: middle portion.
2. A helmet matches if its centre is inside the head region and its area is plausible relative to the person (size sanity check).
3. A vest matches if its overlap with the torso region (intersection over vest area) exceeds a threshold.
4. If several people compete for one PPE box, assign it to the best-scoring person only.
5. Output per item: `yes`, `no`, or `unknown`.

`unknown` is returned (never `no`) when: the person box is smaller than a minimum height, the box touches the frame edge so the head or torso may be cut off, person confidence is below a threshold, or the person overlaps heavily with another person. Only `no` can trigger a violation.

All thresholds above come from config, and their values are chosen from validation data, not guessed.

### 7.2 Temporal logic

```
per (rule, track):   idle --N consecutive violating frames--> open
                     open --M consecutive clear frames-->   closed
                     open --track lost > T seconds-->       closed (reason: track_lost)
```

`uncertain` frames hold the state: they never count towards opening or closing, and a long run of them while idle cancels a half-built streak. Settings count processed frames, so scale them if frames are skipped.

Deduplication key: `(camera_id, rule_id, track_id)`. While an incident is open, new events for that key only update its last-seen time. A track ID switch (tracker failure) can create a duplicate; this is a known limitation and is measured in replay evaluation.

### 7.3 Zones and proximity

- Zones are polygons per camera, stored in normalised coordinates (0-1) so they survive resolution changes. Point-in-polygon on the foot point.
- Proximity applies to person-vehicle pairs. Distance between foot points divided by the person's box height; warn below a configurable ratio.
- Documented limitation: image-space proximity is not physical distance. Perspective, camera angle and height all distort it. It is a screening heuristic, not collision prediction.

### 7.4 Rule interface

```python
class Rule(Protocol):
    rule_id: str
    def evaluate(self, ctx: FrameContext) -> list[Event]: ...
```

Rules: `NoHelmetRule`, `NoVestRule`, `ZoneIntrusionRule`, `ProximityRule`. Each is enabled and tuned per camera.

## 8. Incident management

Two states are kept apart (D17). `active` says whether the violation is still happening and is set only by the temporal logic. The review `status` follows `open -> acknowledged -> resolved`, or `false_positive`; a resolved or false-positive incident can be reopened, and every change is stored. Every transition is stored with who and when. Evidence: a full-frame image with the box drawn, plus a cropped region, saved when the incident opens. Alerts (log, webhook, email) go through an async queue with rate limiting and delivery status, so a slow channel never blocks the video loop.

## 9. Database schema

- `cameras` (id, name, enabled, source, work_area_json, zones_json, safety_config_json, created_at, updated_at) — built
  as one table, not the three (`cameras`/`zones`/`rule_configs`) first sketched here: a camera's zones and its
  safety-rule overrides are always read and written as one unit by `backend/api/cameras.py` (never queried by
  their contents), and `SafetyEngine.from_config` already expects `ppe`/`zone`/`proximity` thresholds as one
  mapping, not one row per rule, so three normalised tables would only add joins with nothing to query them by.
  `safety_config_json` holds exactly the shape `SafetyEngine.from_config` validates (`enabled_rules`, `ppe`,
  `zone`, `proximity` — the same as `experiments/safety/chosen.yaml`); `null` means "use the server's default
  safety configuration for this camera", not "no rules". 
  `source` is an optional webcam index (0, 1, ...) or RTSP/HTTP URL for live camera detection via WebSocket; `null` means no live source.
  A camera is a convenience, not a requirement: the video and image analysis endpoints still accept `work_area`/`zones` directly on every request, and a
  request's own values always win — a camera's saved zones apply only when the request supplies neither.
  A camera's saved rule override, if any, always applies, since there is no per-request way to supply one
  directly. An unregistered `camera_id` behaves exactly as if the registry didn't exist (`resolve_camera_overrides`
  in `backend/api/analyses.py`)
- `incidents` (id, camera_id, rule_id, track_id, status, opened_at, closed_at, severity)
- `incident_evidence` (id, incident_id, path, kind)
- `incident_events` (id, incident_id, from_status, to_status, note, at)
- `alert_deliveries` (id, incident_id, channel, status, attempts, last_error)
- `feedback_labels` (id, incident_id, label, at)
- `model_versions` (id, name, architecture, format, mlflow_run_id, dataset_version, metrics_json, is_active)
- `detection_runs`, `jobs` (as in the original design)

## 10. API (v1)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and active model |
| POST | `/api/v1/detect` | Single-image detection, judged by the same pipeline as one video frame (built) |
| POST | `/api/v1/analyses` | Upload a video, create an analysis job (built, D20) |
| GET | `/api/v1/analyses`, `/api/v1/analyses/{id}` | List jobs, job status and progress (built) |
| POST | `/api/v1/analyses/{id}/cancel` | Stop a job (built) |
| GET | `/api/v1/analyses/{id}/video` | Annotated video of a finished job (built) |
| GET | `/api/v1/model` | Weights fingerprint, size, limits (built; the `/models` registry below is not) |
| WS | `/api/v1/ws/cameras/{camera_id}` | Live camera JSON streaming (built, uses query-param JWT auth) |
| GET | `/api/v1/cameras/{id}/source` | Get webcam index or RTSP URL for a camera |
| PUT | `/api/v1/cameras/{id}/source` | Set webcam index or RTSP URL for a camera |
| GET/POST, PATCH/DELETE | `/api/v1/cameras`, `/api/v1/cameras/{id}` | Camera registry (built) |
| GET/PUT | `/api/v1/cameras/{id}/zones` | Zone configuration (built; read by `/api/v1/analyses` and `/api/v1/detect` as a fallback when a request supplies none) |
| GET/PUT | `/api/v1/cameras/{id}/rules` | Rule overrides (built; always applied by `/api/v1/analyses` and `/api/v1/detect` for a registered camera) |
| GET | `/api/v1/incidents` | Filter by camera, rule, status, date |
| GET | `/api/v1/incidents/{id}` | Detail with evidence |
| PATCH | `/api/v1/incidents/{id}` | Change status or mark false positive |
| GET | `/api/v1/stats` | Violation counts and trends |
| GET | `/api/v1/models` | Versions and metrics |
| POST | `/api/v1/models/{id}/activate` | Switch active model |
| GET | `/api/v1/experiments` | MLflow comparison data |

## 11. Configuration (example)

```yaml
camera_defaults:
  conf_threshold: 0.35
  ppe:
    head_region_fraction: 0.25
    vest_overlap_threshold: 0.5
    min_person_height_px: 80
    edge_margin_px: 5
  temporal:
    open_after_frames: 8
    close_after_frames: 30
    track_lost_seconds: 3
  proximity:
    warn_ratio: 1.0
```

The values above are placeholders. Real values come from validation data and are recorded with the experiment that chose them.

## 12. Evaluation plan

**Data splits:** see D13. Tune only on our carved validation set. The test set (official val images, leakage-checked) is used once per finished model. Real clips are split into `tune` and `final` subsets; thresholds are chosen on `tune` and reported on `final`.

**Detector (offline, held-out test split):** precision, recall, mAP@50, mAP@50-95, F1, confusion matrix, per-class AP, latency (p50/p95), FPS, model size. Compare YOLO n/s/m with fixed seed and dataset version. Ablations: image size, augmentation, frozen vs unfrozen backbone.

**Error analysis:** small objects (by box area), low light (by image brightness), occlusion (proxy: overlap between ground-truth boxes, labelled as a proxy), false positives and negatives with example images.

**System-level (replay evaluation):** a set of short clips labelled by hand with true incident intervals. Run the full pipeline and score at incident level.
- True positive: a predicted incident overlaps a true interval.
- False positive: a predicted incident with no true interval.
- False negative: a true interval with no predicted incident.
- Also report: duplicate incidents per true incident, detection delay.
The labelled set is small and will be described as small. No claim is made beyond what it supports.

**Human feedback:** incidents marked `false_positive` in the UI feed the false positive count, with the caveat that unreviewed incidents are not assumed correct.

## 13. Performance plan

Measure image latency, video throughput, webcam FPS, CPU use, memory, and model load time. Compare PyTorch, ONNX Runtime and OpenVINO on the same machine with warm-up runs, fixed inputs, and p50/p95 over N runs. Report the hardware beside every number. No improvement is claimed without a before/after table.

## 14. Security and privacy

API-key or JWT auth on the API and dashboard; upload size and type limits; evidence retention period with automatic deletion; optional face blurring on evidence (stretch); no face recognition or identity inference. Camera and incident data are treated as sensitive in logs.

## 15. Testing strategy

- Unit: each rule, association, zone geometry, temporal state machine, config validation, dataset validator.
- Component: detector loading and inference, tracker wrapper on a short clip.
- API: endpoints, invalid image, corrupted video, unsupported format, oversized upload.
- Integration: video through detector, tracker, rules and incidents on a fixture clip.
- Rule tests use fabricated `FrameContext` objects, so they need no model.

## 16. Milestones and done criteria

| # | Milestone | Done when |
|---|---|---|
| M0 | Skeleton, Detector, git hygiene | Done |
| M1 | Dataset validator, PPE dataset chosen and licence checked, data validated, analysed and split | Validator passes on the real dataset; `docs/dataset_analysis.md` generated from it; split built with a recorded `dataset_version`; licence in `datasets/README.md`; source zip hash recorded |
| M2 | Training pipeline + MLflow (cloud GPU) | Baseline run reproducible from a config file |
| M3 | Evaluation and n/s/m comparison | Table and plots generated from real runs |
| M4 | Error analysis | Report with examples per failure type |
| M5 | Inference pipelines, ONNX/OpenVINO export | Outputs match PyTorch within tolerance |
| M6 | Tracking and temporal state | Persistent IDs on a test clip; state machine tests pass |
| M7 | Safety engine (association, rules) | All rule tests pass; `uncertain` cases covered |
| M8 | Incident management, evidence, alerts | Dedup verified; lifecycle tested |
| M9 | FastAPI and workers | API tests pass including bad-input cases |
| M10 | React dashboards | All pages work against the real API |
| M11 | Replay evaluation | Incident-level metrics on labelled clips |
| M12 | Benchmarks, Docker, CI, docs, demo video | `docker compose up` works from a clean clone; CI green |

M7 can proceed in parallel with M2 because rules run on fabricated detections.

## 17. Risks

| Risk | Mitigation |
|---|---|
| No local GPU | Cloud GPU for training only; CPU for everything else |
| PPE dataset quality or licence problems | Validate and check licence before training; document provenance |
| Slow CPU inference | Start with the nano model; measure; ONNX Runtime and OpenVINO in M5 |
| Training data is small and partly generated | Report this plainly; use real-clip replay evaluation; do not over-claim |
| Near-duplicate or leaked images inflate scores | Hash-based clustering and leakage removal (D13); re-check after any new data source |
| New pretrained model names (for example `yolo26n.pt`) may not load with the installed Ultralytics version | `scripts/check_models.py` before M2; compare only what loads |
| Tracker ID switches cause duplicate incidents | Measure in replay evaluation; document |
| Small evaluation set | State size and limits plainly |
| Scope too large | Follow scope tiers; cut Stretch first, then Extended |

## 18. Known limitations (to repeat in the README)

- Image-space proximity is not physical distance and does not predict collisions.
- Violations are inferred from absent PPE detections; occlusion and small people can cause misses.
- Performance depends on camera angle, lighting and the training data; results do not transfer automatically to new sites.
- The only vehicle class in the training data is `forklift`; cars, trucks and other vehicles are not detected by the fine-tuned model.
- Part of the training data is generated imagery, and generated images cannot be separated from real ones, so dataset metrics may overstate real-world performance.
- Dataset software licence: the dataset is CC BY 4.0, but the Ultralytics code is AGPL-3.0. That is fine for a portfolio; commercial use needs a licence review.
- Person-in-forklift (operator) detection is image-space: someone standing in front of a forklift can be mistaken for its operator and skipped by the proximity rule.
- Safety thresholds (head region, minimum person size, warn ratio) are placeholders until tuned on validation detections and real clips.
- Every person in the frame is treated as someone who must wear PPE; the system cannot tell workers from passers-by. The mitigation is a per-camera `work_area` polygon (PPE is only checked for people whose feet are inside it); drawing it is a manual, per-camera set-up step. First real run: one worker plus background pedestrians produced 5 incidents, 4 of them on passers-by.
- Person-size limits (e.g. `min_person_height_px: 80`) are in pixels, so they behave differently on a 640x360 copy than on the 1080p original. Results on shrunk clips are not comparable with full-size ones until these become fractions of the frame height.
- The vest detector misses vests that are clearly visible depending on viewing angle (front or back view, leaning worker); on one compliant clip this produced `no_vest` on over a third of frames for a vested worker. Mitigation: per-person equipment memory (an item seen in the last 5 s is never reported missing, only unknown) and a 3 s persistence requirement before an incident opens. Cost: a real vest removal is noticed up to 5 s later. Not yet validated on held-out clips.
- On two held-out clips the detector never found a red hi-vis vest seen from the side (false `no_vest` for the whole clip) and appeared to read a cap as a helmet. Detector coverage across vest colours, head wear and viewing angles is the main limit on real footage.
- Track IDs fragment when a person is partly cut off or hidden: a smoke test on two real clips with a generic person detector gave 6 track IDs for 2 people in one clip. One person can therefore produce more than one incident. This is to be measured with the trained model on real clips and reported.
- The system supports human review. It is not a replacement for safety procedures.
