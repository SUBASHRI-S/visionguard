# VisionGuard roadmap

Last updated 2026-12-04. "Done" means built **and** tested as described in `docs/ARCHITECTURE.md`; it does not mean accurate on real footage. Accuracy claims are in `docs/EXPERIMENTS.md`.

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
| `n_core_imgsz960` | Larger input size (960) | 0.704 | â€” | kept, current default |
| `n_core_imgsz960_s` (Experiment 3) | YOLO11s instead of YOLO11n | no clear gain | â€” | rejected (2.3x slower, no benefit) |
| `n_core_sh17` (Experiment 4) | SH17 photos added to train | no gain | â€” | rejected |
| `n_core_sh17_hard` (Experiment 5) | 28 hand-corrected frames from 3 of our own clips | 0.700 (same) | caught dropped 6/11 â†’ 4/11; gained nothing on unseen clips; started reading hats as helmets | **rejected** |
| `n_core_sh17_neg` (Experiment 6) | SH17 photos with a visible head and no helmet/vest, added as hard negatives (no frames from our own clips) | 0.702 (same) | caught rose 12/19 â†’ 14/19, false alarms unchanged | **accepted**, current candidate default |

The two rejected runs are kept in the record on purpose: a worse model scored the same as a better one on the ordinary
test split, and only the replay gate on real video told them apart.

## Not done yet, in the order I would do it

1. **The three missed short exposures (1.7 s against a 3 s rule).** In `clip_original_small`, three bottom workers with no
   helmet are each visible for only 1.7 s, and the helmet answer is already correct ("no") for the whole time they are
   visible â€” they are missed only because the rule waits 3 s before opening an incident. Plan: a tiered alert, a lower-severity
   "brief exposure" warning at about 1.5 s, with the full violation still needing 3 s. Measure false alarms across all 7
   labelled clips before changing the default.
2. **Duplicate incidents after a track-id change.** 2 to 3 duplicates show up across the 7 clips when ByteTrack gives a
   person a new id after an occlusion. The dashboard should recognise this is probably the same person and not report
   the violation twice.
3. **Small, distant vests (Finding 6).** The vest model is not reliable on workers who are small in the frame; the
   remaining false alarm on clip 12098511 is this. This is a data problem, not a threshold problem: it needs more
   labelled footage of distant workers in vests, then a fine-tune measured the same way as Experiments 5 and 6.
4. **CPU speed benchmarks (M5).** PyTorch against ONNX and OpenVINO on CPU, frames per second at 640 and 960, on a
   stated machine.
5. **Operator and proximity handling.** The operator was recognised on only a minority of frames in the one forklift
   clip we have; a forklift mast can hide the operator. Needs more forklift footage to measure properly.
6. **Reconcile `inference/detector.py` with `pipeline/detector.py`.** Two detector wrappers exist; keep one.
   `tests/test_detector.py` uses the old one.
7. **API completion.** Done: video analysis jobs, model information, shared pipeline factory. Still to do: image
   detection endpoint, cameras / zones / rules endpoints, live updates (WebSocket), per-user login (JWT) instead of a
   shared key, rate limiting, PostgreSQL with Alembic migrations, analysis support in the Docker images.
8. **Dashboard completion.** Done: Analyse page, Review queue, Overview page, a start page explaining the product.
   Still to do: in-browser video playback of the result (needs H.264), live view, zone drawing, camera and rules pages,
   a login screen.
9. **Alerts.** Notification when an incident opens (e-mail or webhook), with quiet hours and a repeat limit.
10. **Operations.** Evidence retention with automatic deletion, optional face blurring on saved pictures, structured
    logs, a deployment guide, publishing the Docker images.
11. **Project polish.** Repository description, topics and licence file, a short demo video or GIF, a README section
    with the honest results table, `docs/KAGGLE_TRAINING.md` brought up to date.

## Known limits (also in the README)

- Results on a few clips illustrate behaviour; 7 labelled clips and 23 episodes is a real but small evaluation set, not
  a statistically strong one.
- Small, distant safety vests are not reliably detected (Finding 6); this is an open, documented limitation.
- Equipment memory can delay a real removal being reported by up to 5 s.
- CPU only; inference takes roughly 70 to 100 ms per frame on the development laptop (not a benchmark).
- The reviewer name is typed by the person; there is no login yet.
- A short violation (under about 3 s) can be missed by design, pending item 1 above.