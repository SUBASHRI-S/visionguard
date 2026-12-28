# Graph Report - cv-detection  (2026-12-26)

## Corpus Check
- 238 files · ~130,311 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: .ipynb 5, (none) 4, .ini 2)

## Summary
- 338 nodes · 647 edges · 14 communities (13 shown, 1 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 36 edges (avg confidence: 0.93)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `e9ef1738`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- routes.py
- store.py
- api
- api.ts
- IncidentList.tsx
- App.tsx
- components.test.tsx
- cameras.py
- hooks.ts
- CameraManagement.tsx
- schemas.py
- main.py
- test_cameras.py
- 0003_add_camera_source.py

## God Nodes (most connected - your core abstractions)
1. `IncidentStore` - 22 edges
2. `Settings` - 17 edges
3. `create_app()` - 15 edges
4. `get_cameras()` - 14 edges
5. `list_incidents()` - 13 edges
6. `login()` - 12 edges
7. `CameraOut` - 10 edges
8. `set_source()` - 10 edges
9. `update_incident()` - 10 edges
10. `IncidentNotFound` - 9 edges

## Surprising Connections (you probably didn't know these)
- `detail_from()` --uses--> `IncidentRecord`  [INFERRED]
  backend/api/schemas.py → incidents/store.py
- `summary_from()` --uses--> `IncidentRecord`  [INFERRED]
  backend/api/schemas.py → incidents/store.py
- `get_evidence()` --uses--> `IncidentNotFound`  [INFERRED]
  backend/api/routes.py → incidents/store.py
- `get_incident()` --uses--> `IncidentNotFound`  [INFERRED]
  backend/api/routes.py → incidents/store.py
- `update_incident()` --uses--> `IncidentNotFound`  [INFERRED]
  backend/api/routes.py → incidents/store.py

## Import Cycles
- None detected.

## Communities (14 total, 1 thin omitted)

### Community 0 - "routes.py"
Cohesion: 0.10
Nodes (20): _client_key(), get_evidence(), get_incident(), get_login_limiter(), get_settings(), get_store(), health(), list_incidents() (+12 more)

### Community 1 - "store.py"
Cohesion: 0.10
Nodes (9): _aware(), Base, EvidenceRow, IncidentEventRow, IncidentRecord, IncidentRow, _jsonable(), _record() (+1 more)

### Community 2 - "api"
Cohesion: 0.10
Nodes (20): build, environment, ports, restart, volumes, VITE_API_URL, args, context (+12 more)

### Community 3 - "api.ts"
Cohesion: 0.14
Nodes (16): CameraSourceInfo, DEFAULT_BASE_URL, LiveDataEvent, LiveFrameEvent, AnalysisJob, AnalysisOptions, AnalysisPage, AnalysisSummary (+8 more)

### Community 4 - "IncidentList.tsx"
Cohesion: 0.13
Nodes (8): api, ApiSettings, IncidentList(), NO_FILTERS, Props, useLoad(), Filters, Status

### Community 5 - "App.tsx"
Cohesion: 0.16
Nodes (4): loadSettings(), saveSettings(), App(), readActor()

### Community 6 - "components.test.tsx"
Cohesion: 0.17
Nodes (4): detail, summary, IncidentDetail, IncidentSummary

### Community 7 - "cameras.py"
Cohesion: 0.11
Nodes (18): camera_out(), create_camera(), delete_camera(), get_camera(), get_cameras(), get_rules(), get_source(), get_zones() (+10 more)

### Community 8 - "hooks.ts"
Cohesion: 0.23
Nodes (9): ApiError, errorFor(), request(), uploadAnalysis(), url(), Loaded, parseHash(), Route (+1 more)

### Community 9 - "CameraManagement.tsx"
Cohesion: 0.43
Nodes (5): CameraManagement(), createCamera(), headers(), loadCameras(), CameraOut

### Community 11 - "schemas.py"
Cohesion: 0.12
Nodes (18): AnalysisJob, AnalysisPage, BoxOut, CameraIn, CameraUpdate, DetectionOut, EvidenceLink, Health (+10 more)

### Community 17 - "main.py"
Cohesion: 0.08
Nodes (9): require_auth(), Settings, SettingsError, create_app(), _load_safety_config(), _yolo_factory(), test_auth_protects_camera_endpoints(), test_websocket_accepts_with_valid_token_when_auth_enabled() (+1 more)

### Community 21 - "test_cameras.py"
Cohesion: 0.06
Nodes (4): client(), test_bad_zone_data_is_refused(), test_create_rejects_an_unsafe_id(), test_websocket_accepts_without_token_when_auth_disabled()

## Knowledge Gaps
- **1 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `IncidentStore` connect `routes.py` to `store.py`, `main.py`?**
  _High betweenness centrality (0.075) - this node is a cross-community bridge._
- **Are the 7 inferred relationships involving `IncidentStore` (e.g. with `get_evidence()` and `get_incident()`) actually correct?**
  _`IncidentStore` has 7 INFERRED edges - model-reasoned connections that need verification._
- **Should `routes.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09696969696969697 - nodes in this community are weakly interconnected._
- **Why does `Settings` connect `main.py` to `routes.py`, `test_cameras.py`?**
  _High betweenness centrality (0.046) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `Settings` (e.g. with `get_evidence()` and `get_settings()`) actually correct?**
  _`Settings` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Should `store.py` be split into smaller, more focused modules?**
  _Cohesion score 0.0990990990990991 - nodes in this community are weakly interconnected._
- **Why does `create_app()` connect `main.py` to `routes.py`, `test_cameras.py`?**
  _High betweenness centrality (0.034) - this node is a cross-community bridge._