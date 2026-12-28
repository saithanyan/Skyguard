# SKYGUARD — Engineering Guide

> Grounded strictly in the SKYGUARD codebase (`skyguard/`). Every file path, class, function, and SQL schema below reflects the actual implementation.

---

## Section 1 – Application Startup

When `streamlit run app.py` executes inside `skyguard/`:
1. **Configuration (`config/settings.py`):** Defines `BASE_DIR`, `DB_PATH` (`data/skyguard.db`), `MISSIONS_DIR`, `DEFAULT_MISSION_ID` (`"demo-mission-01"`), `VISION_SAMPLES_DIR`, `CLIP_MODEL_NAME`, `BLIP_MODEL_NAME`, `RESTRICTED_ZONES`, and `AlertConfig`.
2. **Page Setup & Theme (`app.py` → `main()`):** Calls `st.set_page_config(...)` and `inject_theme()` (`dashboard/theme.py`), injecting the dark navy & blue enterprise CSS (`#0B1120` background, `#111827` surfaces, `#3B82F6`/`#2563EB` blue accents, `#F8FAFC`/`#E2E8F0` text).
3. **Pending Navigation State:** Before sidebar widgets instantiate, `main()` checks `st.session_state` for `pending_nav_page` and `pending_mission_id` so button clicks on `Home` or `Mission Datasets` can switch pages or missions cleanly without Streamlit widget-key conflicts.
4. **Database Initialization (`_get_database()`):** Reads `SKYGUARD_DB_PATH` env var (or falls back to `DB_PATH`) and instantiates `SkyguardDatabase(db_path)`, which enables `PRAGMA foreign_keys = ON;` and runs `initialize_schema()` (creating tables/indexes if new, or migrating legacy schemas safely).
5. **Mission Resolution (`dashboard/mission_context.py` → `resolve_active_mission(db)`):** Calls `db.list_missions()`, validates `st.session_state["active_mission_id"]` (falling back to the first `'ready'` mission if missing/deleted), and renders the sidebar **Active Mission** selector (`mission_selector_box`).
6. **Navigation Dispatch:** `st.sidebar.radio("Navigation", NAVIGATION_PAGES, key="nav_page")` selects one of 10 pages (`Home`, `Mission Datasets`, `Overview`, `Monitoring`, `Alert Centre`, `Entity Tracking`, `Vision Intelligence`, `Security Analyst`, `Incident Management`, `System Information`) and invokes its renderer with `(db, mission_id=active_mid)`.

```mermaid
flowchart TD
    A[streamlit run app.py] --> B[main in app.py]
    B --> C[inject_theme + apply pending_nav_page / pending_mission_id]
    C --> D[_get_database -> SkyguardDatabase]
    D --> E[resolve_active_mission -> sidebar Active Mission]
    E --> F[st.sidebar.radio Navigation]
    F --> G{Selected Page}
    G -->|Home| H[render_landing_page]
    G -->|Mission Datasets| I[render_mission_datasets_page]
    G -->|Operational Pages| J[Pass db + active_mid to views_ops / views_intel]
```

---

## Section 2 – Application Architecture

- **`app.py`:** Application entry point, sidebar navigation, mission status banners (`processing` / `failed`), and page routing.
- **`config/settings.py`:** Paths, model names, zone constants, and `AlertConfig` (`evaluation_timezone = "Asia/Kolkata"`).
- **`database/db.py` (`SkyguardDatabase`):** SQLite schema, backup/migration, foreign-key enforcement, parameterized mission-isolated queries, and atomic `persist_mission_bundle()`.
- **`engine/`:**
  - `event_processor.py` (`EventProcessor`): Correlates frames & telemetry, deduplicates `frame_id`, flags `missing`/`incomplete`/`timestamp_mismatch` telemetry.
  - `entity_tracker.py` (`EntityTracker`): Tracks `confirmed` (explicit `synthetic_entity_id`) vs. `unconfirmed` objects without false description-only merges.
  - `alert_engine.py` (`AlertEngine`): Evaluates 4 configurable rules in `Asia/Kolkata` timezone.
  - `mission_importer.py` (`MissionImporter`): 5-stage validated upload & staging pipeline for JSON, CSV, images, and ZIP.
  - `agent_workflow.py` (`AgentWorkflow`): Deterministic intent parsing, tool selection, retrieval, reasoning, and memory updates.
- **`agents/`:**
  - `tools.py` (`AgentToolkit`): 6 read-only parameterized SQLite tools scoped to `mission_id`.
  - `retrieval_agent.py` (`RetrievalAgent`): Executes selected tools and aggregates evidence.
  - `conversation_memory.py` (`ConversationMemory`): Resolves follow-up anaphora (`"it"`, `"which one"`) and isolates state per `mission_id`.
  - `reasoning_agent.py` (`ReasoningAgent`): Generates 5-part plain-English answers grounded strictly in retrieved SQLite rows.
  - `security_analyst_agent.py` (`SecurityAnalystAgent`): Public Q&A facade (`ask()`, `set_mission()`, `reset_memory()`).
- **`vision/`:** `image_loader.py`, `blip_captioner.py`, `clip_analyzer.py`, `vision_pipeline.py`.
- **`dashboard/`:** `theme.py`, `components.py`, `mission_context.py`, `views_missions.py`, `views_ops.py`, `views_intel.py`.
- **`data/`:** `simulated_frames.json`, `telemetry.json`, `vision_samples/`, `skyguard.db`, and `missions/`.

```mermaid
flowchart LR
    UI[dashboard/ + app.py] --> DB[(database/db.py SQLite)]
    UI --> IMP[engine/mission_importer.py]
    UI --> SAA[agents/security_analyst_agent.py]
    IMP --> EP[EventProcessor] --> ET[EntityTracker] --> AE[AlertEngine]
    IMP --> VP[vision/vision_pipeline.py]
    VP --> DB
    AE --> DB
    SAA --> WF[AgentWorkflow] --> RA[RetrievalAgent] --> TK[AgentToolkit] --> DB
    WF --> RE[ReasoningAgent]
    WF --> CM[ConversationMemory]
```

---

## Section 3 – Database and Data Retrieval

- **Tables (`database/db.py`):** `missions` (parent) + 6 mission-scoped child tables (`frames`, `telemetry`, `tracked_entities`, `events`, `alerts`, `vision_observations`), each with `mission_id TEXT NOT NULL DEFAULT 'demo-mission-01' REFERENCES missions(mission_id)` and `PRAGMA foreign_keys = ON;`.
- **Mission Isolation:** `_validate_mission_id(mission_id)` rejects `None` or empty strings. Every operator-facing query includes `WHERE mission_id = ?` with `?` parameter binding—arbitrary LLM SQL is never executed.
- **Example Parameterized Query (`db.py` → `query_events`):**
  ```python
  clauses: list[str] = ["mission_id = ?"]
  params: list[Any] = [mid]
  if zone:
      clauses.append("zone = ?")
      params.append(zone)
  sql = f"SELECT * FROM events WHERE {' AND '.join(clauses)} ORDER BY timestamp ASC, event_id ASC"
  rows = conn.execute(sql, params).fetchall()
  ```
- **Dashboard Metrics:** `render_overview_page` calls `db.get_table_counts(mission_id)`, `db.query_events(mission_id)`, `db.query_alerts(mission_id)`, and `db.query_tracked_entities(mission_id)` and computes counts/distributions directly from returned lists.

---

## Section 4 – Mission Dataset Import Workflow (`engine/mission_importer.py`)

1. **Stage 1 (Validation & Staging):** `MissionImporter.import_mission()` creates `.staging_<mission_id>/`, enforces `50 MB` file limit, `100 MB` / `100`-file ZIP limit, `50:1` compression ratio guard, extension allowlist, and `is_relative_to()` path-traversal checks. Parses & validates JSON/CSV timestamps/coordinates and image integrity (`load_image`) before any DB write.
2. **Stage 2 (In-Memory Processing):** Runs `EventProcessor` → `EntityTracker` → `AlertEngine` (with `id_prefix=mission_id` to prevent cross-mission PK collisions) and runs `VisionPipeline.analyze_image(..., persist=False, mission_id=mission_id)` on CPU outside any SQLite write transaction.
3. **Stage 3 (Atomic SQLite Commit):** `db.persist_mission_bundle(...)` inserts the `missions` row with `status='processing'` and all 6 record sets in one `BEGIN IMMEDIATE ... COMMIT` transaction.
4. **Stage 4 (File Finalisation):** Moves `.staging_<mission_id>/` → `data/missions/<mission_id>/` and verifies all `image_path`s exist on disk.
5. **Stage 5 (Mark Ready / Recovery):** Only after Stage 4 succeeds does `db.update_mission_status(mission_id, "ready")` run. If Stage 4 fails, the mission is marked `'failed'`—never `'ready'`.

---

## Section 5 – Event and Alert Processing

- **Correlation (`EventProcessor`):** Matches frames to telemetry by `frame_id` (fallback `telemetry_id`), deduplicates `frame_id`, and checks `REQUIRED_TELEMETRY_FIELDS` + timestamp skew (`> 5.0s` → `timestamp_mismatch`) without dropping frames.
- **Entity Linking (`EntityTracker`):** Groups objects with explicit `synthetic_entity_id` as `confirmed`; unlinked objects receive unique `unconfirmed` track IDs so matching descriptions are never falsely merged.
- **Alert Rules (`AlertEngine`):** Evaluates `midnight_main_gate_loitering` (`HIGH`), `restricted_zone_unidentified_person` (`MEDIUM`), `unusual_vehicle_activity` (`LOW`), and `telemetry_operational_alert` (`LOW`/`MEDIUM`) in `Asia/Kolkata` timezone.
- **Demo Example (`demo-mission-01`):** `FRM-0007`, `FRM-0010`, and `FRM-0019` all carry `SYN-VEH-BLUE-TRUCK-01` → linked into `TRK-0003` (`observation_count=3`, zones `North Perimeter`, `Warehouse Loading Bay`, `Main Gate`) → triggers `unusual_vehicle_activity` (`LOW`, `classification="unusual_activity"`) referencing `EVT-FRM-0007-01`, `EVT-FRM-0010-01`, and `EVT-FRM-0019-01`.

---

## Section 6 – Vision Intelligence

- **`vision/image_loader.py`:** Validates extension, runs `Image.verify()`, and converts to RGB.
- **`vision/blip_captioner.py`:** Lazy-loads `Salesforce/blip-image-captioning-base` on CPU (`torch.no_grad()`), generating a natural-language caption.
- **`vision/clip_analyzer.py`:** Lazy-loads `openai/clip-vit-base-patch32` on CPU and ranks `DEFAULT_CLIP_CANDIDATES` by raw `outputs.logits_per_image`. These are **uncalibrated relative similarity scores**, not probabilities or bounding-box object detection confidences.
- **Storage:** Persisted in `vision_observations` (`vision_id`, `mission_id`, `image_id`, `image_path`, `caption`, `clip_candidates_json`, `top_matching_description`, `model_name`, `analysis_timestamp`, `is_synthetic`).

---

## Section 7 – Security Analyst

- **`SecurityAnalystAgent`** orchestrates `AgentWorkflow` → `RetrievalAgent` → `AgentToolkit` (all bound to `mission_id`).
- **Deterministic vs. LLM Reasoning:** By default, `AgentWorkflow.understand_question()` uses deterministic keyword/pattern rules and `ReasoningAgent` synthesizes 5-part plain-English answers (`1. Direct Answer`, `2. What the System Observed`, `3. Why It Matters`, `4. Recommended Next Step`, `5. Supporting Evidence`) strictly from SQLite rows. An optional `llm_synthesizer(question, grounded_context)` callback is supported without granting SQL access.
- **Mission-Scoped Memory:** `dashboard/mission_context.py` stores separate `ConversationMemory` and `chat_history` per `mission_id`, and `ConversationMemory.ensure_mission()` clears context on mission switch.

---

## Section 8 – Complete End-to-End Data Flow

```mermaid
flowchart LR
    U[Uploaded JSON/CSV/Images/ZIP] --> V[Stage 1: Validate & Stage]
    V --> MI[MissionImporter]
    MI --> EP[EventProcessor]
    EP --> ET[EntityTracker]
    ET --> AE[AlertEngine]
    MI --> VP[VisionPipeline BLIP+CLIP]
    AE --> DB[(Stage 3: Atomic SQLite Commit)]
    VP --> DB
    DB --> FS[Stage 4: Finalise Files]
    FS --> RD[Stage 5: Mission Ready]
    RD --> UI[Dashboard Views]
    RD --> SA[SecurityAnalystAgent]
```

---

## Section 9 – How to Run and Maintain

- **Python & Dependencies:** `Python 3.10.11`; install via `pip install -r requirements.txt` inside `skyguard/` (`streamlit==1.47.0`, `pandas==2.2.3`, `pytest==9.2.0`, `Pillow==10.1.0`, `torch>=2.14.1`, `transformers==5.20.2`).
- **Startup (from `skyguard/`):** `streamlit run app.py` (shutdown with `Ctrl+C`).
- **Tests (from `skyguard/`):** `python -m pytest -v`.
- **Database & Backups:** Located at `skyguard/data/skyguard.db`. Backups use `sqlite3.Connection.backup()` (e.g. `skyguard/data/skyguard.db.bak.20261228T041420Z`).
- **Troubleshooting:**
  - *Stale UI after backend edits:* Restart `streamlit run app.py` so Python reloads updated submodules.
  - *Slow first vision analysis:* BLIP (~990 MB) and CLIP (~605 MB) download to `~/.cache/huggingface/hub/` on first run; warm CPU inference takes ~7s/image.

---

## Section 10 – Current Limitations

- Baseline patrol frames and telemetry (`demo-mission-01`) are synthetic (`is_synthetic=True`), and `vision_samples/` are offline `VisDrone2019-DET` (`CC BY-NC-SA 3.0`) images—no live drone video feed is connected.
- BLIP/CLIP run on CPU, so large image batches take ~7s per image.
- `SecurityAnalystAgent` intent parsing is deterministic keyword/pattern-based rather than a general NLU model.
- Confirmed entity linking in synthetic patrols relies on `synthetic_entity_id` rather than visual re-identification.
