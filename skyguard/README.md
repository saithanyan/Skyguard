# SKYGUARD — Agentic Drone Security Intelligence Platform

> **Milestone 1: Project Foundation**  
> **Notice:** All video frame descriptions and drone telemetry in this repository are **synthetic simulated data** generated for development and testing. They do not represent real drone detections.

## Overview

SKYGUARD is an incremental engineering project building an Agentic Drone Security Intelligence Platform.  
Milestone 1 establishes a clean, reproducible Python project foundation with:

- Modular package layout (`config/`, `data/`, `dashboard/`, `agents/`, `engine/`, `database/`, `vision/`, `tests/`)
- Correlated synthetic drone frame observations (`data/simulated_frames.json`) and flight telemetry (`data/telemetry.json`)
- An initial Streamlit dashboard (`app.py`) displaying total simulated frames, observation timeline, object categories, and basic monitoring status
- Automated foundation tests (`tests/test_foundation.py`)

## Project Structure

```text
skyguard/
    app.py
    requirements.txt
    README.md
    config/
        __init__.py
        settings.py
    data/
        simulated_frames.json
        telemetry.json
    agents/
        __init__.py
    engine/
        __init__.py
    database/
        __init__.py
    vision/
        __init__.py
    dashboard/
        __init__.py
        data_loader.py
    tests/
        __init__.py
        test_foundation.py
```

## Setup & Execution

### 1. Prerequisites
- Python **3.10+** (verified on Python `3.10.11`)

### 2. Install Dependencies
From the `skyguard/` directory:

```bash
pip install -r requirements.txt
```

### 3. Run the Automated Foundation Tests

```bash
pytest
```

### 4. Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.

---

## Milestone 4 — Agentic Reasoning Architecture

### Agent Components
- **`agents/security_analyst_agent.py` (`SecurityAnalystAgent`):** Public entry point (`ask(question)`) coordinating the workflow.
- **`engine/agent_workflow.py` (`AgentWorkflow`):** Orchestrates question understanding, tool selection, database retrieval, grounded reasoning, and conversation memory updates.
- **`agents/retrieval_agent.py` (`RetrievalAgent`):** Executes only the selected parameterized SQLite tools.
- **`agents/tools.py` (`AgentToolkit`):** Safe, read-only, parameterized SQLite tools (`search_events`, `search_alerts`, `get_entity_history`, `search_vision_observations`, `get_incident_timeline`, `get_database_summary`). Arbitrary LLM-generated SQL is never executed.
- **`agents/reasoning_agent.py` (`ReasoningAgent`):** Analyzes retrieved records, distinguishes confirmed vs. unconfirmed identities and `unusual_activity` vs. `security_threat`, formats structured evidence-backed answers, and accepts an optional `llm_synthesizer` callback.
- **`agents/conversation_memory.py` (`ConversationMemory`):** Tracks session turns and entity/zone/alert context to resolve follow-up questions (e.g., *"Which one appeared most frequently?"* → *"Where was it observed?"*) while always retrieving factual answers from SQLite.

### Retrieval Workflow
```text
User Question
   ↓
Question Understanding & Follow-up Resolution (ConversationMemory)
   ↓
Tool Selection (AgentWorkflow.identify_tools)
   ↓
Parameterized SQLite Retrieval (RetrievalAgent + AgentToolkit)
   ↓
Grounded Reasoning & Evidence Verification (ReasoningAgent)
   ↓
Structured Response (Direct Answer, Observations, Event/Alert IDs, Limitations, Recommendation)
```

### Model & Runtime Assumptions
- Works **100% offline** using deterministic SQL-backed reasoning with zero paid external APIs or IDE model dependencies.
- Optionally supports an injected `llm_synthesizer(question, grounded_context)` callable for natural-language phrasing over already-retrieved evidence.

### Known Limitations
- Intent parsing uses deterministic keyword/pattern matching; complex multi-clause queries outside supported patterns may require follow-up phrasing.
- Conversation memory is session-scoped in memory and resets when a new `SecurityAnalystAgent` instance is created.
- SKYGUARD never executes physical-world drone actions and clearly marks synthetic observations (`is_synthetic=True`) and offline VisDrone vision samples.

---

## Milestone 5 — Unified Security Intelligence Dashboard

### Dashboard Features
- **A. Security Overview:** Displays total processed frames, events, tracked entities, active alerts, security threat vs. operational alert counts, and latest observation timestamp.
- **B. Observation Timeline:** Chronological event log joined with drone telemetry (`altitude_m`, `battery_pct`, `flight_mode`), filterable by zone, object category, and time range.
- **C. Alert Centre:** Color-coded cards distinguishing `security_threat` (red), `unusual_activity` (amber), and `operational` (blue) alerts, with supporting event IDs and per-alert incident timeline inspection.
- **D. Entity Tracking:** Displays tracked entities, `confirmed` vs. `unconfirmed` status, observation counts, timestamps, and drill-down event history.
- **E. Vision Intelligence:** Displays offline `VisDrone2019-DET` sample images, BLIP captions, CLIP ranked similarity descriptions, and lazy CPU inference on demand.
- **F. Security Analyst Chat:** Interactive chat powered by `SecurityAnalystAgent` with session-scoped `ConversationMemory`, clickable example questions, supporting event/alert IDs, and evidence limitations.
- **G. Incident Timeline:** Unified chronological timeline of events and alerts filterable by zone and time window.

### Configuration
- `config/settings.py`: Centralizes `DB_PATH` (`data/skyguard.db`), `VISION_SAMPLES_DIR`, `CLIP_MODEL_NAME`, `BLIP_MODEL_NAME`, `RESTRICTED_ZONES`, and `AlertConfig` (including `evaluation_timezone = "Asia/Kolkata"`).
- `SKYGUARD_DB_PATH` (optional environment variable): Overrides the default SQLite path at runtime.

### Simulated & Offline Data Disclaimer & Limitations
- Telemetry and frame observations in `data/simulated_frames.json` and `data/telemetry.json` are **synthetic simulated data** (`is_synthetic=True`).
- Vision sample images in `data/vision_samples/` are offline `VisDrone2019-DET` (`CC BY-NC-SA 3.0`) evaluation images, **not** live drone video streams.
- CLIP similarity scores are uncalibrated image-text logits, not calibrated probabilities or bounding-box object detection confidences.
