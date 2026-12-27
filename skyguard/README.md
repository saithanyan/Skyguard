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
