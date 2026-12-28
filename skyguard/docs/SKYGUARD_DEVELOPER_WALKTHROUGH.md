# SKYGUARD — Developer Walkthrough

A beginner-friendly guide to how SKYGUARD runs, using the exact files and functions in this repository.

---

## 1. Which file executes first?
When you run `streamlit run app.py` inside `skyguard/`, Python executes `app.py` and calls `main()` at the bottom:

```python
if __name__ == "__main__":
    main()
```

---

## 2. Which function runs next?
Inside `main()` ([app.py](file:///c:/Users/saith/OneDrive/Desktop/Skyguard/skyguard/app.py)):
1. `inject_theme()` (`dashboard/theme.py`) applies the dark navy and blue CSS styling.
2. `_get_database()` creates a `SkyguardDatabase` instance (`database/db.py`), which opens `data/skyguard.db` and runs `initialize_schema()`.
3. `resolve_active_mission(db)` (`dashboard/mission_context.py`) loads available missions and renders the **Active Mission** dropdown in the sidebar.
4. `st.sidebar.radio("Navigation", NAVIGATION_PAGES, key="nav_page")` picks the active page and calls its `render_*` function (for example, `render_overview_page(db, mission_id=active_mid)`).

---

## 3. How does one page fetch its data?
Each page in `dashboard/views_ops.py` or `dashboard/views_intel.py` calls methods on `SkyguardDatabase` passing `mission_id` explicitly. For example, in `render_monitoring_page` (`dashboard/views_ops.py`):

```python
all_events = db.query_events(mission_id=mission_id)
telemetry_list = db.query_telemetry(mission_id=mission_id)
```

---

## 4. Where does SQL execute?
All SQL executes inside `SkyguardDatabase` in `database/db.py` using parameterized `?` placeholders (never string-interpolated user input):

```python
sql = f"SELECT * FROM events WHERE {' AND '.join(clauses)} ORDER BY timestamp ASC, event_id ASC"
with self._connect(foreign_keys=True) as conn:
    rows = conn.execute(sql, params).fetchall()
```

---

## 5. How does Streamlit display the returned records?
The returned Python dictionaries are formatted into IST timestamps (`format_timestamp()` in `dashboard/theme.py`), humanized labels (`humanize_label()`), and clean HTML cards (`st.markdown(..., unsafe_allow_html=True)`), `st.bar_chart(...)`, and `st.expander(...)` for Technical Details.

---

## 6. How does an uploaded dataset reach the database?
1. On **Mission Datasets** (`render_mission_datasets_page` in `dashboard/views_missions.py`), submitting the form calls `MissionImporter(db=db).import_mission(...)` (`engine/mission_importer.py`).
2. `MissionImporter` validates files and extracts ZIPs into a temporary staging folder.
3. `EventProcessor`, `EntityTracker`, `AlertEngine`, and `VisionPipeline` process the data in memory.
4. `db.persist_mission_bundle(...)` saves everything in one SQLite transaction with `status='processing'`.
5. After moving staged files to `data/missions/<mission_id>/`, `db.update_mission_status(mission_id, "ready")` marks the mission ready.

---

## 7. How does the Security Analyst answer questions?
1. `render_security_analyst_page` (`dashboard/views_intel.py`) calls `analyst_agent.ask(question)` (`agents/security_analyst_agent.py`).
2. `AgentWorkflow.run(question)` (`engine/agent_workflow.py`) parses the question, resolves follow-ups via `ConversationMemory`, picks tools, and calls `RetrievalAgent.retrieve(query_plan)` (`agents/retrieval_agent.py`).
3. `AgentToolkit` (`agents/tools.py`) runs parameterized SQLite queries for `mission_id`.
4. `ReasoningAgent.reason(...)` (`agents/reasoning_agent.py`) turns those exact database rows into a 5-part plain-English answer.

---

## 8. How can I debug an issue?
- **Run tests:** `python -m pytest -v` inside `skyguard/`.
- **Test a single module in Python:**
  ```bash
  python -c "from database.db import SkyguardDatabase; print(SkyguardDatabase().get_table_counts('demo-mission-01'))"
  ```
- **Check Streamlit UI without a browser:** Use `streamlit.testing.v1.AppTest.from_file("app.py").run(timeout=15)` to catch any Python exceptions across all 10 pages.
- **Stale UI code:** If you edited `agents/` or `engine/` while Streamlit was running, press `Ctrl+C` and restart `streamlit run app.py`.
