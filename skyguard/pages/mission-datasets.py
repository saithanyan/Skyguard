from dashboard.page_runner import get_active_context
from dashboard.views_missions import render_mission_datasets_page

db, active_mid, _ = get_active_context()
render_mission_datasets_page(db, mission_id=active_mid)
