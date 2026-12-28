from dashboard.page_runner import get_active_context
from dashboard.views_missions import render_landing_page

db, active_mid, active_mission = get_active_context()
render_landing_page(db, mission_id=active_mid, active_mission=active_mission)
