"""Streamlit entry point:  streamlit run app/main.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.ui import account_box, load_settings, login_ok, mode_banner, password_ok  # noqa: E402
from app.views import (  # noqa: E402
    find_homes,
    labeling,
    listings,
    photo_review,
    plan_day,
    saved,
    settings,
)
from core.config import DISCLAIMER  # noqa: E402

st.set_page_config(
    page_title="Showing Planner",
    page_icon=":material/home:",
    layout="wide",
    initial_sidebar_state=222,
)
st.html(ROOT / "app" / "style.css")
st.logo(
    """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 188 32">
    <path fill="#53ddbc" d="M2 12 16 1l14 11v14q0 4-4 4H6q-4 0-4-4Z"/>
    <path fill="#09241e" d="M16 26Q4 12 16 10q12 2 0 16"/><circle cx="16" cy="16" r="2.6" fill="#53ddbc"/>
    <text x="39" y="22" font-family="Segoe UI, sans-serif" font-size="18" font-weight="600"
          fill="#50ab96">Showing Planner</text></svg>""",
    size="large",
)

_settings = load_settings()
if not password_ok(_settings) or not login_ok():
    st.stop()

pages = [
    # Default page is served at the site root: a custom url_path there gives "Page not found"
    st.Page(find_homes.render, title="Find Homes", icon=":material/search:", default=True),
    st.Page(saved.render, title="Saved Homes", icon=":material/bookmark:", url_path="saved"),
    st.Page(listings.render, title="Listings", icon=":material/home_work:", url_path="listings"),
    st.Page(
        photo_review.render,
        title="Photo Review",
        icon=":material/photo_library:",
        url_path="photo-review",
    ),
    st.Page(labeling.render, title="Labeling", icon=":material/label:", url_path="labeling"),
    st.Page(plan_day.render, title="Plan a Day", icon=":material/route:", url_path="plan-a-day"),
    st.Page(settings.render, title="Settings", icon=":material/settings:", url_path="settings"),
]
with st.sidebar.expander("About scores", icon=":material/info:"):
    st.caption(DISCLAIMER)
account_box()
mode_banner(_settings)
st.navigation(pages).run()
