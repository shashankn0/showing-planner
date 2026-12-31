"""Plan a Day: pick homes, set showing windows, get the route with the least driving"""

from __future__ import annotations

from datetime import date, time, timedelta
from html import escape

import pandas as pd
import streamlit as st

from app import earth, planning, services
from app.ui import context, md
from app.views.listings import demo_button
from app.views.route_map import MAP_CREDIT, route_map
from routing.travel import ATTRIBUTION, LICENSE

DAY_START, DAY_END = time(9), time(18)


def render() -> None:
    settings = context()
    homes = {c.id: c for c in services.candidates_from_db(settings)}
    mapped = {i: c for i, c in homes.items() if c.lat is not None and c.lon is not None}
    dp = st.session_state.get("day_plan")
    tracked = [
        h.listing_id
        for h in services.saved_homes(settings)
        if h.status != "passed" and h.listing_id in mapped
    ]
    picked = st.session_state.get("day_homes", tracked)
    # A plan only counts while its homes are still the picked ones, with their pins where they were
    if dp and (
        [r.listing_id for r in dp.requests] != list(picked)
        or dp.points[1:] != [(mapped[i].lat, mapped[i].lon) for i in picked if i in mapped]
    ):
        del st.session_state["day_plan"]
        dp = None
    if dp:
        _result(settings, dp)
    else:
        st.title("Plan a Day")
    if len(mapped) < len(homes):
        st.caption(
            f"{len(homes) - len(mapped)} listing(s) have no map coordinates and can't be routed. "
            "Look them up or place pins on the Listings page."
        )
    if not mapped:
        st.caption("Add homes on the Listings page or start with a sample day.")
        demo_button(settings, key="demo_listings_plan")
    else:
        with st.expander("Edit homes and times", icon=":material/tune:") if dp else st.container():
            _planner(settings, mapped, tracked)
    _saved(settings)


def _planner(settings, homes: dict, tracked: list[int]) -> None:
    picked = st.multiselect(
        "Homes to show",
        list(homes),
        default=tracked,
        key="day_homes",
        on_change=st.session_state.pop,
        args=("day_plan", None),
        placeholder="Choose homes for this day",
        format_func=lambda i: homes[i].address,
        help="Starts with your Saved Homes. Changing this list resets the times below.",
    )
    if not picked:
        return

    with st.form("plan"):
        c1, c2, c3, c4 = st.columns([2, 4, 2, 2])
        day = c1.date_input("Date", value=date.today() + timedelta(days=1))
        address = c2.text_input("Start and end address", help="Your office works well.")
        start = c3.time_input("Start", DAY_START)
        end = c4.time_input("Back by", DAY_END)
        st.subheader("Showing windows")
        st.caption("Each visit must fit between the start and end of its window.")
        table = st.data_editor(
            pd.DataFrame(
                {
                    "Home": [homes[i].address for i in picked],
                    "From": DAY_START,
                    "To": DAY_END,
                    "Minutes": settings.prefs.service_minutes,
                }
            ),
            hide_index=True,
            width="stretch",
            disabled=["Home"],
            column_config={
                "From": st.column_config.TimeColumn(format="HH:mm", required=True),
                "To": st.column_config.TimeColumn(format="HH:mm", required=True),
                "Minutes": st.column_config.NumberColumn(min_value=5, max_value=240, required=True),
            },
            key="windows_" + "_".join(map(str, picked)),
        )
        go = st.form_submit_button(
            "Plan my day",
            type="secondary" if "day_plan" in st.session_state else "primary",
            icon=":material/route:",
        )

    if go:
        st.session_state.pop("day_plan", None)
        if not address.strip():
            st.error("Enter the address where the day starts and ends.")
            return
        place, problem = services.resolve_destination(settings, "Start", address)
        if place is None:
            st.error(problem)
            return
        requests = [
            planning.Request(i, row["From"], row["To"], int(row["Minutes"]))
            for i, row in zip(picked, table.to_dict("records"), strict=True)
        ]
        try:
            with st.spinner("Finding the best order..."):
                st.session_state["day_plan"] = planning.plan_day(
                    settings, day, address.strip(), (place.lat, place.lon), start, end, requests
                )
        except ValueError as exc:
            st.error(str(exc))
            return
        st.rerun()


def _timeline(dp: planning.DayPlan) -> str:
    plan = dp.plan
    rows = []
    for n, v in enumerate(plan.visits, 1):
        street, _, city = dp.labels[v.place].partition(", ")
        wait = f" · {round(v.wait)} min wait" if v.wait else ""
        rows.append(
            f"<li><small>{round(v.drive)} min drive{wait}</small>"
            f"<div><b>{n}</b><span>{escape(street)}<small>{escape(city)}</small></span>"
            f"<span>{dp.clock(v.arrive):%H:%M}<small>Leave {dp.clock(v.depart):%H:%M}</small></span></div></li>"
        )
    back = plan.drive_minutes - sum(v.drive for v in plan.visits)
    return f"""
        <ol class="stops">
          <li><div><i></i><span>{escape(dp.labels[0])}</span><span>{dp.clock(plan.leave):%H:%M}</span></div></li>
          {"".join(rows)}
          <li><small>{round(back)} min drive</small><div><i></i>Back at start<span>{dp.clock(plan.back):%H:%M}</span></div></li>
        </ol>"""


def _result(settings, dp: planning.DayPlan) -> None:
    plan = dp.plan
    day = dp.plan_date
    with st.container(key="journey", gap=None):
        if plan.visits:
            with st.container(key="scene"):
                st.html(route_map(dp.route_points()))
        st.html(f'<h1 class="route-date">{day:%A, %B} {day.day}</h1>')
        with st.container(key="itinerary", gap="small"):
            if plan.visits:
                note = dp.warning or "Road times without live traffic."
                if note.startswith("No OpenRouteService key"):
                    note = "Straight-line estimates. Road times may vary."
                st.html(f"""
                    <div class="trip">
                      <div><strong>{plan.drive_minutes:.0f}</strong> min driving
                      <span>{len(plan.visits)} of {len(dp.requests)} homes
                      <small>Leave {dp.clock(plan.leave):%H:%M} &middot; Back {dp.clock(plan.back):%H:%M}</small></span></div>
                      <small>{escape(note)}</small>
                      {_timeline(dp)}
                    </div>""")
            else:
                st.html("<div>No showings fit. Adjust the windows below and plan again.</div>")
                if dp.warning:
                    st.caption(md(dp.warning))
            for place, why in plan.skipped.items():
                st.warning(md(f"Skipped {dp.labels[place]}: {why}"))
            if dp.provider == planning.ROAD:
                st.caption(f"Drive times: {ATTRIBUTION} ({LICENSE})")
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                if st.button("Save this route", type="primary", icon=":material/bookmark:"):
                    planning.save_plan(settings, dp)
                    del st.session_state["day_plan"]
                    st.toast("Route saved.")
                    st.rerun()
                urls = earth.route_urls(dp.route_points()) if plan.visits else []
                for n, url in enumerate(urls, 1):
                    label = "Google Maps" if len(urls) == 1 else f"Maps part {n}"
                    st.link_button(
                        label,
                        help=f"Open in Google Maps (part {n} of {len(urls)})",
                        url=url,
                        type="tertiary",
                        icon=":material/north_east:",
                        icon_position="right",
                    )
        if plan.visits:
            st.html(MAP_CREDIT)


def _saved(settings) -> None:
    routes = planning.saved_routes(settings)
    if not routes:
        return
    st.subheader("Saved routes")
    for r in routes:
        label = f"{r.plan_date:%b %d, %Y} · {r.drive_minutes:.0f} min driving ({r.provider})"
        with st.expander(label):
            st.dataframe(r.rows, hide_index=True, width="stretch")
            if r.provider == planning.ROAD:
                st.caption(f"Drive times: {ATTRIBUTION} ({LICENSE})")
