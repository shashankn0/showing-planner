"""Plan a Day: pick homes, set showing windows, get the route with the least driving"""

from __future__ import annotations

from datetime import date, time, timedelta

import pandas as pd
import streamlit as st

from app import earth, planning, services
from app.ui import context, disclaimer, md
from app.views.listings import demo_button
from routing.travel import ATTRIBUTION, LICENSE

DAY_START, DAY_END = time(9), time(18)


def render() -> None:
    settings = context()
    st.title("Plan a Day")
    disclaimer()
    homes = {c.id: c for c in services.candidates_from_db(settings)}
    mapped = {i: c for i, c in homes.items() if c.lat is not None and c.lon is not None}
    if len(mapped) < len(homes):
        st.caption(
            f"{len(homes) - len(mapped)} listing(s) have no map coordinates and can't be routed. "
            "Look them up or place pins on the Listings page."
        )
    if not mapped:
        st.info("Load some listings first, or try the demo.")
        demo_button(settings, key="demo_listings_plan")
    else:
        _planner(settings, mapped)
    _saved(settings)


def _planner(settings, homes: dict) -> None:
    tracked = [
        h.listing_id
        for h in services.saved_homes(settings)
        if h.status != "passed" and h.listing_id in homes
    ]
    picked = st.multiselect(
        "Homes to show (pick these first)",
        list(homes),
        default=tracked,
        format_func=lambda i: homes[i].address,
        help="Starts with your Saved Homes. Changing this list resets the times below.",
    )
    if not picked:
        st.info("Pick at least one home.")
        return

    with st.form("plan"):
        c1, c2, c3, c4 = st.columns([2, 4, 2, 2])
        day = c1.date_input("Date", value=date.today() + timedelta(days=1))
        address = c2.text_input("Start and end address", help="Your office works well.")
        start = c3.time_input("Start", DAY_START)
        end = c4.time_input("Back by", DAY_END)
        st.caption("The whole visit must fit between From and To.")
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
        go = st.form_submit_button("Plan my day", type="primary")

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
    dp = st.session_state.get("day_plan")
    if dp is not None and [r.listing_id for r in dp.requests] == picked:
        _result(settings, dp)


def _result(settings, dp: planning.DayPlan) -> None:
    plan = dp.plan
    st.subheader(f"Route for {dp.plan_date:%A, %B %d}")
    if dp.warning:
        st.warning(dp.warning)
    estimated = dp.provider == planning.ESTIMATE
    a, b, c = st.columns(3)
    a.metric("Driving (estimate)" if estimated else "Driving", f"{plan.drive_minutes:.0f} min")
    a.caption("Straight-line estimate." if estimated else "Road times without live traffic.")
    b.metric("Homes visited", f"{len(plan.visits)} of {len(dp.requests)}")
    if plan.visits:
        c.metric("Leave / back", f"{dp.clock(plan.leave):%H:%M} / {dp.clock(plan.back):%H:%M}")
        st.dataframe(
            [
                {
                    "Stop": n,
                    "Home": dp.labels[v.place],
                    "Drive (min)": round(v.drive),
                    "Wait (min)": round(v.wait),
                    "Arrive": f"{dp.clock(v.arrive):%H:%M}",
                    "Leave": f"{dp.clock(v.depart):%H:%M}",
                }
                for n, v in enumerate(plan.visits, 1)
            ],
            hide_index=True,
            width="stretch",
        )
        urls = earth.route_urls(dp.route_points())
        for n, url in enumerate(urls, 1):
            part = f" (part {n} of {len(urls)})" if len(urls) > 1 else ""
            st.link_button(f"Open route in Google Maps{part}", url)
    for place, why in plan.skipped.items():
        st.warning(md(f"Skipped {dp.labels[place]}: {why}"))
    if not estimated:
        st.caption(f"Drive times: {ATTRIBUTION} ({LICENSE})")
    if st.button("Save this route"):
        planning.save_plan(settings, dp)
        del st.session_state["day_plan"]
        st.toast("Route saved.")
        st.rerun()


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
