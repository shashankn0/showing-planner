"""Road times, planning a day, saving it, the page, and the route link"""

from datetime import date, time
from urllib.parse import parse_qs, urlparse

import pytest
import requests
from sqlalchemy import func, select
from streamlit.testing.v1 import AppTest

from app import earth, planning, services
from app.planning import ESTIMATE, ROAD, Request
from app.views.plan_day import _timeline
from core.config import Settings
from core.db import init_db, session_scope
from core.models import Listing, Showing, TravelTimeCache
from routing.travel import ORS_MAX_PAIRS, TravelError, road_minutes

DAY = date(2027, 1, 15)
START = (33.75, -84.39)


class FakeOrs:
    """Stands in for OpenRouteService: every leg takes 10 minutes unless told otherwise"""

    def __init__(self, status=200, missing=(), body=None):
        self.status, self.missing, self.body, self.calls = status, missing, body, []

    def post(self, url, **kw):
        self.calls.append(kw)
        q = kw["json"]
        out = [
            [None if (i, j) in self.missing else 0 if i == j else 600 for j in q["destinations"]]
            for i in q["sources"]
        ]

        class R:
            status_code = self.status

            def json(_):
                return {"durations": out} if self.body is None else self.body

        return R()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("SHOWING_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("ORS_API_KEY", raising=False)
    s = Settings.from_env(load_env_file=False)
    init_db(s)
    services.load_demo_listings(s, 6)
    return s


def ids(settings, n):
    with session_scope(settings) as s:
        return list(s.scalars(select(Listing.id).order_by(Listing.id)))[:n]


def make_plan(settings, reqs, http=None):
    return planning.plan_day(settings, DAY, "Office", START, time(9), time(18), reqs, http)


def all_day(settings, n):
    return [Request(i, time(9), time(18)) for i in ids(settings, n)]


def test_road_minutes_sends_longitude_first_and_splits_big_tables():
    http = FakeOrs()
    pts = [(33.0 + i / 1000, -84.0) for i in range(61)]
    table = road_minutes(pts, "k", http)
    assert len(table) == 61 and all(len(r) == 61 for r in table) and table[0][1] == 10
    assert len(http.calls) == 2
    assert all(len(c["json"]["sources"]) * 61 <= ORS_MAX_PAIRS for c in http.calls)
    assert http.calls[0]["json"]["locations"][0] == [-84.0, 33.0]


@pytest.mark.parametrize(
    ("http", "message"),
    [
        (FakeOrs(403), "refused the key"),
        (FakeOrs(429), "limit is used up"),
        (FakeOrs(500), "error 500"),
        (FakeOrs(body={"nope": 1}), "can't read"),
        (FakeOrs(body={"durations": [[0]]}), "incomplete"),
    ],
)
def test_road_time_failures_say_what_to_do_and_never_show_the_key(http, message):
    with pytest.raises(TravelError, match=message) as e:
        road_minutes([START, START], "secret-key", http)
    assert "secret-key" not in str(e.value)


def test_no_connection_falls_back_to_estimates_with_a_warning(settings):
    class Down:
        def post(self, *a, **k):
            raise requests.ConnectionError

    settings.ors_api_key = "k"
    dp = make_plan(settings, all_day(settings, 2), Down())
    assert dp.provider == ESTIMATE and "Couldn't reach" in dp.warning


def test_no_key_uses_labeled_estimates(settings):
    dp = make_plan(settings, all_day(settings, 2))
    assert dp.provider == ESTIMATE and "straight-line" in dp.warning


def test_road_times_are_cached_so_replanning_costs_nothing(settings):
    settings.ors_api_key = "k"
    http = FakeOrs()
    for _ in range(2):
        dp = make_plan(settings, all_day(settings, 3), http)
        assert dp.provider == ROAD and dp.plan.drive_minutes == 40 and not dp.warning
    assert len(http.calls) == 1
    with session_scope(settings) as s:
        assert s.scalar(select(func.count()).select_from(TravelTimeCache)) == 16


def test_legs_without_a_road_route_are_estimated_and_say_so(settings):
    settings.ors_api_key = "k"
    dp = make_plan(settings, all_day(settings, 2), FakeOrs(missing={(1, 2), (2, 1)}))
    assert dp.provider == ROAD and "No road route" in dp.warning


def test_plan_problems_are_refused_before_a_request_is_spent(settings):
    settings.ors_api_key, http = "k", FakeOrs()
    with pytest.raises(ValueError, match="at least one home"):
        make_plan(settings, [], http)
    with pytest.raises(ValueError, match="window must end"):
        make_plan(settings, [Request(ids(settings, 1)[0], time(12), time(10))], http)
    services.add_addresses(settings, "1 Nowhere Rd, Testville, GA 30301\n", geocode=False)
    with session_scope(settings) as s:
        bad = s.scalar(select(func.max(Listing.id)))
    with pytest.raises(ValueError, match="no map coordinates"):
        make_plan(settings, [Request(bad, time(9), time(18))], http)
    assert http.calls == []


def test_saved_route_keeps_times_and_skip_reasons_even_after_a_listing_is_deleted(settings):
    a, b = ids(settings, 2)
    reqs = [Request(a, time(10), time(10, 10)), Request(b, time(13), time(14))]
    dp = make_plan(settings, reqs)
    used = settings.prefs.buffer_after_minutes
    settings.prefs.buffer_after_minutes = used + 10  # Changed after planning, so it must not count
    planning.save_plan(settings, dp)
    with session_scope(settings) as s:
        assert set(s.scalars(select(Showing.buffer_after_min))) == {used}
    (r,) = planning.saved_routes(settings)
    assert r.plan_date == DAY and r.drive_minutes == pytest.approx(dp.plan.drive_minutes)
    assert r.rows[0]["Home"] == dp.labels[2] and r.rows[0]["Arrive"] == "13:00"
    assert r.rows[1]["Home"] == dp.labels[1] and "longer than" in r.rows[1]["Skipped because"]
    with session_scope(settings) as s:
        planning.detach_from_routes(s, b)
        s.delete(s.get(Listing, b))
    assert planning.saved_routes(settings) == [r]
    with session_scope(settings) as s:
        assert s.scalar(select(func.count()).select_from(Showing)) == 1


def test_timeline_escapes_addresses_and_follows_the_planned_order(settings):
    reqs = all_day(settings, 2)
    reqs[0].opens = time(14)
    reqs[1].closes = time(11)
    settings.ors_api_key = "k"
    dp = make_plan(settings, reqs, FakeOrs())
    dp.labels = ["<office>", "A & B, <city>", '1 "Main" <script>']
    html = _timeline(dp)
    assert "&lt;office&gt;" in html and "&lt;city&gt;" in html
    assert html.index("1 &quot;Main&quot; &lt;script&gt;") < html.index("A &amp; B")
    assert "<script>" not in html and "<office>" not in html
    assert html.count("10 min drive") == 3
    assert "min wait" in html and "14:00" in html and "Leave 14:30" in html


def test_plan_page_plans_and_saves(settings, monkeypatch):
    for i in ids(settings, 3):
        services.save_home(settings, i)
    monkeypatch.setattr(
        services,
        "resolve_destination",
        lambda *a, **k: (services.Destination(name="Start", lat=START[0], lon=START[1]), ""),
    )
    at = AppTest.from_string("from app.views.plan_day import render\nrender()", default_timeout=30)
    at.run()
    at.button[0].click().run()
    assert "address where the day starts" in at.error[0].value
    at.text_input[0].set_value("1 Office St")
    at.button[0].click().run()
    assert not at.exception, at.exception
    result = "".join(item.proto.body for item in at.get("html"))
    assert "3 of 3 homes" in result
    assert "straight-line" in result.lower()
    stale = at.session_state["day_plan"]
    at.multiselect[0].unselect(at.multiselect[0].value[0]).run()
    assert not any(b.label == "Save this route" for b in at.button)  # Plan belongs to the old homes
    at.multiselect[0].set_value([r.listing_id for r in stale.requests]).run()
    at.session_state["day_plan"] = stale
    with session_scope(settings) as s:
        s.get(Listing, stale.requests[0].listing_id).latitude += 0.01
    at.run()
    assert not any(b.label == "Save this route" for b in at.button)  # A pin moved after planning
    at.text_input[0].set_value("1 Office St")
    next(b for b in at.button if b.label == "Plan my day").click().run()
    next(b for b in at.button if b.label == "Save this route").click().run()
    assert not at.exception, at.exception
    assert len(planning.saved_routes(settings)) == 1


def query(url):
    assert url.startswith("https://www.google.com/maps/dir/?")
    q = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
    assert q["api"] == "1" and q["travelmode"] == "driving"
    return q


def test_short_route_is_one_link():
    (url,) = earth.route_urls([(1.0, 2.0), (3.0, 4.0), (1.0, 2.0)])
    q = query(url)
    assert (q["origin"], q["waypoints"], q["destination"]) == ("1.0,2.0", "3.0,4.0", "1.0,2.0")


def test_direct_route_has_no_waypoints_and_one_point_has_no_link():
    assert "waypoints" not in query(earth.route_urls([(1.0, 2.0), (3.0, 4.0)])[0])
    assert earth.route_urls([(1.0, 2.0)]) == []


def test_long_route_is_split_into_links_that_join_up():
    pts = [(float(i), 0.0) for i in range(8)]
    qs = [query(u) for u in earth.route_urls(pts)]
    assert all(len(q.get("waypoints", "").split("|")) <= 3 for q in qs)
    assert all(a["destination"] == b["origin"] for a, b in zip(qs, qs[1:], strict=False))
    seen = [qs[0]["origin"]]
    for q in qs:
        seen += [w for w in q.get("waypoints", "").split("|") if w] + [q["destination"]]
    assert seen == [f"{a},{b}" for a, b in pts]
