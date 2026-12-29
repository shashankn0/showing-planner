"""Plan a day of showings and save it

No Streamlit here, so it is testable
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from core.config import Settings
from core.db import session_scope
from core.models import Listing, Route, RouteStop, Showing, TravelTimeCache, utcnow
from routing.day import Day, Plan, Stop
from routing.solver import solve
from routing.travel import Http, Point, TravelError, estimate_table, road_minutes

ROAD, ESTIMATE = "openrouteservice", "straight-line estimate"
CACHE_DAYS = 90  # Roads change slowly


@dataclass
class Request:
    """One home the client wants to see"""

    listing_id: int
    opens: time
    closes: time
    visit: int = 30


@dataclass
class DayPlan:
    plan_date: date
    requests: list[Request]
    labels: list[str]  # Start, then the homes
    points: list[Point]
    plan: Plan
    provider: str  # ROAD or ESTIMATE
    buffers: tuple[int, int]  # Minutes before and after each visit, as planned
    warning: str = ""

    def clock(self, minutes: float) -> datetime:
        return datetime.combine(self.plan_date, time()) + timedelta(minutes=minutes)

    def route_points(self) -> list[Point]:
        return [self.points[p] for p in (0, *self.plan.order, 0)]


def minutes_of(t: time) -> int:
    return t.hour * 60 + t.minute


def _key(p: Point) -> str:
    return f"{p[0]:.5f},{p[1]:.5f}"


def drive_table(
    settings: Settings, points: list[Point], http: Http | None = None
) -> tuple[list[list[float]], str, str]:
    """(minutes, provider, warning). Falls back to estimates, and says so, when roads fail

    Never mix estimates with road times unless the warning says so
    """
    guess = estimate_table(points)
    if not settings.ors_api_key:
        return guess, ESTIMATE, "No OpenRouteService key, so these are straight-line estimates."
    keys = [_key(p) for p in points]
    with session_scope(settings) as s:
        rows = s.scalars(
            select(TravelTimeCache).where(
                TravelTimeCache.provider == ROAD,
                TravelTimeCache.origin_key.in_(keys),
                TravelTimeCache.dest_key.in_(keys),
            )
        )
        cached = {(r.origin_key, r.dest_key): r for r in rows}
        known: dict[tuple[str, str], float | None] = {
            pair: r.duration_s / 60
            for pair, r in cached.items()
            if r.expires_at and r.expires_at > utcnow()
        }
        if any((a, b) not in known for a in keys for b in keys):
            try:
                table = road_minutes(points, settings.ors_api_key, http)
            except TravelError as e:
                return guess, ESTIMATE, f"{e} Using straight-line estimates instead."
            known = {(a, b): table[i][j] for i, a in enumerate(keys) for j, b in enumerate(keys)}
            now = utcnow()
            for (a, b), m in known.items():
                if m is None:
                    continue
                row = cached.get((a, b))
                if row is None:
                    row = TravelTimeCache(provider=ROAD, origin_key=a, dest_key=b)
                    s.add(row)
                row.duration_s, row.fetched_at = m * 60, now
                row.expires_at = now + timedelta(days=CACHE_DAYS)
    out = [[known[a, b] for b in keys] for a in keys]
    warning = ""
    if any(m is None for row in out for m in row):
        warning = "No road route was found for some legs, so those use straight-line estimates."
        out = [
            [g if m is None else m for m, g in zip(r, gr, strict=True)]
            for r, gr in zip(out, guess, strict=True)
        ]
    return out, ROAD, warning


def plan_day(
    settings: Settings,
    plan_date: date,
    start_label: str,
    start: Point,
    day_start: time,
    day_end: time,
    requests: list[Request],
    http: Http | None = None,
) -> DayPlan:
    if not requests:
        raise ValueError("Pick at least one home.")
    with session_scope(settings) as s:
        found = {
            x.id: (x.address_full, x.latitude, x.longitude)
            for x in s.scalars(
                select(Listing).where(Listing.id.in_([r.listing_id for r in requests]))
            )
        }
    labels, points = [start_label], [start]
    for r in requests:
        address, lat, lon = found.get(r.listing_id, ("A picked home", None, None))
        if lat is None or lon is None:
            raise ValueError(f"{address} has no map coordinates. Set them on the Listings page.")
        labels.append(address)
        points.append((lat, lon))
    stops = [
        Stop(label, minutes_of(r.opens), minutes_of(r.closes), r.visit)
        for label, r in zip(labels[1:], requests, strict=True)
    ]
    n = len(points)
    before, after = settings.prefs.buffer_before_minutes, settings.prefs.buffer_after_minutes

    def day(table: list[list[float]]) -> Day:
        return Day(
            stops, table, minutes_of(day_start), minutes_of(day_end), before, after
        )  # fmt: skip

    day([[0.0] * n for _ in range(n)])  # Refuse bad times before spending a request
    table, provider, warning = drive_table(settings, points, http)
    plan = solve(day(table))
    return DayPlan(
        plan_date, requests, labels, points, plan, provider, (before, after), warning
    )  # fmt: skip


def save_plan(settings: Settings, dp: DayPlan) -> int:
    """Save the plan as a route with its stops and return the route id"""
    plan, (before, after) = dp.plan, dp.buffers
    with session_scope(settings) as s:
        route = Route(
            plan_date=dp.plan_date,
            provider=dp.provider,
            total_drive_min=plan.drive_minutes,
            # Copy labels so an old route still reads right after a listing is deleted
            summary={"labels": dp.labels, "warning": dp.warning},
        )
        s.add(route)
        showings = []
        for r in dp.requests:
            showings.append(
                Showing(
                    listing_id=r.listing_id, plan_date=dp.plan_date, window_start=r.opens,
                    window_end=r.closes, duration_min=r.visit,
                    buffer_before_min=before,
                    buffer_after_min=after,
                )
            )  # fmt: skip
        s.add_all(showings)
        s.flush()
        for seq, v in enumerate(plan.visits, 1):
            route.stops.append(
                RouteStop(
                    showing_id=showings[v.place - 1].id, seq=seq, kind="showing",
                    arrival=dp.clock(v.arrive), departure=dp.clock(v.depart),
                    drive_min_from_prev=v.drive, wait_min=v.wait,
                )
            )  # fmt: skip
        for seq, (place, why) in enumerate(plan.skipped.items(), len(plan.visits) + 1):
            route.stops.append(
                RouteStop(
                    showing_id=showings[place - 1].id, seq=seq, kind="showing",
                    dropped=True, drop_reason=why,
                )
            )  # fmt: skip
        route.params = {"order": [*plan.order, *plan.skipped]}
        s.flush()
        return route.id


@dataclass
class SavedRoute:
    id: int
    plan_date: date
    provider: str
    drive_minutes: float
    rows: list[dict]


def saved_routes(settings: Settings) -> list[SavedRoute]:
    """Saved days, newest first"""
    with session_scope(settings) as s:
        out = []
        for r in s.scalars(select(Route).order_by(Route.id.desc())):
            labels, order = r.summary["labels"], r.params["order"]
            rows = [
                {
                    "Home": labels[place],
                    "Arrive": f"{x.arrival:%H:%M}" if x.arrival else "",
                    "Leave": f"{x.departure:%H:%M}" if x.departure else "",
                    "Skipped because": x.drop_reason or "",
                }
                for place, x in zip(order, r.stops, strict=True)
            ]
            out.append(SavedRoute(r.id, r.plan_date, r.provider, r.total_drive_min, rows))
        return out


def detach_from_routes(session: Session, listing_id: int) -> None:
    """Call before deleting a listing: saved route stops must stop pointing at its showings"""
    mine = select(Showing.id).where(Showing.listing_id == listing_id)
    session.execute(update(RouteStop).where(RouteStop.showing_id.in_(mine)).values(showing_id=None))
