"""Travel times: straight-line estimates and road times from OpenRouteService

Label estimates wherever shown. Road times have no traffic and are CC BY-SA 4.0:
show ATTRIBUTION wherever they are shown or saved
"""

from __future__ import annotations

from math import asin, cos, radians, sin, sqrt
from typing import Protocol

import requests

EARTH_RADIUS_MILES = 3958.8
DEFAULT_CIRCUITY = 1.35  # Roads are longer than straight lines (a guess, calibrate later)
DEFAULT_MPH = 28.0  # Blended metro driving speed (a guess, calibrate later)

ORS_MATRIX_URL = "https://api.heigit.org/openrouteservice/v2/matrix/driving-car"
ORS_MAX_PAIRS = 3500  # Origins x destinations allowed in one request
ATTRIBUTION = "© openrouteservice by HeiGIT | Data from OpenStreetMap"
LICENSE = "CC BY-SA 4.0"

Point = tuple[float, float]  # (latitude, longitude)


class TravelError(Exception):
    """Road times could not be fetched, the message says what to do"""


class Http(Protocol):
    def post(self, url: str, **kw): ...


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = radians(lat1), radians(lat2)
    dphi, dlmb = p2 - p1, radians(lon2 - lon1)
    a = sin(dphi / 2) ** 2 + cos(p1) * cos(p2) * sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * asin(sqrt(a))


def estimate_minutes(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    circuity: float = DEFAULT_CIRCUITY,
    mph: float = DEFAULT_MPH,
) -> float:
    """Straight-line distance x circuity / speed, in minutes"""
    return haversine_miles(lat1, lon1, lat2, lon2) * circuity / mph * 60.0


def estimate_table(points: list[Point]) -> list[list[float]]:
    """Straight-line estimates between every pair of points, in minutes"""
    return [[estimate_minutes(*a, *b) for b in points] for a in points]


def road_minutes(
    points: list[Point], api_key: str, http: Http | None = None
) -> list[list[float | None]]:
    """Driving minutes between every pair of points. None where no road route was found"""
    n = len(points)
    if n > ORS_MAX_PAIRS:
        raise TravelError(f"Too many places at once ({n}).")
    locations = [[lon, lat] for lat, lon in points]  # This service wants longitude first
    step = ORS_MAX_PAIRS // max(n, 1)
    table: list[list[float | None]] = []
    for first in range(0, n, step):
        rows = list(range(first, min(first + step, n)))
        try:
            r = (http or requests).post(
                ORS_MATRIX_URL,
                json={
                    "locations": locations,
                    "sources": rows,
                    "destinations": list(range(n)),
                    "metrics": ["duration"],
                },
                headers={"Authorization": api_key},
                timeout=30,
            )
        except requests.RequestException as e:
            raise TravelError(f"Couldn't reach OpenRouteService ({type(e).__name__}).") from e
        if r.status_code in (401, 403):
            raise TravelError("OpenRouteService refused the key. Check ORS_API_KEY in .env.")
        if r.status_code == 429:
            raise TravelError("The free OpenRouteService limit is used up. Try again later.")
        if r.status_code != 200:
            raise TravelError(f"OpenRouteService answered with error {r.status_code}.")
        try:
            got = [[None if d is None else d / 60 for d in row] for row in r.json()["durations"]]
        except (ValueError, KeyError, TypeError) as e:
            raise TravelError("OpenRouteService sent an answer this app can't read.") from e
        if len(got) != len(rows) or any(len(row) != n for row in got):
            raise TravelError("OpenRouteService sent an incomplete drive-time table.")
        table += got
    return table
