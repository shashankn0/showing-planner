"""Measure how much driving the route solver saves over simple ways to order a day

    python -m benchmarks.routing            print the results (offline, about a minute)
    python -m benchmarks.routing --fetch    first download road times (needs ORS_API_KEY in .env)

Rules, fixed on 2026-12-24 before any result was seen. Do not tune them to reach a number
  * Days are made up: 5 to 8 of the 60 synthetic demo homes around Atlanta, starting and ending at
    one central point, 9:00 to 18:00, with a 5 minute buffer before and after each visit
  * Visits last 20, 30 or 45 minutes: published guides give 15 to 45 minutes as normal
  * Time windows: no public data says how common each kind is, so the mix is an assumption. The
    headline uses "mixed". Use "flexible" and "tight" to see how much the answer depends on it
  * HEADLINE = total driving on "mixed" days, solver against nearest home next
  * Every method gets the same homes, windows and drive times, and `routing.day.follow` times them
  * Compare minutes only on days when BOTH methods visit every home: otherwise skipping a home
    would look like saving time. Missed homes are reported separately
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from statistics import median

from routing.baselines import earliest_window, listed_order, nearest_next, percent_saved
from routing.day import Day, Plan, Stop, follow
from routing.solver import solve
from routing.travel import ATTRIBUTION, LICENSE, estimate_table, road_minutes
from sources.demo import CENTER, demo_listings

TABLE = Path(__file__).with_name("atlanta_drive_times.json")
SEED = 2026
DAYS = 200
SIDE_DAYS = 50  # For the two sensitivity checks
SOLVER_SECONDS = 0.2

# Share of homes that are: open all day, a 2 hour window, a 1 hour window
MIXES = {"mixed": (40, 35, 25), "flexible": (80, 15, 5), "tight": (10, 30, 60)}
DAY_START, DAY_END = 9 * 60, 18 * 60

RULES: dict[str, Callable[[Day], list[int]]] = {
    "nearest home next": nearest_next,
    "earliest window first": earliest_window,
    "listed order": listed_order,
}


def places() -> list[tuple[float, float]]:
    """The start point, then the demo homes"""
    return [CENTER, *((x.latitude, x.longitude) for x in demo_listings())]


def fetch_table() -> None:
    from core.config import get_settings

    key = get_settings().ors_api_key
    if not key:
        sys.exit("No ORS_API_KEY found. Add your free OpenRouteService key to .env first.")
    minutes = road_minutes(places(), key)
    TABLE.write_text(
        json.dumps(
            {
                "about": "Driving minutes between synthetic demo points. No live traffic.",
                "attribution": ATTRIBUTION,
                "license": LICENSE,
                "fetched": date.today().isoformat(),
                "points": places(),
                "minutes": [[None if m is None else round(m, 2) for m in r] for r in minutes],
            }
        ),
        encoding="utf-8",
    )
    print(f"Saved {TABLE}")


def load_table() -> tuple[list[list[float | None]], str]:
    if not TABLE.exists():
        return estimate_table(places()), "STRAIGHT-LINE ESTIMATE, not real roads (run --fetch)"
    raw = json.loads(TABLE.read_text(encoding="utf-8"))
    if [tuple(p) for p in raw["points"]] != places():
        sys.exit("The saved drive times are for different homes. Run --fetch again.")
    return raw["minutes"], f"road times, no live traffic, fetched {raw['fetched']}. {ATTRIBUTION}"


def usable_homes(table: list[list[float | None]]) -> list[int]:
    """Homes with a road route to and from the start and nearly every other home"""
    good = [
        i
        for i in range(1, len(table))
        if sum(table[i][j] is None or table[j][i] is None for j in range(len(table))) < 5
        and None not in (table[0][i], table[i][0])
    ]
    return [i for i in good if all(None not in (table[i][j], table[j][i]) for j in good)]


def make_day(rng: random.Random, table: list[list[float]], homes: list[int], mix: str) -> Day:
    chosen = rng.sample(homes, rng.randint(5, 8))
    stops = []
    for home in chosen:
        length = rng.choices([DAY_END - DAY_START, 120, 60], MIXES[mix])[0]
        opens = rng.randrange(DAY_START, DAY_END - length + 1, 30)
        stops.append(Stop(f"home {home}", opens, opens + length, rng.choice([20, 30, 45])))
    idx = [0, *chosen]
    return Day(stops, [[table[a][b] for b in idx] for a in idx], DAY_START, DAY_END)


def compare(name: str, before: list[Plan], after: list[Plan]) -> str:
    pairs = [(b, a) for b, a in zip(before, after, strict=True) if not b.skipped and not a.skipped]
    missed = sum(len(b.skipped) for b in before)
    if not pairs:
        return f"  {name:<24} no day where both methods visit every home; missed {missed} homes"
    old, new = sum(b.drive_minutes for b, _ in pairs), sum(a.drive_minutes for _, a in pairs)
    each = [percent_saved(b.drive_minutes, a.drive_minutes) for b, a in pairs]
    no_gain = sum(p < 0.5 for p in each)
    return (
        f"  {name:<24}{percent_saved(old, new):6.1f}%  {median(each):6.1f}%  "
        f"{old / len(pairs):6.0f} -> {new / len(pairs):3.0f}  {len(pairs):5}  {no_gain:7}  {missed:6}"
    )


def run(mix: str, n_days: int, seed: int, table: list[list[float]], homes: list[int]) -> None:
    rng = random.Random(f"{seed}-{mix}")
    days = [make_day(rng, table, homes, mix) for _ in range(n_days)]
    by_rule = {name: [follow(d, rule(d)) for d in days] for name, rule in RULES.items()}
    percent_saved(1, 1)  # Stop now, not after the slow part, if it isn't written yet
    solved = [solve(d, SOLVER_SECONDS) for d in days]
    total = sum(len(d.stops) for d in days)
    print(f"\n{mix.upper()} windows: {n_days} days, {total} homes")
    print(f"  {'solver against':<24}{'total':>7}  {'median':>7}  {'min per day':>13}  "
          f"{'days':>5}  {'no gain':>7}  {'missed':>6}")  # fmt: skip
    # Toughest opponent: an agent who tries all three rules each day and keeps the best
    by_rule["best of the three"] = [
        min(plans, key=lambda p: (len(p.skipped), p.drive_minutes))
        for plans in zip(*by_rule.values(), strict=True)
    ]
    for name, plans in by_rule.items():
        print(compare(name, plans, solved))
    print(f"  the solver itself missed {sum(len(p.skipped) for p in solved)} homes")


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure the driving saved by the route solver.")
    ap.add_argument("--fetch", action="store_true", help="download road times first")
    ap.add_argument("--seed", type=int, default=SEED, help="only the default seed is the headline")
    args = ap.parse_args()
    if args.fetch:
        fetch_table()
    table, source = load_table()
    homes = usable_homes(table)
    print(f"Drive times: {source}")
    print(f"Homes used: {len(homes)} of {len(table) - 1}. Seed {args.seed}.")
    if args.seed != SEED:
        print("PRACTICE SEED: do not quote these numbers.")
    try:
        run("mixed", DAYS, args.seed, table, homes)
        run("flexible", SIDE_DAYS, args.seed, table, homes)
        run("tight", SIDE_DAYS, args.seed, table, homes)
    except NotImplementedError as e:
        sys.exit(f"\nNot finished yet: {e}")
    print(
        "\ntotal = less driving over all compared days. median = the middle day. days = days "
        "compared.\nThe headline is MIXED, nearest home next, total."
    )


if __name__ == "__main__":
    main()
