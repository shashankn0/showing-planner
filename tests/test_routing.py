"""Day timing, the simple baselines, and the OR-Tools solver"""

import random
from itertools import permutations

import pytest

from routing.baselines import earliest_window, listed_order, nearest_next, percent_saved
from routing.day import Day, Stop, follow
from routing.solver import solve

ALL_DAY = (9 * 60, 18 * 60)


def line_day(positions, windows=None, visit=30, **kw):
    """Homes on a straight road: the start is at 0 and one unit is one minute of driving"""
    pts = [0, *positions]
    windows = windows or [ALL_DAY] * len(positions)
    stops = [Stop(f"home {i}", *w, visit) for i, w in enumerate(windows, 1)]
    return Day(stops, [[abs(a - b) for b in pts] for a in pts], **kw)


def random_day(seed, n=5):
    rng = random.Random(seed)
    pts = [(rng.uniform(0, 30), rng.uniform(0, 30)) for _ in range(n + 1)]
    drive = [[abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in pts] for a in pts]
    stops = []
    for i in range(n):
        opens = rng.randrange(9 * 60, 14 * 60, 30)
        stops.append(Stop(f"h{i}", opens, opens + rng.choice([45, 60, 120, 240]), 30))
    return Day(stops, drive, end=15 * 60)


def test_follow_times_each_leg_and_the_drive_home():
    plan = follow(line_day([10, 30]), [1, 2])
    first, second = plan.visits
    assert plan.leave == 540 and (first.arrive, first.depart) == (555, 585)  # 10 drive + 5 buffer
    assert (second.arrive, second.depart) == (615, 645)  # 5 buffer + 20 drive + 5 buffer
    assert plan.drive_minutes == 10 + 20 + 30 and plan.back == 645 + 5 + 30


def test_early_first_stop_means_leaving_later_not_waiting():
    plan = follow(line_day([10], [(600, 660)]), [1])
    assert plan.leave == 585 and plan.visits[0].arrive == 600 and plan.visits[0].wait == 0


def test_waiting_between_homes_is_recorded():
    plan = follow(line_day([10, 20], [ALL_DAY, (720, 780)]), [1, 2])
    assert plan.visits[1].arrive == 720 and plan.visits[1].wait == 720 - (585 + 5 + 10 + 5)


@pytest.mark.parametrize(
    ("day", "why"),
    [
        (line_day([10], [(600, 620)]), "longer than its time window"),
        (line_day([90], [(540, 600)]), "even as the only stop"),
        (line_day([10, 10], [(600, 640), (600, 640)]), "clashes"),
    ],
)
def test_homes_that_do_not_fit_are_skipped_with_a_reason(day, why):
    for plan in (follow(day, listed_order(day)), solve(day, 0.05)):
        assert len(plan.skipped) == 1
        assert why in next(iter(plan.skipped.values()))


def test_the_visit_must_fit_the_window_exactly_and_the_day_end():
    assert not follow(line_day([10], [(555, 585)]), [1]).skipped
    assert follow(line_day([10], [(555, 584)]), [1]).skipped
    assert not follow(line_day([10], end=600), [1]).skipped
    assert follow(line_day([10], end=599), [1]).skipped


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Day([Stop("a", 540, 600)], [[0]]), "2 x 2"),
        (lambda: line_day([10], [(600, 600)]), "window must end after"),
        (lambda: line_day([10], visit=0), "longer than 0"),
        (lambda: line_day([10], end=540), "day must end after"),
        (lambda: Day([Stop("a", 540, 600)], [[0, float("nan")], [1, 0]]), "zero or more"),
    ],
)
def test_bad_input_is_refused_with_a_clear_message(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_listed_order_and_earliest_window():
    day = line_day([1, 2, 3], [(900, 960), (540, 600), (660, 720)])
    assert listed_order(day) == [1, 2, 3]
    assert earliest_window(day) == [2, 3, 1]


def test_nearest_next_goes_to_the_closest_home_each_time():
    assert nearest_next(line_day([30, 10, 20])) == [2, 3, 1]


def test_nearest_next_prefers_an_open_home_over_a_closer_closed_one():
    assert nearest_next(line_day([5, 20], [(720, 780), ALL_DAY])) == [2, 1]


def test_nearest_next_takes_the_soonest_opening_when_all_are_closed():
    assert nearest_next(line_day([5, 20], [(780, 840), (660, 720)])) == [2, 1]


def test_nearest_next_leaves_out_homes_it_can_no_longer_reach():
    assert nearest_next(line_day([10, 11], [(540, 600), (540, 600)])) == [1]


def test_percent_saved():
    assert percent_saved(100, 80) == pytest.approx(20)
    assert percent_saved(80, 100) == pytest.approx(-25)
    assert percent_saved(50, 50) == 0
    with pytest.raises(ValueError):
        percent_saved(0, 10)


def test_solver_does_not_zigzag():
    day = line_day([10, 40, 20, 30])
    assert follow(day, listed_order(day)).drive_minutes == 100
    assert solve(day, 0.05).drive_minutes == 80


def test_solver_visits_every_home_before_it_saves_driving():
    # Skipping the far home would save 100 minutes of driving, but it can be visited
    assert not solve(line_day([5, 50]), 0.05).skipped


def test_solver_keeps_homes_reachable_only_via_another_home():
    day = Day(
        [Stop("target", 540, 1080), Stop("detour", 540, 1080)],
        [[0, 300, 5], [300, 0, 5], [5, 5, 0]],
    )
    assert not follow(day, [1]).visits
    assert len(solve(day, 0.05).visits) == 2


def test_solver_allows_a_stop_that_only_gets_home_through_the_next_one():
    day = Day(
        [Stop("first", 540, 1080), Stop("second", 540, 1080)],
        [[0, 5, 10], [700, 0, 5], [5, 700, 0]],
    )
    assert solve(day, 0.05).order == [1, 2]


@pytest.mark.parametrize("seed", range(20))
def test_solver_matches_trying_every_order(seed):
    """Ground truth for small days: most homes visited, then least driving"""
    day = random_day(seed)
    plans = [follow(day, list(o)) for o in permutations(range(1, len(day.stops) + 1))]
    best = min((len(p.skipped), p.drive_minutes) for p in plans)
    got = solve(day, 0.4)
    assert len(got.skipped) == best[0]
    assert got.drive_minutes == pytest.approx(best[1], abs=0.2)  # Whole-second rounding


def test_a_day_with_no_homes_is_empty():
    plan = solve(Day([], [[0]]))
    assert plan.visits == [] and plan.drive_minutes == 0


def test_benchmark_days_repeat_exactly_and_follow_the_written_rules():
    from benchmarks.routing import make_day, places
    from routing.travel import estimate_table

    table = estimate_table(places())
    homes = list(range(1, len(table)))
    a, b = (
        [make_day(rng, table, homes, "mixed") for _ in range(20)]
        for rng in (random.Random(1), random.Random(1))
    )
    assert a == b
    for day in a:
        assert 5 <= len(day.stops) <= 8 and len({s.label for s in day.stops}) == len(day.stops)
        assert all(day.start <= s.opens < s.closes <= day.end for s in day.stops)


def test_benchmark_leaves_out_homes_without_a_road_route():
    from benchmarks.routing import usable_homes

    n = 8
    table = [[1.0] * n for _ in range(n)]
    for j in range(n):
        table[3][j] = None  # Home 3 can't be driven from
    assert usable_homes(table) == [1, 2, 4, 5, 6, 7]
