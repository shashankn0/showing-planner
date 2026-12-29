"""Simple ways to order a day by hand, the baselines for the solver"""

from __future__ import annotations

from routing.day import Day, try_visit


def listed_order(day: Day) -> list[int]:
    """Visit homes in the order they were given"""
    return list(range(1, len(day.stops) + 1))


def earliest_window(day: Day) -> list[int]:
    """Visit homes by when their window closes, then by when it opens"""
    return sorted(
        range(1, len(day.stops) + 1),
        key=lambda p: (day.stops[p - 1].closes, day.stops[p - 1].opens),
    )


def nearest_next(day: Day) -> list[int]:
    """From wherever you are, go to the nearest home that is open when you arrive

    If every home left would mean waiting, go to the one you can reach first
    """
    order: list[int] = []
    left = set(range(1, len(day.stops) + 1))
    here, now = 0, day.start
    while left:
        reachable = [v for p in sorted(left) if (v := try_visit(day, here, now, p))]
        if not reachable:
            break
        open_now = [v for v in reachable if v.wait == 0]
        if open_now:
            pick = min(open_now, key=lambda v: v.drive)
        else:
            pick = min(reachable, key=lambda v: v.arrive)
        order.append(pick.place)
        left.remove(pick.place)
        here, now = pick.place, pick.depart + day.after
    return order


def percent_saved(baseline_minutes: float, planned_minutes: float) -> float:
    """How much less driving the plan needs, as a percent of the baseline

    Example: 100 minutes before and 80 after is 20.0. A worse plan gives a negative number
    Raise ValueError if the baseline is zero or less: a percent of nothing has no meaning
    """
    if baseline_minutes <= 0:
        raise ValueError("The baseline must be more than 0 minutes.")
    return (baseline_minutes - planned_minutes) / baseline_minutes * 100
