"""One day of showings and the timing of any visit order

Every method only picks the order, `follow` times it, so all are timed by the same rules
Times are minutes after midnight, `drive[i][j]` is driving minutes from place i to place j
Place 0 is where the day starts and ends, place k is `stops[k - 1]`
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Stop:
    label: str
    opens: float  # The whole visit must fit between opens and closes
    closes: float
    visit: float = 30.0


@dataclass(frozen=True)
class Day:
    stops: list[Stop]
    drive: list[list[float]]
    start: float = 9 * 60
    end: float = 18 * 60
    before: float = 5.0  # Parking and walking up, added before each visit
    after: float = 5.0  # Locking up, added after each visit

    def __post_init__(self) -> None:
        n = len(self.stops) + 1
        if len(self.drive) != n or any(len(row) != n for row in self.drive):
            raise ValueError(f"The drive-time table must be {n} x {n} (start plus every home).")
        if any(not 0 <= m < float("inf") for row in self.drive for m in row):
            raise ValueError("Drive times must be zero or more minutes.")
        if self.end <= self.start:
            raise ValueError("The day must end after it starts.")
        for s in self.stops:
            if s.visit <= 0:
                raise ValueError(f"{s.label}: the visit must be longer than 0 minutes.")
            if s.closes <= s.opens:
                raise ValueError(f"{s.label}: the window must end after it starts.")


@dataclass(frozen=True)
class Visit:
    place: int  # 1-based, see the module docstring
    arrive: float  # Visit starts
    depart: float  # Visit ends
    drive: float  # Minutes driven to get here
    wait: float  # Minutes spent waiting for the window to open


@dataclass
class Plan:
    visits: list[Visit] = field(default_factory=list)
    skipped: dict[int, str] = field(default_factory=dict)  # Place -> why
    leave: float = 0.0
    back: float = 0.0
    drive_minutes: float = 0.0

    @property
    def order(self) -> list[int]:
        return [v.place for v in self.visits]


def try_visit(
    day: Day, here: int, now: float, place: int, check_return: bool = True
) -> Visit | None:
    """Drive from `here` (free at `now`) to `place`. None if the window or the day end is missed"""
    stop = day.stops[place - 1]
    drive = day.drive[here][place]
    ready = now + drive + day.before
    arrive = max(ready, stop.opens)
    depart = arrive + stop.visit
    back = day.drive[place][0] if check_return else 0.0
    if depart > stop.closes or depart + day.after + back > day.end:
        return None
    return Visit(place, arrive, depart, drive, arrive - ready)


def follow(day: Day, order: list[int], check_return: bool = True) -> Plan:
    """Visit homes in this order, skipping any whose window can no longer be met"""
    plan = Plan(leave=day.start, back=day.start)
    here, now = 0, day.start
    for place in order:
        v = try_visit(day, here, now, place, check_return)
        if v is None:
            continue
        plan.visits.append(v)
        here, now = place, v.depart + day.after
    if plan.visits:
        first = plan.visits[0]
        plan.leave = first.arrive - day.before - first.drive  # No point leaving early to wait
        plan.visits[0] = Visit(first.place, first.arrive, first.depart, first.drive, 0.0)
        plan.back = now + day.drive[here][0]
        plan.drive_minutes = sum(v.drive for v in plan.visits) + day.drive[here][0]
    visited = set(plan.order)
    plan.skipped = {
        p: why_skipped(day, p) for p in range(1, len(day.stops) + 1) if p not in visited
    }
    return plan


def why_skipped(day: Day, place: int) -> str:
    stop = day.stops[place - 1]
    if stop.visit > stop.closes - stop.opens:
        return "The visit is longer than its time window."
    if try_visit(day, 0, day.start, place) is None:
        return "Can't be reached in its window within the working day, even as the only stop."
    return "Fits on its own, but clashes with the times of the other homes."
