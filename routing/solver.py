"""Pick the best order for a day of showings with Google OR-Tools"""

from __future__ import annotations

from math import ceil, floor

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from routing.day import Day, Plan, follow

DEFAULT_SEARCH_SECONDS = 1.0


def solve(day: Day, seconds: float = DEFAULT_SEARCH_SECONDS) -> Plan:
    if not day.stops:
        return follow(day, [])

    # OR-Tools needs whole numbers, so work in seconds
    # Round durations up and windows inward: a route that fits here also fits the real times
    n = len(day.stops) + 1
    drive = [[ceil(day.drive[a][b] * 60) for b in range(n)] for a in range(n)]
    before, after = ceil(day.before * 60), ceil(day.after * 60)
    visit = [0] + [ceil(s.visit * 60) for s in day.stops]
    start, end = ceil(day.start * 60), floor(day.end * 60)

    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    model = pywrapcp.RoutingModel(manager)

    def drive_cost(i: int, j: int) -> int:
        return drive[manager.IndexToNode(i)][manager.IndexToNode(j)]

    def elapsed(i: int, j: int) -> int:
        a, b = manager.IndexToNode(i), manager.IndexToNode(j)
        return visit[a] + (after if a else 0) + drive[a][b] + (before if b else 0)

    model.SetArcCostEvaluatorOfAllVehicles(model.RegisterTransitCallback(drive_cost))
    horizon = end - start
    # Second number is slack: how long the agent may wait for a window to open
    model.AddDimension(model.RegisterTransitCallback(elapsed), horizon, end, False, "Time")
    clock = model.GetDimensionOrDie("Time")
    clock.CumulVar(model.Start(0)).SetRange(start, end)
    clock.CumulVar(model.End(0)).SetRange(start, end)

    # Skipping one home costs more than any tour's driving: visits come before shorter drives
    skip_penalty = sum(max(row) for row in drive) + 1
    for node in range(1, n):
        stop = day.stops[node - 1]
        index = manager.NodeToIndex(node)
        opens = max(ceil(stop.opens * 60), start)
        closes = min(floor(stop.closes * 60), end)
        if closes - visit[node] >= opens:
            clock.CumulVar(index).SetRange(opens, closes - visit[node])
        else:  # Fits only before rounding
            model.VehicleVar(index).SetValue(-1)
        model.AddDisjunction([index], skip_penalty)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.FromMilliseconds(int(seconds * 1000))
    solution = model.SolveWithParameters(params)
    if solution is None:
        raise RuntimeError("The route solver found no plan. Try a longer search time.")

    order: list[int] = []
    index = solution.Value(model.NextVar(model.Start(0)))
    while not model.IsEnd(index):
        order.append(manager.IndexToNode(index))
        index = solution.Value(model.NextVar(index))
    # Check the drive home once at the end: some stops only get home through the next one
    plan = follow(day, order, check_return=False)
    if plan.order != order or plan.back > day.end + 1e-6:
        raise RuntimeError("The solver's route breaks a time window. Please report this bug.")
    return plan
