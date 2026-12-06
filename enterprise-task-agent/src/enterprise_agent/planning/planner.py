"""Uniform-cost forward state search, independent replay, and safe action layers."""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from itertools import count
from time import perf_counter

from .model import Action, PlanningProblem, State


@dataclass(frozen=True)
class PlanResult:
    status: str
    actions: tuple[Action, ...]
    states: tuple[State, ...]
    cost: float
    explored: int
    runtime_seconds: float
    reasons: tuple[str, ...] = ()


def replay(initial: State, actions: tuple[Action, ...], goal: State) -> tuple[State, ...]:
    """Independent verifier rechecks every permission/precondition and effect."""
    states = [initial]
    for action in actions:
        if not action.requirements <= states[-1]:
            raise ValueError(f"Invalid replay: {action.name} lacks preconditions")
        states.append(frozenset((states[-1] - action.delete) | action.add))
    if not goal <= states[-1]:
        raise ValueError("Replay does not reach goal")
    return tuple(states)


def plan(problem: PlanningProblem) -> PlanResult:
    """Dijkstra/UCS is optimal for nonnegative action costs, including zero-cost loops."""
    begun = perf_counter()
    serial = count()
    frontier = [(0.0, next(serial), problem.initial)]
    best = {problem.initial: 0.0}
    parents: dict[State, tuple[State, Action]] = {}
    explored = 0
    while frontier:
        cost, _, state = heapq.heappop(frontier)
        if cost != best[state]:
            continue
        explored += 1
        if problem.goal <= state:
            steps = []
            current = state
            while current != problem.initial:
                previous, action = parents[current]
                steps.append(action)
                current = previous
            actions = tuple(reversed(steps))
            states = replay(problem.initial, actions, problem.goal)
            return PlanResult("SOLVED", actions, states, cost, explored, perf_counter() - begun)
        for action in problem.actions:
            if action.applicable(state):
                successor = action.apply(state)
                new_cost = cost + action.cost
                if new_cost < best.get(successor, float("inf")):
                    best[successor] = new_cost
                    parents[successor] = (state, action)
                    heapq.heappush(frontier, (new_cost, next(serial), successor))
    return PlanResult("BLOCKED" if problem.blockers else "NO_PLAN", (), (), 0, explored,
                      perf_counter() - begun, problem.blockers or ("Goal unreachable in current action model",))


def compatible(left: Action, right: Action) -> bool:
    """Require independent effects/preconditions and disjoint exclusive resources."""
    return not (left.resources & right.resources or left.delete & (right.requirements | right.add)
                or right.delete & (left.requirements | left.add) or left.add & right.delete
                or right.add & left.delete)


def parallel_layers(initial: State, actions: tuple[Action, ...]) -> list[list[str]]:
    """Conservative valid layers of an already valid plan, not full calendar scheduling."""
    remaining = list(actions)
    state, layers = initial, []
    while remaining:
        selected = []
        for action in remaining:
            if action.applicable(state) and all(compatible(action, other) for other in selected):
                selected.append(action)
        if not selected:
            raise ValueError("Cannot layer actions: unmet preconditions")
        layers.append([a.name for a in selected])
        # Pairwise noninterference allows sequential application to represent the layer.
        for action in selected:
            state = action.apply(state)
            remaining.remove(action)
    return layers
