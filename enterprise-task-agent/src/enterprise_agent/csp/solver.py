"""Plain deterministic backtracking versus MRV and forward checking."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

from .model import Assignment, Problem, Value, validate_solution


@dataclass
class SolveResult:
    status: str
    assignment: Assignment = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    nodes: int = 0
    backtracks: int = 0
    runtime_seconds: float = 0.0


def solve(problem: Problem, improved: bool = True, allow_pending: bool = False) -> SolveResult:
    """Incremental binary constraints; no assignment can change external approvals.

    allow_pending schedules around pending approvals and lists them as conditions.
    """
    begun = perf_counter()
    problem.validate_input()
    result = SolveResult("UNSAT")
    def finish() -> SolveResult:
        result.runtime_seconds = perf_counter() - begun
        return result
    blockers, result.conditions = problem.approval_review(allow_pending)
    if blockers:
        result.status, result.reasons = "BLOCKED_BY_EXTERNAL_APPROVAL", blockers
        return finish()
    if sum(t["cost"] for t in problem.tasks) > problem.policies["maximum_budget"]:
        result.reasons = ["Total approved task cost exceeds budget"]
        return finish()
    tasks = {t["id"]: t for t in problem.tasks}
    # Positive durations imply every precedence cycle is infeasible.
    active, complete = set(), set()
    def cycle(tid: str) -> bool:
        if tid in active:
            return True
        if tid in complete:
            return False
        active.add(tid)
        if any(cycle(p) for p in tasks[tid]["predecessors"]):
            return True
        active.remove(tid)
        complete.add(tid)
        return False
    if any(cycle(tid) for tid in tasks):
        result.reasons = ["Cyclic positive-duration task dependencies"]
        return finish()
    domains = problem.domains()
    empty = [tid for tid, values in domains.items() if not values]
    if empty:
        result.reasons = [f"No legal staff/time domain: {', '.join(empty)}"]
        return finish()

    def consistent(tid: str, value: Value, assigned: Assignment) -> bool:
        employee, start = value
        task = tasks[tid]
        end = start + task["duration_slots"]
        for other_id, (other_employee, other_start) in assigned.items():
            other = tasks[other_id]
            other_end = other_start + other["duration_slots"]
            if employee == other_employee and start < other_end and other_start < end:
                return False
            if other_id in task["predecessors"] and start < other_end:
                return False
            if tid in other["predecessors"] and other_start < end:
                return False
        return True

    order = list(tasks)
    def search(assigned: Assignment, remaining: dict[str, list[Value]]) -> Assignment | None:
        if not remaining:
            return assigned.copy()
        tid = min(remaining, key=lambda key: (len(remaining[key]), order.index(key))) if improved else next(iter(remaining))
        for value in remaining[tid]:
            result.nodes += 1
            if not consistent(tid, value, assigned):
                continue
            assigned[tid] = value
            next_domains = {key: values for key, values in remaining.items() if key != tid}
            if improved:
                next_domains = {key: [v for v in values if consistent(key, v, assigned)]
                                for key, values in next_domains.items()}
            if all(next_domains.values()):
                solution = search(assigned, next_domains)
                if solution is not None:
                    return solution
            del assigned[tid]
        result.backtracks += 1
        return None
    solution = search({}, domains)
    if solution is not None:
        errors = validate_solution(problem, solution, allow_pending)
        if errors:
            raise AssertionError(f"Internal CSP verification failure: {errors}")
        result.status, result.assignment = "SAT", solution
    else:
        result.reasons = ["Exhausted staff/time assignments under non-overlap and precedence constraints; not a minimal conflict explanation"]
    return finish()
