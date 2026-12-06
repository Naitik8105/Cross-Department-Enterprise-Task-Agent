"""Standalone CSP scenarios and measured solver comparison."""
from __future__ import annotations

import copy
import csv
import json
from dataclasses import asdict

from enterprise_agent.io import ROOT, load_data, save_json
from .model import Problem
from .solver import solve

SCENARIOS = ("normal", "unavailable_staff", "resource_competition", "approval_pending",
             "approval_rejected", "insufficient_budget", "impossible_deadline")


def demo() -> dict:
    results = {name: asdict(solve(Problem.from_data(load_data(scenario=name)))) for name in SCENARIOS}
    print("CSP: joint employee/start domains; slots [start, end); external approvals are immutable inputs.")
    print(json.dumps(results, indent=2))
    return results


def evaluate() -> dict:
    rows = []
    assignments = {}
    instances = [(name, Problem.from_data(load_data(scenario=name))) for name in SCENARIOS]
    # Increasing pigeonhole instances: n tasks, one HR officer, n-1 slots, all UNSAT.
    # This creates real non-overlap search pressure without exponential default runtimes.
    for size in (3, 4, 5, 6):
        data = copy.deepcopy(load_data())
        employee = next(e for e in data["employees"] if e["id"] == "EMP-007")
        employee["availability_slots"] = list(range(size - 1))
        data["employees"] = [employee]
        template = data["tasks"][0]
        data["tasks"] = [dict(template, id=f"SCALE-{i}", deadline_slot=size - 1) for i in range(size)]
        instances.append((f"competition_{size}", Problem.from_data(data)))
    for name, problem in instances:
        for improved in (False, True):
            result = solve(problem, improved)
            row = dict(scenario=name, tasks=len(problem.tasks), algorithm="mrv_forward" if improved else "plain",
                       status=result.status, nodes=result.nodes, backtracks=result.backtracks,
                       runtime_seconds=result.runtime_seconds)
            rows.append(row)
            assignments[f"{name}:{row['algorithm']}"] = asdict(result)
    for name, _ in instances:
        assert len({r["status"] for r in rows if r["scenario"] == name}) == 1
    save_json("csp_assignments.json", assignments)
    save_json("csp_metrics.json", rows)
    with (ROOT / "results" / "csp_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))
    return dict(rows=rows)


if __name__ == "__main__":
    demo()
