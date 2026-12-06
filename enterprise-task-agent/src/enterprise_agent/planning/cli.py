"""Planning scenarios, execution failure and authorised fallback replanning."""
from __future__ import annotations

import json

from enterprise_agent.io import load_data, save_json
from .model import PlanningProblem, onboarding_problem
from .planner import PlanResult, parallel_layers, plan, replay


def describe(result: PlanResult) -> dict:
    return dict(status=result.status, actions=[a.name for a in result.actions], cost=result.cost,
                length=len(result.actions), explored=result.explored, runtime_seconds=result.runtime_seconds,
                reasons=result.reasons, states=[sorted(s) for s in result.states],
                precondition_checks=[dict(action=a.name, passed=a.requirements <= state,
                                          required=sorted(a.requirements))
                                     for a, state in zip(result.actions, result.states)])


def replan_demo() -> dict:
    problem = onboarding_problem(load_data())
    original = plan(problem)
    # Execute until immediately before primary provisioning, then observe its failure.
    state, prefix = problem.initial, []
    for action in original.actions:
        if action.name == "provision_primary":
            break
        state = action.apply(state)
        prefix.append(action.name)
    changed = (state - {"primary_route", "it_account_created"}) | {"primary_failed"}
    revised = plan(PlanningProblem(frozenset(changed), problem.actions, problem.goal, problem.blockers))
    assert revised.status == "SOLVED"
    replay(frozenset(changed), revised.actions, problem.goal)
    assert "provision_fallback" in [a.name for a in revised.actions]
    return dict(executed_prefix=prefix, observed_event="Primary provisioning failed; primary_route removed externally",
                changed_state=sorted(changed), revised=describe(revised))


def demo() -> dict:
    results = {}
    for name in ("normal", "approval_pending", "unavailable_staff"):
        problem = onboarding_problem(load_data(scenario=name))
        result = plan(problem)
        results[name] = describe(result)
        if result.status == "SOLVED":
            results[name]["safe_parallel_layers"] = parallel_layers(problem.initial, result.actions)
    results["replanning"] = replan_demo()
    print("Planning: uniform-cost STRIPS forward search; approvals are external facts; fallback after observed failure.")
    print(json.dumps(results, indent=2))
    return results


def evaluate() -> dict:
    results = {}
    for name in ("normal", "approval_pending", "approval_rejected", "insufficient_budget", "unavailable_staff", "workflow_failure"):
        problem = onboarding_problem(load_data(scenario=name))
        result = plan(problem)
        if result.status == "SOLVED":
            replay(problem.initial, result.actions, problem.goal)
        results[name] = describe(result)
    result = dict(scenarios=results, success_rate=sum(r["status"] == "SOLVED" for r in results.values()) / len(results),
                  expected_status_accuracy=sum(results[n]["status"] == status for n, status in
                                               {"normal": "SOLVED", "approval_pending": "BLOCKED", "approval_rejected": "BLOCKED",
                                                "insufficient_budget": "BLOCKED", "unavailable_staff": "NO_PLAN", "workflow_failure": "SOLVED"}.items()) / len(results),
                  replanning=replan_demo())
    save_json("planning_metrics.json", result)
    print(json.dumps({k: ({n: {x: y for x, y in r.items() if x not in {"states", "precondition_checks"}} for n, r in v.items()}
                          if k == "scenarios" else v) for k, v in result.items() if k != "replanning"}, indent=2))
    return result


if __name__ == "__main__":
    demo()
