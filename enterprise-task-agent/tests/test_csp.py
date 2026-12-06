import copy
import pytest

from enterprise_agent.io import load_data
from enterprise_agent.csp.model import Problem, validate_solution
from enterprise_agent.csp.solver import solve


@pytest.mark.parametrize("improved", [False, True])
def test_normal_independent_checker(improved):
    p = Problem.from_data(load_data())
    result = solve(p, improved)
    assert result.status == "SAT"
    assert validate_solution(p, result.assignment) == []


@pytest.mark.parametrize("scenario", ["unavailable_staff", "resource_competition", "impossible_deadline", "insufficient_budget"])
def test_unsat_never_partial(scenario):
    for improved in (False, True):
        result = solve(Problem.from_data(load_data(scenario=scenario)), improved)
        assert result.status == "UNSAT" and result.assignment == {} and result.reasons


@pytest.mark.parametrize("scenario", ["approval_pending", "approval_rejected"])
def test_approval_not_mutated(scenario):
    p = Problem.from_data(load_data(scenario=scenario))
    original = copy.deepcopy(p.approvals)
    assert solve(p).status == "BLOCKED_BY_EXTERNAL_APPROVAL"
    assert p.approvals == original


def test_forged_approver_and_missing_key_cannot_bypass():
    data = load_data()
    data["approvals"]["equipment"]["approver_id"] = "EMP-013"
    next(t for t in data["tasks"] if t["id"] == "T-IT-02")["approval_key"] = None
    assert solve(Problem.from_data(data)).status == "BLOCKED_BY_EXTERNAL_APPROVAL"


def test_checker_catches_role_time_dependency_budget_and_overlap():
    p = Problem.from_data(load_data())
    solution = solve(p).assignment
    bad = dict(solution, **{"T-IT-01": ("EMP-007", 0), "T-HR-01": ("EMP-007", 0)})
    errors = validate_solution(p, bad)
    assert any("ineligible" in e for e in errors)
    assert any("permission" in e for e in errors)
    assert any("overlapping" in e for e in errors)
    assert any("predecessor" in e for e in errors)
    late = dict(solution, **{"T-IT-01": ("EMP-013", 20)})
    assert any("deadline" in e for e in validate_solution(p, late))
    assert any("unavailable" in e for e in validate_solution(p, late))
    p.policies["maximum_budget"] = 0
    assert any("Budget" in e for e in validate_solution(p, solution))


def test_cycle_and_empty_problem():
    data = load_data()
    data["tasks"][0]["predecessors"] = ["T-HR-02"]
    assert solve(Problem.from_data(data)).status == "UNSAT"
    data["tasks"] = []
    assert solve(Problem.from_data(data)).status == "SAT"


def test_exclusive_end_adjacent_tasks_legal():
    data = load_data()
    e = next(e for e in data["employees"] if e["id"] == "EMP-007")
    data["employees"] = [dict(e, availability_slots=[0, 1])]
    template = data["tasks"][0]
    data["tasks"] = [dict(template, id="a", deadline_slot=1),
                     dict(template, id="b", deadline_slot=2, predecessors=["a"])]
    result = solve(Problem.from_data(data))
    assert result.status == "SAT" and result.assignment == {"a": ("EMP-007", 0), "b": ("EMP-007", 1)}


def test_invalid_data_informative():
    data = load_data()
    data["tasks"][0]["duration_slots"] = 0
    with pytest.raises(ValueError, match="Duration"):
        Problem.from_data(data)


def test_task_cannot_replace_normative_approval_key():
    data = load_data()
    next(t for t in data["tasks"] if t["id"] == "T-IT-02")["approval_key"] = "unrelated_approval"
    with pytest.raises(ValueError, match="normative policy"):
        Problem.from_data(data)


def test_optional_permission_and_approval_fields_can_be_absent():
    data = load_data()
    data["tasks"] = [dict(data["tasks"][0])]
    data["tasks"][0].pop("required_permission")
    data["tasks"][0].pop("approval_key")
    result = solve(Problem.from_data(data))
    assert result.status == "SAT"


def test_pending_approval_is_a_condition_only_when_allowed():
    data = load_data(scenario="approval_pending")
    p = Problem.from_data(data)
    assert solve(p).status == "BLOCKED_BY_EXTERNAL_APPROVAL"
    result = solve(p, allow_pending=True)
    assert result.status == "SAT" and result.conditions == [
        "T-IT-02: needs external equipment approval from DIRECTOR before execution"]
    assert validate_solution(p, result.assignment, allow_pending=True) == []
    assert any("invalid external approval" in e for e in validate_solution(p, result.assignment))
    # Rejected or misrouted requests still block even when pending approvals are allowed.
    rejected = Problem.from_data(load_data(scenario="approval_rejected"))
    assert solve(rejected, allow_pending=True).status == "BLOCKED_BY_EXTERNAL_APPROVAL"
    data["approvals"]["equipment"]["required_approver_role"] = "IT_MANAGER"
    assert solve(Problem.from_data(data), allow_pending=True).status == "BLOCKED_BY_EXTERNAL_APPROVAL"
