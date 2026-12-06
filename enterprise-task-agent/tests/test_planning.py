from dataclasses import replace
import pytest

from enterprise_agent.io import load_data
from enterprise_agent.planning.model import Action, PlanningProblem, onboarding_problem
from enterprise_agent.planning.planner import plan, replay, parallel_layers, compatible
from enterprise_agent.planning.cli import replan_demo


def test_normal_replay_and_dependencies():
    p = onboarding_problem(load_data())
    result = plan(p)
    assert result.status == "SOLVED"
    assert p.goal <= replay(p.initial, result.actions, p.goal)[-1]
    names = [a.name for a in result.actions]
    assert names.index("verify_hr") < names.index("provision_primary")
    assert result.cost == sum(a.cost for a in result.actions)


def test_preconditions_never_fire_early():
    action = Action("x", frozenset({"needed"}), frozenset({"done"}))
    with pytest.raises(ValueError, match="Missing preconditions"):
        action.apply(frozenset())
    with pytest.raises(ValueError, match="Invalid replay"):
        replay(frozenset(), (action,), frozenset({"done"}))


def test_pending_and_forged_approval_no_self_approval():
    data = load_data(scenario="approval_pending")
    p = onboarding_problem(data)
    result = plan(p)
    assert result.status == "BLOCKED" and result.actions == ()
    request = next(a for a in p.actions if a.name == "request_finance_approval")
    after = request.apply(p.initial | {"hr_verified"})
    assert "approval_requested" in after and "budget_approved" not in after
    data["approvals"]["equipment"].update(status="approved", approver_id="EMP-013")
    assert plan(onboarding_problem(data)).status == "BLOCKED"


@pytest.mark.parametrize("fact", ["budget_approved", "permission:fake:all", "approval:equipment"])
def test_action_cannot_manufacture_authority(fact):
    with pytest.raises(ValueError, match="cannot change external"):
        Action("bad", frozenset(), frozenset({fact}))


def test_cycle_unreachable_zero_cost_terminates():
    actions = (Action("loop", frozenset({"a"}), frozenset({"b"}), frozenset({"a"}), 0),
               Action("back", frozenset({"b"}), frozenset({"a"}), frozenset({"b"}), 0))
    result = plan(PlanningProblem(frozenset({"a"}), actions, frozenset({"unreachable"})))
    assert result.status == "NO_PLAN" and result.explored == 2


def test_ucs_cost_optimal_not_fewest_actions():
    actions = (Action("expensive", frozenset(), frozenset({"g"}), cost=8),
               Action("first", frozenset(), frozenset({"p"})),
               Action("second", frozenset({"p"}), frozenset({"g"})))
    result = plan(PlanningProblem(frozenset(), actions, frozenset({"g"})))
    assert result.cost == 2 and [a.name for a in result.actions] == ["first", "second"]


def test_replan_fallback_and_missing_permission():
    revised = replan_demo()["revised"]
    assert revised["status"] == "SOLVED" and "provision_fallback" in revised["actions"]
    data = load_data()
    for e in data["employees"]:
        if e["department"] == "IT":
            e["permissions"] = []
    assert plan(onboarding_problem(data)).status == "NO_PLAN"


def test_parallel_layers_actual_preconditions_and_resources():
    p = onboarding_problem(load_data())
    layers = parallel_layers(p.initial, plan(p).actions)
    assert layers[0] == ["verify_hr"]
    assert any("check_budget" in layer and "assign_desk" in layer for layer in layers)
    left = Action("l", frozenset(), frozenset({"x"}), resources=frozenset({"same"}))
    right = Action("r", frozenset(), frozenset({"y"}), resources=frozenset({"same"}))
    assert not compatible(left, right)
    assert parallel_layers(frozenset(), (left, right)) == [["l"], ["r"]]
    deletes = Action("del", frozenset(), frozenset(), frozenset({"x"}))
    requires = Action("req", frozenset({"x"}), frozenset({"g"}))
    assert not compatible(deletes, requires)


def test_already_goal_empty_plan():
    result = plan(PlanningProblem(frozenset({"g"}), (), frozenset({"g"})))
    assert result.status == "SOLVED" and result.cost == 0 and result.actions == ()
