"""Small immutable action/state model; authority exists only in external state."""
from __future__ import annotations

from dataclasses import dataclass
import math

State = frozenset[str]


def protected(proposition: str) -> bool:
    return proposition in {"budget_approved", "budget_available"} or proposition.startswith(("permission:", "approval:"))


@dataclass(frozen=True)
class Action:
    name: str
    preconditions: State
    add: State
    delete: State = frozenset()
    cost: float = 1
    resources: State = frozenset()
    actor_id: str | None = None
    required_permission: str | None = None
    approval_key: str | None = None

    def __post_init__(self) -> None:
        for name in ("preconditions", "add", "delete", "resources"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        if not math.isfinite(self.cost) or self.cost < 0 or self.add & self.delete:
            raise ValueError("Actions need finite nonnegative costs and disjoint effects")
        if any(protected(p) for p in self.add | self.delete):
            raise ValueError("Actions cannot change external permission/approval facts")
        if self.required_permission and not self.actor_id:
            raise ValueError("Permission-dependent action needs an actor")

    @property
    def requirements(self) -> State:
        extra = set()
        if self.required_permission:
            extra.add(f"permission:{self.actor_id}:{self.required_permission}")
        if self.approval_key:
            extra.add(f"approval:{self.approval_key}")
        return self.preconditions | frozenset(extra)

    def applicable(self, state: State) -> bool:
        return self.requirements <= state

    def apply(self, state: State) -> State:
        if not self.applicable(state):
            raise ValueError(f"Missing preconditions for {self.name}: {sorted(self.requirements - state)}")
        return (state - self.delete) | self.add


@dataclass(frozen=True)
class PlanningProblem:
    initial: State
    actions: tuple[Action, ...]
    goal: State
    blockers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "initial", frozenset(self.initial))
        object.__setattr__(self, "goal", frozenset(self.goal))
        object.__setattr__(self, "actions", tuple(self.actions))


def onboarding_problem(data: dict) -> PlanningProblem:
    """Build this module's local world directly from static fixtures, never CSP output."""
    state = {"hr_record_present", "primary_route", "fallback_route", "desk_resource"}
    staff = {e["id"]: e for e in data["employees"]}
    policies = data["policies"]
    for employee in staff.values():
        for permission in set(employee["permissions"]) & set(policies["role_permissions"].get(employee["role"], [])):
            state.add(f"permission:{employee['id']}:{permission}")
    approval = data["approvals"].get("equipment", {})
    required = policies["required_approvers"].get("equipment")
    approved = (required is not None and approval.get("status") == "approved"
                and approval.get("source") == "external_fixture"
                and approval.get("required_approver_role") == required
                and staff.get(approval.get("approver_id"), {}).get("role") == required)
    blockers = []
    if approved:
        state.update({"budget_approved", "approval:equipment"})
    else:
        blockers.append("Equipment needs authorised external Finance-route approval; request does not grant it")
    if sum(t["cost"] for t in data["tasks"]) <= policies["maximum_budget"]:
        state.add("budget_available")
    else:
        blockers.append("Budget insufficient")
    def action(name: str, pre: set, add: set, actor: str, permission: str,
               cost: float = 1, resources: set | None = None, approval_key: str | None = None) -> Action:
        return Action(name, frozenset(pre), frozenset(add), cost=cost,
                      resources=frozenset(resources or {actor}), actor_id=actor,
                      required_permission=permission,
                      approval_key=policies["approval_actions"].get(permission) or approval_key)
    actions = (
        action("verify_hr", {"hr_record_present"}, {"hr_verified"}, "EMP-007", "verify_hr"),
        action("check_budget", {"hr_verified", "budget_available"}, {"budget_checked"}, "EMP-009", "check_budget"),
        action("assign_desk", {"hr_verified", "desk_resource"}, {"desk_assigned"}, "EMP-011", "allocate_desk"),
        action("create_admin_record", {"hr_verified"}, {"admin_record_created"}, "EMP-012", "create_admin_record"),
        action("provision_primary", {"hr_verified", "primary_route"}, {"it_account_created"}, "EMP-013", "provision_standard_account"),
        action("provision_fallback", {"hr_verified", "fallback_route"}, {"it_account_created"}, "EMP-014", "provision_standard_account", cost=3),
        Action("request_finance_approval", frozenset({"hr_verified"}), frozenset({"approval_requested"}), resources=frozenset({"finance_inbox"})),
        action("issue_equipment", {"budget_checked", "budget_approved", "it_account_created"},
               {"equipment_issued"}, "EMP-013", "issue_equipment", approval_key="equipment"),
    )
    state.difference_update(data["scenario"].get("planning_remove", []))
    goal = frozenset({"hr_verified", "budget_checked", "desk_assigned", "admin_record_created",
                      "it_account_created", "equipment_issued"})
    return PlanningProblem(frozenset(state), actions, goal, tuple(blockers))
