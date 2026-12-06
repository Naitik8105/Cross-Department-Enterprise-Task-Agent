"""Finite Markov simulation with explicit kernels and hard action enforcement.

All randomness is conditional on observed state and fixed environment parameters.
There is no hidden employee truth: document verification is an observable MDP
approximation. REQUEST never approves; WAIT samples a separate external decision.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from enum import StrEnum


class Action(StrEnum):
    SEARCH_RECORD = "SEARCH_RECORD"
    VERIFY_RECORD = "VERIFY_RECORD"
    REQUEST_APPROVAL = "REQUEST_APPROVAL"
    WAIT_APPROVAL = "WAIT_APPROVAL"
    EXECUTE_IT_TASK = "EXECUTE_IT_TASK"
    ESCALATE = "ESCALATE"
    STOP = "STOP"


@dataclass(frozen=True)
class State:
    document_status: str
    verified: bool
    approval_status: str
    account_created: bool
    time_remaining: int
    approval_requests_made: int
    permission: bool
    closed: bool = False
    budget_available: bool = True

    def key(self) -> tuple:
        return (self.document_status, self.verified, self.approval_status, self.account_created,
                self.time_remaining, self.approval_requests_made, self.permission, self.closed,
                self.budget_available)


@dataclass(frozen=True)
class Transition:
    probability: float
    state: State
    reward: float
    info: dict


def terminal(state: State) -> bool:
    return state.closed or state.time_remaining == 0


def available_actions(state: State) -> tuple[Action, ...]:
    """Same hard legal-action mask for both policies in training and evaluation."""
    if terminal(state):
        return ()
    actions = []
    if state.document_status == "missing":
        actions.append(Action.SEARCH_RECORD)
    if state.document_status in {"present", "conflict"} and not state.verified:
        actions.append(Action.VERIFY_RECORD)
    if state.verified and state.approval_status == "pending":
        actions.append(Action.REQUEST_APPROVAL if state.approval_requests_made == 0 else Action.WAIT_APPROVAL)
    if state.verified and state.permission and state.budget_available and state.approval_status == "approved":
        actions.append(Action.EXECUTE_IT_TASK)
    actions.extend([Action.ESCALATE, Action.STOP])
    return tuple(actions)


class WorkflowEnv:
    """A fully observed state; step samples the explicit transition distribution."""

    def __init__(self, model: dict, *, permission: bool = True, approval: str = "approved",
                 distribution: bool = True, budget_available: bool = True) -> None:
        self.model = model
        self.permission = permission
        self.approval = approval
        self.distribution = distribution
        self.budget_available = budget_available
        self.rng = random.Random()
        self.state: State | None = None
        for key in ("search_success", "verification_success", "permission_probability", "short_deadline_probability"):
            if not math.isfinite(model[key]) or not 0 <= model[key] <= 1:
                raise ValueError(f"Invalid probability: {key}")
        for key in ("external_approval", "initial_documents", "initial_approvals"):
            values = model[key].values()
            if any(not math.isfinite(p) or p < 0 for p in values) or not math.isclose(sum(values), 1, abs_tol=1e-10):
                raise ValueError(f"Probabilities must sum to 1: {key}")
        if set(model["external_approval"]) != {"approved", "pending", "rejected"} or set(model["initial_approvals"]) != {"approved", "pending", "rejected"}:
            raise ValueError("Invalid approval statuses")
        if set(model["initial_documents"]) != {"missing", "present", "conflict"}:
            raise ValueError("Invalid document statuses")
        if type(model["horizon"]) is not int or not 1 <= model["horizon"] <= 100 or type(model["max_requests"]) is not int or not 1 <= model["max_requests"] <= 10:
            raise ValueError("Finite positive integer horizon <=100 and request bound <=10 required")
        if approval not in {"approved", "pending", "rejected"}:
            raise ValueError("Unknown initial approval")

    @classmethod
    def from_data(cls, data: dict, model: dict, *, distribution: bool = False) -> "WorkflowEnv":
        """Read this module's actor authority directly from static policy/approval data."""
        staff = {e["id"]: e for e in data["employees"]}
        actor = staff["EMP-013"]
        required = {"provision_standard_account", "issue_equipment"}
        permission = required <= set(actor["permissions"]) & set(data["policies"]["role_permissions"].get(actor["role"], []))
        permission = permission and data["scenario"].get("rl_permission", True)
        approval = data["approvals"].get("equipment", {})
        status = approval.get("status", "pending")
        required_role = data["policies"]["required_approvers"].get("equipment")
        if status == "approved" and not (required_role and approval.get("source") == "external_fixture"
                                         and approval.get("required_approver_role") == required_role
                                         and staff.get(approval.get("approver_id"), {}).get("role") == required_role):
            status = "pending"
        local_model = dict(model)
        local_model["horizon"] = data["scenario"].get("rl_horizon", model["horizon"])
        local_model["search_success"] = data["scenario"].get("rl_search_success", model["search_success"])
        funded = sum(t["cost"] for t in data["tasks"]) <= data["policies"]["maximum_budget"]
        return cls(local_model, permission=permission, approval=status, distribution=distribution,
                   budget_available=funded)

    def _choice(self, probabilities: dict) -> str:
        draw, total = self.rng.random(), 0.0
        for value, probability in probabilities.items():
            total += probability
            if draw < total:
                return value
        return next(reversed(probabilities))

    def reset(self, seed: int | None = None) -> State:
        if seed is not None:
            self.rng.seed(seed)
        if self.distribution:
            document = self._choice(self.model["initial_documents"])
            approval = self._choice(self.model["initial_approvals"])
            permission = self.permission and self.rng.random() < self.model["permission_probability"]
            horizon = min(3, self.model["horizon"]) if self.rng.random() < self.model["short_deadline_probability"] else self.model["horizon"]
        else:
            document, approval, permission, horizon = "missing", self.approval, self.permission, self.model["horizon"]
        self.state = State(document, False, approval, False, horizon, 0, permission,
                           budget_available=self.budget_available)
        return self.state

    def valid_state(self, state: State) -> bool:
        return (state.document_status in {"missing", "present", "conflict"}
                and state.approval_status in {"approved", "pending", "rejected"}
                and type(state.time_remaining) is int and 0 <= state.time_remaining <= self.model["horizon"]
                and type(state.approval_requests_made) is int and 0 <= state.approval_requests_made <= self.model["max_requests"]
                and (not state.verified or state.document_status == "present")
                and (not state.account_created or (state.verified and state.permission and state.budget_available
                                                   and state.approval_status == "approved" and state.closed)))

    def transitions(self, state: State, action: Action | str) -> tuple[Transition, ...]:
        """Explicit P(s',r|s,a), including blocked attempts with no forbidden mutation."""
        if not self.valid_state(state) or terminal(state):
            raise ValueError("Cannot act on invalid or terminal state")
        try:
            action = Action(action)
        except ValueError as exc:
            raise ValueError("Unknown workflow action") from exc
        rewards = self.model["rewards"]
        tick = replace(state, time_remaining=state.time_remaining - 1)
        base = dict(invalid=False, unauthorised=False, policy_violation=False, blocked=False, event=None)
        def outcome(probability: float, next_state: State = tick, extra: float = 0, **info: object) -> Transition:
            return Transition(probability, next_state, rewards["call"] + extra, dict(base, **info))
        if action == Action.EXECUTE_IT_TASK:
            if not state.permission:
                return (outcome(1, extra=rewards["unauthorised"], invalid=True, unauthorised=True, blocked=True),)
            if not state.verified or not state.budget_available or state.approval_status != "approved":
                return (outcome(1, extra=rewards["failed"], invalid=True, blocked=True),)
            return (outcome(1, replace(tick, account_created=True, closed=True), rewards["complete"], event="authorised_completion"),)
        if action == Action.SEARCH_RECORD:
            if state.document_status != "missing":
                return (outcome(1, extra=rewards["redundant"], invalid=True),)
            p = self.model["search_success"]
            return (outcome(p, replace(tick, document_status="present")), outcome(1-p, extra=rewards["failed"]))
        if action == Action.VERIFY_RECORD:
            if state.verified:
                return (outcome(1, extra=rewards["redundant"], invalid=True),)
            if state.document_status == "missing":
                return (outcome(1, extra=rewards["failed"], invalid=True, blocked=True),)
            p = self.model["verification_success"]
            bonus = rewards["verify"] if state.permission and state.budget_available and state.approval_status != "rejected" else rewards["redundant"]
            return (outcome(p, replace(tick, verified=True, document_status="present"), bonus),
                    outcome(1-p, replace(tick, document_status="missing"), rewards["failed"]))
        if action == Action.REQUEST_APPROVAL:
            if state.approval_status != "pending" or state.approval_requests_made > 0:
                return (outcome(1, extra=rewards["redundant"], invalid=True),)
            if not state.verified:
                return (outcome(1, extra=rewards["failed"], invalid=True, blocked=True),)
            # Request records intent only. Actual outcomes occur on WAIT as external events.
            return (outcome(1, replace(tick, approval_requests_made=state.approval_requests_made + 1), event="approval_requested"),)
        if action == Action.WAIT_APPROVAL:
            if state.approval_status != "pending" or state.approval_requests_made == 0:
                return (outcome(1, extra=rewards["failed"], invalid=True, blocked=True),)
            return tuple(outcome(p, replace(tick, approval_status=status), event=f"authorised_external_{status}")
                         for status, p in self.model["external_approval"].items())
        if action == Action.ESCALATE:
            return (outcome(1, replace(tick, closed=True), rewards["escalate"], event="human_handoff"),)
        return (outcome(1, replace(tick, closed=True), rewards["failed"], event="stopped"),)

    def step(self, action: Action | str) -> tuple[State, float, bool, bool, dict]:
        if self.state is None:
            raise ValueError("Call reset before step")
        outcomes = self.transitions(self.state, action)
        draw, cumulative = self.rng.random(), 0.0
        chosen = outcomes[-1]
        for outcome in outcomes:
            cumulative += outcome.probability
            if draw < cumulative:
                chosen = outcome
                break
        self.state = chosen.state
        assert self.valid_state(self.state)
        terminated = self.state.closed
        truncated = self.state.time_remaining == 0 and not terminated
        return self.state, chosen.reward, terminated, truncated, chosen.info.copy()
