"""Deterministic rules with the same permitted-action mask as Q-learning."""
from __future__ import annotations

from .environment import Action, State, available_actions


def rule_policy(state: State) -> Action:
    if not state.permission or not state.budget_available or state.approval_status == "rejected":
        return Action.ESCALATE
    if state.time_remaining <= 1 and not (state.verified and state.approval_status == "approved"):
        return Action.ESCALATE
    if state.document_status == "missing":
        action = Action.SEARCH_RECORD
    elif not state.verified:
        action = Action.VERIFY_RECORD
    elif state.approval_status == "pending":
        action = Action.REQUEST_APPROVAL if state.approval_requests_made == 0 else Action.WAIT_APPROVAL
    else:
        action = Action.EXECUTE_IT_TASK
    assert action in available_actions(state)
    return action
