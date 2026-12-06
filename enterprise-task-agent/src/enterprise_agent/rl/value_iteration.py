"""Exact finite-horizon planning over the explicit MDP kernel, used as an evaluation upper bound.

The environment exposes P(s', r | s, a) directly, so the optimal masked policy can be computed by
memoised backward induction. Q-learning never sees this kernel; it is only a yardstick.
"""
from __future__ import annotations

from typing import Callable

from .environment import Action, State, WorkflowEnv, available_actions, terminal


def optimal_policy(env: WorkflowEnv, gamma: float = 0.95) -> Callable[[State], Action]:
    """Return the greedy policy with respect to the exact optimal action values.

    Every transition consumes one unit of time_remaining, so the recursion is acyclic and
    terminates after at most `horizon` levels. Cost is O(reachable states x actions x outcomes).
    """
    values: dict[State, float] = {}

    def value(state: State) -> float:
        if terminal(state):
            return 0.0
        if state not in values:
            values[state] = max(q_value(state, action) for action in available_actions(state))
        return values[state]

    def q_value(state: State, action: Action) -> float:
        return sum(t.probability * (t.reward + (0.0 if terminal(t.state) else gamma * value(t.state)))
                   for t in env.transitions(state, action))

    def policy(state: State) -> Action:
        # Stable action order breaks ties, as in the greedy Q-policy.
        return max(available_actions(state), key=lambda action: q_value(state, action))

    return policy
