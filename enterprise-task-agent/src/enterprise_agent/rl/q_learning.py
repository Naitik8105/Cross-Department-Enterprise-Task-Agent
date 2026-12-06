"""Scratch tabular Q-learning with epsilon-greedy selection and portable tables."""
from __future__ import annotations

import random
from dataclasses import dataclass, asdict
from typing import Callable

from .environment import Action, State, WorkflowEnv, available_actions

QTable = dict[tuple, dict[str, float]]


@dataclass(frozen=True)
class TrainingConfig:
    # 2,500 episodes left late-stage states under-trained (the greedy policy escalated where a
    # search was worth ~+80). 40,000 episodes at alpha 0.1 reach parity with the near-optimal rules.
    episodes: int = 40000
    alpha: float = 0.1
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    max_steps: int = 10
    seed: int = 17

    def __post_init__(self) -> None:
        if self.episodes <= 0 or self.max_steps <= 0 or not 0 < self.alpha <= 1 or not 0 <= self.gamma <= 1:
            raise ValueError("Invalid Q-learning episode/step/alpha/gamma configuration")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Invalid epsilon schedule")


def greedy(table: QTable, state: State) -> Action:
    actions = available_actions(state)
    if not actions:
        raise ValueError("No actions in terminal state")
    # Stable action order breaks ties; no table writes during evaluation.
    row = table.get(state.key(), {})
    return max(actions, key=lambda a: row.get(a.value, 0.0))


def update_q(table: QTable, state: State, action: Action, reward: float, successor: State,
             done: bool, alpha: float, gamma: float) -> float:
    """No bootstrap on termination OR time-limit truncation."""
    row = table.setdefault(state.key(), {})
    old = row.get(action.value, 0.0)
    legal = available_actions(successor) if not done else ()
    bootstrap = max((table.get(successor.key(), {}).get(a.value, 0.0) for a in legal), default=0.0)
    row[action.value] = old + alpha * (reward + gamma * bootstrap - old)
    return row[action.value]


def train(env: WorkflowEnv, config: TrainingConfig) -> tuple[QTable, list[float]]:
    if config.max_steps < env.model["horizon"]:
        raise ValueError("max_steps must cover the finite environment horizon")
    rng = random.Random(config.seed)
    table: QTable = {}
    returns = []
    for episode in range(config.episodes):
        state = env.reset(seed=rng.randrange(2**32))
        epsilon = config.epsilon_start + (config.epsilon_end - config.epsilon_start) * episode / max(1, config.episodes - 1)
        cumulative = 0.0
        for _ in range(config.max_steps):
            action = rng.choice(available_actions(state)) if rng.random() < epsilon else greedy(table, state)
            successor, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            update_q(table, state, action, reward, successor, done, config.alpha, config.gamma)
            cumulative += reward
            state = successor
            if done:
                break
        returns.append(cumulative)
    return table, returns


def portable_table(table: QTable) -> list[dict]:
    return [dict(state=list(key), values=dict(sorted(values.items()))) for key, values in sorted(table.items())]


def restore_table(records: list[dict]) -> QTable:
    return {tuple(row["state"]): dict(row["values"]) for row in records}
