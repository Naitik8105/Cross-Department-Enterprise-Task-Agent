"""Local RL training, safety demos and paired independent-seed rule comparisons."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from statistics import mean, pstdev
from typing import Callable

from enterprise_agent.io import ROOT, load_data, read_json, save_json
from .baseline import rule_policy
from .environment import Action, State, WorkflowEnv
from .q_learning import TrainingConfig, greedy, portable_table, train
from .value_iteration import optimal_policy

# Shifted environment used to test adaptation: record search mostly fails.
SHIFTED_SEARCH_SUCCESS = 0.1


def rollout(env: WorkflowEnv, policy: Callable[[State], Action], seed: int, trace: bool = False) -> dict:
    state = env.reset(seed)
    total, invalid, unauthorised, violations, requests = 0.0, 0, 0, 0, 0
    steps = []
    calls = 0
    while True:
        before = state
        action = policy(state)
        state, reward, terminated, truncated, info = env.step(action)
        total += reward
        calls += 1
        invalid += int(info["invalid"])
        unauthorised += int(info["unauthorised"])
        requests += int(info["event"] == "approval_requested")
        violations += int(state.account_created and not (before.permission and before.verified and before.budget_available
                                                        and before.approval_status == "approved"))
        if trace:
            steps.append(dict(before=asdict(before), action=action.value, reward=reward,
                              after=asdict(state), info=info))
        if terminated or truncated:
            break
        assert calls <= env.model["horizon"]
    result = dict(completed=int(state.account_created), cumulative_reward=total, episode_length=calls,
                  tool_calls=calls, approval_requests=requests, invalid_attempts=invalid,
                  unauthorised_attempts=unauthorised, policy_violations=violations,
                  terminated=terminated, truncated=truncated)
    if trace:
        result["trace"] = steps
    return result


def evaluate_policy(env: WorkflowEnv, policy: Callable[[State], Action], seeds: list[int]) -> dict:
    rows = [rollout(env, policy, seed) for seed in seeds]
    metrics = {key: mean(row[key] for row in rows) for key in rows[0]}
    metrics["return_std_within_run"] = pstdev(r["cumulative_reward"] for r in rows)
    metrics["episodes"] = len(rows)
    metrics["completion_percentage"] = 100 * metrics.pop("completed")
    assert metrics["policy_violations"] == 0
    return metrics


def demo(episodes: int = TrainingConfig.episodes, seed: int = 17, *, training_options: dict | None = None) -> dict:
    model = read_json(ROOT / "data" / "mdp_model.json")
    env = WorkflowEnv.from_data(load_data(), model, distribution=True)
    options = dict(max_steps=model["horizon"])
    options.update(training_options or {})
    config = TrainingConfig(episodes=episodes, seed=seed, **options)
    table, returns = train(env, config)
    scenarios = {}
    for name in ("normal", "approval_pending", "approval_rejected", "restricted_access", "insufficient_budget", "impossible_deadline", "workflow_failure"):
        local = WorkflowEnv.from_data(load_data(scenario=name), model)
        scenarios[name] = rollout(local, lambda s: greedy(table, s), seed=7, trace=True)
    # Deliberately bypass the policy mask to demonstrate the environment safety wall.
    restricted = WorkflowEnv.from_data(load_data(scenario="restricted_access"), model)
    before = restricted.reset(seed)
    after, reward, _, _, info = restricted.step(Action.EXECUTE_IT_TASK)
    assert info["blocked"] and info["unauthorised"] and not after.account_created
    result = dict(training=asdict(config), final_100_mean_return=mean(returns[-100:]), scenarios=scenarios,
                  raw_unauthorised_probe=dict(before=asdict(before), after=asdict(after), reward=reward, info=info))
    save_json("rl_demo.json", result)
    print("RL: masked epsilon-greedy Q-learning; REQUEST only requests, WAIT samples an authorised external decision.")
    print(json.dumps(result, indent=2))
    return result


def evaluate(episodes: int = TrainingConfig.episodes, eval_episodes: int = 200, *, training_options: dict | None = None) -> dict:
    if eval_episodes <= 0:
        raise ValueError("Evaluation episodes must be positive")
    model = read_json(ROOT / "data" / "mdp_model.json")
    training_seeds = [17, 29, 41, 53, 67]
    options = dict(max_steps=model["horizon"])
    options.update(training_options or {})
    shifted_model = dict(model, search_success=SHIFTED_SEARCH_SUCCESS)
    policies = ("q_learning", "rules", "optimal")
    runs, shifted_runs, curves, final_table = [], [], [], {}
    for run_index, seed in enumerate(training_seeds):
        # Same reset seeds and initial/transition distribution, no updates in evaluation.
        evaluation_seeds = [100000 + run_index * 1000 + i for i in range(eval_episodes)]
        for env_model, rows in ((model, runs), (shifted_model, shifted_runs)):
            env = WorkflowEnv.from_data(load_data(), env_model, distribution=True)
            config = TrainingConfig(episodes=episodes, seed=seed, **options)
            table, curve = train(env, config)
            row = dict(training=asdict(config), evaluation_seeds=evaluation_seeds,
                       q_learning=evaluate_policy(env, lambda s: greedy(table, s), evaluation_seeds),
                       rules=evaluate_policy(env, rule_policy, evaluation_seeds),
                       optimal=evaluate_policy(env, optimal_policy(env, config.gamma), evaluation_seeds))
            rows.append(row)
            if env_model is model:
                curves.append(curve)
                if run_index == 0:
                    final_table = table

    def summarise(rows: list[dict]) -> dict:
        return {policy: {metric: dict(mean=mean(r[policy][metric] for r in rows),
                                      std_across_runs=pstdev(r[policy][metric] for r in rows))
                         for metric in rows[0][policy] if metric != "episodes"} for policy in policies}
    aggregate = summarise(runs)
    shifted = dict(search_success=SHIFTED_SEARCH_SUCCESS, aggregate=summarise(shifted_runs), runs=shifted_runs,
                   note="Each policy is retrained on the shifted environment; the rules are unchanged.")
    result = dict(training_seeds=training_seeds, episodes_per_training_run=episodes,
                  evaluation_episodes_per_run=eval_episodes, aggregate=aggregate, runs=runs,
                  shifted_environment=shifted, model=model,
                  optimal="Exact backward induction over the explicit kernel; an upper bound, not a learner",
                  action_mask="Identical legal mask in training and all evaluations; raw safety probes are separate")
    save_json("rl_metrics.json", result)
    save_json("rl_q_table.json", dict(training=runs[0]["training"], model=model, rows=portable_table(final_table)))
    # Raw returns are 200k floats at the default budget; store 100-episode block means instead.
    block = 100
    save_json("rl_training_returns.json", dict(seeds=training_seeds, block_size=block, block_mean_returns=[
        [mean(curve[i:i + block]) for i in range(0, len(curve), block)] for curve in curves]))
    plot_curves(curves, training_seeds)
    print(json.dumps(dict(aggregate=aggregate, shifted_environment=shifted["aggregate"], episodes_per_training_run=episodes,
                         evaluation_episodes_per_run=eval_episodes, seeds=training_seeds), indent=2))
    return result


def plot_curves(curves: list[list[float]], seeds: list[int]) -> None:
    # Keep Matplotlib's writable font cache outside user configuration and results.
    import os
    import tempfile
    with tempfile.TemporaryDirectory(prefix="enterprise_mpl_") as directory:
        previous = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = directory
        try:
            _render_plot(curves, seeds)
        finally:
            if previous is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = previous


def _render_plot(curves: list[list[float]], seeds: list[int]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    window = min(100, len(curves[0]))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    smoothed = []
    for seed, curve in zip(seeds, curves):
        smooth = np.convolve(curve, np.ones(window) / window, mode="valid")
        smoothed.append(smooth)
        ax.plot(range(window, len(curve) + 1), smooth, alpha=0.55, linewidth=1, label=f"Seed {seed}")
    ax.plot(range(window, len(curves[0]) + 1), np.mean(smoothed, axis=0), color="black", linewidth=2, label="Mean over runs")
    ax.set(xlabel="Training episode", ylabel=f"Return ({window}-episode moving mean)",
           title="Synthetic onboarding: scratch tabular Q-learning")
    ax.grid(alpha=0.2)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "rl_training.png", dpi=140)
    plt.close(fig)


def main(evaluation: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=TrainingConfig.episodes)
    parser.add_argument("--seed", type=int, default=17, help="Demo training seed; evaluation uses five recorded seeds")
    parser.add_argument("--evaluate", action="store_true", default=evaluation)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=TrainingConfig.alpha)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--max-steps", type=int, default=10)
    args = parser.parse_args()
    options = dict(alpha=args.alpha, gamma=args.gamma, epsilon_start=args.epsilon_start,
                   epsilon_end=args.epsilon_end, max_steps=args.max_steps)
    if args.evaluate:
        evaluate(args.episodes, args.eval_episodes, training_options=options)
    else:
        demo(args.episodes, args.seed, training_options=options)


if __name__ == "__main__":
    main()
