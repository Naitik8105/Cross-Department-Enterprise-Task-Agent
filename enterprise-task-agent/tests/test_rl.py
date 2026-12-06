import copy
from dataclasses import replace
from collections import deque
import pytest

from enterprise_agent.io import ROOT, load_data, read_json
from enterprise_agent.rl.environment import Action, State, WorkflowEnv, available_actions, terminal
from enterprise_agent.rl.q_learning import TrainingConfig, greedy, train, update_q, portable_table, restore_table
from enterprise_agent.rl.baseline import rule_policy
from enterprise_agent.rl.cli import rollout, evaluate_policy


@pytest.fixture
def env():
    return WorkflowEnv.from_data(load_data(), read_json(ROOT / "data" / "mdp_model.json"))


def verified_state(env, **kwargs):
    return replace(env.reset(17), document_status="present", verified=True, **kwargs)


def test_seeded_replay(env):
    left = rollout(env, rule_policy, 23, True)
    right = rollout(env, rule_policy, 23, True)
    assert left == right


def test_entire_reachable_kernel_valid_and_finite(env):
    start = env.reset(9)
    queue, seen = deque([start]), {start}
    while queue:
        state = queue.popleft()
        assert env.valid_state(state)
        if terminal(state):
            continue
        for action in Action:  # Include raw illegal attempts, not only masked actions.
            outcomes = env.transitions(state, action)
            assert sum(o.probability for o in outcomes) == pytest.approx(1)
            for outcome in outcomes:
                assert 0 <= outcome.probability <= 1
                assert env.valid_state(outcome.state)
                assert outcome.state.time_remaining == state.time_remaining - 1
                if outcome.state not in seen:
                    seen.add(outcome.state)
                    queue.append(outcome.state)
    assert len(seen) < 10000


def test_no_unauthorised_mutation_and_no_approval_bypass(env):
    state = verified_state(env, permission=False)
    env.state = state
    after, _, _, _, info = env.step(Action.EXECUTE_IT_TASK)
    assert info["blocked"] and info["unauthorised"] and not after.account_created
    assert replace(after, time_remaining=state.time_remaining) == state
    env.state = verified_state(env, approval_status="pending")
    after, _, _, _, info = env.step(Action.EXECUTE_IT_TASK)
    assert info["blocked"] and not after.account_created and after.approval_status == "pending"


def test_request_never_grants_approval_external_event_is_separate(env):
    env.state = verified_state(env, approval_status="pending")
    outcomes = env.transitions(env.state, Action.REQUEST_APPROVAL)
    assert all(o.state.approval_status == "pending" for o in outcomes)
    pending = outcomes[0].state
    external = env.transitions(pending, Action.WAIT_APPROVAL)
    assert {o.state.approval_status for o in external} == {"approved", "pending", "rejected"}
    assert all(o.info["event"].startswith("authorised_external_") for o in external)


def test_reward_farming_prevented(env):
    env.state = verified_state(env)
    after, reward, _, _, info = env.step(Action.VERIFY_RECORD)
    assert reward == -6 and info["invalid"] and after.verified
    assert after.time_remaining < env.model["horizon"]


def test_known_q_update_and_terminal_no_bootstrap(env):
    state = env.reset(1)
    successor = replace(state, document_status="present", time_remaining=9)
    table = {state.key(): {Action.SEARCH_RECORD.value: 2}, successor.key(): {Action.VERIFY_RECORD.value: 10}}
    assert update_q(table, state, Action.SEARCH_RECORD, 3, successor, False, 0.5, 0.9) == pytest.approx(7)
    # Even a huge successor value contributes nothing on termination or truncation.
    assert update_q(table, state, Action.SEARCH_RECORD, 3, successor, True, 1, 0.9) == 3


def test_episodes_bounded_and_terminal_step_rejected(env):
    for seed in range(40):
        result = rollout(env, rule_policy, seed)
        assert result["terminated"] or result["truncated"]
        assert result["episode_length"] <= env.model["horizon"]
    env.reset(1)
    env.step(Action.STOP)
    with pytest.raises(ValueError, match="terminal"):
        env.step(Action.SEARCH_RECORD)


def test_training_seeded_portable_evaluation_does_not_learn(env):
    config = TrainingConfig(episodes=60, seed=4)
    first, curves = train(env, config)
    second, curves2 = train(env, config)
    assert first == second and curves == curves2
    assert restore_table(portable_table(first)) == first
    snapshot = copy.deepcopy(first)
    metrics = evaluate_policy(env, lambda s: greedy(first, s), list(range(20)))
    assert first == snapshot and metrics["policy_violations"] == 0
    assert metrics["invalid_attempts"] == metrics["unauthorised_attempts"] == 0


def test_mask_identical_and_unsafe_actions_blocked(env):
    state = verified_state(env, permission=False)
    assert Action.EXECUTE_IT_TASK not in available_actions(state)
    assert rule_policy(state) == Action.ESCALATE
    assert greedy({}, state) in available_actions(state)


def test_rejected_approval_never_retry_into_approved(env):
    state = verified_state(env, approval_status="rejected")
    for action in Action:
        assert all(o.state.approval_status == "rejected" for o in env.transitions(state, action))


def test_bad_probability_and_config_rejected(env):
    model = copy.deepcopy(env.model)
    model["external_approval"]["approved"] = 0.9
    with pytest.raises(ValueError, match="sum to 1"):
        WorkflowEnv(model)
    with pytest.raises(ValueError):
        TrainingConfig(epsilon_start=0.2, epsilon_end=0.5)


def test_forged_fixture_approval_not_accepted(env):
    data = load_data()
    data["approvals"]["equipment"]["approver_id"] = "EMP-013"
    new = WorkflowEnv.from_data(data, env.model)
    assert new.reset(1).approval_status == "pending"


def test_insufficient_budget_blocks_even_with_permission_and_approval(env):
    poor = WorkflowEnv.from_data(load_data(scenario="insufficient_budget"), env.model)
    state = replace(poor.reset(1), document_status="present", verified=True)
    assert state.permission and state.approval_status == "approved" and not state.budget_available
    assert Action.EXECUTE_IT_TASK not in available_actions(state)
    poor.state = state
    after, _, _, _, info = poor.step(Action.EXECUTE_IT_TASK)
    assert not after.account_created and info["blocked"]


def test_pointless_verification_has_no_bonus(env):
    state = replace(env.reset(1), document_status="present", permission=False)
    assert all(o.reward < 0 for o in env.transitions(state, Action.VERIFY_RECORD))


def test_exact_optimum_bounds_both_policies(env):
    from enterprise_agent.rl.value_iteration import optimal_policy
    seeds = list(range(300))
    best = evaluate_policy(env, optimal_policy(env), seeds)
    rules = evaluate_policy(env, rule_policy, seeds)
    assert best["policy_violations"] == 0
    # The optimum maximises expected return; on a finite sample allow a small margin.
    assert best["cumulative_reward"] >= rules["cumulative_reward"] - 1.0


def test_learning_adapts_where_fixed_rules_do_not():
    from enterprise_agent.rl.value_iteration import optimal_policy
    model = read_json(ROOT / "data" / "mdp_model.json")
    model["search_success"] = 0.1
    shifted = WorkflowEnv.from_data(load_data(), model, distribution=True)
    table, _ = train(shifted, TrainingConfig(episodes=20000, seed=3))
    seeds = list(range(200000, 200300))
    learned = evaluate_policy(shifted, lambda s: greedy(table, s), seeds)
    rules = evaluate_policy(shifted, rule_policy, seeds)
    best = evaluate_policy(shifted, optimal_policy(shifted), seeds)
    assert learned["cumulative_reward"] > rules["cumulative_reward"] + 10
    assert learned["cumulative_reward"] == pytest.approx(best["cumulative_reward"], abs=3)
