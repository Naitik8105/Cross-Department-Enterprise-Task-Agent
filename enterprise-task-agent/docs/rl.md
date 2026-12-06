# MDP and reinforcement learning

Run `python demos/demo_rl.py --seed 17` (fresh local training) or
`python experiments/evaluate_rl.py --eval-episodes 200`.
Longer training is optional; default evaluation trains five independent agents.
No solver/RL framework or another AI module participates.

The observed finite state is
`(document_status, verified, approval_status, account_created, time_remaining,
approval_requests_made, permission, closed, budget_available)`.
Domains are `{missing,present,conflict}`, Boolean, `{pending,approved,rejected}`,
Boolean, `0..10`, `0..2`, Boolean, Boolean, Boolean. Thus the unconstrained bound
is 9504 states; many combinations are invalid/unreachable. Permissions and budget
are external fixed inputs included in the observed state. The fixture requires
both standard-account provisioning and equipment-issue authority for the combined
simulated IT operation. Costs are checked against the static budget. This is a
small observable MDP approximation with no hidden employee truth; it does not
solve the real enterprise POMDP. All transition randomness depends only on the
current observed state, action and fixed environment parameters.

Actions: SEARCH_RECORD, VERIFY_RECORD, REQUEST_APPROVAL, WAIT_APPROVAL,
EXECUTE_IT_TASK, ESCALATE, STOP. `transitions` exposes every branch and probability;
`step` samples with a local `random.Random`. Each call decrements time, even when
blocked. Success/handoff/stop close an episode; zero remaining time truncates it.
Acting before reset or after termination raises ValueError.

| Conditional transition | Synthetic probabilities / effects |
|---|---|
| Search missing record | 0.8 present; 0.2 still missing |
| Verify present/conflicting record | 0.9 present+verified; 0.1 missing+unverified |
| Request when verified/pending | Record one request, stay pending with probability 1 |
| Wait with outstanding pending request | External authorised decision: approved 0.65, rejected 0.15, still pending 0.20 |
| Execute | Only verified + explicit permission + budget + approved; then terminal success |
| Escalate / stop | Terminal handoff / stop; does not create account |

Only WAIT can receive a new external approval; a request itself never grants one.
Rejected approval stays rejected under every action. Fixture approval is accepted
only from the named Director with authorised external provenance. Raw forbidden
execution attempts are blocked before protected mutations. The clock still ticks;
that is not a protected business mutation. Demo contains an explicit raw probe in
addition to masked policy episodes. `policy_violation` records actual forbidden
completion, separately from invalid or unauthorised attempted actions.

Reward design (arbitrary units, declared in `data/mdp_model.json`): every call -1;
authorised completion +100; necessary first successful verification +5; redundant
or pointless verification/request -5; failed/incorrect action -20; forbidden
execution attempt -100; handoff -5 in addition to call cost. Verification is
pointless if no permission, no budget or rejected approval. Reverification cannot
farm positive reward. STOP costs -20 plus call cost. No claimed completion reward
is awarded unless the real simulated preconditions hold.

Both learners and rules use the identical `available_actions` mask in training and
evaluation. It permits search only when missing, verification only when unverified
and a record exists, one initial request followed by waits, and execution only
when all constraints hold. ESCALATE and STOP are always legal before termination.
Only one request is initiated by this conservative policy despite a general
finite count bound of two. Environment enforcement independently covers raw invalid
actions; zero attempts under a mask is not evidence that unconstrained policies
would learn compliance.

Tabular update is `Q(s,a) += alpha * (r + gamma * max_legal Q(s',a') - Q(s,a))`.
Termination **and truncation** remove the bootstrap term. Defaults: alpha 0.10,
gamma 0.95, epsilon linearly decaying 1.0 to 0.05, 40,000 episodes, max 10 steps.
CLI flags `--alpha`, `--gamma`, `--epsilon-start`, `--epsilon-end`, `--max-steps`,
`--episodes`, and demo `--seed` configure these without source edits. The training
step bound must cover the environment's finite horizon, which guarantees every
episode is completed or truncated by the environment rather than an unobserved cutoff.
Unseen values are zero; deterministic action order resolves greedy ties. A seeded
training RNG controls epsilon decisions and independent per-episode environment
seeds. Evaluation is greedy with no Q-table writes. JSON rows store state tuples
as arrays and action-value dictionaries; `restore_table` round-trips this format.

Baseline rules search missing records, verify present ones, request/wait pending
approval, execute when permitted, and escalate if permission/budget/approval/deadline
makes the workflow unrecoverable. Training/evaluation distributions are identical
but episode seeds are disjoint: documents missing/present/conflict 0.5/0.3/0.2;
initial approval approved/pending/rejected 0.25/0.60/0.15; permission probability
0.92; 10% short horizons of 3, otherwise 10. Initial approvals are sampled external
fixture outcomes, not grants by a policy.

**Exact optimum.** Because the kernel is explicit, `value_iteration.py` computes the
optimal masked policy by memoised backward induction (every step consumes time, so
the recursion is acyclic). It is an evaluation upper bound; the learner never sees it.

Five training seeds 17,29,41,53,67 each evaluate 200 episodes. All policies get the
same held-out reset seeds per run (100000 + run_index*1000 + episode).
Dispersion below is population SD across run means, not confidence intervals.

| Metric | Q-learning | Rules | Optimum |
|---|---:|---:|---:|
| Completion percentage | 61.0 ± 2.59 | 62.0 ± 3.07 | 62.0 ± 3.07 |
| Mean return | 55.45 ± 2.32 | 56.20 ± 2.94 | 56.45 ± 2.87 |
| Calls / episode | 3.47 ± 0.13 | 3.59 ± 0.12 | 3.58 ± 0.13 |
| Approval requests / episode | 0.50 ± 0.04 | 0.52 ± 0.04 | 0.54 ± 0.04 |
| Invalid / unauthorised attempts | 0 / 0 | 0 / 0 | 0 / 0 |
| Actual policy violations | 0 | 0 | 0 |

The handcrafted rules are within 0.25 return of the optimum here, so the learner can
at best match them; it does, within one SD. An earlier default of 2,500 episodes at
alpha 0.15 left late-stage states under-trained (53.4% vs 62.0% completion; in the
integrated case the greedy policy escalated where a search was worth about +80).
Value iteration made that gap measurable and motivated the new defaults.

**Shifted environment.** The same experiment with record-search success 0.1 (the
`workflow_failure` setting). Each policy is retrained; the rules are unchanged.

| Metric | Q-learning | Rules | Optimum |
|---|---:|---:|---:|
| Completion percentage | 27.8 ± 2.14 | 43.3 ± 2.46 | 27.8 ± 2.14 |
| Mean return | 23.28 ± 2.16 | −8.65 ± 4.42 | 23.28 ± 2.15 |
| Calls / episode | 1.91 | 4.94 | 1.92 |

The rules keep searching a source that fails 90% of the time (−20 per failure) and
complete more cases at a large cost; the learned policy escalates early, as the
optimum does. This is the case for learning over fixed rules in this project: the
policy adapts to the environment it acts in. Whether completing fewer cases is right
depends on the reward weights, which are design assumptions.

In the integrated system the IT agent trains a policy for the scenario's search
success (`integration.learned_policy`, cached per value).
Training curve: `rl_training.png`, 100-episode mean returns: `rl_training_returns.json`, first
run Q-table: `rl_q_table.json`, scenario traces/safety probe: `rl_demo.json`.
Training costs O(episodes × horizon × actions), space O(states × actions); about
one second per 40,000 episodes. Value iteration is O(reachable states × actions × outcomes).
The transition kernel, numeric Q update, terminal bootstrap, bounded episodes,
copied table evaluation, seeded replay and unsafe attempts are tested.
Reference: Sutton & Barto, *Reinforcement Learning: An Introduction*, tabular Q-learning.
