# Forward STRIPS planning

Run `python demos/demo_planning.py` and `python experiments/evaluate_planning.py`.
State is an immutable frozenset of propositions. Each action declares positive
preconditions, add/delete effects, nonnegative cost, actor, required permission,
optional approval and exclusive resources. Invalid effects/costs are rejected.
Permission/approval propositions come from external policy and fixtures and cannot
be added or deleted by any action. Applicability combines positive preconditions
with actor-specific permission and external approval requirements.

Normal actions verify HR, check budget, assign desk, create an administrative
record, provision via primary or fallback IT route, request approval, and issue
equipment. The primary route costs 1, fallback 3; therefore the planner uses an
explicit heap-based **uniform-cost search**, not a cost-optimality claim for BFS.
State best-cost tracking and strict improvement suppress repeated states and
zero-cost loops. Parents reconstruct ordered actions. The independent replay
verifier rechecks requirements and effects and asserts final goal satisfaction.
Results include all intermediate states and precondition checks.

`request_finance_approval` adds only `approval_requested`. It cannot add
`budget_approved` or `approval:equipment`. Pending, rejected, missing or incorrectly
attributed approvals make procurement unreachable and return BLOCKED, with no
illegal plan. The Director in the fixture is the required approver; Finance routes
the process. Removing actor permissions or both provisioning routes gives NO_PLAN.

The normal plan is six actions/cost 6. When the primary route is unavailable it
uses six actions/cost 8. Replanning first simulates a valid prefix, observes a
primary execution failure, removes `primary_route`/account success, adds the
failure observation, and searches again from that changed state. The recomputed
plan uses the already-authorised fallback; replay verifies it from the **changed**
world, not the original start. The original plan does not incorrectly claim a
failed IT action completed.

Parallel layers require every selected action applicable at the layer start,
no delete/precondition or effect conflicts, and disjoint exclusive resources.
They are conservative; a topological order alone is not the planner. After HR,
Finance, desk assignment, an independent admin actor and primary IT can share a
layer. Actions sharing an employee/resource cannot. These are logical unit-step
layers, not a calendar schedule: durations, staff availability windows, deadline
feasibility and assignment optimisation belong to the separate CSP demonstration.

Six supplied evaluation scenarios yield two SOLVED, three correctly BLOCKED and
one correctly NO_PLAN. Thus raw planning success is 2/6 (many fixtures are designed
impossible), and expected-status accuracy is 6/6. Normal search expands 38 states;
failure route also expands 38. `results/planning_metrics.json` contains exact
lengths, costs, expansions, runtime, replay traces and replanning outcome.

For P propositions the state space is at most 2^P. UCS can require exponential
space/time, scanning actions per state and maintaining a heap. This small
propositional model lacks uncertainty, negative preconditions and temporal actions.
No planner library is used. Reference: classical planning and uniform-cost search,
Russell & Norvig.

## In the integrated system

The integrated coordinator does not use `onboarding_problem`; it builds actions from the CSP
allocation (`integration.bind_plan`). Each task becomes an action bound to its assigned actor,
with that actor as an exclusive resource. Only the requested subtasks appear. The IT routing
task has primary (cost 1) and fallback (cost 3) variants. A final "Prepare final report" action
by Management requires every task to be done, so the goal includes the report.

An approved key is an initial fact. A pending key (allowed by the CSP as a condition) is not:
its task is planned without an approval precondition, and the authority check moves to
execution, where the MDP policy must observe an approved external decision before the effect
commits. The plan is executed in CSP finish-slot order and replayed against preconditions
before execution.

Replanning happens in three situations: a primary route failure during execution (search
again from the observed state), a staff member becoming unavailable before execution, and a
tighter deadline before execution (the last two re-run the CSP first). In the
`deadline_change` scenario T-ADM-02 must finish by slot 2, which moves it from slot 3 to slot 1.
