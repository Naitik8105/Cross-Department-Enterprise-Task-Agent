# Integrated case execution

```text
Free-text request + requester role
    → Manager: interpret request (grounded parser; optional Claude, checked) → subtasks
    → Manager: is the requester's role allowed to open this case?          → ACCESS_DENIED
    → HR / IT agent: role-filtered retrieval → Bayesian assessment
         → not confident? HR consults the HR system of record and re-assesses
         → still not confident? BFS finds the reviewer                    → NEEDS_VERIFICATION
    → Finance agent: approval register + budget
    → Manager: CSP schedule (pending approvals become conditions) + independent checker
    → Manager: staff-bound STRIPS plan ending in "Prepare final report", replay verifier
    → Manager dispatches each action to the owning department agent
         → protected IT step: MDP policy verifies, requests and waits for approval, executes or escalates
         → failures and pre-execution updates trigger CSP/planner replanning
    → department messages (need-to-know) → Management report and case ledger
```

| File | Role |
|---|---|
| `request.py` | Request → workflow, subject, optional items, subtasks; clarification when unclear |
| `agents.py` | Department agents, manager agent, `run_case` |
| `integration.py` | Glue: evidence stages, recovery tasks, plan binding, MDP execution, cached Q-policies |
| `llm.py` | Local constrained model, optional Claude backend, grounding check |
| `workflow.py` | Public API used by the app, experiments and tests |
| `search`, `csp`, `uncertainty`, `planning`, `rl` | The five algorithm packages; none imports another |

Each run loads fresh fixtures. The algorithm packages keep independently testable interfaces
(`tests/test_integrity.py` checks they do not import each other). The HTTP handler in `app.py`
serves the UI and read/simulation endpoints on loopback only.

**Evidence.** The owning department retrieves with its own reader role. Bayes consumes
observations from permitted records. If the posterior is below threshold, HR first obtains more
evidence from the HR system of record; only if that is unavailable or still insufficient does the
case go to a reviewer found by directory search.

**Approvals.** Finance supplies only the approval entries the case needs. The CSP rejects
rejected or misrouted approvals. A pending approval routed to the right role is a condition, not
a blocker: the schedule is built, and the protected task is planned without an approval fact.
At execution the IT agent's MDP policy requests the approval and waits; the external director
decision is sampled from the MDP model (seeded) or chosen in the UI. Only an approved decision
lets the protected effect commit. Tasks already completed stay completed; the report lists the
rest as not completed.

**Planning and replanning.** Each action binds the CSP's actor and an exclusive resource.
Preconditions encode completed predecessors, permissions, approval keys and route availability.
Uniform-cost search picks a route; the verifier replays actions in scheduled finish order. After a
primary-route failure the planner searches again from the observed state. A staff or deadline
update that arrives before execution re-runs the CSP and the planner.

**Protected IT step.** The IT agent gives the MDP the assigned actor's permission, the budget
status, the approval status, and the record status: `conflict` if the Bayesian step saw
contradictory sources (IT must re-verify), otherwise `present`. The Q-policy is trained for the
environment it acts in (for example, unreliable search in `workflow_failure`).

**Report.** `report` lists the request, interpreter, requester role, subtasks, completed and
not-completed tasks, evidence sources and decision, conditions, the approval decision, replans,
and counts of tool calls and messages. The ledger (`events`, `tool_calls`, `messages`,
`progress`) is the authoritative record.
