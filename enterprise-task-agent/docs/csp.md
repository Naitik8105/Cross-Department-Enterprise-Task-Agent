# Constraint satisfaction

Run `python demos/demo_csp.py` and `python experiments/evaluate_csp.py`.
The problem assigns one joint value `(employee_id, start_slot)` per task, equivalent
to the employee/start pair of variables. Domain construction enforces eligible
role, explicit employee permission **and** normative role permission, every occupied
availability slot, nonnegative start and exclusive-end deadline.

Binary consistency checks employee non-overlap and both directions of predecessor
relations, including when successors are assigned before predecessors. Total fixed
cost must fit the budget. Mandatory approval is checked before search against
external status, provenance, named actor and required role. A missing task approval
key cannot bypass the normative policy mapping. No approval value is assigned by
the solver. Cycles of positive-duration tasks are immediately UNSAT.

Plain backtracking takes input variable order and employee/start domain order.
The improved version chooses Minimum Remaining Values with input-order ties, then
forward checks every remaining domain against the newly assigned value. It is not
arc consistency and can still be exponential. Search returns a complete solution
or none; unsuccessful partial allocations are never labelled solutions. The
independent full verifier reconstructs all occupied intervals and checks each
constraint directly without calling solver pruning. Its checks are also tested
against deliberately corrupted assignments.

Statuses distinguish SAT, UNSAT, and BLOCKED_BY_EXTERNAL_APPROVAL. Reported reasons
are observed blockers/search exhaustion, **not** minimal unsatisfiable cores. Both
solvers find the normal seven-task assignment; unavailable IT, time competition,
insufficient budget, impossible deadlines, and cyclic dependencies are UNSAT.
Pending/rejected/forged approvals are blocked even when every scheduling variable
would otherwise have a value. Empty task sets are a valid empty assignment.

Measured comparison (deterministic node counts in the checked-in run):

| Instance | Status | Plain nodes / backtracks | MRV+FC nodes / backtracks |
|---|---|---:|---:|
| Normal 7 tasks | SAT | 19 / 0 | 7 / 0 |
| Competition 3 | UNSAT | 10 / 5 | 4 / 3 |
| Competition 4 | UNSAT | 48 / 16 | 15 / 10 |
| Competition 5 | UNSAT | 260 / 65 | 64 / 41 |
| Competition 6 | UNSAT | 1630 / 326 | 325 / 206 |

Competition n has n one-slot tasks, one employee, and n-1 slots: an actual
pigeonhole conflict. A node is an attempted domain value; a backtrack is an exhausted
recursive variable frame. Pre-search failures have zero nodes. Forward checking
reduces attempted nodes here, but its Python filtering overhead makes it slower
on several of these tiny instances; see measured seconds in `results/csp_metrics.csv`.
No timing-based tests or universal speedup claim are made.

Worst-case enumeration is O(d^n) for n tasks and largest joint domain d, with
additional checking/filtering overhead; domains and copied pruning dictionaries
consume space. Fixed costs, integer slots, one staff member per task and no
preemption are modelling limitations. `csp_assignments.json` contains full solutions
and explanations; `csp_metrics.json`/CSV hold comparisons. Reference: Russell &
Norvig, CSP/backtracking, MRV and forward checking.

## Pending approvals in the integrated system

`solve(problem, improved, allow_pending=True)` treats a pending approval as a **condition**
when it is routed to the required approver role with external provenance: the schedule is
built and `SolveResult.conditions` lists what must be obtained before the protected task runs.
Rejected, missing or misrouted approvals still block. `validate_solution(..., allow_pending=True)`
applies the same rule. The standalone demos and experiments keep the default strict behaviour,
where any non-approved key blocks.
