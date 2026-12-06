# Reasoning under uncertainty

Run `python demos/demo_uncertainty.py` and `python experiments/evaluate_uncertainty.py`.
This module assesses a categorical joining-slot claim, independently of scheduling,
planning and permissions. `ACCEPT_EVIDENCE` means a supported factual candidate,
never an instruction to execute a task or disclose data.

For hypotheses h with explicit priors summing to one:
`P(h | evidence) ∝ P(h) × product_origin P(report_origin | h)`.
For K categories, a source with reliability r reports the true value with
probability r; each other value has probability `(1-r)/(K-1)`. Source assumptions:
official 0.97, ticket 0.85, email 0.70. These are invented, not measured source
statistics. The fixed as-of date is 2026-10-23. Freshness is
`r = 1/K + (r_base - 1/K) * 0.5 ** (age_days/180)`; future dates have age zero.
Task times remain working slots, completely separate from freshness dates.

Evidence from distinct origin IDs is assumed conditionally independent. A group
of consistent copies contributes once using its least reliable member, so copying
cannot refresh or strengthen evidence. Contradictory values within one origin
discard that origin and force verification even if others are strong. Distinct
origin IDs do not guarantee real independence; faulty lineage can still miscalibrate.
Unknown sources/values, missing origins, bad dates and invalid priors are errors.

The algorithm accumulates log probabilities and normalises after subtracting the
maximum log weight, avoiding underflow for long evidence lists. Zero-prior
hypotheses stay at zero. Deterministic lexical ties pick a displayed candidate,
but equal/conflicting evidence below threshold requests verification. Missing
evidence preserves priors and requests verification even if a prior is large.
The default acceptance threshold is 0.90 and can be supplied to `infer`.

A numeric test uses two independent reliability-0.8 reports and equal priors:
`P(a|a,a) = .8²/(.8²+.2²) = .94117647`. One hundred copied reports from the same
origin still yield 0.8. Two equal-strength opposite reports yield 0.5. A 180-day-old
0.8 source decays to 0.65. Demo traces contain priors, per-origin likelihoods,
posteriors, conflicts and verification reasons. Runtime is O(K × E) plus sorting
origin groups, space O(K + E).

Evaluation generates 240 seeded synthetic cases (seed 23) from the declared error
model, with 0–3 independent origins, stale/fresh records and occasional copies.
Truth lives in a separate `held_out_labels` array and is supplied only after all
calls to inference. `results/uncertainty_dataset.json` preserves the input/label
separation. The checked-in run accepts 75 cases: accepted accuracy 0.96,
verification rate 0.6875, multicategory Brier score 0.313607 over **all** cases.
Brier is the sum of squared category errors (binary range [0,2]), not the
single-positive-category convention. There is no real-world calibration claim:
generating and evaluating against one synthetic source model favours that model.
Reference: Bayes' rule and discrete probabilistic reasoning, Russell & Norvig.

## In the integrated system: obtaining more evidence

The HR agent first assesses the document repository (stage 1). If the posterior is below the
threshold it consults a second, independently maintained source, the HR system of record
(`data/hr_system.json`, readable by HR roles only), and re-runs inference over both stages.
Only if that source is unavailable or the posterior is still too low does the manager route the
case to a reviewer found by directory search.

| Scenario | Stage 1 (documents) | Stage 2 (HR system) | Outcome |
|---|---|---|---|
| normal | official record + consistent old email, accepted | not needed | proceed |
| conflicting_records | recent official slot 2 vs stale email slot 4: 0.962, accepted with conflict | not needed | proceed; IT re-verifies |
| outdated_records | stale official record and stale email: below threshold | current record: 0.974 | proceed |
| missing_records | no records: 0.5 | no entry | reviewer |

For account recovery the IT agent assesses the ticket; there is no second source, so a
conflicting counter-report or a missing ticket goes to a reviewer, and a ticket that does not
describe an account-access problem (for example a VPN fault) is routed to a reviewer instead of
being recovered.
