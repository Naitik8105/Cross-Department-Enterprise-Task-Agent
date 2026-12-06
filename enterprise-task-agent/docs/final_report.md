# Cross-department enterprise task agent

## Problem and scope

An operations coordinator needs a defensible answer to a request such as "onboard EMP-017 with a laptop and a desk" or "restore access for service ticket 900." The input is a free-text request plus the requester's role. The output is a simulated execution ledger showing how the request was read, which subtasks it needs, the evidence, who did the work, when each task finished, dependencies, approvals, failures, departmental messages and a final report. Thirteen scenarios inject missing, conflicting or outdated records, restricted requesters, pending or rejected approvals, unavailable staff, impossible deadlines, budget shortfalls, route failures, and staff or deadline updates that arrive after scheduling.

## Architecture and module decisions

| Component | Input and decision | Output used downstream |
|---|---|---|
| Request interpretation (GenAI + rules) | A grounded parser reads the workflow, subject and optional items. With the optional Claude backend the model proposes and the parser checks. Unclear requests are returned for clarification. | Workflow, subject, subtask list |
| Department agents (GenAI) | HR, Finance, Administration and IT agents each have a tool allow-list, a reader role for their knowledge sources, and permission checks. The manager agent coordinates. | Tool-call log, need-to-know messages, progress, final report |
| Search | Role-filtered TF-IDF over documents or published ticket issues, run by the owning agent. BFS locates a reviewer. The explorer also offers keyword ranking and DFS. | Permitted evidence with source IDs and reviewer path |
| Uncertainty | Group reports by origin, apply source reliability and freshness, normalise categorical posteriors. If confidence is too low, consult the HR system of record before asking a person. | Accept, or route to a reviewer; conflicts make IT re-verify |
| CSP | Assign each task a permitted employee and legal interval under availability, precedence, budget and approval constraints. Pending approvals become conditions. Plain backtracking vs MRV with forward checking. | Independently checked actor and time assignments |
| Planning | Bind actors and permissions to STRIPS actions, ending with "Prepare final report". Uniform-cost search can choose the more expensive fallback. Replay against preconditions. Replan after failures and updates. | Ordered actions, route choices |
| MDP / RL | At the protected IT step the policy verifies the record, requests and waits for approval, executes or escalates. Tabular Q-learning trained on the environment it acts in; deterministic rules as baseline; exact value iteration as an upper bound. | The protected effect commits only on successful execution |

Language models never authorise anything. The local SmolLM2-135M model writes messages by choosing among verified fact sentences (constrained decoding). The optional Claude backend writes free text that is used only if every identifier and number in it is in the facts. Measurements that led to this design are in [the GenAI document](genai.md). [Base model](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [Pinned ONNX distribution](https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/tree/b8a5c0f183b78c55955a5364f610c36668b5e681)

## Research adaptation

Vishwakarma et al. (EnterpriseBench) motivate agents that retrieve fragmented records and work within hierarchical permissions. We adopt their published IT incident records as the IT agent's knowledge source and as the subject of the account-recovery workflow; any of the 163 tickets can be named in a request, and tickets that do not describe an account-access problem (for example, the 100 VPN tickets) are routed to a reviewer rather than "recovered". Each ticket's Issue field supplies evidence; its published Resolution is withheld. For historical replay, freshness is evaluated at the ticket date, with an assumed single-report reliability of .85 and threshold .80.

What we changed: EnterpriseBench evaluates an LLM agent that decides and acts. Here the decisions are made by explicit algorithms (CSP, planner, Bayes, MDP) and the language model only interprets and narrates, with every output checked. τ-bench motivates policy-following tool execution and repeated-run consistency; we enforce policy with an action mask and per-agent tool allow-lists, and report results over 50 seeds. WorkArena++ motivates compositional, dependent knowledge-work tasks; our subtasks, dependencies and approvals are scheduled and planned rather than left to the model. Only the EnterpriseBench service data are used. [EnterpriseBench paper](https://aclanthology.org/2025.emnlp-main.466/) · [Dataset provenance](../data/enterprisebench/README.md) · [WorkArena++](https://arxiv.org/abs/2407.05291) · [τ-bench](https://arxiv.org/abs/2406.12045)

## Execution and recovery

Normal onboarding schedules seven tasks across the four departments; a request that declines equipment or a desk schedules fewer, and a request without equipment needs no approval at all. Recovery uses three tasks and its own recovery approval key.

* **Outdated records.** When the joining record is stale, the Bayesian posterior falls below threshold; HR consults the HR system of record and the combined evidence is accepted (0.974).
* **Conflicting records.** A recent official record outweighs a stale email (0.962). The conflict is recorded and IT must re-verify the record before the protected step.
* **Pending approval.** The schedule is built with a condition. At the protected step the policy requests approval and waits; the director's response is sampled (approve 0.65, reject 0.15, still pending 0.20) or chosen in the UI. Rejection stops the case after the tasks already done.
* **Route failure.** The coordinator removes the failed route, keeps completed effects, searches from the changed state and replays the fallback.
* **Staff or deadline update.** Arrives after planning and before the first action. Re-solving finds other staff, or moves work earlier (the administrative record moves from slot 3 to slot 1 to meet a deadline of 2).
* **Restricted requester.** An EMPLOYEE may not open either case type; the manager refuses before any record is read.

## Evaluation

Integrated runs ([results](../results/integrated_metrics.json)): 2 workflows × 13 scenarios × 2 policies at seed 7, skipping two scenario-workflow pairs that cannot apply (recovery has no cost and does not use HR records), give 48 runs: 20 completed, 10 infeasible, 8 blocked on approval, 6 needing verification, 4 access denied. At seed 7 both policies reach the same status in every pair. Over 50 seeds:

| Scenario | Policy | Completed | IT tool calls | IT reward |
|---|---|---:|---:|---:|
| normal | Q-learning / rules | 100% / 100% | 2.26 / 2.26 | 99.5 / 99.5 |
| approval_pending | Q-learning / rules | 78% / 78% | 4.52 / 4.52 | 74.2 / 74.2 |
| workflow_failure (search success 0.1) | Q-learning / rules | 90% / 96% | 2.00 / 2.50 | 90.0 / 88.9 |

In `workflow_failure` the learned policy escalates after a failed verification instead of searching a source that usually fails: fewer completions, fewer calls, higher expected reward. Whether that trade is right depends on the reward weights, which are design assumptions.

RL module experiment ([rl.md](rl.md)): with 40,000 training episodes Q-learning reaches 61.0% completion and return 55.45 ± 2.32, against 62.0% / 56.20 for the rules and 62.0% / 56.45 for the exact optimum. The rules are close to optimal on this MDP, so the learner can at best match them. When record search is made unreliable, the retrained Q-policy matches the optimum (23.28) while the unchanged rules score −8.65. An earlier 2,500-episode setting under-trained late states and lost to the rules (53.4% vs 62.0%); that result motivated the change.

Request interpretation: the grounded parser reads 20 of 24 held-out phrasings correctly ([genai.md](genai.md)).

## Limits and contributions

This is a local single-operator simulation. It does not authenticate employees, provision real accounts or persist cases. Two workflows and two optional items are supported, and the parser is keyword-based. The local language model only selects fact sentences. Working slots describe staff allocation; tool steps inside the IT operation have their own horizon. Source reliabilities, reward values and enterprise policies are assumptions, and Bayesian and RL evaluations use data generated from those same assumptions. Each run is isolated, so concurrent cases do not reserve staff across cases.

See the [team responsibility map](contributions.md). It still lists placeholders: the team must record who did what before submission. Setup and commands are in the [README](../README.md).
