# Team contributions

**Cross-Department Enterprise Task Agent: Artificial Intelligence course project, IIT Bhubaneswar, Group 2**

| Member | Area(s) |
|---|---|
| Avirat Joshi | 23CS01073 |
| Siddarth Kadambari | 23CS01027 |
| Naitik Kotadiya | 23CS01034 |
| Vishwas Dabhi | 23CS01015 |
| Meysakthivelan T | 22CS02014 |
| Saksham Garg | 23CS01060 |
| Aneesh Gupta | 23CS01004 |
| Adarsh Chandra | 23CS01001 |

---

## Search: Avirat Joshi, Siddarth Kadambari

* BFS and DFS over the organisational graph (reporting lines plus policy links), used to find the HR manager or a reviewer.
* Keyword-overlap and TF-IDF cosine document retrieval. Documents a role may not read are filtered out **before** ranking.
* Indexing of the EnterpriseBench service tickets for the IT agent, and the role-filtered search in the web app's *Records & directory* tab.
* Evaluation on 10 labelled queries: TF-IDF P@3 .467 / R@3 1.00 vs keyword .433 / .95, with zero access leaks.

Files: `src/enterprise_agent/search/`, `demos/demo_search.py`, `experiments/evaluate_search.py`, `tests/test_search.py`, `data/search_queries.json`, `docs/search.md`

## Constraint satisfaction: Naitik Kotadiya, Vishwas Dabhi

* CSP formulation. Variables: tasks. Domains: (employee, start slot). Constraints: eligible role, required permission, availability, no overlap, precedence, deadlines, budget and approval routing.
* Plain backtracking vs. MRV + forward checking (7 vs 19 value attempts on the normal case), plus an independent solution checker.
* Infeasible and blocked cases (`UNSAT`, `BLOCKED_BY_EXTERNAL_APPROVAL`) with explanations. A pending, correctly routed approval is scheduled as a *condition*.
* Re-solving the schedule after a staff or deadline change.

Files: `src/enterprise_agent/csp/`, `demos/demo_csp.py`, `experiments/evaluate_csp.py`, `tests/test_csp.py`, `docs/csp.md`

## Reasoning under uncertainty: Meysakthivelan T

* Categorical Bayesian assessment of record values, with source reliability, freshness decay and grouping of copies by origin.
* Accept / verify decision at a confidence threshold. Staged evidence: low confidence → HR system of record → human reviewer. Conflicts make IT re-verify.
* Evaluation on 240 synthetic cases (75 accepted, 96 % of them correct).

Files: `src/enterprise_agent/uncertainty/`, `demos/demo_uncertainty.py`, `experiments/evaluate_uncertainty.py`, `tests/test_uncertainty.py`, `data/evidence_model.json`, `data/hr_system.json`, `docs/uncertainty.md`

## Planning and dataset: Saksham Garg

* STRIPS model (actions, preconditions, effects, costs) bound to the CSP's staff. Uniform-cost search, replay verifier, and replanning after route failures and staff or deadline updates.
* Fictional organisation: 17 employees, 22 documents, 7 onboarding tasks, roles, policies, approvals, and the deterministic generator.
* The 12 scenario fixtures (missing, outdated or conflicting records, unavailable staff, approvals, deadlines, budget, workflow failure and more), the data dictionary, and integration of the EnterpriseBench ticket data for the account-recovery workflow.

Files: `src/enterprise_agent/planning/`, `data/`, `tools/generate_data.py`, `demos/demo_planning.py`, `experiments/evaluate_planning.py`, `tests/test_planning.py`, `docs/planning.md`, `docs/data_dictionary.md`

## Reinforcement learning: Aneesh Gupta, Adarsh Chandra

* MDP for the protected IT operation: states, the actions search / verify / request / wait / execute / escalate / stop, transition probabilities, rewards and a hard action mask.
* Tabular ε-greedy Q-learning (40,000 episodes) vs. a rule baseline vs. the exact value-iteration optimum. Return 55.45 / 56.20 / 56.45; under unreliable search 23.28 / −8.65 / 23.28.
* The Q-policy running at the protected IT step of the integrated system, and the 50-seed policy comparison.

Files: `src/enterprise_agent/rl/`, `demos/demo_rl.py`, `experiments/evaluate_rl.py`, `tests/test_rl.py`, `data/mdp_model.json`, `results/rl_*`, `docs/rl.md`

## Generative AI: Avirat Joshi, Siddarth Kadambari, Naitik Kotadiya

* Multi-agent layer: a manager agent plus HR, Finance, Administration and IT agents, each with a tool allow-list, reader role, permission checks and need-to-know messages. The manager interprets, authorises, schedules, plans, dispatches, replans and reports.
* Request interpretation: free text → workflow, subject, optional items and subtasks, with clarification instead of guessing (20 / 24 held-out phrasings correct).
* Language-model backends: local SmolLM2-135M (int8 ONNX) with constrained decoding over verified facts, an optional hosted backend, and the grounding check.

Files: `src/enterprise_agent/agents.py`, `src/enterprise_agent/request.py`, `src/enterprise_agent/llm.py`, `tools/fetch_model.py`, `data/request_eval.json`, `tests/test_agents.py`, `docs/genai.md`

## Shared by the whole team

Integration of the modules (`integration.py`, `workflow.py`), the local web app (`app.py`, `ui/`), integrated evaluation and validation (`experiments/evaluate_integrated.py`, `tools/validate_repository.py`, `tests/test_integrated.py`, `tests/test_integrity.py`), the final report, the README and the demo video.
