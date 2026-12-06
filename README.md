# Cross-Department Enterprise Task Agent

**Artificial Intelligence course project · IIT Bhubaneswar · Group 2**

A local multi-agent system that carries out cross-department requests: **employee onboarding** and **IT account recovery**. You type a request in plain English. A **manager agent** reads it and splits it into subtasks. Then **HR, Finance, Administration and IT agents** gather evidence and act, each with only its own tools and permissions. Every decision is made or checked by five AI modules: **search, constraint satisfaction, planning, Bayesian reasoning and reinforcement learning**. A **generative-AI multi-agent layer** sits on top of them. The result is a full case ledger and a final report saying what was completed, what was blocked and why, and what needs a human.

> 🎬 **Demo video:** _add link here_ (file: `Group2_Enterprise_Agent_demo.mp4`) · 📄 **Final report:** [docs/final_report.md](docs/final_report.md) · 👥 **Contributions:** [section 13](#13-team-and-contributions)

---

## Contents

1. [Problem](#1-problem) · 2. [System overview](#2-system-overview) · 3. [The AI modules](#3-the-ai-modules) · 4. [Repository structure](#4-repository-structure) · 5. [Requirements](#5-requirements) · 6. [Installation](#6-installation) · 7. [Running](#7-running) · 8. [Sample inputs and outputs](#8-sample-inputs-and-outputs) · 9. [Data and model](#9-data-and-model) · 10. [Results](#10-results) · 11. [Research inspiration](#11-research-inspiration) · 12. [Limitations](#12-limitations) · 13. [Team and contributions](#13-team-and-contributions) · 14. [References](#14-references)

---

## 1. Problem

Onboarding a new employee only looks simple because people coordinate by hand. HR verifies the joining record, Finance checks the equipment budget, a director approves the purchase, Administration allocates a desk and creates a record, and IT creates the account and issues a laptop. Records are spread across systems and may be outdated or contradictory. Not every role may read every record, and protected actions need a human approval.

| | |
|---|---|
| **User** | An operations coordinator (or HR / IT staff opening a case) |
| **Input** | A free-text request, the requester's role, a scenario and a random seed |
| **Output** | The interpretation, an evidence table with confidences, a staff and time schedule, an ordered plan, a trace of IT tool calls, department messages, the final status, a final report and a case ledger |
| **Final statuses** | `COMPLETED`, `NEEDS_CLARIFICATION`, `ACCESS_DENIED`, `NEEDS_VERIFICATION`, `UNSAT` (infeasible), `BLOCKED_BY_EXTERNAL_APPROVAL` |
| **Hard rules** | Permission is checked *before* retrieval. A high posterior, a plan or a Q-value never grants authority. Protected actions commit only after an external approval |

**Workflows**

| Workflow | Subtasks (dependencies) |
|---|---|
| Onboarding | `T-HR-01` Verify HR information → `T-FIN-01` Check equipment budget → `T-IT-02` Issue equipment (needs director approval); `T-ADM-01` Allocate desk; `T-ADM-02` Create administrative record; `T-IT-01` Create IT account → `T-HR-02` Close onboarding record |
| Account recovery | `TRIAGE` Verify ticket → `RECOVER` Restore standard account (needs director approval) → `CLOSE` Record service closure |

The equipment tasks are dropped when the request declines a laptop, and the desk task when it declines a desk. Each task records its own feature in `data/tasks.json`.

## 2. System overview

```text
Free-text request + requester role
  → Manager: interpret request (grounded parser) → subtasks, or ask for clarification
  → Manager: may this role open this kind of case? (policies.request_roles)   → ACCESS_DENIED
  → HR / IT agent: role-filtered SEARCH → BAYESIAN assessment
        confidence too low → HR consults the HR system of record → re-assess
        still too low      → BFS over the org graph finds a reviewer          → NEEDS_VERIFICATION
  → Finance agent: approval register + budget
  → Manager: CSP schedule (pending approval = condition) + independent checker → UNSAT
  → Manager: STRIPS PLAN ending in "Prepare final report" + replay verifier
  → Manager dispatches each action to the owning department agent
        protected IT step: RL policy → verify / request approval / wait / execute / escalate
        route failure, staff change or deadline change → CSP + planner replan
  → need-to-know department messages (language model) → final report + case ledger
```

The five algorithm packages never import each other; `tests/test_integrity.py` enforces this. They are connected only in `integration.py` and `agents.py`, and `workflow.py` is the public entry point used by the web app, the experiments and the tests. More detail: [docs/architecture.md](docs/architecture.md).

## 3. The AI modules

All core algorithms are written in plain Python (with NumPy for arrays). No solver, planner or RL library does the work.

### 3.1 Search (`src/enterprise_agent/search/`)
* **`graph_search.py`**: BFS and DFS over the organisational graph (reporting lines plus the extra links in `policies.graph_links`). Used to find the HR manager or a reviewer. BFS returns the shortest path.
* **`document_search.py`**: keyword-overlap and TF-IDF cosine ranking over policies, records and EnterpriseBench tickets. Documents the reader role may not see are **filtered out before ranking**, so a restricted document never leaks through a score.

### 3.2 Constraint satisfaction (`src/enterprise_agent/csp/`)
* **Variables:** each task. **Domain:** pairs of (employee, start slot).
* **Constraints:** eligible role, the employee holding the required permission, availability, no overlapping work, predecessors finishing first, deadlines, total budget ≤ maximum, and approvals that are present and routed to the right role.
* **Solvers:** plain backtracking vs. **MRV + forward checking**. Each solution is re-checked by an independent `validate_solution`.
* A *pending* approval routed to the right approver is treated as a **condition**, not a blocker. Rejected or misrouted approvals give `BLOCKED_BY_EXTERNAL_APPROVAL` / `UNSAT`.

### 3.3 Reasoning under uncertainty (`src/enterprise_agent/uncertainty/`)
* Categorical Bayesian update over the candidate values of a record (e.g. joining slot 2 vs. slot 4).
* Reports are grouped by origin, so copies of one email don't count twice. Each origin is weighted by source reliability (official vs. informal) and by freshness (half-life decay).
* Evidence is accepted at or above the threshold. Below it, the agent first consults a **second source** (the HR system of record, `data/hr_system.json`). If confidence is still too low, the case goes to a human reviewer. A detected conflict makes IT re-verify before the protected step.

### 3.4 Planning (`src/enterprise_agent/planning/`)
* STRIPS actions with preconditions, add/delete effects and costs, bound to the actor chosen by the CSP. Preconditions cover permissions, approval facts, completed predecessors and route availability.
* **Uniform-cost search** finds the cheapest valid plan, which can be a more expensive fallback route. A **replay verifier** checks each plan step by step.
* **Replanning** from the observed state after a route failure, and full CSP + planner re-solve after a staff or deadline change.

### 3.5 Reinforcement learning (`src/enterprise_agent/rl/`)
* **MDP** for the protected IT operation. State: document status, verified, approval status, account created, time left, approval requests made, permission, budget.
* **Actions:** `SEARCH_RECORD`, `VERIFY_RECORD`, `REQUEST_APPROVAL`, `WAIT_APPROVAL`, `EXECUTE_IT_TASK`, `ESCALATE`, `STOP`. A hard **action mask** keeps both policies legal. `REQUEST_APPROVAL` never approves anything; `WAIT_APPROVAL` samples an external decision.
* **Rewards** (`data/mdp_model.json`): +100 complete, +5 verify, −1 per call, −5 redundant, −5 escalate, −20 failed, −100 unauthorised.
* **Policies:** tabular ε-greedy **Q-learning** (40,000 episodes) vs. a fixed **rule baseline** vs. the exact **value-iteration** optimum. In the integrated system, the Q-policy is trained for the environment it runs in.

### 3.6 Generative AI: multi-agent layer (`agents.py`, `request.py`, `llm.py`)

| Agent | Reader role | Tools (allow-list) |
|---|---|---|
| HR | HR_MANAGER | search_records, hr_system, assess_evidence, verify_hr |
| Finance | FINANCE_MANAGER | search_records, approval_register, budget_check, check_budget |
| Administration | ADMIN_MANAGER | search_records, allocate_desk, create_admin_record |
| IT | IT_ADMIN | search_records, ticket_search, assess_evidence, provision_standard_account, issue_equipment, recover_account, execute_protected |
| Management | DIRECTOR | interpret_request, authorise_request, directory_search, schedule, plan, replan, dispatch, report |

* Every tool call goes through `DepartmentAgent.call`, which logs it and raises `PermissionError` for a tool outside the agent's list.
* Agents exchange **need-to-know messages**: completion facts only (task, actor, finish slot, confidence), never document text.
* **Request interpretation** (`request.py`) uses a grounded parser: workflow cues, clause-level negation, and checks that the subject exists. Unclear requests get `NEEDS_CLARIFICATION` instead of a guess.
* **Language model** (`llm.py`): a local **SmolLM2-135M-Instruct** (int8 ONNX, CPU) writes department messages with **constrained decoding**. It can only choose and order verified fact sentences, so it cannot invent facts.
* An optional hosted backend (`ENTERPRISE_AGENT_LLM=claude`, Anthropic API) can also interpret requests and write free-text messages. Every output is checked by `grounded()` and the parser, and anything that fails falls back to the local model.
* The agents **never decide validity or authority**. That comes from search filtering, Bayes, the CSP, planner preconditions and the MDP action mask.

## 4. Repository structure

```text
enterprise-task-agent/
├── src/enterprise_agent/
│   ├── search/            graph_search.py, document_search.py, cli.py
│   ├── csp/               model.py, solver.py, cli.py
│   ├── uncertainty/       bayesian.py, evidence.py, cli.py
│   ├── planning/          model.py, planner.py, cli.py
│   ├── rl/                environment.py, q_learning.py, value_iteration.py, baseline.py, cli.py
│   ├── agents.py          department agents, manager agent, run_case()
│   ├── request.py         free-text request → workflow, subject, subtasks
│   ├── llm.py             local SmolLM2 model, optional hosted backend, grounding check
│   ├── integration.py     evidence stages, recovery workflow, plan binding, MDP execution
│   ├── workflow.py        public API (run_case, search)
│   ├── io.py              fixture loading and scenario replacement
│   ├── app.py             local web server (http://127.0.0.1:8765)
│   └── ui/                index.html, app.js, style.css
├── data/                  employees, documents, tasks, policies, approvals, HR system,
│   ├── scenarios/         evidence and MDP assumptions, request_eval, search_queries
│   └── enterprisebench/   163 published IT tickets + MIT licence
├── demos/                 demo_<module>.py — one standalone demo per module
├── experiments/           evaluate_<module>.py + evaluate_integrated.py
├── tests/                 test_<module>.py, test_agents, test_integrated, test_integrity
├── tools/                 fetch_model.py, generate_data.py, validate_repository.py
├── results/               metrics (JSON/CSV), Q-table, RL curve, validation logs
└── docs/                  final report, architecture, genai, per-module notes, experiments
```

## 5. Requirements

| Item | Version / size |
|---|---|
| Python | **3.11 – 3.13** (tested on 3.12 and 3.13). Very new releases such as 3.15 may not have `onnxruntime` wheels yet, so `pip install` fails there |
| Runtime packages | `numpy`, `matplotlib`, `onnxruntime`, `tokenizers` (installed from `pyproject.toml`) |
| Dev packages | `pytest` (extra `[dev]`) |
| Optional | `anthropic` (extra `[claude]`), only for the optional hosted backend |
| Model | SmolLM2-135M-Instruct int8 ONNX, ~139 MB, downloaded once by `tools/fetch_model.py` |
| Network | Needed only for `pip install` and the one-time model download. Everything else runs **offline**, with **no API keys** |

## 6. Installation

**Windows (PowerShell)**

```powershell
cd enterprise-task-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python tools/fetch_model.py          # prints "Local model verified."
```

**Linux / macOS**

```sh
cd enterprise-task-agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python tools/fetch_model.py
```

`fetch_model.py` downloads three pinned files (model, tokenizer and config) into `models/smollm2/` and checks their SHA-256 hashes. Running it again skips files that are already valid. The fixtures in `data/` are already included; `python tools/generate_data.py` regenerates them deterministically.

## 7. Running

### 7.1 Web workbench: the full integrated system

```sh
python -m enterprise_agent.app            # --port 8766 if 8765 is busy
```

Open **http://127.0.0.1:8765** (loopback only; Ctrl+C stops it).

* **Case runner**: choose a workflow or type a request. Then pick the requester role, scenario, CSP solver (MRV or plain), execution policy (Q-learning or rules), seed and, for approval scenarios, the director's response.
* **Records & directory**: search documents and tickets as any role, using TF-IDF or keyword ranking, with a BFS or DFS path to the HR manager.
* **Evaluation**: stored metrics for every module and the RL training curve.

The web API can also be called directly, e.g. `GET /api/run?request=...&scenario=normal&policy=q_learning&seed=7`.

### 7.2 Standalone module demos and experiments

| Module | Demo | Experiment | Output in `results/` |
|---|---|---|---|
| Search | `python demos/demo_search.py` | `python experiments/evaluate_search.py` | search_metrics.json |
| CSP | `python demos/demo_csp.py` | `python experiments/evaluate_csp.py` | csp_metrics.json / .csv, csp_assignments.json |
| Uncertainty | `python demos/demo_uncertainty.py` | `python experiments/evaluate_uncertainty.py` | uncertainty_metrics.json, uncertainty_dataset.json |
| Planning | `python demos/demo_planning.py` | `python experiments/evaluate_planning.py` | planning_metrics.json |
| RL | `python demos/demo_rl.py` | `python experiments/evaluate_rl.py` | rl_metrics.json, rl_q_table.json, rl_training.png |
| Integrated | (web app) | `python experiments/evaluate_integrated.py` | integrated_metrics.json |

RL options: `python demos/demo_rl.py --episodes 40000 --seed 17` and `python experiments/evaluate_rl.py --episodes 10000 --eval-episodes 500` (also `--alpha --gamma --epsilon-start --epsilon-end --max-steps`).

### 7.3 Tests and one-command validation

```sh
python -m pytest -q                      # 102 tests (2 skipped without the optional anthropic package)
python tools/validate_repository.py      # runs tests, every demo and experiment, pip check; writes logs
```

The validation harness writes `results/validation.json` and `results/validation_logs/`. It exits non-zero if any command fails.

### 7.4 Optional hosted backend

```sh
python -m pip install -e ".[dev,claude]"
export ANTHROPIC_API_KEY=...          # PowerShell: $env:ANTHROPIC_API_KEY="..."
export ENTERPRISE_AGENT_LLM=claude    # PowerShell: $env:ENTERPRISE_AGENT_LLM="claude"
python -m enterprise_agent.app
```

This backend is not needed for any result in this repository.

## 8. Sample inputs and outputs

**Request interpretation** (actual output of `request.interpret`)

| Request | Result |
|---|---|
| `Onboard incoming employee EMP-017 with a laptop and a desk.` | onboarding · EMP-017 · equipment ✔ desk ✔ → 7 tasks |
| `EMP-017 starts Monday and only needs an IT account.` | onboarding · EMP-017 · equipment ✘ desk ✘ → 4 tasks, no approval |
| `hello` | `NEEDS_CLARIFICATION`: "Say whether this is an onboarding or an account recovery request." |
| `Please onboard EMP-005` | `NEEDS_CLARIFICATION`: "EMP-005 is not an incoming employee." |
| `Password reset needed, I am locked out of email (ticket 1955).` | account_recovery · ticket 1955 |

**Scenarios in the Case runner** (seed 7)

| Scenario | Behaviour |
|---|---|
| normal | All 7 onboarding tasks complete across four departments → `COMPLETED` |
| outdated_records | Joining record is stale → HR consults the HR system of record → accepted (0.974) → `COMPLETED` |
| conflicting_records | A recent official record outweighs a stale email (0.962); IT re-verifies before the protected step |
| missing_records | No usable evidence → reviewer found by BFS → `NEEDS_VERIFICATION` |
| approval_pending | Schedule built with a condition; IT requests approval and waits; director's response sampled (approve .65 / reject .15 / pending .20) or chosen in the UI |
| approval_rejected | `BLOCKED_BY_EXTERNAL_APPROVAL` |
| unavailable_staff, impossible_deadline, insufficient_budget | `UNSAT`, with the blocking constraints listed |
| workflow_failure | Primary IT route fails → planner replans from the observed state onto the fallback route |
| staff_change, deadline_change | Update arrives after planning → CSP and planner re-solve (e.g. admin record moves from slot 3 to slot 1) |
| restricted_access | Requester EMPLOYEE is refused before any record is read → `ACCESS_DENIED` |

**Standalone demo excerpts** (from `demos/`)

```text
demo_search   BFS EMP-014 → EMP-007 → EMP-002 (visited 5); DFS same path (visited 3)
              top document for "equipment approval" as IT_ADMIN: DOC-001 Equipment approval policy
demo_csp      normal: SAT  T-HR-01 → (EMP-002, slot 0), T-FIN-01 → (EMP-003, slot 1), ...
demo_uncert.  consistent independent sources: slot_2 with posterior 0.999
demo_planning normal: SOLVED  verify_hr → check_budget → assign_desk → create_admin_record
                              → provision_primary → issue_equipment   (cost 6, 38 states explored)
demo_rl       normal episode: completed in 3 tool calls, reward 102, 0 policy violations
```

Full captured outputs: [results/validation_logs/](results/validation_logs/).

## 9. Data and model

* **Coursework fixtures** (`data/`): 17 fictional employees (including the incoming EMP-017), 22 documents, 7 onboarding tasks, 10 roles with permissions, approvals, an HR system of record, and the evidence and MDP assumptions. All fictional, created by `tools/generate_data.py`. Field definitions: [docs/data_dictionary.md](docs/data_dictionary.md).
* **Scenarios** (`data/scenarios/`): 12 fixture files, each replacing whole tables. `staff_change` and `deadline_change` are applied at run time.
* **Evaluation sets:** `search_queries.json` (10 labelled queries) and `request_eval.json` (24 held-out request phrasings).
* **EnterpriseBench** (`data/enterprisebench/`): 163 published IT service tickets from Vishwakarma et al. (EMNLP 2025), MIT licence, pinned commit. Only the *Issue* field is used; the published *Resolution* is withheld. See [provenance](data/enterprisebench/README.md).
* **Model:** [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), [pinned ONNX revision](https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/tree/b8a5c0f183b78c55955a5364f610c36668b5e681).
* **Seeds:** integrated runs use seed 7 (and 50 seeds for policy comparisons); the RL demo uses 17; uncertainty uses 23. Bayesian freshness uses a fixed "as of" date, so results don't change over time.

## 10. Results

All numbers come from the scripts in `experiments/`. Settings are stored next to each metrics file; see [docs/experiments.md](docs/experiments.md).

| Experiment | Result |
|---|---|
| Search, 10 labelled queries: keyword vs TF-IDF | P@3 .433 / R@3 .95 vs **P@3 .467 / R@3 1.00**; zero access leaks |
| CSP, normal case: plain vs MRV + forward checking | 19 vs **7** value attempts; every impossible or approval case correctly rejected |
| Uncertainty, 240 synthetic cases | 75 accepted, **96 %** of them correct; the rest routed for verification |
| Planning | 6 / 6 expected scenario statuses; valid fallback after a route failure |
| RL, default MDP: Q-learning / rules / exact optimum | return **55.45** / 56.20 / 56.45; zero policy violations |
| RL, unreliable search (success 0.1): Q / rules / optimum | **23.28** / −8.65 / 23.28 |
| Integrated, 48 runs (2 workflows × 13 scenarios × 2 policies, seed 7) | 20 `COMPLETED`, 10 `UNSAT`, 8 `BLOCKED_BY_EXTERNAL_APPROVAL`, 6 `NEEDS_VERIFICATION`, 4 `ACCESS_DENIED` |
| Integrated, 50 seeds, workflow_failure: Q vs rules | completed 90 % vs 96 %, IT calls **2.00** vs 2.50, IT reward **90.0** vs 88.9 |
| Request parser, 24 held-out phrasings | **20 / 24** (83.3 %) |

![RL training curve](results/rl_training.png)

## 11. Research inspiration

| Paper | Idea adopted | What we changed |
|---|---|---|
| **EnterpriseBench** (Vishwakarma et al., 2025) | Fragmented enterprise data and hierarchical permissions; its real IT tickets are the IT agent's knowledge source and the basis of the account-recovery workflow | The paper's LLM agent decides and acts. Here explicit algorithms (CSP, planner, Bayes, MDP) decide, and the language model only interprets and phrases messages, with every output checked |
| **τ-bench** (Yao et al., 2024) | Policy-following tool use and consistency over repeated runs | Policy enforced by tool allow-lists and an MDP action mask; results over 50 seeds |
| **WorkArena++** (Boisvert et al., 2024) | Compositional knowledge-work tasks with dependencies | Dependencies and approvals are scheduled (CSP) and planned (STRIPS) instead of left to the model |

## 12. Limitations

* A local, single-operator simulation: no real authentication, accounts or persistent cases. Each run is isolated, so concurrent cases do not reserve staff across cases.
* Two workflows and two optional items. The request parser is keyword-based; its 4 held-out misses are all negations placed after the noun ("laptop not required").
* The local language model only selects among fact sentences. It adds no new information, and message quality was not evaluated with humans.
* Source reliabilities, rewards and policies are design assumptions. The Bayesian and RL evaluations use data generated from those same assumptions.

## 13. Team and contributions

| Member | Area(s) |
|---|---|
| Avirat Joshi | Search · Generative AI |
| Siddarth Kadambari | Search · Generative AI |
| Naitik Kotadiya | Constraint satisfaction (CSP) · Generative AI |
| Vishwas Dabhi | Constraint satisfaction (CSP) |
| Meysakthivelan T | Reasoning under uncertainty |
| Saksham Garg | Planning · Dataset |
| Aneesh Gupta | Reinforcement learning |
| Adarsh Chandra | Reinforcement learning |

### Search: Avirat Joshi, Siddarth Kadambari

* BFS and DFS over the organisational graph (reporting lines plus policy links), used to find the HR manager or a reviewer.
* Keyword-overlap and TF-IDF cosine document retrieval. Documents a role may not read are filtered out **before** ranking.
* Indexing of the EnterpriseBench service tickets for the IT agent, and the role-filtered search in the web app's *Records & directory* tab.
* Evaluation on 10 labelled queries: TF-IDF P@3 .467 / R@3 1.00 vs keyword .433 / .95, with zero access leaks.

Files: `src/enterprise_agent/search/`, `demos/demo_search.py`, `experiments/evaluate_search.py`, `tests/test_search.py`, `data/search_queries.json`, `docs/search.md`

### Constraint satisfaction: Naitik Kotadiya, Vishwas Dabhi

* CSP formulation. Variables: tasks. Domains: (employee, start slot). Constraints: eligible role, required permission, availability, no overlap, precedence, deadlines, budget and approval routing.
* Plain backtracking vs. MRV + forward checking (7 vs 19 value attempts on the normal case), plus an independent solution checker.
* Infeasible and blocked cases (`UNSAT`, `BLOCKED_BY_EXTERNAL_APPROVAL`) with explanations. A pending, correctly routed approval is scheduled as a *condition*.
* Re-solving the schedule after a staff or deadline change.

Files: `src/enterprise_agent/csp/`, `demos/demo_csp.py`, `experiments/evaluate_csp.py`, `tests/test_csp.py`, `docs/csp.md`

### Reasoning under uncertainty: Meysakthivelan T

* Categorical Bayesian assessment of record values, with source reliability, freshness decay and grouping of copies by origin.
* Accept / verify decision at a confidence threshold. Staged evidence: low confidence → HR system of record → human reviewer. Conflicts make IT re-verify.
* Evaluation on 240 synthetic cases (75 accepted, 96 % of them correct).

Files: `src/enterprise_agent/uncertainty/`, `demos/demo_uncertainty.py`, `experiments/evaluate_uncertainty.py`, `tests/test_uncertainty.py`, `data/evidence_model.json`, `data/hr_system.json`, `docs/uncertainty.md`

### Planning and dataset: Saksham Garg

* STRIPS model (actions, preconditions, effects, costs) bound to the CSP's staff. Uniform-cost search, replay verifier, and replanning after route failures and staff or deadline updates.
* Fictional organisation: 17 employees, 22 documents, 7 onboarding tasks, roles, policies, approvals, and the deterministic generator.
* The 12 scenario fixtures (missing, outdated or conflicting records, unavailable staff, approvals, deadlines, budget, workflow failure and more), the data dictionary, and integration of the EnterpriseBench ticket data for the account-recovery workflow.

Files: `src/enterprise_agent/planning/`, `data/`, `tools/generate_data.py`, `demos/demo_planning.py`, `experiments/evaluate_planning.py`, `tests/test_planning.py`, `docs/planning.md`, `docs/data_dictionary.md`

### Reinforcement learning: Aneesh Gupta, Adarsh Chandra

* MDP for the protected IT operation: states, the actions search / verify / request / wait / execute / escalate / stop, transition probabilities, rewards and a hard action mask.
* Tabular ε-greedy Q-learning (40,000 episodes) vs. a rule baseline vs. the exact value-iteration optimum. Return 55.45 / 56.20 / 56.45; under unreliable search 23.28 / −8.65 / 23.28.
* The Q-policy running at the protected IT step of the integrated system, and the 50-seed policy comparison.

Files: `src/enterprise_agent/rl/`, `demos/demo_rl.py`, `experiments/evaluate_rl.py`, `tests/test_rl.py`, `data/mdp_model.json`, `results/rl_*`, `docs/rl.md`

### Generative AI: Avirat Joshi, Siddarth Kadambari, Naitik Kotadiya

* Multi-agent layer: a manager agent plus HR, Finance, Administration and IT agents, each with a tool allow-list, reader role, permission checks and need-to-know messages. The manager interprets, authorises, schedules, plans, dispatches, replans and reports.
* Request interpretation: free text → workflow, subject, optional items and subtasks, with clarification instead of guessing (20 / 24 held-out phrasings correct).
* Language-model backends: local SmolLM2-135M (int8 ONNX) with constrained decoding over verified facts, an optional hosted backend, and the grounding check.

Files: `src/enterprise_agent/agents.py`, `src/enterprise_agent/request.py`, `src/enterprise_agent/llm.py`, `tools/fetch_model.py`, `data/request_eval.json`, `tests/test_agents.py`, `docs/genai.md`

### Shared by the whole team

Integration of the modules (`integration.py`, `workflow.py`), the local web app (`app.py`, `ui/`), integrated evaluation and validation (`experiments/evaluate_integrated.py`, `tools/validate_repository.py`, `tests/test_integrated.py`, `tests/test_integrity.py`), the final report, the README and the demo video.

## 14. References

1. H. Vishwakarma et al. *Can LLMs Help You at Work? A Sandbox for Evaluating LLM Agents in Enterprise Environments.* EMNLP 2025, pp. 9178–9212. [link](https://aclanthology.org/2025.emnlp-main.466/)
2. L. Boisvert et al. *WorkArena++: Towards Compositional Planning and Reasoning-based Common Knowledge Work Tasks.* NeurIPS 37, 2024, pp. 5996–6051. [arXiv:2407.05291](https://arxiv.org/abs/2407.05291)
3. S. Yao et al. *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains.* 2024. [arXiv:2406.12045](https://arxiv.org/abs/2406.12045)
4. Hugging Face. *SmolLM2-135M-Instruct* model card, 2024. [link](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
