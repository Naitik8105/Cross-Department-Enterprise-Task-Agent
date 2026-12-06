# Multi-agent layer and language models

## Agents

`src/enterprise_agent/agents.py` defines four department agents and a manager agent. Each
department agent owns:

| Agent | Reader role (knowledge filter) | Tools (allow-list) | Knowledge sources |
|---|---|---|---|
| HR | HR_MANAGER | search_records, hr_system, assess_evidence, verify_hr | HR-restricted documents, HR system of record |
| Finance | FINANCE_MANAGER | search_records, approval_register, budget_check, check_budget | finance documents, approval register |
| Administration | ADMIN_MANAGER | search_records, allocate_desk, create_admin_record | administration documents |
| IT | IT_ADMIN | search_records, ticket_search, assess_evidence, provision_standard_account, issue_equipment, recover_account, execute_protected | IT documents, EnterpriseBench service tickets |
| Management | DIRECTOR | interpret_request, authorise_request, directory_search, schedule, plan, replan, dispatch, report | directory, agent messages |

* **Tools.** Every call goes through `DepartmentAgent.call`, which logs it and raises
  `PermissionError` for a tool outside the agent's list. The run records all calls
  (`tool_calls` in the API response; "Agent activity" in the UI).
* **Permissions.** `authorise` checks, independently of the CSP, that a task belongs to the
  agent's department, that the assigned employee works in that department, and that both the
  employee and the employee's role hold the required permission.
* **Knowledge.** `knowledge()` retrieves with the agent's reader role, so filtering happens before
  ranking. IT cannot see the HR joining record or payroll; HR cannot see service tickets.
* **Need-to-know messages.** When a task finishes, its agent sends a `Message` to the departments
  that own dependent tasks and to Management. A message holds completion facts (task, actor,
  finish slot and, for HR, the verification confidence), never document text. Finance shares only
  the approval entries a case needs.

The manager agent interprets the request, checks that the requester's role may open that kind of
case (`policies.request_roles`), asks HR or IT for evidence, takes approval records from Finance,
calls the CSP and the planner, dispatches each planned action to the owning department, tracks
progress (`progress`), replans after failures or updates, and writes the final report (`report`).

The agents do not decide whether an action is valid or authorised. Those decisions come from:
role-filtered search, Bayesian acceptance, CSP feasibility and approval provenance, planner
preconditions with replay, and the MDP's action mask.

## Request interpretation

`request.py` turns free text into a workflow, a subject (employee ID or ticket number) and the
optional onboarding items (equipment, desk). Tasks carry a `feature` field in `data/tasks.json`;
the selected items decide which tasks are scheduled, and predecessor links to dropped tasks are
removed. Unclear requests are never guessed. The result is `NEEDS_CLARIFICATION` when the
workflow is unknown, the subject is missing or is not an incoming employee, the ticket does not
exist, or an item is both requested and declined.

## Language-model backends

| Backend | How to select | Interprets requests | Writes messages |
|---|---|---|---|
| Local SmolLM2-135M-Instruct, int8 ONNX | default | no (grounded parser only) | constrained decoding over verified fact sentences |
| Claude (`claude-opus-5-5`) | `ENTERPRISE_AGENT_LLM=claude`, `pip install -e ".[claude]"`, `ant auth login` or `ANTHROPIC_API_KEY` | yes, JSON schema, checked by the parser | free text, used only if grounded |

Checks on the Claude backend (`llm.py`):

* Interpretation uses structured output with a fixed schema. Its workflow must agree with the
  parser whenever the parser has a signal; otherwise the case asks for clarification. Its subject
  must appear in the request text and exist in the records; otherwise the parser's subject is
  kept. For optional items the model's reading is used and any disagreement is logged. Choosing
  an item grants nothing: equipment still needs the director's approval.
* A message is used only if every identifier, slot and number in it appears in the facts it
  was given (`grounded()`) and it is at most 400 characters. Otherwise, and on refusal, API error
  or no connectivity, the local backend writes the message.
* The request opts into server-side refusal fallbacks (`fallbacks: "default"`).

The default configuration needs no network or credentials after `tools/fetch_model.py`, as the
course requires.

## Why the local model does not interpret requests

We measured small local models on request interpretation by log-likelihood scoring of the
answer options:

| Model | Setup | Result |
|---|---|---|
| SmolLM2-135M-Instruct (int8) | zero-shot yes/no and workflow choice | yes/no near chance; "My email account is locked" scored as onboarding |
| SmolLM2-135M-Instruct (int8) | 4-shot, contextual calibration | workflow better for recovery, still read "Please onboard the new hire" as recovery |
| Qwen2.5-0.5B-Instruct (int8, 512 MB) | zero-shot, same 12 requests | 18 / 28 fields correct; greedy generation answered "onboarding" for a locked email account |

None was reliable enough to decide which tasks a case needs, so the offline path uses the
grounded parser. On 24 held-out phrasings written after the parser was frozen
(`data/request_eval.json`) it reads 20 correctly (83.3%). The four misses all negate after the
noun ("laptop not required", "Desk not needed", "already have a laptop", "leave it out"); each
over-includes an item rather than dropping one. These are the cases the Claude backend is meant
to handle; we have not measured the Claude backend on this set because that needs a paid API
call.

## Limits

* The local model only chooses among fact sentences. It adds no information and is there to
  show where a model fits, not to claim generation quality.
* The parser covers two workflows and two optional items with keyword cues and clause-level
  negation. It is not general language understanding.
* No human evaluation of message quality was run.
