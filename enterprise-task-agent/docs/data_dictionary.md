# Data dictionary

All IDs are stable fabricated strings. JSON arrays preserve deterministic input
order; algorithm tie breaking is explicitly sorted or follows documented order.

| File / field | Type and meaning |
|---|---|
| employees.id, name | Unique EMP-NNN; explicitly fictional display name |
| department | HR, Finance, Administration, IT, Management |
| employment_status | active for the 16 staff; incoming for EMP-017 |
| role | Key in policies.role_permissions |
| manager_id | Existing employee ID or null; reporting link, not authority inheritance |
| skills, eligible_tasks | Descriptive permission-like capability labels; role/permissions remain normative |
| availability_slots | Nonnegative integer occupied slots available to this person |
| permissions | Explicit capabilities; must also be allowed by the role's normative permissions |
| documents.id | Unique DOC-NNN |
| title, body | Synthetic text; returned only to an allowed role |
| source_type | policy, email, record, ticket |
| timestamp | ISO timestamp; descriptive/freshness data, not a schedule slot |
| allowed_roles | Explicit allow list; all other roles denied |
| origin_id | Copy lineage; DOC-008 and DOC-021 share ORIGIN-008 |
| tasks.id, name, department | Unique T-DEPT-NN and human description |
| duration_slots | Positive integer occupying every slot until exclusive end |
| eligible_roles | Roles that may perform the task |
| predecessors | IDs that must finish before this task starts |
| required_permission | Capability checked on employee and normative role, or null |
| approval_key | Lookup in approvals; mandatory normative action mapping also enforced |
| cost | Nonnegative fictional currency; fixed task total, not multiplied by duration |
| deadline_slot | Exclusive latest finish measured from slot 0 |
| feature | Optional request item the task serves (equipment, desk) or null for always-required tasks |
| policies.role_permissions | Normative role-to-permission map |
| approval_actions | Permission-to-approval-key map; issuing equipment requires equipment approval |
| required_approvers | equipment → DIRECTOR; Finance routes but cannot grant this approval |
| maximum_budget | Budget cap; pending approval does not supply available funds |
| permitted_delegations | Empty; no implicit delegation or hierarchy-derived authority |
| graph_links | Explicit public directory links supplementing manager/report edges |
| request_roles | Workflow → roles that may open that case type |
| approvals.status | approved / pending / rejected |
| required_approver_role, approver_id | Required role and identified external fixture approver; pending/rejected have null ID |
| approvals.source | external_fixture; solvers never change this table |
| scenarios.replace | Whole-table replacement dictionary, not deep merging |
| uncertainty_evidence | Claim value, source_class, ISO date, origin_id; no true label |
| search_queries.relevant_ids | Human-authored synthetic relevance labels, used only for retrieval evaluation |
| evidence_model | Explicit priors, as_of date, source reliability, half life and accept threshold |
| mdp_model | Finite horizon/request bound; initial and transition probabilities; reward assumptions |
| hr_system.<EMP> | HR system of record entry: value, updated timestamp, origin_id, source_class, allowed_roles |
| request_eval | Held-out request text with intended workflow, subject and optional items (null when not applicable) |

Directory output contains only IDs and roles. Private salaries/notes never enter
graph nodes. Unknown requester roles raise an informative error. The uncertainty
module assumes its supplied records have already been authorised for the caller;
it performs no protected retrieval or enterprise action.

Regenerate base/scenario tables with `python tools/generate_data.py`. Model JSON
files are deliberately separate declared assumptions and are not overwritten by
the generator. `tests/test_integrity.py` checks counts, ID references, units, role
sets, scenario replacement semantics and module import isolation.
