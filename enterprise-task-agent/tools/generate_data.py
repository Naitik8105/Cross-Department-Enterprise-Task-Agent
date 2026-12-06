"""Generate deterministic, entirely fictional fixtures. Run from any directory."""
from __future__ import annotations

import copy
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def write(name: str, obj: object) -> None:
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    permissions = {
        "DIRECTOR": ["approve_equipment", "view_payroll"],
        "HR_MANAGER": ["verify_hr", "view_hr", "view_payroll"],
        "FINANCE_MANAGER": ["check_budget", "view_payroll"],
        "ADMIN_MANAGER": ["allocate_desk", "create_admin_record"],
        "IT_MANAGER": ["provision_standard_account", "issue_equipment"],
        "HR_OFFICER": ["verify_hr", "view_hr"],
        "FINANCE_OFFICER": ["check_budget"],
        "ADMIN_OFFICER": ["allocate_desk", "create_admin_record"],
        "IT_ADMIN": ["provision_standard_account", "issue_equipment"],
        "EMPLOYEE": [],
    }
    layout = [
        ("Management", "DIRECTOR", None),
        ("HR", "HR_MANAGER", 1), ("Finance", "FINANCE_MANAGER", 1),
        ("Administration", "ADMIN_MANAGER", 1), ("IT", "IT_MANAGER", 1),
        ("Management", "DIRECTOR", 1),
        ("HR", "HR_OFFICER", 2), ("HR", "HR_OFFICER", 7),
        ("Finance", "FINANCE_OFFICER", 3), ("Finance", "FINANCE_OFFICER", 9),
        ("Administration", "ADMIN_OFFICER", 4), ("Administration", "ADMIN_OFFICER", 11),
        ("IT", "IT_ADMIN", 5), ("IT", "IT_ADMIN", 13),
        ("HR", "HR_OFFICER", 8), ("IT", "IT_ADMIN", 14),
        ("IT", "EMPLOYEE", 5),
    ]
    employees = [dict(id=f"EMP-{i:03}", name=f"Fictional Staff {i:02}", department=dept,
                      employment_status="incoming" if i == 17 else "active",
                      role=role, manager_id=f"EMP-{manager:03}" if manager else None,
                      skills=permissions[role].copy(), eligible_tasks=permissions[role].copy(),
                      availability_slots=list(range(8)), permissions=permissions[role].copy())
                 for i, (dept, role, manager) in enumerate(layout, 1)]
    write("employees.json", employees)
    policies = dict(synthetic=True, time_unit="working_slot", start_slot=0,
                    end_convention="exclusive", maximum_budget=1200,
                    role_permissions=permissions, permitted_delegations=[],
                    approval_actions={"issue_equipment": "equipment"},
                    required_approvers={"equipment": "DIRECTOR"},
                    graph_links=[["EMP-014", "EMP-007"]],
                    # Roles allowed to open each case type. The request itself is authorised before any work starts.
                    request_roles={"onboarding": ["HR_MANAGER", "HR_OFFICER", "DIRECTOR"],
                                   "account_recovery": ["IT_ADMIN", "IT_MANAGER", "DIRECTOR"]})
    write("policies.json", policies)
    approvals = {"equipment": dict(status="approved", required_approver_role="DIRECTOR",
                                  approver_id="EMP-001", source="external_fixture")}
    write("approvals.json", approvals)
    # The last column names the optional request feature a task serves. None means always required.
    task_rows = [
        ("T-HR-01", "Verify HR information", "HR", 1, ["HR_OFFICER", "HR_MANAGER"], [], "verify_hr", None, 0, 3, None),
        ("T-FIN-01", "Check equipment budget", "Finance", 1, ["FINANCE_OFFICER", "FINANCE_MANAGER"], ["T-HR-01"], "check_budget", None, 0, 5, "equipment"),
        ("T-ADM-01", "Allocate desk", "Administration", 2, ["ADMIN_OFFICER", "ADMIN_MANAGER"], ["T-HR-01"], "allocate_desk", None, 100, 6, "desk"),
        ("T-ADM-02", "Create administrative record", "Administration", 1, ["ADMIN_OFFICER", "ADMIN_MANAGER"], ["T-HR-01"], "create_admin_record", None, 0, 6, None),
        ("T-IT-01", "Create IT account", "IT", 1, ["IT_ADMIN", "IT_MANAGER"], ["T-HR-01"], "provision_standard_account", None, 0, 6, None),
        ("T-IT-02", "Issue equipment", "IT", 1, ["IT_ADMIN", "IT_MANAGER"], ["T-FIN-01"], "issue_equipment", "equipment", 800, 7, "equipment"),
        ("T-HR-02", "Close onboarding record", "HR", 1, ["HR_OFFICER", "HR_MANAGER"], ["T-ADM-01", "T-ADM-02", "T-IT-01", "T-IT-02"], "verify_hr", None, 0, 8, None),
    ]
    fields = ["id", "name", "department", "duration_slots", "eligible_roles", "predecessors",
              "required_permission", "approval_key", "cost", "deadline_slot", "feature"]
    tasks = [dict(zip(fields, row)) for row in task_rows]
    write("tasks.json", tasks)
    all_roles = list(permissions)
    docs = [
        ("Equipment approval policy", "Equipment laptop purchase requires director external approval and finance budget check.", "Finance", all_roles, "policy"),
        ("HR verification guide", "Verify joining date identity and onboarding employee records with HR.", "HR", all_roles, "policy"),
        ("Desk allocation procedure", "Administration allocates workspace desk seating after HR verification.", "Administration", all_roles, "policy"),
        ("IT account provisioning", "Create standard IT account only after HR verification with provision permission.", "IT", all_roles, "policy"),
        ("Private payroll EMP-017", "Restricted payroll salary 73000 bank account FAKE-017.", "Finance", ["HR_MANAGER", "FINANCE_MANAGER", "DIRECTOR"], "record"),
        ("Joining record EMP-017", "HR official joining date slot 2 employee onboarding identity confirmed.", "HR", ["HR_MANAGER", "HR_OFFICER"], "record"),
        ("Joining date old email", "Employee EMP-017 joining date slot 2 old provisional onboarding message.", "HR", all_roles, "email"),
        ("Equipment request ticket", "Laptop equipment purchase request approval pending finance budget.", "IT", all_roles, "ticket"),
        ("Budget ceiling", "Maximum equipment onboarding budget 1200 finance cost allocation.", "Finance", all_roles, "policy"),
        ("IT failure recovery", "Failed IT account provisioning escalate authorised fallback manual account route.", "IT", all_roles, "policy"),
        ("Directory management", "HR manager reporting hierarchy management responsible employee contact.", "Management", all_roles, "record"),
        ("Restricted personnel notes", "Private disciplinary case FAKE sensitive HR personnel detail.", "HR", ["HR_MANAGER"], "record"),
        ("Onboarding deadline", "Complete onboarding tasks before deadline slot 8 report blockers.", "Management", all_roles, "policy"),
        ("Desk ticket", "Desk seating workspace ticket pending administration allocation.", "Administration", all_roles, "ticket"),
        ("Verification conflict", "Conflicting joining date records require authorised HR verification.", "HR", all_roles, "policy"),
        ("Approval rejection", "Rejected equipment approval cannot purchase request manager verification.", "Finance", all_roles, "email"),
        ("Leave calendar", "Staff unavailable working slot availability calendar task scheduling.", "Administration", all_roles, "record"),
        ("Non overlap rule", "An employee cannot perform overlapping tasks in one working slot.", "Management", all_roles, "policy"),
        ("Role access policy", "Permission role access sensitive document filter before search ranking.", "Management", all_roles, "policy"),
        ("Incoming employee checklist", "EMP-017 onboarding HR finance desk IT account equipment checklist.", "HR", all_roles, "record"),
        ("Equipment ticket copy", "Laptop equipment purchase request approval pending finance budget.", "IT", all_roles, "ticket"),
        ("Visitor policy", "Visitors sign reception register with temporary badge.", "Administration", all_roles, "policy"),
    ]
    documents = [dict(id=f"DOC-{i:03}", title=title, body=body, department=dept,
                      source_type=kind, timestamp=("2026-10-20T09:00:00Z" if i == 6 else
                                                  "2025-01-01T09:00:00Z" if i == 7 else "2026-10-01T09:00:00Z"),
                      allowed_roles=roles, origin_id="ORIGIN-008" if i in (8, 21) else f"ORIGIN-{i:03}")
                 for i, (title, body, dept, roles, kind) in enumerate(docs, 1)]
    write("documents.json", documents)
    # HR system of record: a second, independently maintained source the HR agent can consult
    # when the document repository alone does not give enough confidence.
    write("hr_system.json", {"EMP-017": dict(field="joining_date", value="slot_2", updated="2026-10-22T09:00:00Z",
                                             origin_id="HRIS-EMP-017", source_class="official",
                                             allowed_roles=["HR_MANAGER", "HR_OFFICER"])})
    queries = [
        ("equipment director approval policy", ["DOC-001", "DOC-016"]),
        ("verify HR identity", ["DOC-002", "DOC-015"]),
        ("desk workspace seating", ["DOC-003", "DOC-014"]),
        ("standard account provisioning", ["DOC-004", "DOC-010"]),
        ("maximum budget ceiling", ["DOC-009"]),
        ("failed IT recovery fallback", ["DOC-010"]),
        ("onboarding deadline blockers", ["DOC-013"]),
        ("sensitive permission role access", ["DOC-019"]),
        ("visitor reception badge", ["DOC-022"]),
        ("staff unavailable calendar", ["DOC-017"]),
    ]
    write("search_queries.json", [dict(query=q, relevant_ids=ids, role="IT_ADMIN") for q, ids in queries])
    # Each replace value replaces a complete base table. Other keys are module-local inputs.
    def scenario(name: str, description: str, replace: dict | None = None, **inputs: object) -> None:
        write(f"scenarios/{name}.json", dict(name=name, description=description,
                                           replace=replace or {}, **inputs))
    scenario("normal", "Feasible onboarding with preexisting authorised equipment approval.")
    conflicting = copy.deepcopy(documents)
    conflicting[6]["body"] = "Employee EMP-017 joining date slot 4 old provisional onboarding message."
    scenario("conflicting_records", "Recent HR record conflicts with stale email.", {"documents": conflicting},
             uncertainty_evidence=[
                 dict(value="slot_2", source_class="official", timestamp="2026-10-20", origin_id="HR-17"),
                 dict(value="slot_4", source_class="email", timestamp="2025-01-01", origin_id="MAIL-17")])
    unavailable = copy.deepcopy(employees)
    for employee in unavailable:
        if employee["department"] == "IT":
            employee["availability_slots"] = []
    scenario("unavailable_staff", "All authorised IT staff unavailable.", {"employees": unavailable},
             planning_remove=["primary_route", "fallback_route"], rl_permission=False)
    scenario("restricted_access", "An EMPLOYEE requester may not open the case; IT cannot read payroll.",
             requester_role="EMPLOYEE", search_query="payroll salary bank", rl_permission=False)
    for name, status in [("approval_pending", "pending"), ("approval_rejected", "rejected")]:
        changed = copy.deepcopy(approvals)
        changed["equipment"].update(status=status, approver_id=None)
        scenario(name, f"Equipment external approval is {status}.", {"approvals": changed})
    impossible = copy.deepcopy(tasks)
    for task in impossible:
        task["deadline_slot"] = 1
    scenario("impossible_deadline", "Dependent tasks cannot all finish by exclusive slot 1.",
             {"tasks": impossible}, rl_horizon=1)
    poor = copy.deepcopy(policies)
    poor["maximum_budget"] = 500
    scenario("insufficient_budget", "900 cost exceeds 500 budget.", {"policies": poor})
    scenario("workflow_failure", "Primary IT route fails after HR verification.",
             planning_remove=["primary_route"], rl_search_success=0.1)
    competition = copy.deepcopy(tasks[:1])
    competition += [dict(competition[0], id="T-HR-03", name="Competing HR task")]
    for task in competition:
        task["deadline_slot"] = 1
    one = copy.deepcopy(employees)
    for employee in one:
        if "verify_hr" in employee["permissions"] and employee["id"] != "EMP-007":
            employee["availability_slots"] = []
    scenario("resource_competition", "Two HR tasks need one person in the only slot.",
             {"employees": one, "tasks": competition})
    missing = [d for d in documents if d["id"] not in ("DOC-006", "DOC-007")]
    scenario("missing_records", "No joining records and no HR system entry; verify with an authorised person.",
             {"documents": missing}, uncertainty_evidence=[], hr_system_available=False)
    outdated = copy.deepcopy(documents)
    outdated[5]["timestamp"] = "2025-01-01T09:00:00Z"
    scenario("outdated_records", "The only joining record is stale; the HR system of record is current.",
             {"documents": outdated})


if __name__ == "__main__":
    main()
