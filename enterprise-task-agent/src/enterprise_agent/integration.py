"""Glue between the five algorithm packages. Agents call these; the packages never call each other."""
from __future__ import annotations

import re
from dataclasses import asdict, replace
from functools import lru_cache

from .io import ROOT, load_data, read_json
from .search.document_search import retrieve
from .uncertainty.bayesian import infer
from .planning.model import Action, PlanningProblem
from .rl.environment import WorkflowEnv
from .rl.baseline import rule_policy
from .rl.q_learning import train, TrainingConfig, greedy

REPORT = "REPORT"
SOURCE_CLASS = {"record": "official", "email": "email", "ticket": "ticket"}
ACCOUNT_ISSUE = re.compile(r"\b(?:email account|mailbox|password|locked out|account (?:is |has been |was )?locked"
                           r"|log ?in|sign ?in|outlook)\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def tickets() -> list[dict]:
    records = read_json(ROOT / "data/enterprisebench/it_tickets.json")
    return [dict(id=f"EB-{r['id']}", title=f"IT ticket {r['id']}", body=r["Issue"],
                 allowed_roles=["IT_MANAGER", "IT_ADMIN"], origin_id=f"EB-{r['id']}",
                 timestamp=r["assigned_date"]) for r in records]


def ticket_ids() -> set[str]:
    return {t["id"][3:] for t in tickets()}


@lru_cache(maxsize=4)
def learned_policy(search_success: float):
    """Q-table trained on the environment the IT agent is about to act in.

    Training is cheap (about a second), so a scenario that changes the environment, such as
    unreliable record search, gets a policy fitted to it. The fixed rules cannot adapt.
    """
    model = read_json(ROOT / "data/mdp_model.json")
    model["search_success"] = search_success
    env = WorkflowEnv.from_data(load_data(), model, distribution=True)
    return train(env, TrainingConfig())[0]


def recovery_case(data: dict, scenario: str) -> None:
    """Coursework extension for published service tickets, with an explicit local recovery policy."""
    policy = data["policies"]
    policy["required_approvers"]["recovery"] = "DIRECTOR"
    policy["approval_actions"]["recover_account"] = "recovery"
    for role in ("IT_ADMIN", "IT_MANAGER"):
        policy["role_permissions"][role].append("recover_account")
    for employee in data["employees"]:
        if employee["role"] in ("IT_ADMIN", "IT_MANAGER"):
            employee["permissions"].append("recover_account")
    status = {"approval_rejected": "rejected", "approval_pending": "pending"}.get(scenario, "approved")
    data["approvals"]["recovery"] = dict(status=status, required_approver_role="DIRECTOR",
        approver_id="EMP-001" if status == "approved" else None, source="external_fixture")
    tasks = []
    for tid, name, dept, role, permission, pred, key in [
        ("TRIAGE", "Verify ticket", "IT", "IT_ADMIN", "provision_standard_account", [], None),
        ("RECOVER", "Restore standard account", "IT", "IT_ADMIN", "recover_account", ["TRIAGE"], "recovery"),
        ("CLOSE", "Record service closure", "Administration", "ADMIN_OFFICER", "create_admin_record", ["RECOVER"], None)]:
        tasks.append(dict(id=tid, name=name, department=dept, eligible_roles=[role], required_permission=permission,
                          predecessors=pred, approval_key=key, duration_slots=1, cost=0, feature=None,
                          deadline_slot=1 if scenario == "impossible_deadline" else 8))
    data["tasks"] = tasks


def onboarding_evidence(data: dict, subject: str, reader_role: str) -> list[dict]:
    """Stage 1 + stage 2 evidence for the joining date, as the HR agent sees it."""
    model = read_json(ROOT / "data/evidence_model.json")
    roles = set(data["policies"]["role_permissions"])
    query = f"joining date slot {subject}"
    hits = retrieve(data["documents"], query, reader_role, roles, limit=len(data["documents"]))
    visible = {h["id"] for h in hits}
    evidence = []
    for document in data["documents"]:
        found = re.search(r"joining date slot (\d+)", document["body"])
        about = subject in document["title"] + " " + document["body"]
        if document["id"] in visible and found and about and document.get("source_type") in SOURCE_CLASS:
            evidence.append(dict(value="slot_" + found[1], origin_id=document["origin_id"],
                                 timestamp=document["timestamp"], source_class=SOURCE_CLASS[document["source_type"]],
                                 document=document["id"]))
    stages: list[dict] = [dict(source="document repository", query=query, matches=hits[:3],
                   evidence=evidence, belief=infer(model["hypotheses"], evidence, model))]
    if stages[0]["belief"]["decision"] == "ACCEPT_EVIDENCE":
        return stages
    # Not enough confidence: obtain more evidence from the HR system of record before
    # asking a person. Access is checked against the record's own role list.
    record = read_json(ROOT / "data/hr_system.json").get(subject)
    if not data["scenario"].get("hr_system_available", True) or record is None:
        stages.append(dict(source="HR system of record", query=subject, evidence=[], belief=stages[0]["belief"],
                           note=f"No HR system entry for {subject}."))
    elif reader_role not in record["allowed_roles"]:
        stages.append(dict(source="HR system of record", query=subject, evidence=[], belief=stages[0]["belief"],
                           note=f"{reader_role} may not read the HR system."))
    else:
        extra = dict(value=record["value"], origin_id=record["origin_id"], timestamp=record["updated"],
                     source_class=record["source_class"], document=record["origin_id"])
        combined = evidence + [extra]
        stages.append(dict(source="HR system of record", query=subject, evidence=[extra],
                           belief=infer(model["hypotheses"], combined, model)))
    return stages


def recovery_evidence(data: dict, ticket: str, reader_role: str) -> list[dict]:
    """Stage 1 evidence that the ticket reports an account-access problem, as IT sees it."""
    model = read_json(ROOT / "data/evidence_model.json")
    roles = set(data["policies"]["role_permissions"])
    record_id = f"EB-{ticket}"
    missing = data["scenario"]["name"] == "missing_records"
    corpus = [d for d in tickets() if not (missing and d["id"] == record_id)]
    hits = retrieve(corpus, f"ticket {ticket}", reader_role, roles, limit=3)
    priors = {"account_issue": .5, "other": .5}
    evidence = []
    record = next((d for d in corpus if d["id"] == record_id), None)
    if record and any(h["id"] == record_id for h in hits):
        # Historical replay: freshness is evaluated at the ticket date.
        model = dict(model, as_of=record["timestamp"], accept_threshold=.80)
        value = "account_issue" if ACCOUNT_ISSUE.search(record["body"]) else "other"
        evidence.append(dict(value=value, origin_id=record["id"], timestamp=record["timestamp"],
                             source_class="ticket", document=record["id"]))
        if data["scenario"]["name"] == "conflicting_records":
            other = "other" if value == "account_issue" else "account_issue"
            evidence.append(dict(evidence[0], origin_id="LOCAL-COUNTERREPORT", value=other, document="LOCAL-COUNTERREPORT"))
    return [dict(source="EnterpriseBench service tickets", query=f"ticket {ticket}", matches=hits,
                 evidence=evidence, belief=infer(priors, evidence, model))]


def bind_plan(data: dict, allocation: dict, route_task: str, pending: set[str]):
    """STRIPS actions bound to the CSP allocation.

    Approved keys become initial facts. A pending key adds no fact: its task is planned as
    conditional and the authority check moves to execution, where only an external decision
    observed by the MDP lets the protected effect commit.
    """
    facts = {"primary_route", "fallback_route"}
    for employee in data["employees"]:
        for p in set(employee["permissions"]) & set(data["policies"]["role_permissions"][employee["role"]]):
            facts.add(f"permission:{employee['id']}:{p}")
    actions, task_ids = [], {}
    for task in data["tasks"]:
        tid = task["id"]
        actor, _ = allocation[tid]
        required = {f"done:{p}" for p in task["predecessors"]}
        key = task.get("approval_key")
        if key and key not in pending:
            facts.add("approval:" + key)  # CSP validated the approver's role and provenance.
        variants = ("primary", "fallback") if tid == route_task else ("",)
        for route in variants:
            name = task["name"] + (f" ({route})" if route else "")
            pre = required | ({route + "_route"} if route else set())
            actions.append(Action(name, frozenset(pre), frozenset({"done:" + tid}),
                cost=3 if route == "fallback" else 1, resources=frozenset({actor}), actor_id=actor,
                required_permission=task["required_permission"], approval_key=None if key in pending else key))
            task_ids[name] = tid
    done = frozenset("done:" + t["id"] for t in data["tasks"])
    actions.append(Action("Prepare final report", done, frozenset({"report_prepared"}),
                          resources=frozenset({"Management"}), actor_id="Management"))
    task_ids["Prepare final report"] = REPORT
    return PlanningProblem(frozenset(facts), tuple(actions), done | {"report_prepared"}), task_ids


def tool_execution(data: dict, task: dict, actor: str, state: frozenset, policy: str, seed: int,
                   document_status: str, approval_status: str, decision: str | None = None) -> dict:
    """Run the IT agent's tool loop for a protected operation in the finite MDP."""
    model = read_json(ROOT / "data/mdp_model.json")
    model["search_success"] = data["scenario"].get("rl_search_success", model["search_success"])
    if decision:  # A decision supplied in the UI fixes the external WAIT outcome.
        model["external_approval"] = {s: float(s == decision) for s in ("approved", "pending", "rejected")}
    permission = f"permission:{actor}:{task['required_permission']}" in state and data["scenario"].get("rl_permission", True)
    funded = sum(t["cost"] for t in data["tasks"]) <= data["policies"]["maximum_budget"]
    env = WorkflowEnv(model, permission=permission, approval=approval_status, distribution=False,
                      budget_available=funded)
    env.state = replace(env.reset(seed), document_status=document_status)
    table = learned_policy(model["search_success"]) if policy == "q_learning" else None
    trace = []
    while True:
        before = env.state
        action = rule_policy(before) if table is None else greedy(table, before)
        after, reward, ended, truncated, info = env.step(action)
        trace.append(dict(action=action.value, before=asdict(before), after=asdict(after), reward=reward, event=info["event"]))
        if ended or truncated:
            return dict(completed=after.account_created, approval_status=after.approval_status,
                        trace=trace, policy=policy, actor=actor, tool_calls=len(trace),
                        total_reward=sum(t["reward"] for t in trace))
