"""Department agents and the manager agent that coordinates them.

Each department agent has its own responsibilities (the tasks of its department), tools (an
explicit allow-list checked on every call), knowledge sources (documents filtered by its reader
role before ranking) and access permissions (checked against the policy for every action).
Agents exchange Message objects that carry only completion facts, never source documents.

The manager interprets the request, asks the owning agents for evidence and approval records,
calls the CSP and planner, dispatches planned actions to departments, monitors progress,
replans after failures and writes the final report. Language models only phrase messages and
propose request interpretations; validity and authority come from the algorithm modules.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, replace

from . import integration as glue
from .csp.model import Problem, validate_solution
from .csp.solver import solve
from .io import load_data
from .llm import backend
from .planning.planner import plan, replay
from .request import DEFAULT_REQUESTS, interpret, select_tasks
from .search.document_search import retrieve
from .search.graph_search import Directory

SCENARIOS = ("normal", "missing_records", "conflicting_records", "outdated_records", "approval_pending",
             "approval_rejected", "unavailable_staff", "impossible_deadline", "insufficient_budget",
             "restricted_access", "workflow_failure", "staff_change", "deadline_change")
WORKFLOWS = ("onboarding", "account_recovery")
# Scenarios whose fixture change cannot affect a workflow are refused instead of reported as passes.
NOT_APPLICABLE = {"account_recovery": {"insufficient_budget": "recovery tasks have no cost",
                                       "outdated_records": "recovery evidence comes from tickets, not HR records"}}
LIVE_UPDATES = ("staff_change", "deadline_change")
# Pre-execution deadline updates: tighter but still feasible, so the revised schedule must move work.
DEADLINE_UPDATES = {"onboarding": ("T-ADM-02", 2), "account_recovery": ("RECOVER", 2)}
ROUTE_TASK = {"onboarding": "T-IT-01", "account_recovery": "RECOVER"}
DEFAULT_REQUESTER = {"onboarding": "HR_MANAGER", "account_recovery": "IT_ADMIN"}


@dataclass
class Message:
    sender: str
    recipient: str
    task_id: str
    facts: list[str]
    text: str


class DepartmentAgent:
    department = ""
    reader_role = ""
    tools: tuple[str, ...] = ()
    sources = ("policy documents",)

    def __init__(self, case: "Case") -> None:
        self.case = case
        self.inbox: list[Message] = []

    def call(self, tool: str, **details) -> None:
        """Every tool use is logged; a tool outside the allow-list is refused and logged."""
        allowed = tool in self.tools
        self.case.tool_calls.append(dict(agent=self.department, tool=tool, allowed=allowed, **details))
        if not allowed:
            raise PermissionError(f"The {self.department} agent has no {tool} tool")

    def knowledge(self, query: str, limit: int = 3) -> list[dict]:
        self.call("search_records", query=query)
        return retrieve(self.corpus(), query, self.reader_role, self.case.roles, limit=limit)

    def corpus(self) -> list[dict]:
        return self.case.data["documents"]

    def authorise(self, task: dict, actor: str) -> None:
        """Independent of the CSP: a department only runs its own tasks with permitted staff."""
        employee = self.case.staff.get(actor, {})
        permission = task.get("required_permission")
        granted = self.case.data["policies"]["role_permissions"].get(employee.get("role"), [])
        if task["department"] != self.department or employee.get("department") != self.department:
            raise PermissionError(f"{task['id']} is not {self.department} work for {actor}")
        if permission and not (permission in employee.get("permissions", []) and permission in granted):
            raise PermissionError(f"{actor} lacks {permission}")

    def perform(self, task: dict, actor: str) -> None:
        self.authorise(task, actor)
        self.call(task.get("required_permission") or "record_task", task=task["id"], actor=actor)

    def facts(self, task: dict, actor: str, finish: int) -> list[str]:
        return [f"{actor} completed {task['name']} at slot {finish}.",
                f"{task['name']} finished at slot {finish} under {actor}."]

    def hand_off(self, task: dict, actor: str, finish: int, recipients: list["DepartmentAgent"]) -> Message:
        """Send only completion facts to departments that depend on this task, and Management."""
        facts = self.facts(task, actor, finish)
        received = [m.text for m in self.inbox if m.task_id in task["predecessors"]]
        text = self.case.write(self.department, facts, received)
        for agent in recipients:
            agent.inbox.append(Message(self.department, agent.department, task["id"], facts, text))
        return Message(self.department, ", ".join(a.department for a in recipients), task["id"], facts, text)

    def describe(self) -> dict:
        return dict(department=self.department, reader_role=self.reader_role, tools=list(self.tools),
                    knowledge_sources=list(self.sources))


class HRAgent(DepartmentAgent):
    department, reader_role = "HR", "HR_MANAGER"
    tools = ("search_records", "hr_system", "assess_evidence", "verify_hr")
    sources = ("HR-restricted documents", "HR system of record")

    def verify_identity(self, subject: str) -> list[dict]:
        self.call("search_records", query=f"joining date slot {subject}")
        stages = glue.onboarding_evidence(self.case.data, subject, self.reader_role)
        if len(stages) > 1:
            self.call("hr_system", subject=subject, note=stages[1].get("note", "record read"))
        self.call("assess_evidence", stages=len(stages))
        return stages

    def facts(self, task, actor, finish):
        base = super().facts(task, actor, finish)
        if task["id"] == "T-HR-01":
            belief = self.case.out["evidence"]
            base.append(f"{self.case.subject} identity and joining date verified at "
                        f"{belief['posterior_confidence']:.1%} confidence.")
        return base


class FinanceAgent(DepartmentAgent):
    department, reader_role = "Finance", "FINANCE_MANAGER"
    tools = ("search_records", "approval_register", "budget_check", "check_budget")
    sources = ("finance documents", "approval register")

    def approval_register(self, keys: set[str]) -> dict:
        """Finance owns the approval register; others receive only the entries they need."""
        self.call("approval_register", keys=sorted(keys))
        return {k: copy.deepcopy(v) for k, v in self.case.data["approvals"].items() if k in keys}

    def budget(self) -> dict:
        total = sum(t["cost"] for t in self.case.data["tasks"])
        limit = self.case.data["policies"]["maximum_budget"]
        self.call("budget_check", total=total, limit=limit)
        return dict(total=total, limit=limit, within=total <= limit)


class AdministrationAgent(DepartmentAgent):
    department, reader_role = "Administration", "ADMIN_MANAGER"
    tools = ("search_records", "allocate_desk", "create_admin_record")
    sources = ("administration documents",)


class ITAgent(DepartmentAgent):
    department, reader_role = "IT", "IT_ADMIN"
    tools = ("search_records", "ticket_search", "assess_evidence", "provision_standard_account",
             "issue_equipment", "recover_account", "execute_protected")
    sources = ("IT documents", "EnterpriseBench service tickets")

    def corpus(self):
        return self.case.data["documents"] + glue.tickets()

    def triage(self, ticket: str) -> list[dict]:
        self.call("ticket_search", ticket=ticket)
        stages = glue.recovery_evidence(self.case.data, ticket, self.reader_role)
        self.call("assess_evidence", stages=len(stages))
        return stages

    def execute_protected(self, task: dict, actor: str, state: frozenset, document_status: str,
                          approval_status: str) -> dict:
        """The MDP policy decides verify / request approval / wait / execute / escalate."""
        self.authorise(task, actor)
        self.call("execute_protected", task=task["id"], actor=actor, policy=self.case.policy)
        return glue.tool_execution(self.case.data, task, actor, state, self.case.policy, self.case.seed,
                                   document_status, approval_status, self.case.decision)


class Case:
    """One simulated request. Holds the manager's state and the ledger of agent activity."""

    def __init__(self, data, policy, seed, decision, narration, improved):
        self.data, self.policy, self.seed, self.decision = data, policy, seed, decision
        self.narration, self.improved = narration, improved
        self.llm = backend() if narration else None
        self.tool_calls: list[dict] = []
        self.messages: list[dict] = []
        self.progress: list[dict] = []
        self.roles = set(data["policies"]["role_permissions"])
        self.staff = {e["id"]: e for e in data["employees"]}
        self.subject = None
        self.out: dict = {}
        self.hr, self.finance, self.it = HRAgent(self), FinanceAgent(self), ITAgent(self)
        self.agents: dict[str, DepartmentAgent] = {a.department: a for a in (
            self.hr, self.finance, AdministrationAgent(self), self.it)}

    def write(self, department: str, facts: list[str], received: list[str]) -> str:
        return self.llm.write(department, facts, received) if self.llm else facts[0]

    def track(self, task_id: str, status: str, detail: str = "") -> None:
        self.progress.append(dict(task=task_id, status=status, detail=detail))


class ManagerAgent:
    department = "Management"
    tools = ("interpret_request", "authorise_request", "directory_search", "schedule", "plan", "replan",
             "dispatch", "report")

    def __init__(self, case: Case) -> None:
        self.case = case

    def call(self, tool: str, **details) -> None:
        self.case.tool_calls.append(dict(agent="Management", tool=tool, allowed=tool in self.tools, **details))

    def run(self, workflow_hint: str | None, request: str, scenario: str, requester_role: str | None) -> dict:
        case, data = self.case, self.case.data
        out = case.out
        out.update(scenario=scenario, events=[], plan=[], replans=[], seed=case.seed, request_text=request,
                   agents=[a.describe() for a in case.agents.values()] + [dict(department="Management",
                   reader_role="DIRECTOR", tools=list(self.tools), knowledge_sources=["directory", "agent messages"])])
        self.call("interpret_request")
        reading = interpret(request, data, glue.ticket_ids(), case.llm if case.narration else None)
        out["interpretation"] = asdict(reading)
        workflow = reading.workflow
        out["workflow"] = workflow or workflow_hint
        if reading.clarification:
            return self.finish("NEEDS_CLARIFICATION", reading.clarification)
        if workflow_hint and workflow != workflow_hint:
            return self.finish("NEEDS_CLARIFICATION", f"The request reads as {workflow}, not {workflow_hint}.")
        if scenario in NOT_APPLICABLE.get(workflow, {}):
            raise ValueError(f"{scenario} does not apply to {workflow}: {NOT_APPLICABLE[workflow][scenario]}")
        role = requester_role or data["scenario"].get("requester_role") or DEFAULT_REQUESTER[workflow]
        out["role"] = role
        if role not in case.roles:
            raise ValueError("Unknown requester role")
        allowed = data["policies"]["request_roles"][workflow]
        self.call("authorise_request", role=role, permitted_roles=allowed)
        if role not in allowed:
            return self.finish("ACCESS_DENIED", f"{role} may not open an {workflow.replace('_', ' ')} case; "
                                                f"allowed roles are {', '.join(allowed)}.")
        case.subject = reading.subject
        if workflow == "account_recovery":
            glue.recovery_case(data, scenario)
        data["tasks"] = select_tasks(data["tasks"], reading.features)
        reading.tasks = [t["id"] for t in data["tasks"]]
        out["interpretation"]["tasks"] = reading.tasks
        for task in data["tasks"]:
            case.track(task["id"], "pending")

        # Evidence from the owning department, then the reviewer from the directory.
        stages = (case.it.triage(reading.subject) if workflow == "account_recovery"
                  else case.hr.verify_identity(reading.subject))
        belief = stages[-1]["belief"]
        out["evidence_stages"] = stages
        out["evidence"] = belief
        directory = Directory(data["employees"], case.roles, data["policies"]["graph_links"])
        self.call("directory_search")
        start = "EMP-014" if workflow == "account_recovery" else reading.subject
        path = directory.find(start, role="IT_MANAGER" if workflow == "account_recovery" else "HR_MANAGER",
                              requester_role=role)
        out["search"] = dict(matches=stages[0].get("matches", []), directory=asdict(path))
        if belief["decision"] != "ACCEPT_EVIDENCE" or (workflow == "account_recovery" and belief["candidate_value"] != "account_issue"):
            reviewer = path.path[-1] if path.path else "an authorised reviewer"
            tried = " and ".join(s["source"] for s in stages)
            what = ("does not describe an account-access problem" if belief["decision"] == "ACCEPT_EVIDENCE"
                    else f"is at {belief['posterior_confidence']:.1%} confidence after checking the {tried}")
            return self.finish("NEEDS_VERIFICATION", f"The evidence {what}. Route it to {reviewer} for verification.")

        # Approvals come from Finance's register; the CSP decides what they allow.
        finance = case.finance
        keys = {t["approval_key"] for t in data["tasks"] if t.get("approval_key")}
        data["approvals"] = finance.approval_register(keys)
        out["budget"] = finance.budget()
        self.call("schedule", solver="mrv_forward" if case.improved else "plain")
        problem = Problem.from_data(data)
        solution = solve(problem, case.improved, allow_pending=True)
        out["schedule"] = asdict(solution)
        if solution.status != "SAT":
            return self.finish(solution.status, " ".join(solution.reasons))
        if validate_solution(problem, solution.assignment, allow_pending=True):
            raise RuntimeError("Schedule failed verification")
        pending = {k for k in keys if data["approvals"][k]["status"] == "pending"}
        out["conditions"] = solution.conditions
        route = ROUTE_TASK[workflow]
        tasks = {t["id"]: t for t in data["tasks"]}
        protected = next((t["id"] for t in data["tasks"] if t.get("approval_key")), route)

        def build(allocation):
            self.call("plan")
            return glue.bind_plan(data, allocation, route, pending)

        def remaining(domain, ids, current):
            result = plan(replace(domain, initial=current))
            if result.status != "SOLVED":
                return None
            # Execute in finish-slot order (CSP), ties in planner order; the report goes last.
            def finish_slot(action):
                tid = ids[action.name]
                return float("inf") if tid == glue.REPORT else solution.assignment[tid][1] + tasks[tid]["duration_slots"]
            ordered = tuple(sorted(result.actions, key=finish_slot))
            replay(current, ordered, domain.goal)
            return list(ordered)

        domain, ids = build(solution.assignment)
        state = domain.initial
        actions = remaining(domain, ids, state)
        out["plan"] = [a.name for a in actions or []]
        if scenario in LIVE_UPDATES:
            # An external update arrives after planning and before the first action.
            old_schedule = out["schedule"]
            if scenario == "staff_change":
                lost = solution.assignment[route][0]
                case.staff[lost]["availability_slots"] = []
                change = f"{lost} became unavailable."
            else:
                tid, deadline = DEADLINE_UPDATES[workflow]
                tasks[tid]["deadline_slot"] = deadline
                change = f"{tid} must now finish by slot {deadline}."
            self.call("replan", reason=change)
            solution = solve(Problem.from_data(data), case.improved, allow_pending=True)
            out["schedule"] = asdict(solution)
            out["previous_schedule"] = old_schedule
            if solution.status != "SAT":
                out["replans"].append(dict(failure=change, revised=[]))
                return self.finish(solution.status, change + " " + " ".join(solution.reasons))
            domain, ids = build(solution.assignment)
            state = domain.initial
            actions = remaining(domain, ids, state)
            out["replans"].append(dict(failure=change, revised=[a.name for a in actions or []]))

        while actions:
            action = actions.pop(0)
            tid = ids[action.name]
            if tid == glue.REPORT:
                state = action.apply(state)
                continue
            task = tasks[tid]
            actor, start = solution.assignment[tid]
            agent = case.agents[task["department"]]
            self.call("dispatch", task=tid, to=agent.department, actor=actor)
            if scenario == "workflow_failure" and tid == route and "primary_route" in action.preconditions:
                case.track(tid, "failed", "primary route failed before committing effects")
                state = state - {"primary_route"}
                self.call("replan", reason=f"{action.name} failed")
                actions = remaining(domain, ids, state)
                out["replans"].append(dict(failure=action.name, revised=[a.name for a in actions or []]))
                continue
            case.track(tid, "running", actor)
            if tid == protected:
                verifier = "TRIAGE" if workflow == "account_recovery" else "T-HR-01"
                document = ("missing" if "done:" + verifier not in state else
                            "conflict" if belief["conflicts"] else "present")
                key = task.get("approval_key")
                approval = data["approvals"][key]["status"] if key else "approved"
                execution = case.it.execute_protected(task, actor, state, document, approval)
                out["execution"] = execution
                if key and approval == "pending":
                    out["approval_event"] = dict(key=key, decision=execution["approval_status"],
                        source="simulated external director" + (" (chosen in UI)" if case.decision else " (sampled)"))
                if not execution["completed"]:
                    case.track(tid, "blocked", execution["approval_status"])
                    if execution["approval_status"] == "rejected":
                        return self.finish("BLOCKED_BY_EXTERNAL_APPROVAL",
                                           f"The director rejected the {key} request; IT stopped before {task['name'].lower()}.")
                    return self.finish("ESCALATED", f"IT handed {tid} to a human before changing the protected resource.")
            else:
                agent.perform(task, actor)
            state = action.apply(state)
            finish_slot = start + task["duration_slots"]
            case.track(tid, "done", f"slot {finish_slot}")
            event = dict(id=tid, name=action.name, actor=actor, department=task["department"], start=start,
                         finish=finish_slot)
            if case.narration:
                dependants = {tasks[t]["department"] for t in tasks if tid in tasks[t]["predecessors"]}
                recipients = [case.agents[d] for d in sorted(dependants)]
                event["received"] = [m.text for m in agent.inbox if m.task_id in task["predecessors"]]
                message = agent.hand_off(task, actor, finish_slot, recipients)
                event["message"] = message.text
                case.messages.append(asdict(message))
            out["events"].append(event)
        if not domain.goal <= state:
            return self.finish("NO_PLAN", "The available routes cannot reach the case goal.")
        return self.finish("COMPLETED", f"All {len(tasks)} scheduled tasks completed in the simulation.")

    def finish(self, status: str, reason: str) -> dict:
        case, out = self.case, self.case.out
        out.update(status=status, reason=reason, tool_calls=case.tool_calls, messages=case.messages,
                   progress=case.progress)
        self.call("report")
        done = [e["id"] for e in out.get("events", [])]
        out["report"] = dict(
            status=status, reason=reason, request=out.get("request_text"), workflow=out.get("workflow"),
            requester_role=out.get("role"), subject=case.subject,
            subtasks=out.get("interpretation", {}).get("tasks", []), completed=done,
            not_completed=[t for t in out.get("interpretation", {}).get("tasks", []) if t not in done],
            evidence=None if "evidence" not in out else dict(
                decision=out["evidence"]["decision"], confidence=out["evidence"]["posterior_confidence"],
                value=out["evidence"]["candidate_value"], conflicts=out["evidence"]["conflicts"],
                sources=[s["source"] for s in out.get("evidence_stages", [])]),
            conditions=out.get("conditions", []), approval=out.get("approval_event"),
            replans=out.get("replans", []), tool_calls=len(case.tool_calls), messages=len(case.messages),
            interpreter=out.get("interpretation", {}).get("interpreter"),
            language_model=case.llm.name if case.llm else None)
        if case.narration:
            notes = []
            for name, agent in case.agents.items():
                events = [e for e in out["events"] if e["department"] == name]
                if events:
                    last = events[-1]
                    facts = [f"{name} completed {', '.join(e['name'] for e in events)}.",
                             f"{last['actor']} finished {last['name']} at slot {last['finish']}.",
                             f"{name} finished {len(events)} scheduled tasks by slot {last['finish']}."]
                    notes.append(dict(agent=name, text=case.write(name, facts, [e["message"] for e in events])))
            received = [n["text"] for n in notes]
            overview = case.write("Management", [reason, f"{status}. {reason}"], received)
            notes.append(dict(agent="Management", text=overview))
            out["handoffs"] = notes
        return out


def run_case(case: str | None = "onboarding", scenario: str = "normal", policy: str = "q_learning", seed: int = 7,
             narration: bool = True, improved: bool = True, external_decision: str | None = None,
             request: str | None = None, requester_role: str | None = None) -> dict:
    """Run one request through the manager and department agents. Each call starts from fixtures."""
    if (case is not None and case not in WORKFLOWS) or scenario not in SCENARIOS or policy not in ("rules", "q_learning"):
        raise ValueError("Unknown workflow, scenario or policy")
    if case is None and not request:
        raise ValueError("Give a workflow or a request")
    if external_decision and (scenario != "approval_pending" or external_decision not in ("approved", "rejected")):
        raise ValueError("External decisions apply only to the pending approval scenario")
    data = load_data(scenario="normal" if scenario in LIVE_UPDATES else scenario)
    data["scenario"]["name"] = scenario
    state = Case(data, policy, seed, external_decision, narration, improved)
    return ManagerAgent(state).run(case, request or DEFAULT_REQUESTS[case], scenario, requester_role)
