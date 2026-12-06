"""Turn a free-text request into a workflow, a subject and the subtasks it needs.

The grounded parser always runs. With the Claude backend the model proposes an interpretation
and the parser checks it: the workflow must agree with the parser whenever the parser has a
clear signal, and the subject must appear in the request text and exist in the records. A
disagreement is not resolved by guessing; the case is returned for clarification.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

DEFAULT_REQUESTS = {
    "onboarding": "Onboard incoming employee EMP-017 with a laptop and a desk.",
    "account_recovery": "Restore the email account reported in ticket 900.",
}
FEATURES = {
    "equipment": ("laptop", "equipment", "workstation", "computer", "device", "hardware", "monitor"),
    "desk": ("desk", "workspace", "seat", "seating", "office space", "cubicle"),
}
WORKFLOW_CUES = {
    "onboarding": ("onboard", "new hire", "joiner", "joining", "joins", "incoming", "hired", "starts", "induction"),
    "account_recovery": ("locked", "password", "log in", "login", "sign in", "recover", "restore",
                         "mailbox", "email account", "unlock", "reset", "access my", "cannot access", "can't access"),
}
NEGATION = re.compile(r"\b(?:no|not|without|don't|doesn't|dont|never|skip|own)\b")
LIMITING = re.compile(r"\b(?:only|just)\b")
EMPLOYEE_ID = re.compile(r"\bEMP-\d{3}\b", re.IGNORECASE)
TICKET_ID = re.compile(r"\b(?:ticket\s*(?:#|no\.?|number)?\s*|EB-)(\d+)\b", re.IGNORECASE)


@dataclass
class Interpretation:
    request: str
    workflow: str | None
    subject: str | None
    features: dict[str, bool]
    tasks: list[str] = field(default_factory=list)
    clarification: str | None = None
    interpreter: str = "grounded parser"
    notes: list[str] = field(default_factory=list)


def _clauses(text: str) -> list[str]:
    return [c.strip() for c in re.split(r"[.;,:!?]|\bbut\b|\bhowever\b", text) if c.strip()]


def _mentions(clause: str, words: tuple[str, ...]) -> list[int]:
    return [m.start() for w in words for m in re.finditer(r"\b" + re.escape(w) + r"s?\b", clause)]


def parse_features(text: str) -> tuple[dict[str, bool], list[str]]:
    """Clause-level negation: 'no desk' or 'their own laptop' excludes; 'only an IT account'
    excludes unmentioned items; otherwise the standard checklist (all items) applies."""
    lowered = text.lower()
    positive = {f: False for f in FEATURES}
    negative = {f: False for f in FEATURES}
    limited = False
    for clause in _clauses(lowered):
        limited |= bool(LIMITING.search(clause))
        for feature, words in FEATURES.items():
            for start in _mentions(clause, words):
                negated = bool(NEGATION.search(clause[:start]))
                (negative if negated else positive)[feature] = True
    notes, result = [], {}
    for feature in FEATURES:
        if positive[feature] and negative[feature]:
            result[feature] = None
            notes.append(f"{feature}: both requested and declined")
        elif negative[feature]:
            result[feature] = False
            notes.append(f"{feature}: declined in the request")
        elif positive[feature]:
            result[feature] = True
            notes.append(f"{feature}: requested")
        else:
            result[feature] = not limited
            notes.append(f"{feature}: not mentioned; " + ("request limits its scope" if limited else "standard checklist"))
    return result, notes


def parse_workflow(text: str) -> tuple[str | None, str | None, list[str]]:
    lowered = text.lower()
    employee = EMPLOYEE_ID.search(text)
    ticket = TICKET_ID.search(text)
    scores = {w: sum(cue in lowered for cue in cues) for w, cues in WORKFLOW_CUES.items()}
    scores["onboarding"] += bool(employee)
    scores["account_recovery"] += bool(ticket)
    notes = [f"cue score {w}={s}" for w, s in scores.items()]
    best = max(scores.values())
    leaders = [w for w, s in scores.items() if s == best]
    workflow = leaders[0] if best > 0 and len(leaders) == 1 else None
    subject = None
    if workflow == "onboarding" and employee:
        subject = employee[0].upper()
    elif workflow == "account_recovery" and ticket:
        subject = ticket[1]
    return workflow, subject, notes


def select_tasks(tasks: list[dict], features: dict[str, bool]) -> list[dict]:
    """Keep required tasks and tasks for requested features; drop links to removed tasks."""
    kept = [dict(t) for t in tasks if not t.get("feature") or features.get(t["feature"])]
    ids = {t["id"] for t in kept}
    for task in kept:
        task["predecessors"] = [p for p in task["predecessors"] if p in ids]
    return kept


def interpret(text: str, data: dict, ticket_ids: set[str], model=None) -> Interpretation:
    text = (text or "").strip()[:1000]
    workflow, subject, notes = parse_workflow(text)
    features, feature_notes = parse_features(text)
    result = Interpretation(text, workflow, subject, features, notes=notes + feature_notes)
    proposal = model.interpret(text, catalogue(data)) if model is not None else None
    if model is not None and proposal:
        result.interpreter = f"{model.name}, checked by the grounded parser"
        result.notes.append("model rationale: " + proposal.get("rationale", "")[:300])
        proposed = proposal.get("workflow")
        if proposed == "unsupported":
            result.workflow = None
        elif workflow is None or proposed == workflow:
            result.workflow = proposed
        else:
            result.clarification = f"The model read this as {proposed} but the request cues indicate {workflow}."
            return result
        raw = str(proposal.get("subject", "")).strip()
        if raw and raw.lower() in text.lower():
            result.subject = raw.upper() if result.workflow == "onboarding" else re.sub(r"\D", "", raw)
        elif raw:
            result.notes.append(f"model subject {raw!r} does not appear in the request; ignored")
        # The model reads phrasing ("they already have a laptop") better than keyword negation.
        # Item selection grants nothing: equipment still needs the director's approval, so the
        # model's reading is used and any disagreement is recorded for the report.
        for feature in FEATURES:
            if features[feature] is not None and features[feature] != proposal.get(feature):
                result.notes.append(f"{feature}: parser read {features[feature]}, model read {proposal.get(feature)}; used the model")
            features[feature] = bool(proposal.get(feature))
    if result.workflow is None:
        result.clarification = "Say whether this is an onboarding or an account recovery request."
        return result
    if result.workflow == "onboarding":
        staff = {e["id"]: e for e in data["employees"]}
        if not result.subject or result.subject not in staff:
            result.clarification = "Name the incoming employee by ID (for example EMP-017)."
        elif staff[result.subject].get("employment_status") != "incoming":
            result.clarification = f"{result.subject} is not an incoming employee."
        elif any(v is None for v in features.values()):
            unclear = [f for f, v in features.items() if v is None]
            result.clarification = "Confirm whether to include: " + ", ".join(unclear) + "."
    else:
        result.features = {f: False for f in FEATURES}
        if not result.subject or result.subject not in ticket_ids:
            result.clarification = "Give the service ticket number for the locked account."
    return result


def catalogue(data: dict) -> dict:
    """What the model may choose from. No records, only task names and optional features."""
    return {
        "onboarding": {"subject": "incoming employee ID, e.g. EMP-017",
                       "optional_items": {f: [t["name"] for t in data["tasks"] if t.get("feature") == f]
                                          for f in FEATURES},
                       "always": [t["name"] for t in data["tasks"] if not t.get("feature")]},
        "account_recovery": {"subject": "service ticket number, e.g. 900",
                             "always": ["Verify ticket", "Restore standard account", "Record service closure"]},
    }
