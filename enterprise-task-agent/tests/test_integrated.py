import pytest
from enterprise_agent.workflow import run_case, tickets, search


@pytest.mark.parametrize("case,count", [("onboarding", 7), ("account_recovery", 3)])
def test_normal_task_handoffs_and_execution(case, count):
    run = run_case(case)
    assert run["status"] == "COMPLETED" and len(run["events"]) == count
    assert run["handoffs"][-1]["agent"] == "Management"
    assert all(e["message"] for e in run["events"])
    assert run["events"][-1]["received"]
    for event in run["events"]:
        assert run["schedule"]["assignment"][event["id"]] == (event["actor"], event["start"])
    assert run["execution"]["trace"][-1]["action"] == "EXECUTE_IT_TASK"
    assert run["execution"]["trace"][-1]["before"]["verified"]
    assert run["execution"]["trace"][-1]["before"]["approval_status"] == "approved"
    assert run["plan"][-1] == "Prepare final report"
    assert run["report"]["completed"] == [e["id"] for e in run["events"]] and not run["report"]["not_completed"]


@pytest.mark.parametrize("scenario,expected", [
    ("missing_records", "NEEDS_VERIFICATION"), ("approval_rejected", "BLOCKED_BY_EXTERNAL_APPROVAL"),
    ("impossible_deadline", "UNSAT"), ("unavailable_staff", "UNSAT"), ("insufficient_budget", "UNSAT"),
    ("restricted_access", "ACCESS_DENIED")])
def test_preflight_prevents_all_execution(scenario, expected):
    r = run_case(scenario=scenario, narration=False)
    assert r["status"] == expected and r["events"] == [] and "execution" not in r


def test_restricted_requester_is_refused_before_any_record_is_read():
    r = run_case(scenario="restricted_access", narration=False)
    assert r["role"] == "EMPLOYEE" and "evidence" not in r
    assert not any(c["tool"] == "search_records" for c in r["tool_calls"])


def test_low_confidence_obtains_more_evidence_before_asking_a_person():
    outdated = run_case(scenario="outdated_records", narration=False)
    assert [s["source"] for s in outdated["evidence_stages"]] == ["document repository", "HR system of record"]
    assert outdated["evidence_stages"][0]["belief"]["decision"] != "ACCEPT_EVIDENCE"
    assert outdated["evidence"]["decision"] == "ACCEPT_EVIDENCE" and outdated["status"] == "COMPLETED"
    missing = run_case(scenario="missing_records", narration=False)
    assert len(missing["evidence_stages"]) == 2 and missing["status"] == "NEEDS_VERIFICATION"
    normal = run_case(narration=False)
    assert len(normal["evidence_stages"]) == 1  # Enough confidence: no extra lookups.


def test_conflict_is_resolved_by_reliability_and_rechecked_by_it():
    r = run_case(scenario="conflicting_records", narration=False)
    assert r["evidence"]["conflicts"] and r["evidence"]["candidate_value"] == "slot_2"
    assert r["execution"]["trace"][0]["before"]["document_status"] == "conflict"


@pytest.mark.parametrize("case", ["onboarding", "account_recovery"])
def test_fallback_and_staff_reassignment(case):
    r = run_case(case, "workflow_failure", narration=False)
    assert r["status"] == "COMPLETED" and "primary" in r["replans"][0]["failure"]
    assert any("fallback" in e["name"] for e in r["events"])
    r = run_case(case, "staff_change", narration=False)
    assert r["status"] == "COMPLETED" and r["schedule"]["assignment"] != r["previous_schedule"]["assignment"]
    r = run_case(case, "deadline_change", narration=False)
    assert r["status"] == "COMPLETED" and r["replans"]
    task = next(t for t in ("T-ADM-02", "RECOVER") if t in r["schedule"]["assignment"])
    assert r["schedule"]["assignment"][task][1] + 1 <= 2


def test_deadline_change_moves_work_in_the_revised_schedule():
    r = run_case("onboarding", "deadline_change", narration=False)
    assert r["schedule"]["assignment"]["T-ADM-02"] != r["previous_schedule"]["assignment"]["T-ADM-02"]


@pytest.mark.parametrize("case,blocked_after", [("onboarding", 4), ("account_recovery", 1)])
def test_pending_approval_is_requested_and_awaited_by_the_policy(case, blocked_after):
    for decision, expected in [("approved", "COMPLETED"), ("rejected", "BLOCKED_BY_EXTERNAL_APPROVAL")]:
        r = run_case(case, "approval_pending", external_decision=decision, narration=False)
        actions = [t["action"] for t in r["execution"]["trace"]]
        assert r["status"] == expected and r["approval_event"]["decision"] == decision
        assert "REQUEST_APPROVAL" in actions and "WAIT_APPROVAL" in actions
        assert r["conditions"]
        if decision == "rejected":
            assert len(r["events"]) == blocked_after and actions[-1] == "ESCALATE"
    with pytest.raises(ValueError):
        run_case(external_decision="approved")


def test_scenarios_that_cannot_apply_are_refused():
    for scenario in ("insufficient_budget", "outdated_records"):
        with pytest.raises(ValueError, match="does not apply"):
            run_case("account_recovery", scenario, narration=False)


def test_free_text_request_selects_subtasks():
    r = run_case(None, request="EMP-017 starts Monday and only needs an IT account.", narration=False)
    assert r["status"] == "COMPLETED"
    assert r["interpretation"]["tasks"] == ["T-HR-01", "T-ADM-02", "T-IT-01", "T-HR-02"]
    assert "T-IT-02" not in r["schedule"]["assignment"]
    # Without equipment there is no approval to wait for, so a pending approval does not block.
    r = run_case(None, scenario="approval_pending", request="Onboard EMP-017, no laptop needed.", narration=False)
    assert r["status"] == "COMPLETED" and not r["conditions"]


@pytest.mark.parametrize("request_text,status", [
    ("hello", "NEEDS_CLARIFICATION"),
    ("Please onboard EMP-005", "NEEDS_CLARIFICATION"),
    ("Onboard EMP-017 with a desk but no desk", "NEEDS_CLARIFICATION"),
    ("My mailbox is locked, ticket 717", "NEEDS_VERIFICATION"),  # 717 is a VPN ticket
    ("Password reset needed, I am locked out of email (ticket 1955).", "COMPLETED"),
])
def test_unclear_or_mismatched_requests_are_not_guessed(request_text, status):
    assert run_case(None, request=request_text, narration=False)["status"] == status


def test_benchmark_retrieval_does_not_disclose_tickets_to_other_roles():
    assert len(tickets()) == 163
    assert search("email account ticket 900", "IT_ADMIN")["matches"][0]["id"] == "EB-900"
    assert all(not r["id"].startswith("EB-") for r in search("email account ticket 900", "EMPLOYEE")["matches"])
    r = run_case("account_recovery", "conflicting_records", narration=False)
    assert r["status"] == "NEEDS_VERIFICATION" and r["events"] == []
