"""Department agents: tool allow-lists, permissions, need-to-know messages, language-model checks."""
import json
from types import SimpleNamespace

import pytest

from enterprise_agent.agents import Case, run_case
from enterprise_agent.io import load_data
from enterprise_agent.llm import ClaudeModel, grounded
from enterprise_agent.request import interpret, parse_features, parse_workflow


def case(scenario="normal"):
    data = load_data(scenario=scenario)
    data["scenario"]["name"] = scenario
    return Case(data, "rules", 7, None, narration=False, improved=True)


def task(tid):
    return next(t for t in load_data()["tasks"] if t["id"] == tid)


def test_each_agent_refuses_tools_outside_its_allow_list():
    c = case()
    with pytest.raises(PermissionError):
        c.finance.call("issue_equipment")
    with pytest.raises(PermissionError):
        c.agents["Administration"].call("approval_register")
    assert c.tool_calls[-1]["allowed"] is False


def test_agents_refuse_other_departments_work_and_unpermitted_staff():
    c = case()
    with pytest.raises(PermissionError, match="not IT work"):
        c.it.perform(task("T-HR-01"), "EMP-002")
    with pytest.raises(PermissionError, match="not HR work"):
        c.hr.perform(task("T-HR-01"), "EMP-013")  # An IT admin cannot verify HR data.
    c.staff["EMP-013"]["permissions"] = []
    with pytest.raises(PermissionError, match="lacks"):
        c.it.perform(task("T-IT-01"), "EMP-013")


def test_knowledge_is_filtered_by_each_agents_reader_role():
    c = case()
    hr = {m["id"] for m in c.hr.knowledge("joining record EMP-017", limit=22)}
    it = {m["id"] for m in c.it.knowledge("joining record EMP-017", limit=22)}
    assert "DOC-006" in hr and "DOC-006" not in it
    assert not [m for m in c.it.knowledge("payroll salary bank", limit=22) if m["id"] == "DOC-005"]
    assert any(m["id"].startswith("EB-") for m in c.it.knowledge("email account locked", limit=5))
    assert not any(m["id"].startswith("EB-") for m in c.hr.knowledge("email account locked", limit=5))


def test_messages_carry_completion_facts_only_and_reach_dependants():
    r = run_case(narration=True)
    hr_message = next(m for m in r["messages"] if m["task_id"] == "T-HR-01")
    assert set(hr_message["recipient"].split(", ")) == {"Administration", "Finance", "IT"}
    text = " ".join(m["text"] + " ".join(m["facts"]) for m in r["messages"])
    for secret in ("73000", "FAKE-017", "disciplinary", "joining date slot 2 employee onboarding"):
        assert secret not in text


def test_finance_shares_only_the_approval_entries_needed():
    c = case()
    c.data["approvals"]["unrelated"] = {"status": "approved"}
    assert set(c.finance.approval_register({"equipment"})) == {"equipment"}


def test_grounding_check_rejects_invented_identifiers():
    facts = ["EMP-013 completed Issue equipment at slot 3."]
    assert grounded("EMP-013 issued the equipment at slot 3.", facts)
    assert not grounded("EMP-099 issued the equipment at slot 3.", facts)
    assert not grounded("EMP-013 issued it at slot 4.", facts)
    assert not grounded("", facts)


class FakeClient:
    def __init__(self, payload, stop="end_turn"):
        self.payload, self.stop = payload, stop
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(stop_reason=self.stop,
                               content=[SimpleNamespace(type="text", text=json.dumps(self.payload))])


class Fallback:
    name = "fallback"

    def write(self, department, facts, received=None):
        return "FALLBACK"


def test_claude_messages_are_used_only_when_grounded():
    pytest.importorskip("anthropic")
    facts = ["EMP-013 completed Issue equipment at slot 3."]
    good = ClaudeModel(FakeClient({"message": "EMP-013 has issued the equipment (slot 3)."}), Fallback())
    assert good.write("IT", facts) == "EMP-013 has issued the equipment (slot 3)."
    bad = ClaudeModel(FakeClient({"message": "EMP-099 issued it."}), Fallback())
    assert bad.write("IT", facts) == "FALLBACK"
    refused = ClaudeModel(FakeClient({"message": "EMP-013"}, stop="refusal"), Fallback())
    assert refused.write("IT", facts) == "FALLBACK"
    request = good.client.calls[0]
    assert request["model"] == "claude-opus-5-5" and request["output_config"]["format"]["type"] == "json_schema"


def test_claude_interpretation_is_checked_by_the_grounded_parser():
    pytest.importorskip("anthropic")
    data = load_data()
    agree = ClaudeModel(FakeClient(dict(workflow="onboarding", subject="EMP-017", equipment=False, desk=True,
                                        rationale="remote laptop")), Fallback())
    reading = interpret("Onboard EMP-017; they have a laptop already, give them a desk.", data, {"900"}, agree)
    assert reading.workflow == "onboarding" and reading.features == {"equipment": False, "desk": True}
    assert reading.clarification is None and "claude" in reading.interpreter
    clash = ClaudeModel(FakeClient(dict(workflow="account_recovery", subject="900", equipment=False, desk=False,
                                        rationale="")), Fallback())
    assert interpret("Onboard EMP-017 with a laptop.", data, {"900"}, clash).clarification
    invented = ClaudeModel(FakeClient(dict(workflow="onboarding", subject="EMP-016", equipment=True, desk=True,
                                           rationale="")), Fallback())
    assert interpret("Onboard the new joiner EMP-017.", data, {"900"}, invented).subject == "EMP-017"


@pytest.mark.parametrize("text,workflow,equipment,desk", [
    ("Please onboard the new hire EMP-017. She needs a laptop and a desk.", "onboarding", True, True),
    ("EMP-017 joins on Monday; create the IT account, no laptop or desk needed.", "onboarding", False, False),
    ("New joiner EMP-017 needs a workspace seat but will bring their own laptop.", "onboarding", False, True),
    ("Onboard EMP-017. They work remotely, so no desk, but ship them a laptop.", "onboarding", True, False),
    ("Restore access for the user in ticket 900.", "account_recovery", None, None),
])
def test_grounded_parser(text, workflow, equipment, desk):
    assert parse_workflow(text)[0] == workflow
    if equipment is not None:
        assert parse_features(text)[0] == {"equipment": equipment, "desk": desk}
