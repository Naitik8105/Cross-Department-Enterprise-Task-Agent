"""Repository boundaries and static fixture integrity, not an integrated workflow."""
import ast
import json
from pathlib import Path
import pytest

from enterprise_agent.io import ROOT, load_data, read_json


def test_no_ai_module_imports_another_module():
    modules = {"search", "csp", "uncertainty", "planning", "rl"}
    for module in modules:
        for file in (ROOT / "src" / "enterprise_agent" / module).glob("*.py"):
            tree = ast.parse(file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    imported = [node.module or ""]
                    assert node.level < 2, f"Module boundary crossing in {file.name}"
                else:
                    continue
                for target in modules - {module}:
                    assert not any(n == f"enterprise_agent.{target}" or n.startswith(f"enterprise_agent.{target}.") for n in imported)


def test_static_fixtures_references_units_and_minimum_counts():
    data = load_data()
    roles = data["policies"]["role_permissions"]
    employees = {e["id"]: e for e in data["employees"]}
    tasks = {t["id"]: t for t in data["tasks"]}
    assert len(employees) >= 16 and len(data["documents"]) >= 20 and len(tasks) >= 6
    assert employees["EMP-017"]["employment_status"] == "incoming"
    assert data["policies"]["time_unit"] == "working_slot"
    for e in employees.values():
        assert e["manager_id"] is None or e["manager_id"] in employees
        assert e["role"] in roles and set(e["permissions"]) <= set(roles[e["role"]])
        assert all(type(slot) is int and slot >= 0 for slot in e["availability_slots"])
    for task in tasks.values():
        assert set(task["predecessors"]) <= set(tasks)
        assert set(task["eligible_roles"]) <= set(roles)
    for doc in data["documents"]:
        assert set(doc["allowed_roles"]) <= set(roles)
        assert {"id", "title", "body", "department", "source_type", "timestamp"} <= doc.keys()
    for path in (ROOT / "data" / "scenarios").glob("*.json"):
        scenario = read_json(path)
        assert set(scenario["replace"]) <= {"employees", "documents", "tasks", "policies", "approvals"}
        assert load_data(scenario=path.stem)["scenario"]["name"] == path.stem


def test_missing_malformed_and_path_input(tmp_path):
    with pytest.raises(ValueError, match="Missing data file"):
        read_json(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        read_json(bad)
    with pytest.raises(ValueError, match="Scenario"):
        load_data(scenario="../normal")


def test_loading_resources_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_data()["employees"][-1]["id"] == "EMP-017"


def test_missing_fields_and_bad_scenario_shape_are_informative(tmp_path):
    base = load_data()
    for name in ("employees", "documents", "tasks", "policies", "approvals"):
        (tmp_path / f"{name}.json").write_text(json.dumps(base[name]), encoding="utf-8")
    (tmp_path / "scenarios").mkdir()
    scenario = tmp_path / "scenarios" / "normal.json"
    scenario.write_text(json.dumps({"replace": {"employees": [{}]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed employees"):
        load_data(tmp_path)
    scenario.write_text(json.dumps({"replace": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="replace object"):
        load_data(tmp_path)
