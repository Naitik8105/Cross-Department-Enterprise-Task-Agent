"""File IO only. No business rules or calls between AI modules."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def read_json(path: Path) -> Any:
    """Read a local JSON fixture with a useful error on missing/malformed input."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Missing data file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {path.name}: {exc.msg}") from exc


def load_data(data_dir: Path | None = None, scenario: str = "normal") -> dict:
    """Load base files; scenario keys replace entire top-level values (no deep merge)."""
    directory = Path(data_dir) if data_dir is not None else ROOT / "data"
    data = {name: read_json(directory / f"{name}.json") for name in
            ("employees", "documents", "tasks", "policies", "approvals")}
    if Path(scenario).name != scenario:
        raise ValueError("Scenario must be a fixture name, not a path")
    overlay = read_json(directory / "scenarios" / f"{scenario}.json")
    if not isinstance(overlay, dict) or not isinstance(overlay.get("replace"), dict):
        raise ValueError("Scenario must be an object with a replace object")
    if set(overlay["replace"]) - data.keys():
        raise ValueError("Scenario replaces an unknown base table")
    data.update(overlay["replace"])
    required = {
        "employees": {"id", "role", "manager_id", "permissions", "availability_slots"},
        "documents": {"id", "title", "body", "allowed_roles"},
        "tasks": {"id", "duration_slots", "eligible_roles", "predecessors", "cost", "deadline_slot"},
    }
    for name, fields in required.items():
        if not isinstance(data[name], list) or any(not isinstance(row, dict) or fields - row.keys() for row in data[name]):
            raise ValueError(f"Malformed {name} table: expected rows with {sorted(fields)}")
    for name in ("policies", "approvals"):
        if not isinstance(data[name], dict):
            raise ValueError(f"Malformed {name} table: expected an object")
    policy_fields = {"role_permissions", "approval_actions", "required_approvers", "maximum_budget"}
    if policy_fields - data["policies"].keys():
        raise ValueError(f"Missing policy fields: {sorted(policy_fields - data['policies'].keys())}")
    data["scenario"] = overlay
    return data


def save_json(name: str, value: Any) -> Path:
    """Write small reproducible result artifacts relative to the checkout."""
    path = ROOT / "results" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
