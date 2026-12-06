"""Command validation harness only; never connects or integrates AI modules."""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    results = ROOT / "results"
    logs = results / "validation_logs"
    logs.mkdir(parents=True, exist_ok=True)
    commands = [["-m", "pytest", "-q"]]
    commands += [[f"demos/demo_{name}.py"] for name in ("search", "csp", "uncertainty", "planning", "rl")]
    commands += [[f"experiments/evaluate_{name}.py"] for name in ("search", "csp", "uncertainty", "planning", "rl")]
    commands += [["-m", "pip", "check"], ["-m", "compileall", "-q", "src", "demos", "experiments", "tools"]]
    commands += [["experiments/evaluate_integrated.py"]]
    records = []
    for index, args in enumerate(commands):
        begun = perf_counter()
        result = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        logfile = logs / f"{index:02}_{Path(args[-1]).stem}.txt"
        logfile.write_text(result.stdout + result.stderr, encoding="utf-8")
        record = dict(command="python " + " ".join(args), exit_code=result.returncode,
                      runtime_seconds=perf_counter() - begun, log=str(logfile.relative_to(ROOT)).replace("\\", "/"))
        records.append(record)
        print(f"{record['command']}: exit {result.returncode} ({record['runtime_seconds']:.2f}s)", flush=True)
        if result.returncode:
            print(result.stdout + result.stderr, flush=True)
    report = dict(python=platform.python_version(), platform=platform.system(),
                  dependencies={p: importlib.metadata.version(p) for p in ("enterprise-task-agent", "pytest", "numpy", "matplotlib")},
                  commands=records, all_passed=all(r["exit_code"] == 0 for r in records))
    (results / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
