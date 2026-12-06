"""Run both policies on every applicable integrated case, score request interpretation on a
held-out set, and exercise actual local inference."""
from statistics import mean

from enterprise_agent.integration import ticket_ids
from enterprise_agent.io import ROOT, load_data, read_json, save_json
from enterprise_agent.request import interpret
from enterprise_agent.workflow import NOT_APPLICABLE, SCENARIOS, WORKFLOWS, run_case

SEEDS = range(50)


def interpretation_accuracy() -> dict:
    """Grounded parser only (the default, offline path). Held-out phrasings in data/request_eval.json."""
    data, ids = load_data(), ticket_ids()
    rows = []
    for row in read_json(ROOT / "data/request_eval.json"):
        reading = interpret(row["request"], data, ids)
        if row["workflow"] is None:
            correct = reading.clarification is not None
        else:
            correct = (reading.workflow == row["workflow"] and reading.subject == row["subject"]
                       and reading.clarification is None
                       and (row["equipment"] is None or (reading.features["equipment"] == row["equipment"]
                                                         and reading.features["desk"] == row["desk"])))
        rows.append(dict(row, correct=correct, read=dict(workflow=reading.workflow, subject=reading.subject,
                                                         features=reading.features, clarification=reading.clarification)))
    return dict(accuracy=mean(r["correct"] for r in rows), count=len(rows), rows=rows)


def evaluate():
    runs, seeded = [], []
    for case in WORKFLOWS:
        for scenario in SCENARIOS:
            if scenario in NOT_APPLICABLE.get(case, {}):
                continue
            for policy in ("q_learning", "rules"):
                r = run_case(case, scenario, policy, narration=False)
                runs.append(dict(case=case, scenario=scenario, policy=policy, status=r["status"],
                                 executed=len(r["events"]), replans=len(r["replans"]),
                                 tool_calls=len(r["tool_calls"]),
                                 it_calls=r["execution"]["tool_calls"] if "execution" in r else 0))
    # Scenarios whose IT step is stochastic, over many seeds: completion and tool calls per policy.
    for scenario in ("normal", "conflicting_records", "approval_pending", "workflow_failure"):
        for policy in ("q_learning", "rules"):
            results = [run_case("onboarding", scenario, policy, seed, narration=False) for seed in SEEDS]
            executed = [r["execution"] for r in results if "execution" in r]
            seeded.append(dict(scenario=scenario, policy=policy, seeds=len(SEEDS),
                               completed=mean(r["status"] == "COMPLETED" for r in results),
                               mean_it_calls=mean(e["tool_calls"] for e in executed),
                               mean_it_reward=mean(e["total_reward"] for e in executed)))
    samples = [run_case(c) for c in WORKFLOWS]
    requests = interpretation_accuracy()
    save_json("integrated_metrics.json", dict(runs=runs, seeded=seeded, seed=7, request_interpretation=requests,
                                              not_applicable=NOT_APPLICABLE, generated_reports=samples))
    print(f"Recorded {len(runs)} integrated runs, {len(seeded)} seeded comparisons and "
          f"{len(samples)} local model reports.")
    print(f"Request interpretation (grounded parser, held out): {requests['accuracy']:.1%} of {requests['count']}")
    for row in seeded:
        print(f"{row['scenario']:20} {row['policy']:10} completed {row['completed']:.0%}  "
              f"IT calls {row['mean_it_calls']:.2f}  IT reward {row['mean_it_reward']:.1f}")


if __name__ == "__main__":
    evaluate()
