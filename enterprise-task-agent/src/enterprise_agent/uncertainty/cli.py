"""Standalone Bayesian demonstrations and seeded held-out synthetic evaluation."""
from __future__ import annotations

import copy
import json
import random
from statistics import mean

from enterprise_agent.io import ROOT, load_data, read_json, save_json
from .bayesian import infer
from .evidence import reliability


def examples() -> dict:
    model = read_json(ROOT / "data" / "evidence_model.json")
    original = dict(value="slot_2", source_class="official", timestamp=model["as_of"], origin_id="HR-A")
    consistent = [original, dict(original, origin_id="HR-B")]
    conflict = load_data(scenario="conflicting_records")["scenario"]["uncertainty_evidence"]
    equal = [original, dict(original, value="slot_4", origin_id="HR-B")]
    return {name: infer(model["hypotheses"], records, model) for name, records in
            [("consistent_independent", consistent), ("old_conflict", conflict),
             ("copies_not_independent", [original] * 8), ("missing", []), ("equal_conflict", equal)]}


def demo() -> dict:
    result = examples()
    print("Bayes: synthetic freshness likelihoods, one observation per origin; confidence grants no permission.")
    print(json.dumps(result, indent=2))
    return result


def make_dataset(seed: int = 23, count: int = 240) -> dict:
    rng = random.Random(seed)
    model = read_json(ROOT / "data" / "evidence_model.json")
    cases, labels = [], []
    for index in range(count):
        truth = rng.choice(["slot_2", "slot_4"])
        records = []
        for j in range(rng.choice([0, 1, 2, 3])):
            record = dict(source_class=rng.choice(list(model["reliabilities"])),
                          timestamp=rng.choice([model["as_of"], "2025-01-01"]),
                          origin_id=f"CASE-{index}-SOURCE-{j}")
            r = reliability(record, model, 2)
            record["value"] = truth if rng.random() < r else ("slot_4" if truth == "slot_2" else "slot_2")
            records.append(record)
            if rng.random() < 0.3:
                records.append(copy.deepcopy(record))
        # Labels deliberately live outside inference inputs.
        cases.append(dict(priors=model["hypotheses"], evidence=records))
        labels.append(truth)
    return dict(seed=seed, model=model, inference_inputs=cases, held_out_labels=labels)


def evaluate() -> dict:
    dataset = make_dataset()
    predictions = [infer(case["priors"], case["evidence"], dataset["model"])
                   for case in dataset["inference_inputs"]]
    accepted = [(p, truth) for p, truth in zip(predictions, dataset["held_out_labels"])
                if p["decision"] == "ACCEPT_EVIDENCE"]
    brier = mean(sum((p["posterior"][h] - int(h == truth)) ** 2 for h in p["posterior"])
                 for p, truth in zip(predictions, dataset["held_out_labels"]))
    result = dict(seed=dataset["seed"], count=len(predictions), accepted_count=len(accepted),
                  accepted_accuracy=mean(p["candidate_value"] == truth for p, truth in accepted) if accepted else None,
                  verification_rate=1 - len(accepted) / len(predictions), brier_score=brier,
                  brier_definition="Sum over both categories, range [0, 2]; all predictions evaluated",
                  model=dataset["model"], examples=examples())
    save_json("uncertainty_dataset.json", dataset)
    save_json("uncertainty_metrics.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "examples"}, indent=2))
    return result


if __name__ == "__main__":
    demo()
