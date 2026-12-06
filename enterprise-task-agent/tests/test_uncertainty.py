import copy
import math
import pytest

from enterprise_agent.io import ROOT, load_data, read_json
from enterprise_agent.uncertainty.bayesian import infer
from enterprise_agent.uncertainty.evidence import reliability
from enterprise_agent.uncertainty.cli import make_dataset


@pytest.fixture
def model():
    return dict(as_of="2026-10-23", half_life_days=180,
                reliabilities={"official": 0.8}, accept_threshold=0.9)


def record(value="a", origin="one"):
    return dict(value=value, origin_id=origin, source_class="official", timestamp="2026-10-23")


def test_hand_bayes_example(model):
    result = infer({"a": 0.5, "b": 0.5}, [record(), record(origin="two")], model)
    assert result["posterior"]["a"] == pytest.approx(0.64 / (0.64 + 0.04))
    assert result["decision"] == "ACCEPT_EVIDENCE"
    assert sum(result["posterior"].values()) == pytest.approx(1)


def test_duplicate_copies_not_overcounted(model):
    one = infer({"a": 0.5, "b": 0.5}, [record()], model)
    many = infer({"a": 0.5, "b": 0.5}, [record()] * 100, model)
    assert one["posterior"] == many["posterior"]
    assert many["posterior_confidence"] == pytest.approx(0.8)


def test_missing_conflicting_and_same_origin_conflict(model):
    priors = {"a": 0.5, "b": 0.5}
    assert infer(priors, [], model)["posterior"] == priors
    for evidence in ([], [record(), record("b", "two")], [record(), record("b")]):
        result = infer(priors, evidence, model)
        assert result["decision"] == "VERIFY_WITH_AUTHORISED_PERSON"
        assert result["posterior_confidence"] == pytest.approx(0.5)


def test_stale_records_decay_to_chance(model):
    old = dict(record(), timestamp="2026-04-26")  # exactly 180 days
    assert reliability(old, model, 2) == pytest.approx(0.65)
    result = infer({"a": 0.5, "b": 0.5}, [record(), dict(old, value="b", origin_id="two")], model)
    assert result["candidate_value"] == "a"


def test_numerical_stability_many_evidence_and_zero_prior(model):
    evidence = [record(origin=str(i)) for i in range(2000)]
    result = infer({"a": 0.5, "b": 0.5}, evidence, model)
    assert math.isfinite(result["posterior_confidence"])
    assert result["posterior_confidence"] == pytest.approx(1)
    assert infer({"a": 1.0, "b": 0.0}, [record("b")], model)["posterior"]["b"] == 0


def test_confidence_is_not_approval_and_input_not_mutated(model):
    data = load_data(scenario="approval_pending")
    before = copy.deepcopy(data)
    records = [record(origin=str(i)) for i in range(4)]
    result = infer({"a": 0.5, "b": 0.5}, records, model)
    assert result["decision"] == "ACCEPT_EVIDENCE" and result["authorises_action"] is False
    assert data == before and data["approvals"]["equipment"]["status"] == "pending"


def test_invalid_priors_and_unknown_evidence(model):
    with pytest.raises(ValueError, match="sum to one"):
        infer({"a": 0.4, "b": 0.5}, [], model)
    with pytest.raises(ValueError, match="outside"):
        infer({"a": 0.5, "b": 0.5}, [record("c")], model)
    with pytest.raises(ValueError, match="origin"):
        infer({"a": 0.5, "b": 0.5}, [dict(record(), origin_id=None)], model)


def test_seeded_data_has_no_truth_in_inference_inputs():
    dataset = make_dataset(9, 25)
    assert dataset == make_dataset(9, 25)
    assert len(dataset["held_out_labels"]) == 25
    assert all(set(case) == {"priors", "evidence"} for case in dataset["inference_inputs"])
