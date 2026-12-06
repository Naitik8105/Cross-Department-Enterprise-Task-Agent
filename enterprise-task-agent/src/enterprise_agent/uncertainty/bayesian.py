"""Log-space Bayes: P(H|E) proportional to P(H) times grouped likelihoods."""
from __future__ import annotations

import math
from .evidence import group_evidence


def infer(priors: dict[str, float], evidence: list[dict], model: dict,
          threshold: float | None = None) -> dict:
    """Infer a claim from authorised supplied evidence; never perform a policy action."""
    if len(priors) < 2 or any(not math.isfinite(p) or p < 0 for p in priors.values()) or not math.isclose(sum(priors.values()), 1, abs_tol=1e-10):
        raise ValueError("At least two finite nonnegative priors must sum to one")
    threshold = model["accept_threshold"] if threshold is None else threshold
    if not 0 < threshold <= 1:
        raise ValueError("Threshold must be in (0, 1]")
    observations, conflicts = group_evidence(evidence, priors, model)
    log_prob = {value: math.log(p) if p else -math.inf for value, p in priors.items()}
    trace = []
    for record in observations:
        r = record["reliability"]
        likelihood = {value: r if value == record["value"] else (1 - r) / (len(priors) - 1)
                      for value in priors}
        for value in priors:
            log_prob[value] += math.log(likelihood[value])
        trace.append(dict(record, likelihoods=likelihood))
    peak = max(log_prob.values())
    weights = {value: math.exp(log_p - peak) for value, log_p in log_prob.items()}
    denominator = sum(weights.values())
    posterior = {value: weight / denominator for value, weight in weights.items()}
    candidate = max(sorted(posterior), key=posterior.get)
    if len({r["value"] for r in observations}) > 1:
        conflicts.append("Independent sources report conflicting values")
    accept = bool(observations) and not any("discarded" in c for c in conflicts) and posterior[candidate] >= threshold
    return dict(candidate_value=candidate, posterior_confidence=posterior[candidate], posterior=posterior,
                priors=dict(priors), evidence_summary=trace, conflicts=conflicts,
                decision="ACCEPT_EVIDENCE" if accept else "VERIFY_WITH_AUTHORISED_PERSON",
                reason="Grouped evidence reaches threshold" if accept else
                       "Missing, internally contradictory, or insufficient-confidence evidence",
                threshold=threshold, authorises_action=False)
