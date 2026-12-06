"""Synthetic source/freshness model and conservative origin dependence handling."""
from __future__ import annotations

from datetime import date


def reliability(record: dict, model: dict, count: int) -> float:
    """Decay source correctness toward random chance with a synthetic half-life."""
    if record.get("source_class") not in model["reliabilities"]:
        raise ValueError("Unknown evidence source class")
    base = model["reliabilities"][record["source_class"]]
    half_life = model["half_life_days"]
    if not 1 / count <= base < 1 or half_life <= 0:
        raise ValueError("Reliability must be >= chance and < 1; half-life must be positive")
    try:
        age = max(0, (date.fromisoformat(model["as_of"]) - date.fromisoformat(record["timestamp"][:10])).days)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("Evidence needs valid ISO date timestamp and model as_of") from exc
    return 1 / count + (base - 1 / count) * 0.5 ** (age / half_life)


def group_evidence(records: list[dict], hypotheses: dict, model: dict) -> tuple[list[dict], list[str]]:
    """One observation per origin. Conflicting same-origin values are discarded.

    For consistent copies use the least reliable member: copies cannot refresh or
    strengthen evidence. Distinct origins are assumed conditionally independent.
    """
    grouped: dict[str, list[dict]] = {}
    for record in records:
        if record.get("value") not in hypotheses:
            raise ValueError("Evidence value outside declared hypotheses")
        if not record.get("origin_id"):
            raise ValueError("Evidence requires origin_id to model copied reports")
        reliability(record, model, len(hypotheses))
        grouped.setdefault(record["origin_id"], []).append(record)
    observations, conflicts = [], []
    for origin, copies in sorted(grouped.items()):
        if len({r["value"] for r in copies}) > 1:
            conflicts.append(f"Origin {origin} has contradictory copies; discarded")
            continue
        representative = min(copies, key=lambda r: (reliability(r, model, len(hypotheses)), r["timestamp"]))
        observations.append(dict(origin_id=origin, value=representative["value"],
                                 reliability=reliability(representative, model, len(hypotheses)),
                                 copies=len(copies), source_class=representative["source_class"],
                                 timestamp=representative["timestamp"]))
    return observations, conflicts
