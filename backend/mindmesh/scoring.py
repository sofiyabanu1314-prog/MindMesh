"""Transparent weighted scoring and deterministic counterfactual analysis.

Scores are model-generated judgments on a 0-10 scale, NOT scientific measurements.
"""
from __future__ import annotations

from .schemas import CRITERIA, ValidationError

DEFAULT_WEIGHTS = {"alignment": 20, "social_impact": 15, "technical_feasibility": 15,
                   "affordability": 15, "safety_ethics": 15, "accessibility": 10,
                   "sustainability": 10}
BASIS_NOTE = "Scores are model-generated judgments (0-10), not measurements."


def normalize_weights(weights: dict | None) -> dict[str, float]:
    """Validate and rescale weights to percentages summing to 100."""
    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    if set(w) != set(CRITERIA):
        raise ValidationError(f"Weights must define exactly: {CRITERIA}")
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0 for v in w.values()):
        raise ValidationError("Weights must be non-negative numbers.")
    total = sum(w.values())
    if total <= 0:
        raise ValidationError("At least one weight must be positive.")
    return {k: round(v * 100 / total, 2) for k, v in w.items()}


def score_solution(scores: dict, weights: dict | None = None) -> dict:
    w = normalize_weights(weights)
    breakdown = [{"criterion": c, "score": scores[c], "weight_pct": w[c],
                  "contribution": round(scores[c] * w[c] / 100, 3),
                  "basis": "model_judgment"} for c in CRITERIA]
    return {"total": round(sum(b["contribution"] for b in breakdown), 3),
            "breakdown": breakdown, "note": BASIS_NOTE}


def rank_solutions(solution_scores: dict, weights: dict | None = None) -> list[dict]:
    rows = [{"id": sid, **score_solution(s, weights)} for sid, s in solution_scores.items()]
    return sorted(rows, key=lambda r: (-r["total"], r["id"]))


def _clamp(v: float) -> float:
    return max(0.0, min(10.0, v))


# Hypothetical score shifts per scenario; assumption-dependent, not predictions.
SCENARIOS = {
    "best_case": {"affordability": 1, "technical_feasibility": 1, "sustainability": 1, "social_impact": 1},
    "expected_case": {},
    "worst_case": {"affordability": -2, "technical_feasibility": -1.5, "sustainability": -1.5, "safety_ethics": -1},
}
WEIGHT_SHIFTS = {
    "budget_cut": {"affordability": 2.0},
    "time_pressure": {"technical_feasibility": 2.0},
    "equity_focus": {"accessibility": 2.0, "social_impact": 1.5},
    "safety_first": {"safety_ethics": 2.0},
}


def counterfactuals(solution_scores: dict, weights: dict | None = None) -> dict:
    """Best/expected/worst scenarios per solution plus preference shifts under changed priorities."""
    base = normalize_weights(weights)
    scenarios = {}
    for sid, row in solution_scores.items():
        scenarios[sid] = {}
        for name, shift in SCENARIOS.items():
            adj = {c: _clamp(row[c] + shift.get(c, 0)) for c in CRITERIA}
            scenarios[sid][name] = score_solution(adj, base)["total"]
    shifts = {}
    for name, mult in WEIGHT_SHIFTS.items():
        w = {c: base[c] * mult.get(c, 1.0) for c in CRITERIA}
        ranked = rank_solutions(solution_scores, w)
        shifts[name] = {"preferred": ranked[0]["id"],
                        "totals": {r["id"]: r["total"] for r in ranked}}
    base_rank = rank_solutions(solution_scores, base)
    return {"hypothetical": True,
            "disclaimer": "Hypothetical and assumption-dependent; not guaranteed predictions.",
            "baseline_preferred": base_rank[0]["id"],
            "scenarios": scenarios, "priority_shifts": shifts,
            "preference_stable": all(s["preferred"] == base_rank[0]["id"] for s in shifts.values())}
