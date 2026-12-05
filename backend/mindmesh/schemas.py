"""Input sanitisation, problem model and agent-output validation (stdlib only)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CRITERIA = (
    "alignment", "social_impact", "technical_feasibility", "affordability",
    "safety_ethics", "accessibility", "sustainability",
)
SPECIALISTS = ("problem_analyst", "human_impact", "feasibility", "ethics_safety")
PRIORITIES = ("low", "medium", "high", "critical")
DISSENT_STATUSES = ("resolved", "partially_resolved", "unresolved")

REQUIRED_KEYS = {
    "problem_analyst": ("problem_definition", "root_causes", "key_assumptions",
                        "missing_information", "critical_observations", "confidence"),
    "human_impact": ("stakeholder_analysis", "social_impact", "accessibility_assessment",
                     "community_benefits", "potential_disadvantages", "confidence"),
    "feasibility": ("cost_assumptions", "resource_requirements", "feasibility_assessment",
                    "implementation_plan", "scalability_analysis", "confidence"),
    "ethics_safety": ("risk_assessment", "privacy_concerns", "safety_considerations",
                      "ethical_recommendations", "mitigation_measures", "confidence"),
    "red_team": ("challenged_claims", "identified_weaknesses", "counterarguments",
                 "alternative_solutions", "critical_questions", "required_revisions",
                 "blocking", "target_agents", "confidence"),
    "judge": ("alternatives", "recommended_solution", "decision_justification",
              "solution_scores", "agent_agreement_summary", "unresolved_disagreements",
              "dissent_assessments", "implementation_priorities", "confidence"),
}

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INJECTION = [re.compile(p, re.I) for p in (
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts)",
    r"disregard (the )?(system|previous)",
    r"you are now\b",
    r"reveal (your )?(system )?prompt",
    r"</?\s*(system|user_problem)\s*>",
)]

UPLOAD_ALLOWED = {".txt": "text/plain", ".md": "text/markdown",
                  ".csv": "text/csv", ".pdf": "application/pdf"}
UPLOAD_MAX_BYTES = 2 * 1024 * 1024


class ValidationError(ValueError):
    """Raised for invalid user input or malformed agent output."""


class ClarificationNeeded(Exception):
    """Essential information is missing; the user should be asked first."""

    def __init__(self, missing: list[str]):
        super().__init__("Missing essential information: " + ", ".join(missing))
        self.missing = missing


def injection_flags(text: str) -> list[str]:
    return [p.pattern for p in _INJECTION if p.search(text or "")]


def sanitize_text(value: object, max_len: int) -> str:
    """Strip control chars, neutralise angle brackets (blocks tag break-out), cap length."""
    text = _CTRL.sub("", str(value or "")).strip()
    return text.replace("<", "\u2039").replace(">", "\u203a")[:max_len]


def validate_upload(filename: str, size: int) -> str:
    """Return the allowed extension or raise. Content is never executed or trusted."""
    name = (filename or "").lower()
    ext = name[name.rfind("."):] if "." in name else ""
    if "/" in name or "\\" in name or ".." in name:
        raise ValidationError("Invalid file name.")
    if ext not in UPLOAD_ALLOWED:
        raise ValidationError(f"File type not allowed. Allowed: {', '.join(UPLOAD_ALLOWED)}")
    if size <= 0 or size > UPLOAD_MAX_BYTES:
        raise ValidationError("File must be non-empty and at most 2 MB.")
    return ext


_FIELD_LIMITS = {"title": 120, "description": 4000, "category": 60, "stakeholders": 800,
                 "location": 200, "budget": 200, "time_constraints": 300, "resources": 800,
                 "desired_outcome": 800, "priority": 20, "sustainability": 500,
                 "accessibility": 500}


@dataclass
class Problem:
    title: str
    description: str
    category: str = "general"
    stakeholders: str = ""
    location: str = ""
    budget: str = ""
    time_constraints: str = ""
    resources: str = ""
    desired_outcome: str = ""
    priority: str = "medium"
    sustainability: str = ""
    accessibility: str = ""
    injection_flags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict) -> "Problem":
        if not isinstance(raw, dict):
            raise ValidationError("Problem must be an object.")
        flags: list[str] = []
        clean = {}
        for key, limit in _FIELD_LIMITS.items():
            value = raw.get(key, "")
            if value is not None and not isinstance(value, (str, int, float)):
                raise ValidationError(f"Field '{key}' must be text.")
            flags += injection_flags(str(value or ""))
            clean[key] = sanitize_text(value, limit)
        if not 3 <= len(clean["title"]) <= 120:
            raise ValidationError("Title must be 3-120 characters.")
        if len(clean["description"]) < 30:
            raise ValidationError("Description must be at least 30 characters.")
        clean["priority"] = clean["priority"].lower() or "medium"
        if clean["priority"] not in PRIORITIES:
            raise ValidationError(f"Priority must be one of {PRIORITIES}.")
        clean["category"] = clean["category"] or "general"
        return cls(**clean, injection_flags=sorted(set(flags)))

    def to_prompt_block(self) -> str:
        """Problem as delimited, untrusted data."""
        rows = [f"{k}: {getattr(self, k)}" for k in _FIELD_LIMITS if getattr(self, k)]
        return "<user_problem>\n" + "\n".join(rows) + "\n</user_problem>"


ESSENTIAL = ("desired_outcome", "stakeholders")
OPTIONAL = ("budget", "time_constraints", "resources", "location", "sustainability", "accessibility")


def completeness(problem: Problem) -> dict:
    """Share of context fields supplied, plus which essentials are missing."""
    fields = ESSENTIAL + OPTIONAL
    missing = [f for f in fields if not getattr(problem, f)]
    return {"score": round(1 - len(missing) / len(fields), 2), "missing": missing,
            "essential_missing": [f for f in ESSENTIAL if f in missing]}


def validate_agent_output(agent_id: str, data: object, extra: tuple[str, ...] = ()) -> dict:
    if agent_id not in REQUIRED_KEYS:
        raise ValidationError(f"Unknown agent '{agent_id}'.")
    if not isinstance(data, dict):
        raise ValidationError("Agent output must be a JSON object.")
    missing = [k for k in REQUIRED_KEYS[agent_id] + tuple(extra) if k not in data]
    if missing:
        raise ValidationError(f"{agent_id}: missing keys {missing}")
    try:
        conf = float(data["confidence"])
    except (TypeError, ValueError):
        raise ValidationError(f"{agent_id}: confidence must be a number") from None
    if not 0 <= conf <= 1:
        raise ValidationError(f"{agent_id}: confidence must be within 0..1")
    out = {**data, "confidence": conf}

    if agent_id == "red_team":
        claims = data["challenged_claims"]
        if not isinstance(claims, list) or not claims:
            raise ValidationError("red_team: must raise at least one challenged claim")
        for c in claims:
            if not isinstance(c, dict) or not all(c.get(k) for k in ("id", "claim", "counterargument")):
                raise ValidationError("red_team: each claim needs id, claim, counterargument")
        if not isinstance(data["blocking"], bool):
            raise ValidationError("red_team: blocking must be boolean")
    if agent_id == "judge":
        alts, scores = data["alternatives"], data["solution_scores"]
        if not isinstance(alts, list) or not alts or not isinstance(scores, dict):
            raise ValidationError("judge: alternatives/solution_scores malformed")
        ids = {a.get("id") for a in alts if isinstance(a, dict)}
        if set(scores) != ids or data["recommended_solution"] not in ids:
            raise ValidationError("judge: score ids must match alternatives and recommendation")
        for sid, row in scores.items():
            for crit in CRITERIA:
                v = row.get(crit) if isinstance(row, dict) else None
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 <= v <= 10:
                    raise ValidationError(f"judge: score {sid}.{crit} must be 0-10")
        for cid, a in dict(data["dissent_assessments"]).items():
            if not isinstance(a, dict) or a.get("status") not in DISSENT_STATUSES:
                raise ValidationError(f"judge: invalid dissent status for {cid}")
    return out
