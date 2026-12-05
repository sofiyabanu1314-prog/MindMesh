"""DEMO MODE: deterministic SAMPLE responses for the college drinking-water scenario.

These are NOT model outputs. Demo Mode returns this scenario regardless of the input problem.
"""
from __future__ import annotations

import copy

from .providers import AgentRequest

DEMO_NOTICE = ("DEMO MODE: all agent outputs are deterministic sample data for the "
               "'Smart drinking water for a college community' scenario, not real AI analysis.")

DEMO_PROBLEM = {
    "title": "Smart drinking water solutions for a college community",
    "description": ("A college has insufficient drinking-water facilities for students and staff and a "
                    "limited budget for improvements. Queues are long at peak hours and some existing "
                    "tanks are rarely cleaned."),
    "category": "education", "stakeholders": "Students, faculty, hostel residents, maintenance staff",
    "location": "Sample college campus", "budget": "Limited (sample: INR 5,00,000)",
    "time_constraints": "Before next academic term (about 4 months)",
    "resources": "Facilities team of 3, existing tanks and pipelines",
    "desired_outcome": "Safe, accessible drinking water for everyone on campus",
    "priority": "high", "sustainability": "Reduce plastic bottles; low upkeep",
    "accessibility": "Reachable by wheelchair users; usable at all hours",
}

ALTERNATIVES = [
    {"id": "A", "name": "Additional refill stations", "description": "Install more drinking-water refill stations."},
    {"id": "B", "name": "Improve existing storage", "description": "Clean, repair and upgrade existing tanks and pipelines."},
    {"id": "C", "name": "Smart maintenance & monitoring", "description": "Sensors and alerts for water quality and upkeep."},
]
S = ("alignment", "social_impact", "technical_feasibility", "affordability",
     "safety_ethics", "accessibility", "sustainability")


def _scores(a, b, c):
    return {sid: dict(zip(S, vals)) for sid, vals in zip("ABC", (a, b, c))}


INITIAL = {
    "problem_analyst": {
        "problem_definition": "Water access is limited at peak times AND source quality/upkeep is uncertain.",
        "root_causes": ["Too few access points", "Irregular tank cleaning", "No water-quality data"],
        "key_assumptions": ["Demand peaks between classes", "Existing pipes can feed new stations"],
        "missing_information": ["Current water test results", "Tank condition survey"],
        "critical_observations": ["Capacity and quality are separate problems"], "confidence": 0.62},
    "human_impact": {
        "stakeholder_analysis": ["Students (largest group)", "Staff", "Wheelchair users", "Hostel residents"],
        "social_impact": "Shorter queues and less plastic use improve daily comfort and health.",
        "accessibility_assessment": "Stations need low spouts and step-free routes.",
        "community_benefits": ["Equitable access", "Lower bottle spending"],
        "potential_disadvantages": ["Remote blocks may stay underserved"], "confidence": 0.7},
    "feasibility": {
        "cost_assumptions": ["Station unit cost and install: sample estimate only, to be quoted"],
        "resource_requirements": ["Plumbing contractor", "Electrical points", "Facilities staff time"],
        "feasibility_assessment": "Stations fit the budget and the 4-month window.",
        "implementation_plan": ["Site survey", "Quotes", "Install", "Pilot"],
        "scalability_analysis": "Stations can be added in phases.", "confidence": 0.66},
    "ethics_safety": {
        "risk_assessment": ["Contaminated source water served through new taps"],
        "privacy_concerns": ["Sensors, if added, must not track individuals"],
        "safety_considerations": ["Water testing before commissioning"],
        "ethical_recommendations": ["Publish test results openly"],
        "mitigation_measures": ["Quarterly testing", "Filter replacement schedule"], "confidence": 0.68},
}

INITIAL_JUDGE = {
    "alternatives": ALTERNATIVES, "recommended_solution": "A",
    "decision_justification": "Stations address the visible access shortage within budget and timeline.",
    "solution_scores": _scores((9, 8, 8, 6, 7, 8, 6), (7, 7, 8, 8, 8, 7, 7), (6, 6, 5, 5, 7, 6, 8)),
    "agent_agreement_summary": "Specialists broadly support more access points; quality gaps noted.",
    "unresolved_disagreements": [], "dissent_assessments": {},
    "implementation_priorities": ["Survey sites", "Procure stations"], "confidence": 0.6}

RED = {
    1: {"challenged_claims": [
            {"id": "c1", "claim": "New stations fix the water problem.", "category": "root cause",
             "counterargument": "If tanks are dirty, stations just distribute unsafe water faster.",
             "evidence": "Analyst lists irregular tank cleaning and no test data."},
            {"id": "c2", "claim": "Stations fit the budget.", "category": "cost",
             "counterargument": "Filters, servicing and plumbing are recurring costs not yet estimated.",
             "evidence": "Feasibility gives no maintenance costing."},
            {"id": "c3", "claim": "Safety is covered by quarterly testing.", "category": "safety",
             "counterargument": "Testing without remediation of tanks leaves the hazard in place.",
             "evidence": "Ethics guardian flags source contamination as the top risk."}],
        "identified_weaknesses": ["Treats symptom (access) before cause (quality/upkeep)"],
        "counterarguments": ["Fix storage first, then add points"],
        "alternative_solutions": ["Storage upgrade now, monitoring later"],
        "critical_questions": ["What do current water tests show?", "Who maintains new stations?"],
        "required_revisions": ["Cost maintenance", "Put source quality before expansion"],
        "blocking": True, "target_agents": ["problem_analyst", "feasibility", "ethics_safety"],
        "confidence": 0.74},
    2: {"challenged_claims": [
            {"id": "c4", "claim": "Storage fixes remove the queue problem.", "category": "demand",
             "counterargument": "Safer water does not add access points; peak queues may persist.",
             "evidence": "Human Impact notes remote blocks remain underserved."}],
        "identified_weaknesses": ["Access shortfall is deferred, not solved"],
        "counterarguments": ["Plan a small, phased station rollout after storage works"],
        "alternative_solutions": ["Hybrid B then A"],
        "critical_questions": ["Which blocks are worst affected?"],
        "required_revisions": ["Add a phased station plan"], "blocking": False,
        "target_agents": ["feasibility"], "confidence": 0.7},
}

REVISIONS = {
    ("problem_analyst", 1): ({"problem_definition": "Two linked problems: source quality/upkeep first, access capacity second.",
                              "root_causes": ["Irregular tank cleaning", "No water-quality data", "Too few access points"]},
                             [{"change": "Reframed quality as the primary root cause", "reason": "Challenge c1", "resolves": ["c1"]}]),
    ("feasibility", 1): ({"cost_assumptions": ["Storage cleaning/repair (sample estimate)", "Recurring station upkeep to be costed"],
                          "feasibility_assessment": "Storage work is cheaper and faster; stations later if budget remains."},
                         [{"change": "Added maintenance costs and sequenced storage first", "reason": "Challenge c2", "resolves": ["c2"]}]),
    ("ethics_safety", 1): ({"safety_considerations": ["Test and remediate tanks before adding any tap"],
                            "mitigation_measures": ["Tank cleaning schedule", "Test, remediate, retest"]},
                           [{"change": "Made remediation a precondition, not just testing", "reason": "Challenge c3", "resolves": ["c3"]}]),
    ("feasibility", 2): ({"implementation_plan": ["Storage upgrade", "Test results", "Phase-2 stations for worst blocks"],
                          "scalability_analysis": "Phase-2 stations scale with leftover budget."},
                         [{"change": "Added phased station rollout after storage works", "reason": "Challenge c4", "resolves": ["c4"]}]),
}

FINAL_JUDGE = {
    "alternatives": ALTERNATIVES, "recommended_solution": "B",
    "decision_justification": ("Improving existing storage removes the contamination risk and is cheapest; "
                               "the Red Team showed station-first would spread unsafe water."),
    "solution_scores": _scores((9, 8, 8, 5, 6, 8, 6), (8, 7, 8, 8, 9, 7, 7), (6, 6, 5, 5, 7, 6, 8)),
    "agent_agreement_summary": "All specialists revised toward quality-first; access shortfall remains.",
    "unresolved_disagreements": ["Peak-hour queues may persist until a later station phase."],
    "dissent_assessments": {
        "c1": {"status": "resolved", "assessment": "Quality now precedes expansion."},
        "c2": {"status": "partially_resolved", "assessment": "Maintenance costing still needs real quotes."},
        "c3": {"status": "resolved", "assessment": "Remediation is a precondition."},
        "c4": {"status": "unresolved", "assessment": "Access gap is acknowledged but deferred."}},
    "implementation_priorities": ["Tank survey and test", "Clean/repair storage", "Retest and publish",
                                  "Phase-2 stations for worst blocks", "Optional monitoring pilot"],
    "confidence": 0.72}


class DemoProvider:
    name, model, is_demo = "demo", "sample-data", True

    def generate_json(self, req: AgentRequest) -> dict:
        rnd = int(req.payload.get("round", 1))
        a = req.agent_id
        if a == "judge":
            return copy.deepcopy(INITIAL_JUDGE if req.task == "initial_recommendation" else FINAL_JUDGE)
        if a == "red_team":
            return copy.deepcopy(RED[min(rnd, 2)])
        if req.task == "revise":
            overrides, notes = REVISIONS.get((a, rnd), ({}, [{"change": "No change", "reason": "Not challenged", "resolves": []}]))
            base = copy.deepcopy(req.payload.get("previous_output") or INITIAL[a])
            base.pop("revision_notes", None)
            return {**base, **copy.deepcopy(overrides), "revision_notes": copy.deepcopy(notes)}
        return copy.deepcopy(INITIAL[a])
