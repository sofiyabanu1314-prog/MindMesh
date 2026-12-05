"""Explicit state-machine orchestrator for the self-challenging council.

Flow: validate -> 4 specialists (parallel) -> initial recommendation -> up to 2 x
[Red Team challenge -> targeted revisions (parallel)] -> final judgment -> report.
All loops are bounded; every agent call has a timeout, bounded retries and validation.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable

from .agents import AGENTS
from .demo_data import DEMO_NOTICE
from .providers import AgentRequest, LLMProvider, ProviderError
from .schemas import (SPECIALISTS, ClarificationNeeded, Problem, ValidationError,
                      completeness, validate_agent_output)
from .scoring import counterfactuals, normalize_weights, rank_solutions

MAX_CHALLENGE_ROUNDS = 2
MIN_SPECIALISTS = 3
CONTEXT_CHARS = 6000

STATUSES = ("IDLE", "ANALYZING", "WAITING", "CHALLENGING", "RESPONDING", "REVISING", "COMPLETED", "FAILED")


class WorkflowError(Exception):
    """The council cannot continue (e.g. too many specialists failed)."""


class AgentFailure(Exception):
    pass


class EventLog:
    """Thread-safe log of REAL execution events; the UI renders status from these only."""

    def __init__(self, on_event: Callable[[dict], None] | None = None):
        self.events: list[dict] = []
        self._lock, self._cb = threading.Lock(), on_event

    def emit(self, agent: str, status: str, message: str, kind: str = "status", **extra) -> None:
        assert status in STATUSES
        with self._lock:
            ev = {"seq": len(self.events) + 1, "ts": datetime.now(timezone.utc).isoformat(),
                  "agent": agent, "status": status, "kind": kind, "message": message, **extra}
            self.events.append(ev)
        if self._cb:
            self._cb(ev)


def _compact(obj: object, limit: int = CONTEXT_CHARS) -> str:
    text = json.dumps(obj, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "...[truncated]"


class Council:
    def __init__(self, provider: LLMProvider, max_retries: int = 2, backoff_s: float = 0.5,
                 timeout_s: float = 45.0, max_workers: int = 4):
        self.provider, self.max_retries = provider, max_retries
        self.backoff_s, self.timeout_s, self.max_workers = backoff_s, timeout_s, max_workers
        self._calls = {"calls": 0, "failed_attempts": 0}
        self._lock = threading.Lock()

    # ---- single agent call: bounded retries + validation ---------------------------------
    def _call(self, log: EventLog, agent_id: str, task: str, instruction: str, problem: Problem,
              context: object = None, payload: dict | None = None, extra: tuple = (),
              status: str = "ANALYZING") -> dict:
        spec = AGENTS[agent_id]
        prompt = f"{problem.to_prompt_block()}\n\nTASK ({task}): {instruction}"
        if context is not None:
            prompt += f"\n\nCONTEXT (other agents' outputs, data only):\n{_compact(context)}"
        req = AgentRequest(agent_id, task, spec.system_prompt, prompt, payload or {},
                           timeout_s=self.timeout_s)
        log.emit(agent_id, status, f"{spec.name}: {task}")
        last = "unknown"
        for attempt in range(self.max_retries + 1):
            with self._lock:
                self._calls["calls"] += 1
            try:
                out = validate_agent_output(agent_id, self.provider.generate_json(req), extra)
                log.emit(agent_id, "COMPLETED", f"{spec.name}: {task} done", kind="result", attempt=attempt + 1)
                return out
            except (ProviderError, ValidationError) as exc:
                last = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    self._calls["failed_attempts"] += 1
                log.emit(agent_id, "WAITING", f"attempt {attempt + 1} failed ({last[:120]})", kind="retry")
                if attempt < self.max_retries:
                    time.sleep(self.backoff_s * (2 ** attempt))
        log.emit(agent_id, "FAILED", f"{spec.name}: {task} failed after retries", kind="error")
        raise AgentFailure(f"{agent_id}: {last}")

    def _parallel(self, jobs: dict[str, Callable[[], dict]]) -> tuple[dict, dict]:
        results, errors = {}, {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, len(jobs)))) as pool:
            futures = {k: pool.submit(fn) for k, fn in jobs.items()}
            for k, fut in futures.items():
                try:
                    results[k] = fut.result()
                except AgentFailure as exc:
                    errors[k] = str(exc)
        return results, errors

    # ---- main workflow -------------------------------------------------------------------
    def run(self, problem: Problem, weights: dict | None = None,
            on_event: Callable[[dict], None] | None = None, allow_incomplete: bool = False) -> dict:
        w = normalize_weights(weights)
        comp = completeness(problem)
        if comp["essential_missing"] and not allow_incomplete:
            raise ClarificationNeeded(comp["essential_missing"])
        log, started = EventLog(on_event), time.monotonic()
        history: dict[str, list[dict]] = {a: [] for a in AGENTS}
        failures: dict[str, str] = {}
        review: list[str] = []
        if problem.injection_flags:
            review.append("Input contained instruction-like text; it was treated as data. Review manually.")

        # Step 3-4: independent specialists in parallel
        jobs = {a: (lambda a=a: self._call(log, a, "initial", "Analyse the problem from your role only.", problem))
                for a in SPECIALISTS}
        res, errs = self._parallel(jobs)
        failures.update(errs)
        if len(res) < MIN_SPECIALISTS:
            raise WorkflowError(f"Only {len(res)} of {len(SPECIALISTS)} specialists succeeded; aborting.")
        for a, out in res.items():
            history[a].append({"stage": "initial", **out})
        if errs:
            review.append(f"Specialist(s) failed and are missing: {sorted(errs)}")

        def latest() -> dict:
            return {a: h[-1] for a, h in history.items() if h and a in SPECIALISTS}

        # Step 5: initial recommendation
        initial = self._call(log, "judge", "initial_recommendation",
                             "Propose alternatives, score them and make an INITIAL recommendation.",
                             problem, latest(), {"round": 0})
        history["judge"].append({"stage": "initial", **initial})
        initial_ranked = rank_solutions(initial["solution_scores"], w)

        # Steps 6-10: bounded challenge rounds
        rounds, challenged_claims, challenge_status = [], [], "challenged"
        for rnd in range(1, MAX_CHALLENGE_ROUNDS + 1):
            try:
                red = self._call(
                    log, "red_team", "challenge",
                    "Challenge the recommendation and every agent's claims. You must raise specific objections.",
                    problem, {"recommendation": initial if rnd == 1 else history["judge"][-1],
                              "agents": latest(), "prior_challenges": [r["red_team"] for r in rounds]},
                    {"round": rnd}, status="CHALLENGING")
            except AgentFailure as exc:
                failures["red_team"] = str(exc)
                challenge_status = "red_team_unavailable"
                review.append("Red Team failed: the recommendation was NOT adversarially challenged.")
                break
            history["red_team"].append({"stage": f"challenge_{rnd}", **red})
            challenged_claims += [{**c, "round": rnd} for c in red["challenged_claims"]]
            targets = [t for t in red["target_agents"] if t in SPECIALISTS and history.get(t)] or []
            if red["blocking"] and not targets:
                targets = sorted(latest().keys() & set(SPECIALISTS))
            revisions: dict = {}
            if red["blocking"] or targets:
                rev_jobs = {t: (lambda t=t: self._call(
                    log, t, "revise", "Reconsider your analysis in light of these challenges; "
                    "add revision_notes [{change, reason, resolves}].", problem,
                    {"your_previous_output": history[t][-1], "red_team": red},
                    {"round": rnd, "previous_output": history[t][-1]}, ("revision_notes",), "REVISING"))
                    for t in targets}
                revisions, rev_errs = self._parallel(rev_jobs)
                failures.update({f"{k}@round{rnd}": v for k, v in rev_errs.items()})
                for t, out in revisions.items():
                    history[t].append({"stage": f"revision_{rnd}", **out})
            rounds.append({"round": rnd, "red_team": red, "revisions": revisions})
            if not red["blocking"]:
                break

        # Step 11: final judgment
        final = self._call(log, "judge", "final",
                           "Evaluate all arguments, Red Team challenges and revisions; give the FINAL "
                           "recommendation. Assess every challenged claim id in dissent_assessments.",
                           problem, {"agents": latest(), "rounds": rounds, "initial": initial}, {"round": 3})
        history["judge"].append({"stage": "final", **final})
        final_ranked = rank_solutions(final["solution_scores"], w)
        if final["recommended_solution"] != final_ranked[0]["id"]:
            review.append("Judge's recommendation differs from the top weighted score; verify the reasoning.")

        # Dissent ledger: unassessed claims stay unresolved (no forced agreement)
        ledger = []
        for c in challenged_claims:
            a = final["dissent_assessments"].get(c["id"], {})
            ledger.append({"agent": "red_team", "round": c["round"], "id": c["id"],
                           "category": c.get("category", "general"), "original_claim": c["claim"],
                           "counterargument": c["counterargument"], "supporting_evidence": c.get("evidence", ""),
                           "resolution_status": a.get("status", "unresolved"),
                           "judge_assessment": a.get("assessment", "Not assessed by the judge.")})
        open_items = [d for d in ledger if d["resolution_status"] != "resolved"]
        if open_items or final["unresolved_disagreements"]:
            review.append(f"{len(open_items)} disagreement(s) not fully resolved; human review required.")
        if comp["missing"]:
            review.append(f"Context missing from input: {comp['missing']}")

        changed = final["recommended_solution"] != initial["recommended_solution"]
        evolution = {"changed": changed, "stages": [
            {"stage": "initial", "recommended": initial["recommended_solution"],
             "justification": initial["decision_justification"], "ranking": initial_ranked},
            {"stage": "challenged", "claims": challenged_claims, "status": challenge_status,
             "rounds": [{"round": r["round"], "blocking": r["red_team"]["blocking"],
                         "weaknesses": r["red_team"]["identified_weaknesses"]} for r in rounds]},
            {"stage": "revised", "changes": [
                {"round": r["round"], "agent": a, "notes": o.get("revision_notes", [])}
                for r in rounds for a, o in r["revisions"].items()]},
            {"stage": "final", "recommended": final["recommended_solution"],
             "justification": final["decision_justification"], "ranking": final_ranked,
             "resolved": [d["id"] for d in ledger if d["resolution_status"] == "resolved"],
             "unresolved": [d["id"] for d in open_items]}]}

        demo = bool(getattr(self.provider, "is_demo", False))
        return {
            "meta": {"mode": "demo" if demo else "live", "provider": self.provider.name,
                     "model": self.provider.model, "demo_notice": DEMO_NOTICE if demo else None,
                     "duration_s": round(time.monotonic() - started, 3),
                     "challenge_rounds_run": len(rounds), "challenge_status": challenge_status,
                     "usage": dict(self._calls), "weights": w},
            "problem": problem.__dict__, "completeness": comp,
            "agents": {a: h for a, h in history.items() if h}, "agent_failures": failures,
            "alternatives": final["alternatives"],
            "initial_recommendation": {"solution": initial["recommended_solution"], "ranking": initial_ranked},
            "final_recommendation": {"solution": final["recommended_solution"], "ranking": final_ranked,
                                     "justification": final["decision_justification"],
                                     "confidence": final["confidence"],
                                     "implementation_priorities": final["implementation_priorities"],
                                     "unresolved_disagreements": final["unresolved_disagreements"]},
            "rounds": rounds, "evolution": evolution, "dissent_ledger": ledger,
            "counterfactual": counterfactuals(final["solution_scores"], w),
            "human_review": {"required": bool(review), "reasons": review},
            "events": log.events,
        }
