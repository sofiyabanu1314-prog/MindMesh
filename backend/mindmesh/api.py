"""FastAPI layer. NOTE: written but NOT executed in the authoring sandbox (no fastapi installed)."""
from __future__ import annotations

import os
import time
from collections import defaultdict, deque

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from .orchestrator import Council, WorkflowError
from .providers import build_provider
from .schemas import ClarificationNeeded, Problem, ValidationError, completeness
from .storage import Storage

RATE_LIMIT, RATE_WINDOW_S = 10, 60.0  # analyses per client per minute


def create_app(provider=None, storage: Storage | None = None) -> FastAPI:
    provider = provider or build_provider()
    storage = storage or Storage(os.environ.get("DATABASE_PATH", "mindmesh.db"))
    council = Council(provider)
    origins = [o for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",") if o]
    app = FastAPI(title="MINDMESH", docs_url=None if os.environ.get("APP_ENV") == "production" else "/docs")
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["Content-Type"])
    hits: dict[str, deque] = defaultdict(deque)

    def limit(request: Request) -> None:
        now, q = time.monotonic(), hits[request.client.host if request.client else "?"]
        while q and now - q[0] > RATE_WINDOW_S:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            raise HTTPException(429, "Too many requests; try again shortly.")
        q.append(now)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "mode": "demo" if provider.is_demo else "live"}

    @app.post("/api/problems/check")
    def check(body: dict):
        try:
            return completeness(Problem.from_dict(body))
        except ValidationError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.post("/api/analyses", status_code=201)
    def analyse(body: dict, request: Request):
        limit(request)
        try:
            problem = Problem.from_dict(body.get("problem", {}))
            report = council.run(problem, body.get("weights"), allow_incomplete=bool(body.get("allow_incomplete")))
        except ValidationError as exc:
            raise HTTPException(422, str(exc)) from None
        except ClarificationNeeded as exc:
            raise HTTPException(409, {"needs_clarification": exc.missing}) from None
        except WorkflowError:
            raise HTTPException(502, "The AI council could not complete the analysis.") from None
        return {"id": storage.save(report), "report": report}

    @app.get("/api/analyses")
    def list_analyses(search: str = "", category: str = "", since: str = ""):
        return storage.list(search, category, since)

    @app.get("/api/analyses/{rid}")
    def get_analysis(rid: str):
        report = storage.get(rid)
        if report is None:
            raise HTTPException(404, "Not found")
        return report

    @app.delete("/api/analyses/{rid}", status_code=204)
    def delete_analysis(rid: str):
        if not storage.delete(rid):
            raise HTTPException(404, "Not found")

    @app.get("/api/stats")
    def stats():
        return storage.stats()

    return app
