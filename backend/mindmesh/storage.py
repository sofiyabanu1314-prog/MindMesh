"""SQLite persistence (parameterised queries only). Dashboard stats come from stored rows."""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone

SCHEMA = """CREATE TABLE IF NOT EXISTS analyses(
  id TEXT PRIMARY KEY, title TEXT NOT NULL, category TEXT NOT NULL, mode TEXT NOT NULL,
  recommended TEXT, confidence REAL, review_required INTEGER, created_at TEXT NOT NULL,
  report_json TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at);
CREATE INDEX IF NOT EXISTS idx_analyses_category ON analyses(category);"""


class Storage:
    def __init__(self, path: str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)

    def save(self, report: dict) -> str:
        rid = uuid.uuid4().hex
        fin = report["final_recommendation"]
        self._db.execute(
            "INSERT INTO analyses VALUES (?,?,?,?,?,?,?,?,?)",
            (rid, report["problem"]["title"], report["problem"]["category"], report["meta"]["mode"],
             fin["solution"], fin["confidence"], int(report["human_review"]["required"]),
             datetime.now(timezone.utc).isoformat(), json.dumps(report)))
        self._db.commit()
        return rid

    def get(self, rid: str) -> dict | None:
        row = self._db.execute("SELECT report_json FROM analyses WHERE id=?", (rid,)).fetchone()
        return json.loads(row["report_json"]) if row else None

    def list(self, search: str = "", category: str = "", since: str = "", limit: int = 50) -> list[dict]:
        sql, args = "SELECT id,title,category,mode,recommended,confidence,review_required,created_at FROM analyses WHERE 1=1", []
        if search:
            sql += " AND title LIKE ? ESCAPE '\\'"
            args.append("%" + search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
        if category:
            sql += " AND category=?"; args.append(category)
        if since:
            sql += " AND created_at>=?"; args.append(since)
        sql += " ORDER BY created_at DESC LIMIT ?"; args.append(max(1, min(limit, 200)))
        return [dict(r) for r in self._db.execute(sql, args)]

    def delete(self, rid: str) -> bool:
        cur = self._db.execute("DELETE FROM analyses WHERE id=?", (rid,))
        self._db.commit()
        return cur.rowcount > 0

    def stats(self) -> dict:
        r = self._db.execute("SELECT COUNT(*) n, AVG(confidence) c, SUM(review_required) rv FROM analyses").fetchone()
        return {"total_analyses": r["n"], "avg_confidence": round(r["c"], 3) if r["c"] is not None else None,
                "needing_human_review": r["rv"] or 0,
                "by_mode": {x["mode"]: x["n"] for x in self._db.execute(
                    "SELECT mode, COUNT(*) n FROM analyses GROUP BY mode")}}
