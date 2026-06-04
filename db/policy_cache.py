"""
SQLite cache for policy data and key-info retrieval results.

Tables
------
policies
    One row per policy.  Stores basic card data (premiums, insurer, etc.)
    and the product-summary doc URL.

policy_key_info
    One row per policy.  Stores the full key-info check results and the
    pros/cons evaluation as JSON blobs, plus a retrieved_at timestamp.

policy_contexts
    One row per retrieved context block across all check items for a policy.
    Used for traceability / future re-use.

Usage
-----
    from db.policy_cache import init_db, save_policy, load_policy
                                  save_key_info, load_key_info

    init_db()          # call once at server startup
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent
_DB_PATH = _PROJECT_ROOT / "db" / "insurance_cache.db"

# One connection per thread — SQLite connections are not thread-safe.
_local = threading.local()


def _conn() -> sqlite3.Connection:
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = sqlite3.connect(str(_DB_PATH), check_same_thread=False)
        _local.conn.row_factory = sqlite3.Row
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA foreign_keys=ON")
    return _local.conn


# ── Schema ─────────────────────────────────────────────────────────────────────

_DDL = """
CREATE TABLE IF NOT EXISTS policies (
    policy_name         TEXT PRIMARY KEY,
    insurer             TEXT NOT NULL DEFAULT '',
    annual_premium      TEXT NOT NULL DEFAULT 'N/A',
    total_premium       TEXT NOT NULL DEFAULT 'N/A',
    coverage_term_years TEXT NOT NULL DEFAULT 'N/A',
    credit_rating       TEXT NOT NULL DEFAULT 'N/A',
    roi                 REAL NOT NULL DEFAULT 0.0,
    product_summary_url TEXT NOT NULL DEFAULT '',
    local_pdf_available INTEGER NOT NULL DEFAULT 0,
    saved_at            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policy_key_info (
    policy_name     TEXT PRIMARY KEY REFERENCES policies(policy_name) ON DELETE CASCADE,
    check_results   TEXT NOT NULL,   -- JSON: List[{dimension_key, dimension_label, checks:[...]}]
    pros            TEXT NOT NULL,   -- JSON: List[str]
    cons            TEXT NOT NULL,   -- JSON: List[str]
    retrieved_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policy_contexts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_name     TEXT NOT NULL REFERENCES policies(policy_name) ON DELETE CASCADE,
    dimension_key   TEXT NOT NULL,
    item_key        TEXT NOT NULL,
    item_label      TEXT NOT NULL,
    context_text    TEXT NOT NULL,
    relevance       REAL NOT NULL DEFAULT 0.0,
    query           TEXT NOT NULL DEFAULT '',
    round_no        INTEGER NOT NULL DEFAULT 0,
    saved_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_contexts_policy ON policy_contexts(policy_name);
CREATE INDEX IF NOT EXISTS idx_contexts_item   ON policy_contexts(policy_name, item_key);
"""


def init_db() -> None:
    """Create tables if they don't exist.  Safe to call multiple times."""
    c = _conn()
    c.executescript(_DDL)
    c.commit()
    logger.info("[DB] Initialised at %s", _DB_PATH)


# ── Policy card ────────────────────────────────────────────────────────────────

def save_policy(card: Dict[str, Any]) -> None:
    """Upsert a policy card row (from the SSE policy event)."""
    now = datetime.now(timezone.utc).isoformat()
    c = _conn()
    c.execute(
        """
        INSERT INTO policies
            (policy_name, insurer, annual_premium, total_premium,
             coverage_term_years, credit_rating, roi,
             product_summary_url, local_pdf_available, saved_at)
        VALUES (?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(policy_name) DO UPDATE SET
            insurer             = excluded.insurer,
            annual_premium      = excluded.annual_premium,
            total_premium       = excluded.total_premium,
            coverage_term_years = excluded.coverage_term_years,
            credit_rating       = excluded.credit_rating,
            roi                 = excluded.roi,
            product_summary_url = excluded.product_summary_url,
            local_pdf_available = excluded.local_pdf_available,
            saved_at            = excluded.saved_at
        """,
        (
            card.get("policy_name", ""),
            card.get("insurer", ""),
            card.get("annual_premium", "N/A"),
            card.get("total_premium", "N/A"),
            str(card.get("coverage_term_years", "N/A")),
            card.get("credit_rating", "N/A"),
            float(card.get("roi", 0.0)),
            card.get("pdf_url", card.get("product_summary_url", "")),
            int(bool(card.get("local_pdf_available", False))),
            now,
        ),
    )
    c.commit()
    logger.debug("[DB] Saved policy card: %s", card.get("policy_name"))


def load_policy(policy_name: str) -> Optional[Dict[str, Any]]:
    """Return the stored policy card dict, or None if not found."""
    row = _conn().execute(
        "SELECT * FROM policies WHERE policy_name = ?", (policy_name,)
    ).fetchone()
    if row is None:
        return None
    return dict(row)


# ── Key info + evaluation ──────────────────────────────────────────────────────

def save_key_info(
    policy_name: str,
    check_results_payload: List[Dict[str, Any]],
    pros: List[str],
    cons: List[str],
    contexts_by_item: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """
    Persist key-info results and evaluation for a policy.

    Args:
        policy_name:           Policy identifier.
        check_results_payload: The serialised dimension list already prepared
                               for the SSE event (matches _key_info_to_dict output).
        pros:                  Evaluation pros list.
        cons:                  Evaluation cons list.
        contexts_by_item:      Optional flat list of context rows
                               [{dimension_key, item_key, item_label,
                                 context_text, relevance, query, round_no}].
    """
    now = datetime.now(timezone.utc).isoformat()
    c = _conn()

    # Ensure the parent policies row exists (minimal upsert so FK is satisfied)
    c.execute(
        """
        INSERT INTO policies (policy_name, saved_at)
        VALUES (?, ?)
        ON CONFLICT(policy_name) DO NOTHING
        """,
        (policy_name, now),
    )

    c.execute(
        """
        INSERT INTO policy_key_info (policy_name, check_results, pros, cons, retrieved_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(policy_name) DO UPDATE SET
            check_results = excluded.check_results,
            pros          = excluded.pros,
            cons          = excluded.cons,
            retrieved_at  = excluded.retrieved_at
        """,
        (
            policy_name,
            json.dumps(check_results_payload, ensure_ascii=False),
            json.dumps(pros, ensure_ascii=False),
            json.dumps(cons, ensure_ascii=False),
            now,
        ),
    )

    if contexts_by_item:
        # Replace all existing context rows for this policy
        c.execute("DELETE FROM policy_contexts WHERE policy_name = ?", (policy_name,))
        c.executemany(
            """
            INSERT INTO policy_contexts
                (policy_name, dimension_key, item_key, item_label,
                 context_text, relevance, query, round_no, saved_at)
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            [
                (
                    policy_name,
                    ctx["dimension_key"],
                    ctx["item_key"],
                    ctx["item_label"],
                    ctx["context_text"],
                    float(ctx.get("relevance", 0.0)),
                    ctx.get("query", ""),
                    int(ctx.get("round_no", 0)),
                    now,
                )
                for ctx in contexts_by_item
            ],
        )

    c.commit()
    logger.info("[DB] Saved key info for '%s'", policy_name)


def load_key_info(policy_name: str) -> Optional[Dict[str, Any]]:
    """
    Return cached key-info for a policy, or None if not found.

    Returns a dict with keys:
        check_results  — list of dimension dicts (same shape as SSE payload)
        pros           — list of str
        cons           — list of str
        retrieved_at   — ISO timestamp string
    """
    row = _conn().execute(
        "SELECT check_results, pros, cons, retrieved_at FROM policy_key_info WHERE policy_name = ?",
        (policy_name,),
    ).fetchone()
    if row is None:
        return None
    try:
        return {
            "check_results": json.loads(row["check_results"]),
            "pros":          json.loads(row["pros"]),
            "cons":          json.loads(row["cons"]),
            "retrieved_at":  row["retrieved_at"],
        }
    except json.JSONDecodeError as exc:
        logger.warning("[DB] Corrupt key_info for '%s': %s", policy_name, exc)
        return None
