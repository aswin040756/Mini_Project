import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def get_db_path() -> str:
    return os.getenv("DATABASE_PATH", "studybuddy.db")


@contextmanager
def get_connection(db_path: Optional[str] = None):
    path = db_path or get_db_path()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources_json TEXT NOT NULL,
                mode TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inputs_json TEXT NOT NULL,
                predicted_score REAL NOT NULL,
                grade TEXT NOT NULL,
                status TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def check_db_health(db_path: Optional[str] = None) -> bool:
    try:
        with get_connection(db_path) as conn:
            conn.execute("SELECT 1")
        return True
    except sqlite3.Error:
        return False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_chat_entry(
    message: str,
    answer: str,
    sources: List[Dict[str, Any]],
    mode: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    created_at = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO chat_history (message, answer, sources_json, mode, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (message, answer, json.dumps(sources), mode, created_at),
        )
        row_id = cursor.lastrowid
    return {
        "id": row_id,
        "message": message,
        "answer": answer,
        "sources": sources,
        "mode": mode,
        "created_at": created_at,
    }


def save_prediction_entry(
    inputs: Dict[str, Any],
    predicted_score: float,
    grade: str,
    status: str,
    recommendation: str,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    created_at = _utc_now_iso()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_history (
                inputs_json, predicted_score, grade, status, recommendation, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                json.dumps(inputs),
                predicted_score,
                grade,
                status,
                recommendation,
                created_at,
            ),
        )
        row_id = cursor.lastrowid
    return {
        "id": row_id,
        "inputs": inputs,
        "predicted_score": predicted_score,
        "grade": grade,
        "status": status,
        "recommendation": recommendation,
        "created_at": created_at,
    }


def fetch_history(
    kind: str = "all",
    limit: int = 30,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with get_connection(db_path) as conn:
        if kind in ("all", "chat"):
            rows = conn.execute(
                """
                SELECT id, message, answer, sources_json, mode, created_at
                FROM chat_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            for row in rows:
                items.append(
                    {
                        "id": row["id"],
                        "kind": "chat",
                        "created_at": row["created_at"],
                        "message": row["message"],
                        "answer": row["answer"],
                        "sources": json.loads(row["sources_json"]),
                        "mode": row["mode"],
                    }
                )

        if kind in ("all", "predict"):
            rows = conn.execute(
                """
                SELECT id, inputs_json, predicted_score, grade, status, recommendation, created_at
                FROM prediction_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            for row in rows:
                items.append(
                    {
                        "id": row["id"],
                        "kind": "predict",
                        "created_at": row["created_at"],
                        "inputs": json.loads(row["inputs_json"]),
                        "predicted_score": row["predicted_score"],
                        "grade": row["grade"],
                        "status": row["status"],
                        "recommendation": row["recommendation"],
                    }
                )

    items.sort(key=lambda x: (x["created_at"], x["id"]), reverse=True)
    return items[:limit]


def clear_history(db_path: Optional[str] = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM chat_history")
        conn.execute("DELETE FROM prediction_history")
