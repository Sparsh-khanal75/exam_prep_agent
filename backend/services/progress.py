"""Quiz results stored in SQLite so progress survives restarts."""
import sqlite3
from contextlib import contextmanager

from backend.config import PROGRESS_DB


@contextmanager
def _db():
    conn = sqlite3.connect(PROGRESS_DB)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init():
    with _db() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS quiz_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                score INTEGER NOT NULL,
                total INTEGER NOT NULL,
                taken_at TEXT DEFAULT (datetime('now', 'localtime'))
            )""")


def record(topic: str, score: int, total: int) -> None:
    with _db() as c:
        c.execute("INSERT INTO quiz_results (topic, score, total) VALUES (?, ?, ?)",
                  (topic.strip().lower(), score, total))


def summary() -> dict:
    with _db() as c:
        history = [dict(r) for r in c.execute(
            "SELECT topic, score, total, taken_at FROM quiz_results ORDER BY id DESC LIMIT 50")]
        topics = [dict(r) for r in c.execute("""
            SELECT topic, COUNT(*) AS attempts,
                   ROUND(100.0 * SUM(score) / SUM(total), 1) AS accuracy,
                   MAX(taken_at) AS last_attempt
            FROM quiz_results GROUP BY topic ORDER BY accuracy ASC""")]
    # topics under 60% are the ones to revise
    weak = [t["topic"] for t in topics if t["accuracy"] < 60]
    return {"topics": topics, "history": history, "weak_topics": weak}
