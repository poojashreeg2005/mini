import sqlite3
from pathlib import Path
from datetime import datetime, timezone

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATABASE_DIR = PROJECT_DIR / "database"
DATABASE_FILE = DATABASE_DIR / "sentinelfl.db"


def initialize_database():
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DATABASE_FILE) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS detection_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                device TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                detection TEXT NOT NULL,
                source TEXT NOT NULL,
                inference_ms REAL
            )
        """)

        conn.commit()


def save_detection(
    device,
    prediction,
    confidence,
    detection,
    source,
    inference_ms
):
    initialize_database()

    timestamp = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(DATABASE_FILE) as conn:
        cursor = conn.execute("""
            INSERT INTO detection_logs (
                timestamp,
                device,
                prediction,
                confidence,
                detection,
                source,
                inference_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            device,
            prediction,
            confidence,
            detection,
            source,
            inference_ms
        ))

        conn.commit()

        return cursor.lastrowid


def get_recent_detections(limit=20):
    initialize_database()

    with sqlite3.connect(DATABASE_FILE) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT *
            FROM detection_logs
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(row) for row in rows]


def get_detection_statistics():
    initialize_database()

    with sqlite3.connect(DATABASE_FILE) as conn:
        total = conn.execute("""
            SELECT COUNT(*) FROM detection_logs
        """).fetchone()[0]

        attacks = conn.execute("""
            SELECT COUNT(*) FROM detection_logs
            WHERE detection = 'ATTACK'
        """).fetchone()[0]

        benign = conn.execute("""
            SELECT COUNT(*) FROM detection_logs
            WHERE detection = 'BENIGN'
        """).fetchone()[0]

    return {
        "total": total,
        "attacks": attacks,
        "benign": benign
    }