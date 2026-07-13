"""
database.py
------------
Handles all SQLite database operations for the AI Emotion Detection System.

Tables:
    Users            -> stores registered user credentials
    Emotion_History   -> stores every prediction made by a user
"""

import sqlite3
import hashlib
import os
import binascii
from datetime import datetime
from contextlib import contextmanager

DB_PATH = "data/emotion_system.db"

# ---------------------------------------------------------------------
# Password hashing (stdlib only — PBKDF2-HMAC-SHA256, no external deps)
# ---------------------------------------------------------------------
_PBKDF2_ITERATIONS = 260_000


def _hash_password(password: str) -> str:
    """Return 'salt$hash' hex string using PBKDF2-HMAC-SHA256."""
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"{binascii.hexlify(salt).decode()}${binascii.hexlify(dk).decode()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, hash_hex = stored.split("$")
        salt = binascii.unhexlify(salt_hex)
        expected = binascii.unhexlify(hash_hex)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
        return dk == expected
    except (ValueError, binascii.Error):
        return False


@contextmanager
def get_connection():
    """Context manager that yields a SQLite connection and guarantees closing it."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Create tables if they do not already exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with get_connection() as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS Users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS Emotion_History (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                input_text TEXT NOT NULL,
                detected_emotion TEXT NOT NULL,
                confidence REAL NOT NULL,
                all_scores TEXT,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES Users(user_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS Emotion_Graph (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                from_emotion TEXT NOT NULL,
                to_emotion TEXT NOT NULL,
                weight INTEGER DEFAULT 1,
                FOREIGN KEY (user_id) REFERENCES Users(user_id)
            )
        """)


# ---------------------------------------------------------------------
# User authentication
# ---------------------------------------------------------------------

def register_user(username: str, password: str) -> tuple[bool, str]:
    """Register a new user with a bcrypt-hashed password."""
    if not username or not password:
        return False, "Username and password cannot be empty."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."

    hashed = _hash_password(password)
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO Users (username, password, created_at) VALUES (?, ?, ?)",
                (username, hashed, datetime.now().isoformat()),
            )
        return True, "Registration successful. Please log in."
    except sqlite3.IntegrityError:
        return False, "Username already exists."


def authenticate_user(username: str, password: str):
    """Return the user row if credentials are valid, else None."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM Users WHERE username = ?", (username,)
        ).fetchone()

    if row is None:
        return None
    if _verify_password(password, row["password"]):
        return dict(row)
    return None


# ---------------------------------------------------------------------
# Emotion history
# ---------------------------------------------------------------------

def save_prediction(user_id: int, input_text: str, emotion: str,
                     confidence: float, all_scores: str):
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO Emotion_History
               (user_id, input_text, detected_emotion, confidence, all_scores, timestamp)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (user_id, input_text, emotion, confidence, all_scores,
             datetime.now().isoformat()),
        )


def get_user_history(user_id: int, limit: int = 500):
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT * FROM Emotion_History
               WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?""",
            (user_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def get_last_emotion(user_id: int):
    with get_connection() as conn:
        row = conn.execute(
            """SELECT detected_emotion FROM Emotion_History
               WHERE user_id = ? ORDER BY timestamp DESC LIMIT 1""",
            (user_id,),
        ).fetchone()
    return row["detected_emotion"] if row else None


def record_transition(user_id: int, from_emotion: str, to_emotion: str):
    """Record an edge in the emotion transition graph (increments weight if exists)."""
    with get_connection() as conn:
        existing = conn.execute(
            """SELECT id, weight FROM Emotion_Graph
               WHERE user_id=? AND from_emotion=? AND to_emotion=?""",
            (user_id, from_emotion, to_emotion),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE Emotion_Graph SET weight = weight + 1 WHERE id = ?",
                (existing["id"],),
            )
        else:
            conn.execute(
                """INSERT INTO Emotion_Graph (user_id, from_emotion, to_emotion, weight)
                   VALUES (?, ?, ?, 1)""",
                (user_id, from_emotion, to_emotion),
            )


def get_transition_graph(user_id: int):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM Emotion_Graph WHERE user_id = ?", (user_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def clear_user_history(user_id: int):
    with get_connection() as conn:
        conn.execute("DELETE FROM Emotion_History WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM Emotion_Graph WHERE user_id = ?", (user_id,))
