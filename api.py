from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, Optional
import sqlite3
import joblib
import json
import hashlib
import pandas as pd
from datetime import datetime, timezone, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
DB_PATH = BASE_DIR / "mindcare.db"
IST = timezone(timedelta(hours=5, minutes=30))

app = FastAPI(title="Student MindCare AI — API Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def now_ist_str() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %I:%M:%S %p IST")


def hash_pw(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL,
            full_name TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT DEFAULT 'anonymous',
            timestamp TEXT NOT NULL,
            inputs TEXT NOT NULL,
            predicted_stress TEXT NOT NULL,
            confidence REAL,
            alert_triggered INTEGER DEFAULT 0
        )
    """)
    if cur.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO users (username, password_hash, role, full_name) VALUES (?, ?, ?, ?)",
            [
                ("student1", hash_pw("pass123"), "student", "Aarav Sharma (5th Sem CSE)"),
                ("student2", hash_pw("pass123"), "student", "Priya Verma (5th Sem AIML)"),
                ("counselor1", hash_pw("admin123"), "counselor", "Dr. R. K. Gupta (Campus Wellness)")
            ]
        )
    conn.commit()
    conn.close()


init_db()

if not (ARTIFACT_DIR / "stress_model.joblib").exists():
    raise RuntimeError("Artifacts missing! Run 'python train.py' first.")

model = joblib.load(ARTIFACT_DIR / "stress_model.joblib")
with open(ARTIFACT_DIR / "metadata.json") as f:
    meta = json.load(f)


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str
    password: str
    full_name: str
    role: str = "student"


class SurveySubmission(BaseModel):
    student_id: Optional[str] = "anonymous"
    inputs: Dict[str, Any]


@app.post("/login")
def login(req: LoginRequest):
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT username, role, full_name FROM users WHERE username = ? AND password_hash = ?",
        (req.username, hash_pw(req.password))
    ).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return {"username": row[0], "role": row[1], "full_name": row[2]}


@app.post("/register")
def register(req: RegisterRequest):
    if req.role not in ["student", "counselor"]:
        raise HTTPException(status_code=400, detail="Invalid role")
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            "INSERT INTO users (username, password_hash, role, full_name) VALUES (?, ?, ?, ?)",
            (req.username, hash_pw(req.password), req.role, req.full_name)
        )
        conn.commit()
    except sqlite3.IntegrityError:
        conn.close()
        raise HTTPException(status_code=400, detail="Username already exists")
    conn.close()
    return {"status": "created", "username": req.username}


@app.post("/predict")
def predict(sub: SurveySubmission):
    ordered_features = list(meta["features"].keys())
    row_data = [sub.inputs.get(f, meta["features"][f].get("default", 1)) for f in ordered_features]
    input_df = pd.DataFrame([row_data], columns=ordered_features)

    pred_idx = int(model.predict(input_df)[0])
    conf = float(model.predict_proba(input_df).max())
    label = meta["classes"][pred_idx]
    now = now_ist_str()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    alert_triggered = 0
    if label == "High" and sub.student_id != "anonymous":
        last = cur.execute(
            "SELECT predicted_stress FROM predictions WHERE student_id = ? ORDER BY id DESC LIMIT 1",
            (sub.student_id,)
        ).fetchone()
        if last and last[0] == "High":
            alert_triggered = 1

    cur.execute(
        "INSERT INTO predictions (student_id, timestamp, inputs, predicted_stress, confidence, alert_triggered) VALUES (?, ?, ?, ?, ?, ?)",
        (sub.student_id, now, json.dumps(sub.inputs), label, conf, alert_triggered)
    )
    conn.commit()
    conn.close()

    return {
        "prediction": label,
        "confidence": round(conf * 100, 2),
        "timestamp": now,
        "alert_triggered": bool(alert_triggered)
    }


@app.get("/history/{student_id}")
def get_history(student_id: str):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, timestamp, predicted_stress, confidence, alert_triggered FROM predictions WHERE student_id = ? ORDER BY id ASC",
        (student_id,)
    ).fetchall()
    conn.close()
    score_map = {"Low": 1, "Moderate": 2, "High": 3}
    return {
        "records": [
            {
                "sno": idx,
                "id": r[0],
                "timestamp": r[1],
                "stress": r[2],
                "stress_numeric": score_map.get(r[2], 1),
                "confidence": round(r[3] * 100, 2),
                "alert_triggered": bool(r[4])
            }
            for idx, r in enumerate(rows, start=1)
        ]
    }


@app.get("/alerts")
def get_alerts():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT p.id, p.student_id, u.full_name, p.timestamp, p.predicted_stress, p.confidence, p.alert_triggered
        FROM predictions p
        LEFT JOIN users u ON p.student_id = u.username
        WHERE p.alert_triggered = 1 OR p.predicted_stress = 'High'
        ORDER BY p.id DESC LIMIT 20
    """).fetchall()
    conn.close()
    return {
        "alerts": [
            {
                "id": r[0],
                "student_id": r[1],
                "full_name": r[2] or r[1],
                "timestamp": r[3],
                "stress": r[4],
                "confidence": round(r[5] * 100, 2),
                "escalated": bool(r[6])
            }
            for r in rows
        ]
    }


@app.get("/stats")
def get_stats():
    conn = sqlite3.connect(DB_PATH)
    total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    rows = conn.execute("SELECT predicted_stress, COUNT(*) FROM predictions GROUP BY predicted_stress").fetchall()
    conn.close()
    return {"total": total, "distribution": {r[0]: r[1] for r in rows}}


@app.get("/health")
def health():
    return {"status": "online", "model": meta.get("best_model"), "accuracy": meta.get("test_accuracy")}