"""Immutable prediction snapshot storage.

Uses Supabase PostgREST when SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are configured
in Streamlit secrets; otherwise falls back to SQLite. The service-role key is used
server-side only and must never be committed to GitHub. SQLite is convenient but
not guaranteed to survive all Streamlit Community Cloud restarts/redeploys.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import requests
import streamlit as st

DB_PATH = Path(__file__).with_name("invest_history.db")


def _secret(name: str) -> str:
    value = os.getenv(name, "")
    try:
        value = value or str(st.secrets.get(name, ""))
    except Exception:
        pass
    return value.strip()


def supabase_config() -> tuple[str, str] | None:
    url = _secret("SUPABASE_URL").rstrip("/")
    key = _secret("SUPABASE_SERVICE_ROLE_KEY")
    if url and key:
        return url, key
    return None


def storage_mode() -> str:
    return "Supabase" if supabase_config() else "Local SQLite"


def _headers(key: str) -> dict:
    return {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}


def _db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def init_storage() -> None:
    with _db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id TEXT PRIMARY KEY, created_at TEXT, ticker TEXT, company TEXT, exchange TEXT,
            horizon TEXT, horizon_days INTEGER, reference_price REAL, median_price REAL,
            low60 REAL, high60 REAL, low90 REAL, high90 REAL, expected_return_pct REAL,
            std_return_pct REAL, probability_positive_pct REAL, snapshot_json TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS outcomes (
            prediction_id TEXT PRIMARY KEY, checked_at TEXT, actual_price REAL,
            actual_return_pct REAL, note TEXT
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS ranking_scans (
            scan_id TEXT PRIMARY KEY, created_at TEXT, horizon TEXT,
            constituent_count INTEGER, price_coverage INTEGER, snapshot_json TEXT NOT NULL
        )""")


def save_prediction(snapshot: dict[str, Any]) -> str:
    cfg = supabase_config()
    if cfg:
        url, key = cfg
        row = {
            "id": snapshot["id"], "created_at": snapshot["created_at"],
            "ticker": snapshot["ticker"], "company": snapshot["company"],
            "exchange": snapshot["exchange"], "horizon": snapshot["horizon"],
            "horizon_days": snapshot["horizon_days"],
            "reference_price": snapshot["forecast"]["reference_price"],
            "median_price": snapshot["forecast"]["median_price"],
            "low60": snapshot["forecast"]["low60"], "high60": snapshot["forecast"]["high60"],
            "low90": snapshot["forecast"]["low90"], "high90": snapshot["forecast"]["high90"],
            "expected_return_pct": snapshot["forecast"]["expected_return_pct"],
            "std_return_pct": snapshot["forecast"]["std_return_pct"],
            "probability_positive_pct": snapshot["forecast"]["prob_positive_pct"],
            "snapshot": snapshot,
        }
        response = requests.post(
            f"{url}/rest/v1/predictions", headers={**_headers(key), "Prefer": "return=minimal"},
            json=row, timeout=20,
        )
        response.raise_for_status()
        return "Supabase"
    with _db() as con:
        f = snapshot["forecast"]
        con.execute("""INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            snapshot["id"], snapshot["created_at"], snapshot["ticker"], snapshot["company"],
            snapshot["exchange"], snapshot["horizon"], snapshot["horizon_days"],
            f["reference_price"], f["median_price"], f["low60"], f["high60"],
            f["low90"], f["high90"], f["expected_return_pct"], f["std_return_pct"],
            f["prob_positive_pct"], json.dumps(snapshot, default=str),
        ))
    return "Local SQLite"


def list_predictions(limit: int = 100) -> list[dict]:
    cfg = supabase_config()
    if cfg:
        url, key = cfg
        response = requests.get(
            f"{url}/rest/v1/predictions?select=*&order=created_at.desc&limit={int(limit)}",
            headers=_headers(key), timeout=20,
        )
        response.raise_for_status()
        rows = response.json()
        output = []
        for row in rows:
            snap = row.get("snapshot") or {}
            if not snap and row.get("snapshot_json"):
                try:
                    snap = json.loads(row["snapshot_json"])
                except Exception:
                    snap = {}
            if snap:
                output.append(snap)
        return output
    with _db() as con:
        rows = con.execute("SELECT snapshot_json FROM predictions ORDER BY created_at DESC LIMIT ?", (int(limit),)).fetchall()
    out = []
    for row in rows:
        try:
            out.append(json.loads(row[0]))
        except Exception:
            continue
    return out


def save_outcome(prediction_id: str, checked_at: str, actual_price: float, actual_return_pct: float, note: str = "") -> None:
    cfg = supabase_config()
    if cfg:
        url, key = cfg
        response = requests.post(
            f"{url}/rest/v1/prediction_outcomes",
            headers={**_headers(key), "Prefer": "resolution=merge-duplicates,return=minimal"},
            json={"prediction_id": prediction_id, "checked_at": checked_at, "actual_price": actual_price,
                  "actual_return_pct": actual_return_pct, "note": note}, timeout=20,
        )
        response.raise_for_status()
        return
    with _db() as con:
        con.execute("INSERT OR REPLACE INTO outcomes VALUES (?,?,?,?,?)", (
            prediction_id, checked_at, float(actual_price), float(actual_return_pct), note
        ))


def get_outcome(prediction_id: str) -> dict | None:
    cfg = supabase_config()
    if cfg:
        url, key = cfg
        response = requests.get(
            f"{url}/rest/v1/prediction_outcomes?select=*&prediction_id=eq.{prediction_id}&limit=1",
            headers=_headers(key), timeout=20,
        )
        response.raise_for_status()
        rows = response.json()
        return rows[0] if rows else None
    with _db() as con:
        row = con.execute("SELECT * FROM outcomes WHERE prediction_id=?", (prediction_id,)).fetchone()
    return dict(row) if row else None



def _json_safe(value):
    """Convert numpy/pandas scalar values and NaN to JSON-safe native values."""
    import math
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_ranking_scan(snapshot: dict[str, Any]) -> str:
    """Save an immutable horizon-specific Nifty 500 Top 25 ranking snapshot."""
    clean = _json_safe(snapshot)
    cfg = supabase_config()
    if cfg:
        url, key = cfg
        row = {
            "scan_id": clean["scan_id"],
            "created_at": clean["created_at"],
            "horizon": clean["horizon"],
            "constituent_count": clean["constituent_count"],
            "price_coverage": clean["price_coverage"],
            "snapshot": clean,
        }
        response = requests.post(
            f"{url}/rest/v1/ranking_scans",
            headers={**_headers(key), "Prefer": "return=minimal"},
            json=row, timeout=30,
        )
        response.raise_for_status()
        return "Supabase"
    with _db() as con:
        con.execute(
            "INSERT INTO ranking_scans VALUES (?,?,?,?,?,?)",
            (clean["scan_id"], clean["created_at"], clean["horizon"],
             clean["constituent_count"], clean["price_coverage"],
             json.dumps(clean, allow_nan=False, default=str)),
        )
    return "Local SQLite"


def list_ranking_scans(limit: int = 30) -> list[dict]:
    cfg = supabase_config()
    if cfg:
        url, key = cfg
        response = requests.get(
            f"{url}/rest/v1/ranking_scans?select=*&order=created_at.desc&limit={int(limit)}",
            headers=_headers(key), timeout=25,
        )
        response.raise_for_status()
        return [row.get("snapshot", {}) for row in response.json() if row.get("snapshot")]
    with _db() as con:
        rows = con.execute(
            "SELECT snapshot_json FROM ranking_scans ORDER BY created_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
    output = []
    for row in rows:
        try:
            output.append(json.loads(row[0]))
        except Exception:
            continue
    return output
