"""Utilitas pemformatan angka/tanggal Indonesia dan proteksi CSRF KopiGrade (T3.4 & T3.5)."""

from __future__ import annotations

from datetime import datetime, timezone
import hmac
import secrets
from typing import Any
from zoneinfo import ZoneInfo

from flask import current_app, request, session

BULAN_PENDEK_ID: dict[int, str] = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "Mei",
    6: "Jun",
    7: "Jul",
    8: "Agu",
    9: "Sep",
    10: "Okt",
    11: "Nov",
    12: "Des",
}


def format_percent(prob: float, decimals: int = 1) -> str:
    """Memformat probabilitas [0..1] menjadi string persen dengan koma desimal, mis. 0.924 -> '92,4%'."""
    pct = float(prob) * 100.0
    formatted = f"{pct:.{decimals}f}".replace(".", ",")
    return f"{formatted}%"


def format_number_id(val: float, decimals: int = 2) -> str:
    """Memformat angka float dengan koma desimal Indonesia."""
    return f"{float(val):.{decimals}f}".replace(".", ",")


def format_datetime_wib(iso_str: str) -> str:
    """Memformat string ISO8601 menjadi waktu WIB Indonesia, mis. '5 Nov 2026, 09.14'."""
    if not iso_str:
        return "-"
    cleaned = iso_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    wib = dt.astimezone(ZoneInfo("Asia/Jakarta"))
    bulan = BULAN_PENDEK_ID[wib.month]
    return f"{wib.day} {bulan} {wib.year}, {wib.hour:02d}.{wib.minute:02d}"


def get_csrf_token() -> str:
    """Mengambil atau membuat CSRF token di dalam session pengguna."""
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(24)
    return str(session["_csrf_token"])


def verify_csrf() -> bool:
    """Memverifikasi CSRF token dari form field 'csrf_token' atau header 'X-CSRF-Token'."""
    if not current_app.config.get("CSRF_ENABLED", True):
        return True
    expected = session.get("_csrf_token")
    if not expected:
        return False
    provided = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token") or ""
    return hmac.compare_digest(str(expected), str(provided))
