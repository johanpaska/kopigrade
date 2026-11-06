"""Lapisan akses database SQLite untuk riwayat prediksi KopiGrade (T3.3)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from flask import current_app, g


def get_db() -> sqlite3.Connection:
    """Mendapatkan koneksi SQLite per-request yang disimpan di flask.g."""
    if "db" not in g:
        db_path = Path(current_app.config["DATABASE"])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        g.db = conn
    return g.db


def close_db(exc: BaseException | None = None) -> None:
    """Menutup koneksi SQLite pada akhir request."""
    db: sqlite3.Connection | None = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    """Menginisialisasi tabel dan indeks dari app/schema.sql."""
    db = get_db()
    schema_path = Path(__file__).resolve().parent / "schema.sql"
    db.executescript(schema_path.read_text(encoding="utf-8"))
    db.commit()


def ensure_db_initialized(app) -> None:
    """Memastikan skema SQLite sudah terinisialisasi saat aplikasi start."""
    db_path = Path(app.config["DATABASE"])
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path = Path(__file__).resolve().parent / "schema.sql"
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        conn.commit()


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    d["probabilities"] = json.loads(d["probabilities"]) if isinstance(d["probabilities"], str) else d["probabilities"]
    d["low_confidence"] = bool(d["low_confidence"])
    d["saved"] = bool(d["saved"])
    return d


def insert_prediction(record: dict[str, Any]) -> str:
    """Menyimpan hasil prediksi baru (default saved=0) ke tabel predictions."""
    db = get_db()
    now_iso = record.get("created_at") or datetime.now(timezone.utc).isoformat()
    probs_json = (
        json.dumps(record["probabilities"], ensure_ascii=False)
        if not isinstance(record["probabilities"], str)
        else record["probabilities"]
    )
    db.execute(
        """
        INSERT INTO predictions (
            id, created_at, image_file, thumb_file, label_key,
            confidence, probabilities, low_confidence, inference_ms,
            model_version, saved, saved_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record["id"],
            now_iso,
            record["image_file"],
            record["thumb_file"],
            record["label_key"],
            float(record["confidence"]),
            probs_json,
            1 if record.get("low_confidence") else 0,
            int(record.get("inference_ms", 0)),
            str(record.get("model_version", "1.0.0-s2")),
            1 if record.get("saved") else 0,
            record.get("saved_at"),
        ),
    )
    db.commit()
    return str(record["id"])


def get_prediction(pred_id: str) -> dict[str, Any] | None:
    """Mengambil 1 prediksi berdasarkan id."""
    db = get_db()
    row = db.execute("SELECT * FROM predictions WHERE id = ?", (pred_id,)).fetchone()
    return _row_to_dict(row)


def mark_saved(pred_id: str) -> bool:
    """Menandai hasil prediksi sebagai tersimpan di riwayat (saved=1)."""
    db = get_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    cur = db.execute(
        "UPDATE predictions SET saved = 1, saved_at = COALESCE(saved_at, ?) WHERE id = ?",
        (now_iso, pred_id),
    )
    db.commit()
    return cur.rowcount > 0


def delete_prediction(pred_id: str) -> bool:
    """Menghapus record prediksi beserta file gambar & thumbnail-nya dari disk."""
    db = get_db()
    row = db.execute(
        "SELECT image_file, thumb_file FROM predictions WHERE id = ?",
        (pred_id,),
    ).fetchone()
    if row is None:
        return False

    upload_dir = Path(current_app.config["UPLOAD_DIR"])
    for fname in (row["image_file"], row["thumb_file"]):
        if fname:
            fpath = upload_dir / fname
            if fpath.exists():
                try:
                    fpath.unlink()
                except OSError:
                    pass

    db.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
    db.commit()
    return True


def list_saved(
    label_key: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Mengambil daftar prediksi yang sudah disimpan (saved=1), diurutkan terbaru."""
    db = get_db()
    if label_key:
        rows = db.execute(
            """
            SELECT * FROM predictions
            WHERE saved = 1 AND label_key = ?
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (label_key, int(limit), int(offset)),
        ).fetchall()
    else:
        rows = db.execute(
            """
            SELECT * FROM predictions
            WHERE saved = 1
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (int(limit), int(offset)),
        ).fetchall()
    return [_row_to_dict(r) for r in rows if r is not None]


def count_saved(label_key: str | None = None) -> int:
    """Menghitung total prediksi yang tersimpan (saved=1), opsional difilter per kelas."""
    db = get_db()
    if label_key:
        row = db.execute(
            "SELECT COUNT(*) AS cnt FROM predictions WHERE saved = 1 AND label_key = ?",
            (label_key,),
        ).fetchone()
    else:
        row = db.execute(
            "SELECT COUNT(*) AS cnt FROM predictions WHERE saved = 1"
        ).fetchone()
    return int(row["cnt"]) if row else 0


def purge_unsaved(older_than_hours: float = 24.0) -> int:
    """Menghapus record saved=0 yang lebih tua dari older_than_hours beserta file-nya."""
    db = get_db()
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=older_than_hours)).isoformat()
    rows = db.execute(
        "SELECT id, image_file, thumb_file FROM predictions WHERE saved = 0 AND created_at < ?",
        (cutoff,),
    ).fetchall()

    upload_dir = Path(current_app.config["UPLOAD_DIR"])
    for r in rows:
        for fname in (r["image_file"], r["thumb_file"]):
            if fname:
                fpath = upload_dir / fname
                if fpath.exists():
                    try:
                        fpath.unlink()
                    except OSError:
                        pass

    cur = db.execute(
        "DELETE FROM predictions WHERE saved = 0 AND created_at < ?",
        (cutoff,),
    )
    db.commit()
    return int(cur.rowcount)


def purge_orphan_files() -> int:
    """Menghapus file di UPLOAD_DIR yang tidak memiliki referensi di tabel predictions."""
    db = get_db()
    rows = db.execute("SELECT image_file, thumb_file FROM predictions").fetchall()
    referenced: set[str] = set()
    for r in rows:
        if r["image_file"]:
            referenced.add(r["image_file"])
        if r["thumb_file"]:
            referenced.add(r["thumb_file"])

    upload_dir = Path(current_app.config["UPLOAD_DIR"])
    if not upload_dir.exists():
        return 0

    removed = 0
    for fpath in upload_dir.iterdir():
        if fpath.is_file() and fpath.name != ".gitkeep" and fpath.name not in referenced:
            try:
                fpath.unlink()
                removed += 1
            except OSError:
                pass
    return removed
