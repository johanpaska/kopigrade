"""Lapisan akses database SQLite untuk riwayat prediksi & lot KopiGrade (T3.3 & T8.0)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from flask import current_app, g

PREDICTIONS_MIGRATION_STATEMENTS: dict[str, str] = {
    "batch_id": "ALTER TABLE predictions ADD COLUMN batch_id TEXT",
    "cam": "ALTER TABLE predictions ADD COLUMN cam TEXT",
    "morph": "ALTER TABLE predictions ADD COLUMN morph TEXT",
    "source": "ALTER TABLE predictions ADD COLUMN source TEXT NOT NULL DEFAULT 'upload'",
    "true_label": "ALTER TABLE predictions ADD COLUMN true_label TEXT",
    "detections": "ALTER TABLE predictions ADD COLUMN detections TEXT",
}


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


def _apply_schema_and_migrations(conn: sqlite3.Connection) -> None:
    """Menjalankan schema.sql dan migrasi kolom baru secara idempoten (T8.0)."""
    schema_path = Path(__file__).resolve().parent / "schema.sql"
    conn.executescript(schema_path.read_text(encoding="utf-8"))

    existing_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
    }
    for col_name, ddl in PREDICTIONS_MIGRATION_STATEMENTS.items():
        if col_name not in existing_cols:
            conn.execute(ddl)

    conn.execute("CREATE INDEX IF NOT EXISTS idx_pred_batch ON predictions(batch_id)")
    conn.commit()


def init_db() -> None:
    """Menginisialisasi tabel, indeks, dan migrasi dari app/schema.sql."""
    db = get_db()
    _apply_schema_and_migrations(db)


def ensure_db_initialized(app) -> None:
    """Memastikan skema dan migrasi SQLite sudah terinisialisasi saat aplikasi start."""
    db_path = Path(app.config["DATABASE"])
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        _apply_schema_and_migrations(conn)


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    d["probabilities"] = (
        json.loads(d["probabilities"])
        if isinstance(d.get("probabilities"), str)
        else d.get("probabilities", [])
    )
    if isinstance(d.get("cam"), str) and d["cam"]:
        try:
            d["cam"] = json.loads(d["cam"])
        except Exception:
            d["cam"] = None
    if isinstance(d.get("morph"), str) and d["morph"]:
        try:
            d["morph"] = json.loads(d["morph"])
        except Exception:
            d["morph"] = None
    if isinstance(d.get("detections"), str) and d["detections"]:
        try:
            d["detections"] = json.loads(d["detections"])
        except Exception:
            d["detections"] = None
    d["low_confidence"] = bool(d.get("low_confidence"))
    d["saved"] = bool(d.get("saved"))
    d["source"] = d.get("source") or "upload"
    return d


def _batch_row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    if isinstance(d.get("summary"), str) and d["summary"]:
        try:
            d["summary"] = json.loads(d["summary"])
        except Exception:
            d["summary"] = None
    d["saved"] = bool(d.get("saved"))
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
    cam_val = record.get("cam")
    cam_json = (
        json.dumps(cam_val, ensure_ascii=False)
        if cam_val is not None and not isinstance(cam_val, str)
        else cam_val
    )
    morph_val = record.get("morph")
    morph_json = (
        json.dumps(morph_val, ensure_ascii=False)
        if morph_val is not None and not isinstance(morph_val, str)
        else morph_val
    )
    det_val = record.get("detections")
    det_json = (
        json.dumps(det_val, ensure_ascii=False)
        if det_val is not None and not isinstance(det_val, str)
        else det_val
    )

    db.execute(
        """
        INSERT INTO predictions (
            id, created_at, image_file, thumb_file, label_key,
            confidence, probabilities, low_confidence, inference_ms,
            model_version, saved, saved_at, batch_id, cam, morph, source, true_label, detections
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            str(record.get("model_version", "2.0.0-yolo11s")),
            1 if record.get("saved") else 0,
            record.get("saved_at"),
            record.get("batch_id"),
            cam_json,
            morph_json,
            str(record.get("source") or "upload"),
            record.get("true_label"),
            det_json,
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


def _unlink_upload_files(filenames: list[str]) -> None:
    upload_dir = Path(current_app.config["UPLOAD_DIR"])
    for fname in filenames:
        if fname:
            fpath = upload_dir / fname
            if fpath.exists():
                try:
                    fpath.unlink()
                except OSError:
                    pass


def delete_prediction(pred_id: str) -> bool:
    """Menghapus record prediksi beserta file gambar & thumbnail-nya dari disk."""
    db = get_db()
    row = db.execute(
        "SELECT image_file, thumb_file FROM predictions WHERE id = ?",
        (pred_id,),
    ).fetchone()
    if row is None:
        return False

    _unlink_upload_files([row["image_file"], row["thumb_file"]])
    db.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
    db.commit()
    return True


def list_saved(
    label_key: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Mengambil daftar prediksi tunggal yang sudah disimpan (saved=1 & batch_id IS NULL), urut terbaru."""
    db = get_db()
    if label_key:
        rows = db.execute(
            """
            SELECT * FROM predictions
            WHERE saved = 1 AND batch_id IS NULL AND label_key = ?
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (label_key, int(limit), int(offset)),
        ).fetchall()
    else:
        rows = db.execute(
            """
            SELECT * FROM predictions
            WHERE saved = 1 AND batch_id IS NULL
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            (int(limit), int(offset)),
        ).fetchall()
    return [_row_to_dict(r) for r in rows if r is not None]


def list_saved_for_export(label_key: str | None = None) -> list[dict[str, Any]]:
    """Mengambil seluruh prediksi tunggal yang tersimpan tanpa batas pagination untuk ekspor CSV."""
    db = get_db()
    if label_key:
        rows = db.execute(
            """
            SELECT * FROM predictions
            WHERE saved = 1 AND batch_id IS NULL AND label_key = ?
            ORDER BY created_at DESC
            """,
            (label_key,),
        ).fetchall()
    else:
        rows = db.execute(
            """
            SELECT * FROM predictions
            WHERE saved = 1 AND batch_id IS NULL
            ORDER BY created_at DESC
            """
        ).fetchall()
    return [_row_to_dict(r) for r in rows if r is not None]


def count_saved(label_key: str | None = None) -> int:
    """Menghitung total prediksi tunggal yang tersimpan (saved=1 & batch_id IS NULL)."""
    db = get_db()
    if label_key:
        row = db.execute(
            "SELECT COUNT(*) AS cnt FROM predictions WHERE saved = 1 AND batch_id IS NULL AND label_key = ?",
            (label_key,),
        ).fetchone()
    else:
        row = db.execute(
            "SELECT COUNT(*) AS cnt FROM predictions WHERE saved = 1 AND batch_id IS NULL"
        ).fetchone()
    return int(row["cnt"]) if row else 0


# ==============================================================================
# Fungsi Batch / Mode Lot (F-13)
# ==============================================================================
def create_batch(batch_id: str, created_at: str | None = None) -> str:
    """Membuat sesi lot (batch) baru dengan saved=0."""
    db = get_db()
    now_iso = created_at or datetime.now(timezone.utc).isoformat()
    db.execute(
        "INSERT INTO batches (id, created_at, saved) VALUES (?, ?, 0)",
        (batch_id, now_iso),
    )
    db.commit()
    return batch_id


def get_batch(batch_id: str) -> dict[str, Any] | None:
    """Mengambil data batch berdasarkan id."""
    db = get_db()
    row = db.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone()
    return _batch_row_to_dict(row)


def count_batch_items(batch_id: str) -> int:
    """Menghitung jumlah foto yang sudah masuk ke sebuah batch."""
    db = get_db()
    row = db.execute(
        "SELECT COUNT(*) AS cnt FROM predictions WHERE batch_id = ?",
        (batch_id,),
    ).fetchone()
    return int(row["cnt"]) if row else 0


def list_batch_items(batch_id: str) -> list[dict[str, Any]]:
    """Mengambil seluruh item prediksi dalam suatu batch sesuai urutan masuk."""
    db = get_db()
    rows = db.execute(
        "SELECT * FROM predictions WHERE batch_id = ? ORDER BY created_at ASC, rowid ASC",
        (batch_id,),
    ).fetchall()
    return [_row_to_dict(r) for r in rows if r is not None]


def finalize_batch(batch_id: str, summary: dict[str, Any]) -> bool:
    """Menyimpan ringkasan komposisi lot dan menandai finalized_at."""
    db = get_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    summary_json = json.dumps(summary, ensure_ascii=False)
    cur = db.execute(
        "UPDATE batches SET finalized_at = ?, summary = ? WHERE id = ?",
        (now_iso, summary_json, batch_id),
    )
    db.commit()
    return cur.rowcount > 0


def mark_batch_saved(batch_id: str) -> bool:
    """Menandai batch beserta seluruh item di dalamnya sebagai tersimpan (saved=1)."""
    db = get_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    cur = db.execute(
        "UPDATE batches SET saved = 1, saved_at = COALESCE(saved_at, ?) WHERE id = ?",
        (now_iso, batch_id),
    )
    db.execute(
        "UPDATE predictions SET saved = 1, saved_at = COALESCE(saved_at, ?) WHERE batch_id = ?",
        (now_iso, batch_id),
    )
    db.commit()
    return cur.rowcount > 0


def delete_batch(batch_id: str) -> bool:
    """Menghapus batch beserta seluruh item prediksi dan file gambarnya dari disk."""
    db = get_db()
    batch_row = db.execute("SELECT id FROM batches WHERE id = ?", (batch_id,)).fetchone()
    if batch_row is None:
        return False

    item_rows = db.execute(
        "SELECT image_file, thumb_file FROM predictions WHERE batch_id = ?",
        (batch_id,),
    ).fetchall()
    files_to_remove: list[str] = []
    for r in item_rows:
        files_to_remove.extend([r["image_file"], r["thumb_file"]])
    _unlink_upload_files(files_to_remove)

    db.execute("DELETE FROM predictions WHERE batch_id = ?", (batch_id,))
    db.execute("DELETE FROM batches WHERE id = ?", (batch_id,))
    db.commit()
    return True


def list_saved_batches(limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
    """Mengambil daftar batch yang sudah disimpan (saved=1 & finalized_at IS NOT NULL)."""
    db = get_db()
    rows = db.execute(
        """
        SELECT * FROM batches
        WHERE saved = 1 AND finalized_at IS NOT NULL
        ORDER BY created_at DESC
        LIMIT ? OFFSET ?
        """,
        (int(limit), int(offset)),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        b = _batch_row_to_dict(r)
        if b is not None:
            first_item = db.execute(
                "SELECT thumb_file FROM predictions WHERE batch_id = ? ORDER BY created_at ASC, rowid ASC LIMIT 1",
                (b["id"],),
            ).fetchone()
            b["thumb_file"] = first_item["thumb_file"] if first_item else ""
            out.append(b)
    return out


def list_saved_batches_for_export() -> list[dict[str, Any]]:
    """Mengambil semua batch yang tersimpan untuk ekspor CSV."""
    db = get_db()
    rows = db.execute(
        """
        SELECT * FROM batches
        WHERE saved = 1 AND finalized_at IS NOT NULL
        ORDER BY created_at DESC
        """
    ).fetchall()
    return [_batch_row_to_dict(r) for r in rows if r is not None]


def count_saved_batches() -> int:
    """Menghitung total batch yang sudah disimpan."""
    db = get_db()
    row = db.execute(
        "SELECT COUNT(*) AS cnt FROM batches WHERE saved = 1 AND finalized_at IS NOT NULL"
    ).fetchone()
    return int(row["cnt"]) if row else 0


def purge_unsaved(older_than_hours: float = 24.0) -> int:
    """Menghapus prediksi tunggal & batch saved=0 yang lebih tua dari older_than_hours beserta filenya."""
    db = get_db()
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=older_than_hours)).isoformat()

    # 1. Hapus prediksi tunggal (batch_id IS NULL) yang belum disimpan
    single_rows = db.execute(
        "SELECT id, image_file, thumb_file FROM predictions WHERE saved = 0 AND batch_id IS NULL AND created_at < ?",
        (cutoff,),
    ).fetchall()
    files_to_remove: list[str] = []
    for r in single_rows:
        files_to_remove.extend([r["image_file"], r["thumb_file"]])

    cur_single = db.execute(
        "DELETE FROM predictions WHERE saved = 0 AND batch_id IS NULL AND created_at < ?",
        (cutoff,),
    )
    removed_count = int(cur_single.rowcount)

    # 2. Hapus batch saved=0 yang sudah tua beserta itemnya
    old_batches = db.execute(
        "SELECT id FROM batches WHERE saved = 0 AND created_at < ?",
        (cutoff,),
    ).fetchall()
    for b in old_batches:
        bid = b["id"]
        b_items = db.execute(
            "SELECT image_file, thumb_file FROM predictions WHERE batch_id = ?",
            (bid,),
        ).fetchall()
        for it in b_items:
            files_to_remove.extend([it["image_file"], it["thumb_file"]])
        cur_items = db.execute("DELETE FROM predictions WHERE batch_id = ?", (bid,))
        removed_count += int(cur_items.rowcount)
        db.execute("DELETE FROM batches WHERE id = ?", (bid,))

    _unlink_upload_files(files_to_remove)
    db.commit()
    return removed_count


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
