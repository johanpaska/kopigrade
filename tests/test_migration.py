"""Unit test untuk migrasi skema database v1.0 ke v1.1 secara idempoten (T8.0)."""

from __future__ import annotations

import sqlite3
import uuid

from app import create_app
from app.database import ensure_db_initialized, get_prediction, init_db

SCHEMA_V1_0 = """
CREATE TABLE predictions (
  id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  image_file TEXT NOT NULL,
  thumb_file TEXT NOT NULL,
  label_key TEXT NOT NULL,
  confidence REAL NOT NULL,
  probabilities TEXT NOT NULL,
  low_confidence INTEGER NOT NULL,
  inference_ms INTEGER NOT NULL,
  model_version TEXT NOT NULL,
  saved INTEGER NOT NULL DEFAULT 0,
  saved_at TEXT
);
CREATE INDEX idx_pred_saved_created ON predictions(saved, created_at DESC);
CREATE INDEX idx_pred_label ON predictions(label_key);
"""


def test_idempotent_migration_from_v1_0_schema(tmp_path) -> None:
    db_file = tmp_path / "legacy_v1.sqlite"
    legacy_id = uuid.uuid4().hex

    # 1. Buat DB dengan skema lama v1.0 dan masukkan 1 record
    with sqlite3.connect(str(db_file)) as conn:
        conn.executescript(SCHEMA_V1_0)
        conn.execute(
            """
            INSERT INTO predictions (
                id, created_at, image_file, thumb_file, label_key,
                confidence, probabilities, low_confidence, inference_ms,
                model_version, saved, saved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                legacy_id,
                "2026-11-05T02:14:00+00:00",
                "a" * 32 + ".jpg",
                "b" * 32 + ".jpg",
                "premium",
                0.924,
                '[{"key":"premium","name":"Premium","mutu":1,"prob":0.924}]',
                0,
                10,
                "1.0.0-s2",
                1,
                "2026-11-05T02:15:00+00:00",
            ),
        )
        conn.commit()

    # 2. Jalankan create_app (memicu ensure_db_initialized migrasi ke-1)
    app = create_app(
        "testing",
        {
            "DATABASE": db_file,
            "UPLOAD_DIR": tmp_path / "uploads",
        },
    )

    # 3. Jalankan migrasi ke-2 untuk memastikan idempoten
    ensure_db_initialized(app)
    with app.app_context():
        init_db()
        rec = get_prediction(legacy_id)
        assert rec is not None
        assert rec["id"] == legacy_id
        assert rec["label_key"] == "premium"
        assert rec["saved"] is True
        assert rec["batch_id"] is None
        assert rec["cam"] is None
        assert rec["morph"] is None
        assert rec["source"] == "upload"
        assert rec["true_label"] is None

    # 4. Pastikan seluruh kolom baru dan tabel batches sudah ada
    with sqlite3.connect(str(db_file)) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(predictions)").fetchall()}
        for expected_col in ("batch_id", "cam", "morph", "source", "true_label"):
            assert expected_col in cols

        batch_cols = {row[1] for row in conn.execute("PRAGMA table_info(batches)").fetchall()}
        assert {"id", "created_at", "finalized_at", "summary", "saved", "saved_at"} <= batch_cols
