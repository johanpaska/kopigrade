"""Unit test untuk akses database SQLite dan CLI pembersihan (T3.3, T3.8, T5.1)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
import uuid

from app import create_app
from app.database import (
    count_saved,
    delete_prediction,
    get_prediction,
    init_db,
    insert_prediction,
    list_saved,
    mark_saved,
    purge_orphan_files,
    purge_unsaved,
)
from src.config import ROOT_DIR


def _make_record(
    label_key: str = "premium",
    saved: bool = False,
    created_at: str | None = None,
    image_file: str | None = None,
    thumb_file: str | None = None,
) -> dict:
    pid = uuid.uuid4().hex
    return {
        "id": pid,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "image_file": image_file or f"{uuid.uuid4().hex}.jpg",
        "thumb_file": thumb_file or f"{uuid.uuid4().hex}.jpg",
        "label_key": label_key,
        "confidence": 0.924,
        "probabilities": [
            {"key": "premium", "name": "Premium", "mutu": 1, "prob": 0.924, "prob_text": "92,4%"},
            {"key": "longberry", "name": "Longberry", "mutu": 2, "prob": 0.051, "prob_text": "5,1%"},
            {"key": "peaberry", "name": "Peaberry", "mutu": 3, "prob": 0.019, "prob_text": "1,9%"},
            {"key": "defect", "name": "Defect", "mutu": 4, "prob": 0.006, "prob_text": "0,6%"},
        ],
        "low_confidence": False,
        "inference_ms": 12,
        "model_version": "1.0.0-s2",
        "saved": saved,
    }


def test_crud_filter_and_pagination(tmp_path) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": upload_dir,
        },
    )
    with app.app_context():
        init_db()
        img_name = f"{uuid.uuid4().hex}.jpg"
        thumb_name = f"{uuid.uuid4().hex}.jpg"
        (upload_dir / img_name).write_bytes(b"img")
        (upload_dir / thumb_name).write_bytes(b"thumb")

        rec1 = _make_record("premium", saved=False, image_file=img_name, thumb_file=thumb_name)
        insert_prediction(rec1)

        fetched = get_prediction(rec1["id"])
        assert fetched is not None
        assert fetched["id"] == rec1["id"]
        assert fetched["saved"] is False
        assert count_saved() == 0

        # Simpan ke riwayat
        assert mark_saved(rec1["id"]) is True
        fetched_after = get_prediction(rec1["id"])
        assert fetched_after is not None
        assert fetched_after["saved"] is True
        assert fetched_after["saved_at"] is not None
        assert count_saved() == 1

        # Tambah beberapa item tersimpan kelas lain
        rec2 = _make_record("longberry", saved=True)
        rec3 = _make_record("defect", saved=True)
        insert_prediction(rec2)
        insert_prediction(rec3)

        assert count_saved() == 3
        assert count_saved("longberry") == 1
        assert len(list_saved(label_key="longberry")) == 1
        assert len(list_saved(limit=2, offset=0)) == 2
        assert len(list_saved(limit=2, offset=2)) == 1

        # Hapus rec1 dan pastikan file ikut terhapus
        assert delete_prediction(rec1["id"]) is True
        assert get_prediction(rec1["id"]) is None
        assert not (upload_dir / img_name).exists()
        assert not (upload_dir / thumb_name).exists()
        assert delete_prediction("nonexistent") is False


def test_purge_unsaved_and_orphan_files_and_cli(tmp_path) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": upload_dir,
        },
    )
    old_iso = (datetime.now(timezone.utc) - timedelta(hours=30)).isoformat()
    recent_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()

    with app.app_context():
        old_img = f"{uuid.uuid4().hex}.jpg"
        old_thumb = f"{uuid.uuid4().hex}.jpg"
        (upload_dir / old_img).write_bytes(b"old")
        (upload_dir / old_thumb).write_bytes(b"old_t")

        rec_old_unsaved = _make_record(
            "peaberry", saved=False, created_at=old_iso, image_file=old_img, thumb_file=old_thumb
        )
        rec_old_saved = _make_record("premium", saved=True, created_at=old_iso)
        rec_recent_unsaved = _make_record("defect", saved=False, created_at=recent_iso)

        insert_prediction(rec_old_unsaved)
        insert_prediction(rec_old_saved)
        insert_prediction(rec_recent_unsaved)

        removed = purge_unsaved(older_than_hours=24.0)
        assert removed == 1
        assert get_prediction(rec_old_unsaved["id"]) is None
        assert not (upload_dir / old_img).exists()
        assert get_prediction(rec_old_saved["id"]) is not None
        assert get_prediction(rec_recent_unsaved["id"]) is not None

        # Buat file yatim (orphan)
        orphan_path = upload_dir / "orphan123.jpg"
        orphan_path.write_bytes(b"orphan")
        removed_orphans = purge_orphan_files()
        assert removed_orphans == 1
        assert not orphan_path.exists()

    # Uji via Flask CLI runner (T3.8)
    runner = app.test_cli_runner()
    res_init = runner.invoke(args=["init-db"])
    assert res_init.exit_code == 0
    res_purge = runner.invoke(args=["purge-unsaved", "--hours", "1"])
    assert res_purge.exit_code == 0
    assert "Berhasil menghapus 1 prediksi" in res_purge.output
    res_orph = runner.invoke(args=["purge-orphans"])
    assert res_orph.exit_code == 0


def test_sql_queries_use_parameter_binding() -> None:
    db_code = (ROOT_DIR / "app" / "database.py").read_text(encoding="utf-8")
    # Pastikan tidak ada f-string di dalam db.execute(...)
    assert re.search(r"execute\(\s*f['\"]", db_code) is None
