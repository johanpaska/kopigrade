"""Perintah CLI Flask untuk inisialisasi DB dan pembersihan file berkala (T3.3 & T3.8)."""

from __future__ import annotations

import click
from flask import Flask, current_app

from app.database import init_db, purge_orphan_files, purge_unsaved


def register_cli(app: Flask) -> None:
    """Mendaftarkan command CLI kustom pada instance Flask."""

    @app.cli.command("init-db")
    def init_db_command() -> None:
        """Membuat tabel dan indeks SQLite KopiGrade."""
        init_db()
        click.echo("Database SQLite KopiGrade berhasil diinisialisasi.")

    @app.cli.command("purge-unsaved")
    @click.option("--hours", default=None, type=float, help="Batas jam untuk prediksi saved=0")
    def purge_unsaved_command(hours: float | None) -> None:
        """Menghapus prediksi yang belum disimpan (saved=0) lebih tua dari TTL beserta filenya."""
        ttl = hours if hours is not None else float(current_app.config.get("UNSAVED_TTL_HOURS", 24))
        removed = purge_unsaved(older_than_hours=ttl)
        click.echo(f"Berhasil menghapus {removed} prediksi yang belum disimpan (> {ttl} jam).")

    @app.cli.command("purge-orphans")
    def purge_orphans_command() -> None:
        """Menghapus file di uploads/ yang tidak tercatat di database."""
        removed = purge_orphan_files()
        click.echo(f"Berhasil menghapus {removed} file yatim (orphan) di folder uploads.")
