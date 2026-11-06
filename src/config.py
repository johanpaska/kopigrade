"""Konfigurasi terpusat untuk pipeline data dan pelatihan model CNN KopiGrade."""

from pathlib import Path

SEED: int = 42
IMG_SIZE: int = 128

# Urutan index model (0..3). JANGAN diubah setelah training.
CLASSES: list[str] = ["premium", "longberry", "peaberry", "defect"]

CLASS_DISPLAY: dict[str, str] = {
    "premium": "Premium",
    "longberry": "Longberry",
    "peaberry": "Peaberry",
    "defect": "Defect",
}

CLASS_MUTU: dict[str, int] = {
    "premium": 1,
    "longberry": 2,
    "peaberry": 3,
    "defect": 4,
}

CLASS_METADATA: dict[str, dict[str, str | int]] = {
    "premium": {
        "index": 0,
        "key": "premium",
        "name": "Premium",
        "mutu": 1,
        "description": (
            "Biji pipih (flat bean) utuh dengan ukuran, bentuk, dan warna hijau kebiruan "
            "yang seragam serta bebas dari cacat fisik."
        ),
        "recommendation": (
            "Siap diproses sebagai lot utama grade tinggi (specialty/premium). "
            "Simpan pada kelembapan ruang yang terjaga."
        ),
    },
    "longberry": {
        "index": 1,
        "key": "longberry",
        "name": "Longberry",
        "mutu": 2,
        "description": (
            "Biji kopi berbentuk memanjang dan lonjong dengan ukuran lebih besar "
            "serta warna hijau muda yang khas."
        ),
        "recommendation": (
            "Pisahkan sebagai lot varietas khusus (Longberry specialty) agar profil "
            "sangrai merata dan nilai jual optimal."
        ),
    },
    "peaberry": {
        "index": 2,
        "key": "peaberry",
        "name": "Peaberry",
        "mutu": 3,
        "description": (
            "Biji tunggal (kopi lanang) berbentuk bulat lonjong dan padat tanpa sisi pipih "
            "akibat pembuahan satu biji di dalam buah ceri."
        ),
        "recommendation": (
            "Sortir terpisah sebagai lot Peaberry khusus karena karakteristik bentuk bulat "
            "membutuhkan profil sangrai tersendiri dan bernilai jual premium."
        ),
    },
    "defect": {
        "index": 3,
        "key": "defect",
        "name": "Defect",
        "mutu": 4,
        "description": (
            "Biji kopi cacat fisik seperti pecah, hitam, asam, berjamur, keriput, "
            "atau berlubang akibat serangan serangga."
        ),
        "recommendation": (
            "Sebaiknya disortir dan dipisahkan dari lot utama agar tidak menurunkan "
            "grade mutu dan cita rasa hasil seduhan."
        ),
    },
}

SPLIT: dict[str, float] = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw" / "usk-coffee"
REJECTED_DIR: Path = DATA_DIR / "raw" / "_rejected"
PROCESSED_DIR: Path = DATA_DIR / "processed"
SPLITS_DIR: Path = DATA_DIR / "splits"
SPLIT_CSV: Path = SPLITS_DIR / "split.csv"
EXPERIMENTS_DIR: Path = ROOT_DIR / "experiments"
MODEL_DIR: Path = ROOT_DIR / "model"
REPORTS_DIR: Path = ROOT_DIR / "reports"
