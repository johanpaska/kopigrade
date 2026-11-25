CREATE TABLE IF NOT EXISTS predictions (
  id TEXT PRIMARY KEY,               -- uuid4 hex (32 karakter)
  created_at TEXT NOT NULL,          -- ISO8601 UTC
  image_file TEXT NOT NULL,          -- nama file di uploads/
  thumb_file TEXT NOT NULL,
  label_key TEXT NOT NULL,
  confidence REAL NOT NULL,
  probabilities TEXT NOT NULL,       -- JSON array
  low_confidence INTEGER NOT NULL,
  inference_ms INTEGER NOT NULL,
  model_version TEXT NOT NULL,
  saved INTEGER NOT NULL DEFAULT 0,
  saved_at TEXT,
  batch_id TEXT,                     -- v1.1 F-13: referensi ke batches.id (NULL untuk scan tunggal)
  cam TEXT,                          -- v1.1 F-12: JSON 8x8 Grad-CAM
  morph TEXT,                        -- v1.1 F-16: JSON analisis bentuk & warna
  source TEXT NOT NULL DEFAULT 'upload', -- v1.1 F-15: 'upload' atau 'sample'
  true_label TEXT,                   -- v1.1 F-15: kelas asli jika source='sample'
  detections TEXT                    -- v2.0 YOLO11: JSON daftar bounding box & label biji terdeteksi
);

CREATE INDEX IF NOT EXISTS idx_pred_saved_created ON predictions(saved, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_pred_label ON predictions(label_key);

CREATE TABLE IF NOT EXISTS batches (
  id TEXT PRIMARY KEY,               -- uuid4 hex (32 karakter)
  created_at TEXT NOT NULL,          -- ISO8601 UTC
  finalized_at TEXT,
  summary TEXT,                      -- JSON ringkasan komposisi lot (FR-13.6)
  saved INTEGER NOT NULL DEFAULT 0,
  saved_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_batch_saved_created ON batches(saved, created_at DESC);
