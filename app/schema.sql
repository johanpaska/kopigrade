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
  saved_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_pred_saved_created ON predictions(saved, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_pred_label ON predictions(label_key);
