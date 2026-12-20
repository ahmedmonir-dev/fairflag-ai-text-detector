-- User corrections, used as extra training data by training/train.py --feedback.
CREATE TABLE IF NOT EXISTS feedback (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at    TEXT    NOT NULL,              -- UTC, ISO 8601
  true_label    INTEGER NOT NULL CHECK (true_label IN (0, 1)),  -- 1 = AI
  model_version TEXT    NOT NULL,              -- model that made the prediction
  text          TEXT    NOT NULL
);
