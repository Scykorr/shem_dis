CREATE TABLE IF NOT EXISTS a03_batch_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    batch_index INTEGER NOT NULL,
    evidence_ids_hash TEXT NOT NULL,
    evidence_ids_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(run_id, evidence_ids_hash)
);

CREATE INDEX IF NOT EXISTS idx_a03_batch_checkpoints_run ON a03_batch_checkpoints(run_id);
