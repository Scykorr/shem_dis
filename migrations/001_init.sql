PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    archived_at TEXT,
    clone_of TEXT,
    passport_json TEXT NOT NULL,
    config_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id),
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    author_or_org TEXT,
    date TEXT,
    provenance TEXT NOT NULL,
    source_url TEXT,
    source_hash TEXT NOT NULL,
    license_or_access TEXT NOT NULL,
    original_path TEXT NOT NULL,
    classification TEXT NOT NULL DEFAULT 'unknown',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id),
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    version INTEGER NOT NULL,
    kind TEXT NOT NULL,
    original_hash TEXT NOT NULL,
    normalized_hash TEXT,
    mapping_json TEXT NOT NULL,
    locale_json TEXT NOT NULL,
    quality_report_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_rows (
    row_id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id),
    record_hash TEXT NOT NULL,
    origin_group TEXT NOT NULL,
    partition TEXT,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dataset_rows_dataset ON dataset_rows(dataset_id);
CREATE INDEX IF NOT EXISTS idx_dataset_rows_hash ON dataset_rows(record_hash);

CREATE TABLE IF NOT EXISTS evidence (
    evidence_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id),
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    dataset_id TEXT,
    locator TEXT NOT NULL,
    excerpt_or_value TEXT,
    unit TEXT,
    region TEXT NOT NULL,
    period TEXT NOT NULL,
    population TEXT,
    evidence_status TEXT NOT NULL,
    origin_group TEXT NOT NULL,
    partition TEXT NOT NULL,
    limitations_json TEXT NOT NULL,
    kind TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS splits (
    split_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id),
    rules_json TEXT NOT NULL,
    exploratory_hash TEXT NOT NULL,
    validation_hash TEXT NOT NULL,
    holdout_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    approved_at TEXT
);

CREATE TABLE IF NOT EXISTS model_profiles (
    profile_id TEXT PRIMARY KEY,
    project_id TEXT,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id),
    mode TEXT NOT NULL,
    provider_mode TEXT NOT NULL,
    model_profiles_hash TEXT NOT NULL,
    data_hash TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL,
    budget_json TEXT NOT NULL,
    usage_json TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    pause_reason TEXT,
    stop_reason TEXT,
    revision INTEGER NOT NULL DEFAULT 1,
    parent_run_id TEXT
);

CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    agent_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    input_manifest_json TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    output_hash TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attempts (
    attempt_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    run_id TEXT NOT NULL,
    attempt_no INTEGER NOT NULL,
    status TEXT NOT NULL,
    request_json TEXT NOT NULL,
    response_json TEXT,
    usage_json TEXT,
    error TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    run_id TEXT,
    project_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    version INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS calculations (
    calc_id TEXT PRIMARY KEY,
    run_id TEXT,
    project_id TEXT NOT NULL,
    dataset_hash TEXT NOT NULL,
    method_id TEXT NOT NULL,
    params_json TEXT NOT NULL,
    filters_json TEXT NOT NULL,
    n INTEGER,
    assumptions_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    warnings_json TEXT NOT NULL,
    software_version TEXT NOT NULL,
    script_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    partition_used TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hypotheses (
    hypothesis_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    parent_version INTEGER,
    payload_json TEXT NOT NULL,
    state TEXT NOT NULL,
    score REAL,
    duplicate_of TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (hypothesis_id, version, run_id)
);

CREATE TABLE IF NOT EXISTS critiques (
    review_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    hypothesis_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    reviewer_role TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    active_block INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS block_resolutions (
    resolution_id TEXT PRIMARY KEY,
    review_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS verifications (
    verification_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS test_plans (
    plan_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    hypothesis_id TEXT NOT NULL,
    hypothesis_version INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    plan_hash TEXT NOT NULL,
    approved_at TEXT,
    locked INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS test_results (
    test_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    approved_by TEXT,
    approval_time TEXT
);

CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    state TEXT NOT NULL,
    report_hash TEXT,
    exported_paths_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS expert_forms (
    form_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    expert_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    mapping_sealed_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS expert_reviews (
    review_row_id TEXT PRIMARY KEY,
    form_id TEXT NOT NULL,
    blinded_card_id TEXT NOT NULL,
    expert_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    submitted_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS human_decisions (
    decision_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    actor TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    object_id TEXT,
    run_id TEXT,
    project_id TEXT,
    old_hash TEXT,
    new_hash TEXT,
    reason TEXT,
    details_json TEXT
);

CREATE TABLE IF NOT EXISTS secrets_meta (
    secret_ref TEXT PRIMARY KEY,
    present INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);
