PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS corpus_regions (
    region_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS corpus_publications (
    publication_id TEXT PRIMARY KEY,
    region_id TEXT NOT NULL,
    story_id TEXT,
    source TEXT,
    channel TEXT,
    published_at TEXT,
    published_month TEXT,
    title TEXT,
    raw_text TEXT,
    cleaned_text TEXT,
    url TEXT,
    rubric_source TEXT,
    dedupe_key TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(region_id, dedupe_key)
);

CREATE INDEX IF NOT EXISTS idx_corpus_pub_region_month ON corpus_publications(region_id, published_month);
CREATE INDEX IF NOT EXISTS idx_corpus_pub_story ON corpus_publications(region_id, story_id);
CREATE INDEX IF NOT EXISTS idx_corpus_pub_published ON corpus_publications(published_at);

CREATE TABLE IF NOT EXISTS corpus_surveys (
    survey_id TEXT PRIMARY KEY,
    region_id TEXT NOT NULL,
    published_at TEXT,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS corpus_macro_stats (
    stat_id TEXT PRIMARY KEY,
    region_id TEXT NOT NULL,
    indicator_code TEXT,
    period TEXT,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS corpus_nlp_annotations (
    annotation_id TEXT PRIMARY KEY,
    publication_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    rubric TEXT,
    rubric_confidence REAL,
    general_sentiment TEXT,
    sentiment_confidence REAL,
    mentions_target INTEGER NOT NULL DEFAULT 0,
    target_entities_json TEXT NOT NULL,
    processed_at TEXT NOT NULL,
    UNIQUE(publication_id, model_version)
);

CREATE TABLE IF NOT EXISTS corpus_a03_coding (
    coding_id TEXT PRIMARY KEY,
    publication_id TEXT NOT NULL,
    run_id TEXT,
    target_tone TEXT,
    theme TEXT,
    rationale TEXT,
    story_representative_id TEXT,
    propagated_from_story INTEGER NOT NULL DEFAULT 0,
    model_version TEXT,
    coded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_corpus_a03_pub ON corpus_a03_coding(publication_id, run_id);
