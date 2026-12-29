CREATE TABLE IF NOT EXISTS corpus_regions (
    region_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS corpus_publications (
    publication_id TEXT NOT NULL,
    region_id TEXT NOT NULL,
    story_id TEXT,
    source TEXT,
    channel TEXT,
    published_at TIMESTAMPTZ,
    published_month DATE NOT NULL,
    title TEXT,
    raw_text TEXT,
    cleaned_text TEXT,
    url TEXT,
    rubric_source TEXT,
    dedupe_key TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (region_id, published_month, publication_id),
    UNIQUE (region_id, published_month, dedupe_key)
) PARTITION BY LIST (region_id);

CREATE TABLE IF NOT EXISTS corpus_publications_default
    PARTITION OF corpus_publications DEFAULT
    PARTITION BY RANGE (published_month);

CREATE TABLE IF NOT EXISTS corpus_publications_default_month
    PARTITION OF corpus_publications_default DEFAULT;

CREATE TABLE IF NOT EXISTS corpus_surveys (
    survey_id TEXT PRIMARY KEY,
    region_id TEXT NOT NULL,
    published_at TIMESTAMPTZ,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS corpus_macro_stats (
    stat_id TEXT PRIMARY KEY,
    region_id TEXT NOT NULL,
    indicator_code TEXT,
    period TEXT,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS corpus_nlp_annotations (
    annotation_id TEXT PRIMARY KEY,
    publication_id TEXT NOT NULL,
    region_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    rubric TEXT,
    rubric_confidence DOUBLE PRECISION,
    general_sentiment TEXT,
    sentiment_confidence DOUBLE PRECISION,
    mentions_target BOOLEAN NOT NULL DEFAULT FALSE,
    target_entities JSONB NOT NULL DEFAULT '[]'::jsonb,
    processed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (publication_id, model_version)
);

CREATE TABLE IF NOT EXISTS corpus_a03_coding (
    coding_id TEXT PRIMARY KEY,
    publication_id TEXT NOT NULL,
    region_id TEXT NOT NULL,
    run_id TEXT,
    target_tone TEXT,
    theme TEXT,
    rationale TEXT,
    story_representative_id TEXT,
    propagated_from_story BOOLEAN NOT NULL DEFAULT FALSE,
    model_version TEXT,
    coded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_corpus_pub_story ON corpus_publications (region_id, story_id);
CREATE INDEX IF NOT EXISTS idx_corpus_pub_published ON corpus_publications (region_id, published_at);
CREATE INDEX IF NOT EXISTS idx_corpus_nlp_pub ON corpus_nlp_annotations (publication_id, model_version);
CREATE INDEX IF NOT EXISTS idx_corpus_a03_run ON corpus_a03_coding (run_id, publication_id);

CREATE MATERIALIZED VIEW IF NOT EXISTS corpus_media_frequency_monthly AS
SELECT
    p.region_id,
    p.published_month,
    COALESCE(a.rubric, p.rubric_source, 'Не указана') AS rubric,
    COALESCE(a.general_sentiment, 'UNASSIGNED') AS general_sentiment,
    COUNT(*) AS publications_count,
    COUNT(DISTINCT COALESCE(p.story_id, p.publication_id)) AS unique_stories_count
FROM corpus_publications p
LEFT JOIN LATERAL (
    SELECT rubric, general_sentiment
    FROM corpus_nlp_annotations ann
    WHERE ann.publication_id = p.publication_id
    ORDER BY ann.processed_at DESC
    LIMIT 1
) a ON TRUE
GROUP BY 1, 2, 3, 4;

CREATE UNIQUE INDEX IF NOT EXISTS idx_corpus_media_frequency_monthly
    ON corpus_media_frequency_monthly (region_id, published_month, rubric, general_sentiment);
