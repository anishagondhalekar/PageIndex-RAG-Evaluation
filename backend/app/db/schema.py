"""SQLite DDL definitions for the RAG comparative evaluation database."""

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    original_filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL UNIQUE,
    storage_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL CHECK (file_size_bytes > 0),
    page_count INTEGER NOT NULL CHECK (page_count >= 1),
    status TEXT NOT NULL DEFAULT 'uploaded' CHECK (status IN ('uploaded', 'indexed', 'failed')),
    error_message TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS document_pages (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    text TEXT NOT NULL,
    char_count INTEGER NOT NULL CHECK (char_count >= 0),
    PRIMARY KEY (document_id, page_number)
);

CREATE TABLE IF NOT EXISTS index_records (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    architecture TEXT NOT NULL CHECK (architecture IN ('vector', 'hierarchical', 'pageindex')),
    status TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'completed', 'failed')),
    artifact_path TEXT,
    external_doc_id TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    build_time_ms REAL,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (document_id, architecture)
);

CREATE TABLE IF NOT EXISTS queries (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    query_text TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('single', 'compare', 'benchmark')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS answers (
    id TEXT PRIMARY KEY,
    query_id TEXT NOT NULL REFERENCES queries(id) ON DELETE CASCADE,
    architecture TEXT NOT NULL CHECK (architecture IN ('vector', 'hierarchical', 'pageindex')),
    status TEXT NOT NULL CHECK (status IN ('success', 'failed')),
    answer_text TEXT,
    cited_pages_json TEXT NOT NULL DEFAULT '[]',
    retrieval_time_ms REAL,
    generation_time_ms REAL,
    total_time_ms REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    context_tokens INTEGER,
    model_name TEXT,
    error_message TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS context_items (
    id TEXT PRIMARY KEY,
    answer_id TEXT NOT NULL REFERENCES answers(id) ON DELETE CASCADE,
    rank INTEGER NOT NULL CHECK (rank >= 1),
    page_start INTEGER NOT NULL CHECK (page_start >= 1),
    page_end INTEGER NOT NULL CHECK (page_end >= page_start),
    title TEXT,
    node_id TEXT,
    score REAL,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL CHECK (token_count >= 0)
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    dataset_name TEXT NOT NULL,
    architectures_json TEXT NOT NULL,
    judge_model TEXT NOT NULL,
    generation_model TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    question_count INTEGER NOT NULL DEFAULT 0 CHECK (question_count >= 0),
    repetitions INTEGER NOT NULL DEFAULT 1 CHECK (repetitions >= 1),
    experiment_group_id TEXT,
    langsmith_dataset_id TEXT,
    langsmith_experiment_prefix TEXT,
    summary_json TEXT NOT NULL DEFAULT '{}',
    error_message TEXT,
    started_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS eval_scores (
    id TEXT PRIMARY KEY,
    eval_run_id TEXT NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    question_id TEXT NOT NULL,
    category TEXT,
    repetition INTEGER NOT NULL DEFAULT 1,
    question_text TEXT NOT NULL,
    reference_answer TEXT,
    expected_pages_json TEXT NOT NULL DEFAULT '[]',
    architecture TEXT NOT NULL CHECK (architecture IN ('vector', 'hierarchical', 'pageindex')),
    answer_id TEXT REFERENCES answers(id) ON DELETE SET NULL,
    status TEXT NOT NULL CHECK (status IN ('success', 'failed')),
    correctness_score REAL,
    relevance_score REAL,
    faithfulness_score REAL,
    context_relevance REAL,
    citation_precision REAL,
    citation_recall REAL,
    page_f1 REAL,
    citation_accuracy REAL,
    retrieval_latency_ms REAL,
    latency_ms REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    indexing_time_ms REAL,
    storage_bytes INTEGER,
    judge_reasoning TEXT,
    langsmith_experiment_name TEXT,
    langsmith_run_id TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_index_records_doc ON index_records(document_id);
CREATE INDEX IF NOT EXISTS idx_queries_doc_created ON queries(document_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_answers_query ON answers(query_id);
CREATE INDEX IF NOT EXISTS idx_context_items_answer ON context_items(answer_id, rank);
CREATE INDEX IF NOT EXISTS idx_eval_scores_run ON eval_scores(eval_run_id, architecture);
"""
