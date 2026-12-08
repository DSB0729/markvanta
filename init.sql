CREATE EXTENSION IF NOT EXISTS vector;

-- user_id is a plain nullable column for now; the users table and
-- foreign key come in Week 3 when login is added.
CREATE TABLE IF NOT EXISTS documents (
    id            SERIAL PRIMARY KEY,
    user_id       INTEGER,
    filename      TEXT NOT NULL,
    file_type     TEXT NOT NULL CHECK (file_type IN ('pdf', 'image')),
    source_method TEXT CHECK (source_method IN ('text', 'ocr', 'vision')),
    page_count    INTEGER,
    status        TEXT NOT NULL DEFAULT 'processing',
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           SERIAL PRIMARY KEY,
    document_id  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number  INTEGER NOT NULL,
    chunk_index  INTEGER NOT NULL,
    content      TEXT NOT NULL,
    embedding    vector(384),          -- all-MiniLM-L6-v2 produces 384 dimensions
    tsv          tsvector              -- used later for hybrid (keyword) search
);

CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks (document_id);

-- HNSW index for fast cosine-similarity search
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
