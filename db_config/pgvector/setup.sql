CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS filings (
    id bigserial primary key,
    ticker text NOT NULL,
    form_type text NOT NULL,
    filing_date date NOT NULL,
    section_item text NOT NULL,
    source_url text,
    html_content text,
    created_at timestamp DEFAULT now(),
    UNIQUE(ticker, form_type, filing_date, section_item)
);

CREATE TABLE IF NOT EXISTS filings_embeddings (              
    id bigserial primary key,
    filing_id bigint REFERENCES filings(id) ON DELETE CASCADE,
    chunk_index integer NOT NULL,
    text_content text NOT NULL,
    chunk_table_id text,
    embedding vector(1536)
);

CREATE INDEX ON filings_embeddings USING hnsw (embedding vector_cosine_ops);

CREATE INDEX idx_filing_id ON filings_embeddings(filing_id);