-- ============================================================================
-- DevDocs RAG — Supabase PostgreSQL + pgvector Schema
-- ============================================================================
-- Run this entire file in the Supabase SQL Editor before running `ingest.py`.
--
-- Why this schema is structured this way:
--   1. `vector(768)` uses Gemini's `gemini-embedding-001` with Matryoshka
--      dimension truncation to 768 dims — compact, fast, and safely under
--      pgvector's 2,000-dimension HNSW index ceiling.
--   2. `fts` is a STORED generated `tsvector` column that indexes both
--      `section_title` and `content`, allowing instant PostgreSQL full-text
--      keyword search alongside semantic vector search.
--   3. `chunk_key` uniquely identifies each chunk (`source_file::section::idx`)
--      so re-running `ingest.py` cleanly upserts instead of duplicating rows.
-- ============================================================================

-- 1. Enable the pgvector extension for vector similarity search
create extension if not exists vector;

-- 2. Main table holding chunked documentation and its embeddings
create table if not exists public.doc_chunks (
    id            bigint generated always as identity primary key,
    chunk_key     text not null unique,
    source_file   text not null,
    section_title text not null,
    content       text not null,
    embedding     vector(768) not null,

    -- Auto-maintained full-text search vector combining heading + body text.
    -- Weight 'A' gives section titles higher lexical importance than body ('B').
    fts           tsvector generated always as (
        setweight(to_tsvector('english', coalesce(section_title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(content, '')), 'B')
    ) stored,

    created_at    timestamptz not null default now()
);

-- 3. Indexes for fast retrieval
-- HNSW (Hierarchical Navigable Small World) provides high-recall approximate
-- nearest-neighbor search with cosine distance (`<=>`) without needing a
-- training step like IVFFlat.
create index if not exists doc_chunks_embedding_hnsw_idx
    on public.doc_chunks
    using hnsw (embedding vector_cosine_ops);

-- GIN index accelerates PostgreSQL full-text search (`fts @@ query`).
create index if not exists doc_chunks_fts_gin_idx
    on public.doc_chunks
    using gin (fts);

-- ============================================================================
-- RPC 1: Vector-Only Search (Cosine Similarity)
-- ============================================================================
-- Uses pgvector's cosine distance operator `<=>` and converts it into a
-- similarity score in [-1, 1] via `1 - (embedding <=> query_embedding)`.
create or replace function public.match_chunks_vector(
    query_embedding vector(768),
    match_count     int default 5
)
returns table (
    id            bigint,
    source_file   text,
    section_title text,
    content       text,
    similarity    double precision,
    rrf_score     double precision
)
language sql
stable
as $$
    select
        dc.id,
        dc.source_file,
        dc.section_title,
        dc.content,
        (1 - (dc.embedding <=> query_embedding))::double precision as similarity,
        (1 - (dc.embedding <=> query_embedding))::double precision as rrf_score
    from public.doc_chunks as dc
    order by dc.embedding <=> query_embedding asc
    limit match_count;
$$;

-- ============================================================================
-- RPC 2: Hybrid Search (Vector Similarity + Full-Text Search via RRF)
-- ============================================================================
-- Why Reciprocal Rank Fusion (RRF)?
--   Cosine similarity (0..1) and PostgreSQL `ts_rank_cd` (unbounded) live on
--   incompatible scales. RRF merges rankings purely by rank position:
--       score = weight / (rrf_k + rank)
--   where `rrf_k = 60` is the standard smoothing constant that prevents a
--   single #1 rank from completely overpowering consensus results.
create or replace function public.match_chunks_hybrid(
    query_text       text,
    query_embedding  vector(768),
    match_count      int default 5,
    full_text_weight double precision default 1.0,
    semantic_weight  double precision default 1.0,
    rrf_k            int default 60
)
returns table (
    id            bigint,
    source_file   text,
    section_title text,
    content       text,
    similarity    double precision,
    keyword_score double precision,
    rrf_score     double precision
)
language sql
stable
as $$
    with semantic_candidates as (
        select
            dc.id,
            (1 - (dc.embedding <=> query_embedding))::double precision as similarity,
            row_number() over (order by dc.embedding <=> query_embedding asc) as rank_ix
        from public.doc_chunks as dc
        order by dc.embedding <=> query_embedding asc
        limit least(match_count * 4, 40)
    ),
    full_text_candidates as (
        select
            dc.id,
            ts_rank_cd(dc.fts, websearch_to_tsquery('english', query_text))::double precision as keyword_score,
            row_number() over (
                order by ts_rank_cd(dc.fts, websearch_to_tsquery('english', query_text)) desc
            ) as rank_ix
        from public.doc_chunks as dc
        where dc.fts @@ websearch_to_tsquery('english', query_text)
        order by keyword_score desc
        limit least(match_count * 4, 40)
    ),
    fused as (
        select
            coalesce(s.id, f.id) as id,
            coalesce(s.similarity, 0.0) as cached_similarity,
            coalesce(f.keyword_score, 0.0) as keyword_score,
            (
                coalesce(semantic_weight / (rrf_k + s.rank_ix), 0.0) +
                coalesce(full_text_weight / (rrf_k + f.rank_ix), 0.0)
            )::double precision as rrf_score
        from semantic_candidates as s
        full outer join full_text_candidates as f
            on s.id = f.id
    )
    select
        dc.id,
        dc.source_file,
        dc.section_title,
        dc.content,
        -- Compute exact cosine similarity even if a chunk only entered via FTS
        (1 - (dc.embedding <=> query_embedding))::double precision as similarity,
        fused.keyword_score,
        fused.rrf_score
    from fused
    join public.doc_chunks as dc
        on dc.id = fused.id
    order by fused.rrf_score desc, similarity desc
    limit match_count;
$$;
