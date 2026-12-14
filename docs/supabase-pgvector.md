# Supabase pgvector & Hybrid Search Guide

Supabase includes the `pgvector` PostgreSQL extension, enabling you to store dense embeddings alongside relational metadata and run semantic, keyword, and hybrid search in a single database.

## Choosing Distance Operators in pgvector

`pgvector` supports three primary distance operators for `vector` columns:

- `<=>` (**Cosine distance**): Measures the angle between two vectors, ignoring magnitude. Cosine similarity is computed as `1 - (a <=> b)`. Recommended for text embeddings such as `gemini-embedding-001`.
- `<->` (**L2 / Euclidean distance**): Measures straight-line distance between two vectors. Useful when vector magnitudes carry meaning.
- `<#>` (**Negative inner product**): Fastest when vectors are already unit-normalized (L2 norm = 1). Note that `<#>` returns the *negative* dot product because PostgreSQL indexes only sort ascending.

Always match your index operator class (`vector_cosine_ops`, `vector_l2_ops`, or `vector_ip_ops`) to the exact distance operator used in your `ORDER BY` clause; otherwise PostgreSQL falls back to a sequential scan.

## HNSW vs IVFFlat Vector Indexes

`pgvector` offers two approximate nearest-neighbor (ANN) index types:

- **HNSW (Hierarchical Navigable Small World)**: Builds a multi-layer proximity graph. It delivers higher query recall and can be created on an empty table without a training phase, at the cost of slower inserts and higher memory usage. Standard `vector` HNSW indexes support up to **2,000 dimensions** (use `halfvec` for up to 4,000 dimensions).
- **IVFFlat (Inverted File Flat)**: Partitions vectors into Voronoi clusters (`lists`). It builds faster and uses less RAM, but you must create it *after* loading representative data and tune `ivfflat.probes` at query time to avoid low recall.

For most production RAG apps on Supabase, HNSW with `vector_cosine_ops` and 768-dimensional embeddings is the recommended default.

## Full-Text Search with tsvector and GIN Indexes

Semantic vector search excels at conceptual similarity ("how to clean up DB connections") but can miss exact identifiers, error codes, or acronyms (such as `ERR_RLS_DENIED` or `use_cache=False`). PostgreSQL full-text search fills this gap.

Add a generated `tsvector` column and index it with GIN:

```sql
alter table doc_chunks
add column fts tsvector generated always as (
    to_tsvector('english', section_title || ' ' || content)
) stored;

create index doc_chunks_fts_idx on doc_chunks using gin (fts);
```

At query time, use `websearch_to_tsquery('english', query_text)` instead of `to_tsquery` because `websearch_to_tsquery` safely parses raw user input without throwing syntax errors on punctuation or stray boolean operators.

## Reciprocal Rank Fusion (RRF) for Hybrid Search

Hybrid search combines semantic vector results with full-text keyword results using **Reciprocal Rank Fusion (RRF)**. Because cosine similarity and `ts_rank_cd` have different numeric distributions, RRF ignores raw scores and fuses results using rank positions:

```text
rrf_score = (semantic_weight / (k + semantic_rank)) + (full_text_weight / (k + fts_rank))
```

The smoothing constant `k` is conventionally set to `60`. A chunk that ranks high in *both* vector and keyword search rises to the top, while an exact keyword match that vector search missed still surfaces in the top 5.

## Calling Postgres RPC Functions from supabase-py

Supabase exposes PostgreSQL functions automatically through PostgREST via `client.rpc(function_name, params)`.

```python
response = supabase.rpc(
    "match_chunks_hybrid",
    {
        "query_text": question,
        "query_embedding": embedding_vector,
        "match_count": 5,
    },
).execute()

rows = response.data
```

Make sure the Python parameter keys match the exact SQL argument names declared in `create or replace function ...`, and pass `query_embedding` as a plain Python list of floats.
