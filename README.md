# DevDocs RAG

A production-style technical documentation Q&A assistant built without LangChain or n8n — featuring Markdown heading-aware chunking, Supabase `pgvector` + PostgreSQL full-text **Hybrid Search (Reciprocal Rank Fusion)**, strict inline `[source_file — section_title]` citations, hallucination refusal guardrails, and automated **Recall@5** evaluation.

## Demo

![DevDocs RAG Demo](./assets/demo-screenshot.jpg)

## Architecture

```text
Markdown Docs (./docs/*.md)
       │  ingest.py (heading split -> ~500 tokens, 10% overlap -> Gemini 768-dim embeddings)
       ▼
Supabase PostgreSQL + pgvector (`doc_chunks` with HNSW + GIN `fts` indexes)
       │  rag.py (`match_chunks_vector` or `match_chunks_hybrid` with RRF + similarity threshold)
       ▼
Gemini (`gemini-3.1-flash-lite`) with strict inline citation prompt
       │  main.py (`POST /ask`)
       ▼
React + Tailwind Dark-Mode Chat UI (`frontend/`)
```

## Folder Structure

```text
.
├── .env.example
├── README.md
├── requirements.txt
├── schema.sql               # pgvector table, HNSW + GIN indexes, vector & hybrid RRF RPCs
├── ingest.py                # Markdown chunker + Gemini embeddings + Supabase upsert
├── rag.py                   # Query embedding, retrieval, thresholding, Gemini generation
├── main.py                  # FastAPI server (`POST /ask`, `GET /health`)
├── eval.py                  # Automated Recall@5 & latency benchmark
├── eval_dataset.json        # 20 developer Q&A ground-truth evaluation pairs
├── docs/                    # Sample FastAPI & Supabase documentation
│   ├── fastapi-dependencies.md
│   ├── fastapi-middleware-and-errors.md
│   ├── supabase-pgvector.md
│   └── supabase-rls-and-auth.md
└── frontend/                # Vite + React + Tailwind CSS dark-mode UI (JavaScript)
```

## Setup Instructions

### 1. Configure Supabase Database

1. Create a Supabase project (or open an existing one).
2. Open the **SQL Editor** in Supabase and run the entire contents of [`schema.sql`](./schema.sql).
   - Enables `pgvector`
   - Creates `doc_chunks` with HNSW (`vector_cosine_ops`) and GIN (`fts`) indexes
   - Creates `match_chunks_vector` and `match_chunks_hybrid` RPC functions

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Fill in `GEMINI_API_KEY`, `SUPABASE_URL`, and `SUPABASE_SERVICE_ROLE_KEY` in `.env`.

### 3. Install Python Dependencies & Ingest Docs

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python ingest.py
```

### 4. Start the FastAPI Backend

```bash
uvicorn main:app --reload --port 8000
```

Test it directly:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I disable dependency caching in FastAPI?", "mode": "hybrid"}'
```

### 5. Start the React Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

### 6. Run Automated Retrieval Evaluation

```bash
python eval.py
```

## Retrieval Benchmark (`eval.py`)

Measured across all 20 developer questions in `eval_dataset.json`:

| Mode     | Hits  | Recall@5 | Avg Latency (ms) |
| -------- | ----- | -------- | ---------------- |
| `vector` | 20/20 | 100.0%   | 482.5 ms         |
| `hybrid` | 20/20 | 100.0%   | 384.1 ms         |
