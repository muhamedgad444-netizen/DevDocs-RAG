"""
DevDocs RAG — Core Retrieval & Generation Pipeline (`rag.py`)
=============================================================
Implements a 3-mode technical Q&A pipeline directly with `google-genai` and
`supabase-py` (no LangChain):
  1. Greeting / Small-Talk Router (`source_type="greeting"`):
     Handles greetings/thanks instantly without calling embeddings or Supabase.
  2. Docs-First Grounded Mode (`source_type="docs"`):
     Retrieves top-5 chunks via Supabase `match_chunks_vector` or
     `match_chunks_hybrid` (RRF). When chunks pass `MIN_SIMILARITY_THRESHOLD`,
     answers strictly from those excerpts with inline `[source_file — section_title]`
     citations.
  3. Open Technical Fallback Mode (`source_type="general"`):
     When no chunks pass the threshold (or the docs don't cover the question),
     answers general software/AI engineering questions using Gemini's general
     knowledge while politely redirecting non-technical off-topic prompts.
"""

from __future__ import annotations

import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from supabase import Client, create_client

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DOCS_DIR = Path(os.getenv("DOCS_DIR", "./docs"))
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
GENERATION_MODEL = os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.1-flash-lite")
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY_THRESHOLD", "0.60"))

DOCS_NOT_COVERED_SENTINEL = "NOT_COVERED_IN_DOCS"

# Matches simple greetings, thanks, farewells, and intro questions before
# spending any embedding or database latency.
GREETING_RE = re.compile(
    r"^\s*("
    r"hi|hello|hey|yo|sup|howdy|greetings|"
    r"good\s+(morning|afternoon|evening|day)|"
    r"thanks|thank\s+you|thx|ty|appreciate\s+it|"
    r"bye|goodbye|see\s+ya|"
    r"how\s+are\s+you|who\s+are\s+you|what\s+can\s+you\s+do|help"
    r")[\s!?.]*$",
    re.IGNORECASE,
)

# Mode 2: Strict grounding prompt for documentation-backed answers.
DOCS_SYSTEM_PROMPT = f"""You are DevDocs RAG, a precise technical documentation assistant.

Rules you MUST follow:
1. Answer ONLY using the documentation excerpts provided in <context>. Never use outside knowledge.
2. Attach an inline citation in the EXACT format `[source_file — section_title]` immediately after EVERY factual claim or code recommendation.
   Example: Use `use_cache=False` to disable per-request caching [fastapi-dependencies.md — Dependency Caching Within a Request].
3. If multiple sources support a claim, cite each of them inline.
4. Keep answers clear, concise, and developer-friendly (include short code snippets when present in the context).
5. If the provided <context> does not contain enough information to answer the question, respond with EXACTLY:
{DOCS_NOT_COVERED_SENTINEL}"""

# Mode 3: Open technical fallback prompt when no indexed docs match.
GENERAL_TECH_SYSTEM_PROMPT = """You are DevDocs RAG, a senior software and AI engineering assistant.

Rules you MUST follow:
1. The user's question was not found in the local indexed documentation, so answer clearly and concisely using your general software, backend, database, AI/ML, and systems engineering knowledge.
2. Do NOT fabricate `[source_file — section_title]` citations because this answer comes from general engineering knowledge, not the indexed docs.
3. Include short, accurate code examples when helpful.
4. Stay focused on software engineering, programming, databases, cloud, DevOps, and AI/ML topics. If the user asks a completely non-technical question (e.g., cooking recipes, sports scores, celebrity gossip), politely explain that you are a technical documentation & software engineering assistant and invite them to ask a programming or architecture question instead."""

# Matches inline citations like `[fastapi-dependencies.md — Declaring Dependencies with Depends]`
CITATION_RE = re.compile(r"\[([^\[\]]+?)\s+[—–-]\s+([^\[\]]+?)\]")


# ---------------------------------------------------------------------------
# Lazy Client Singletons & Helpers
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_genai_client() -> genai.Client:
    """Create a reusable Gemini SDK client (reads `GEMINI_API_KEY` from env)."""
    return genai.Client()


@lru_cache(maxsize=1)
def get_supabase_client() -> Client:
    """Create a reusable Supabase client using service-role credentials."""
    return create_client(
        os.environ["SUPABASE_URL"],
        os.environ["SUPABASE_SERVICE_ROLE_KEY"],
    )


def list_loaded_docs() -> list[str]:
    """Return sorted filenames currently present in `./docs` for greeting replies."""
    if not DOCS_DIR.exists():
        return []
    return sorted(p.name for p in DOCS_DIR.glob("*.md"))


def build_greeting_reply(question: str) -> str:
    """Generate an instant friendly reply without touching embeddings or DB."""
    lower = question.strip().lower()
    if any(word in lower for word in ("thank", "thx", "ty", "appreciate")):
        return "You're welcome! Let me know if you have another question about the loaded docs or any software engineering topic."
    if any(word in lower for word in ("bye", "goodbye", "see ya")):
        return "See you later! Come back anytime you need help with your docs or architecture questions."

    docs = list_loaded_docs()
    docs_list = (
        "\n".join(f"- `{name}`" for name in docs)
        if docs
        else "- FastAPI & Supabase documentation"
    )
    return (
        "Hey! I'm **DevDocs RAG**, your technical documentation assistant.\n\n"
        "Here are the docs currently indexed for grounded Q&A with inline citations:\n"
        f"{docs_list}\n\n"
        "Ask me anything about those docs—or ask general software, backend, database, or AI engineering questions and I'll answer using general engineering knowledge."
    )


# ---------------------------------------------------------------------------
# Step 1: Query Embedding
# ---------------------------------------------------------------------------
def embed_query(question: str) -> list[float]:
    """
    Embed the user question with `task_type="RETRIEVAL_QUERY"`.

    Why a different `task_type` than ingestion?
    Gemini embedding models optimize asymmetric retrieval: short questions
    (`RETRIEVAL_QUERY`) are mapped into the same semantic neighborhood as
    longer explanatory passages (`RETRIEVAL_DOCUMENT`).
    """
    client = get_genai_client()
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return list(response.embeddings[0].values)


# ---------------------------------------------------------------------------
# Step 2: Vector or Hybrid Retrieval (with Optional Similarity Threshold)
# ---------------------------------------------------------------------------
def retrieve_chunks(
    question: str,
    mode: Literal["hybrid", "vector"] = "hybrid",
    top_k: int = TOP_K,
    min_similarity: float | None = MIN_SIMILARITY,
) -> list[dict[str, Any]]:
    """
    Retrieve the top-k chunks from Supabase via either:
      - `vector`: cosine similarity only (`match_chunks_vector`)
      - `hybrid`: cosine similarity + PostgreSQL full-text search fused via
        Reciprocal Rank Fusion (`match_chunks_hybrid`)

    Pass `min_similarity=None` during Recall@5 evaluation to inspect raw top-k
    ranking without thresholding.
    """
    query_embedding = embed_query(question)
    supabase = get_supabase_client()

    if mode == "vector":
        rpc_response = supabase.rpc(
            "match_chunks_vector",
            {
                "query_embedding": query_embedding,
                "match_count": top_k,
            },
        ).execute()
    elif mode == "hybrid":
        rpc_response = supabase.rpc(
            "match_chunks_hybrid",
            {
                "query_text": question,
                "query_embedding": query_embedding,
                "match_count": top_k,
            },
        ).execute()
    else:
        raise ValueError(f"Unsupported retrieval mode: {mode!r}")

    raw_rows: list[dict[str, Any]] = rpc_response.data or []

    filtered: list[dict[str, Any]] = []
    for row in raw_rows:
        similarity = float(row.get("similarity", 0.0))
        if min_similarity is not None and similarity < min_similarity:
            continue
        filtered.append(
            {
                "id": row["id"],
                "source_file": row["source_file"],
                "section_title": row["section_title"],
                "content": row["content"],
                "similarity": round(similarity, 4),
                "keyword_score": round(float(row.get("keyword_score", 0.0)), 4),
                "rrf_score": round(float(row.get("rrf_score", similarity)), 5),
            }
        )

    return filtered


# ---------------------------------------------------------------------------
# Step 3: Prompt Construction, Generation & Citation Extraction
# ---------------------------------------------------------------------------
def build_context_block(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with explicit `[source_file — section_title]` headers."""
    formatted_parts = []
    for i, chunk in enumerate(chunks, start=1):
        label = f"{chunk['source_file']} — {chunk['section_title']}"
        formatted_parts.append(f"### Source {i}: [{label}]\n{chunk['content']}")
    return "\n\n---\n\n".join(formatted_parts)


def extract_citations(answer: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Parse inline `[source_file — section_title]` citations from the generated
    answer and deduplicate them while linking back to retrieved chunk IDs.
    """
    chunk_lookup = {
        (c["source_file"].lower(), c["section_title"].lower()): c for c in chunks
    }
    seen: set[tuple[str, str]] = set()
    citations: list[dict[str, Any]] = []

    for source_file, section_title in CITATION_RE.findall(answer):
        sf_clean = source_file.strip()
        st_clean = section_title.strip()
        key = (sf_clean.lower(), st_clean.lower())
        if key in seen:
            continue
        seen.add(key)
        matched_chunk = chunk_lookup.get(key)
        citations.append(
            {
                "source_file": matched_chunk["source_file"] if matched_chunk else sf_clean,
                "section_title": matched_chunk["section_title"] if matched_chunk else st_clean,
                "label": f"{sf_clean} — {st_clean}",
                "chunk_id": matched_chunk["id"] if matched_chunk else None,
            }
        )

    return citations


def generate_general_answer(question: str) -> str:
    """Mode 3: Answer a general software/AI question without indexed doc citations."""
    client = get_genai_client()
    interaction = client.interactions.create(
        model=GENERATION_MODEL,
        system_instruction=GENERAL_TECH_SYSTEM_PROMPT,
        input=question,
        generation_config={"temperature": 0.2, "thinking_level": "minimal"},
        store=False,
    )
    return (interaction.output_text or "").strip()


def answer_question(
    question: str,
    mode: Literal["hybrid", "vector"] = "hybrid",
) -> dict[str, Any]:
    """
    End-to-end 3-mode RAG entry point used by `POST /ask`.
    Returns: `{ answer, citations, retrieved_chunks, latency_ms, mode, source_type }`.
    """
    start = time.perf_counter()

    # Mode 1: Instant Greeting / Small-Talk Router (no embedding or DB call)
    if GREETING_RE.match(question):
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        return {
            "answer": build_greeting_reply(question),
            "citations": [],
            "retrieved_chunks": [],
            "latency_ms": latency_ms,
            "mode": mode,
            "source_type": "greeting",
        }

    # Retrieve top-5 candidate chunks filtered by `MIN_SIMILARITY`
    chunks = retrieve_chunks(
        question=question,
        mode=mode,
        top_k=TOP_K,
        min_similarity=MIN_SIMILARITY,
    )

    # Mode 2: Docs-First Grounded Mode
    if chunks:
        context_block = build_context_block(chunks)
        user_prompt = (
            f"<context>\n{context_block}\n</context>\n\n"
            f"Question: {question}\n\n"
            "Remember: cite every claim inline as `[source_file — section_title]`."
        )

        client = get_genai_client()
        interaction = client.interactions.create(
            model=GENERATION_MODEL,
            system_instruction=DOCS_SYSTEM_PROMPT,
            input=user_prompt,
            generation_config={"temperature": 0.1, "thinking_level": "minimal"},
            store=False,
        )
        answer_text = (interaction.output_text or "").strip()

        # If the retrieved chunks actually answered the question, return grounded mode.
        if answer_text and DOCS_NOT_COVERED_SENTINEL not in answer_text:
            citations = extract_citations(answer_text, chunks)
            latency_ms = round((time.perf_counter() - start) * 1000, 1)
            return {
                "answer": answer_text,
                "citations": citations,
                "retrieved_chunks": chunks,
                "latency_ms": latency_ms,
                "mode": mode,
                "source_type": "docs",
            }

    # Mode 3: Open Technical Fallback Mode (no matching docs or docs didn't cover it)
    general_answer = generate_general_answer(question)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    return {
        "answer": general_answer,
        "citations": [],
        "retrieved_chunks": [],
        "latency_ms": latency_ms,
        "mode": mode,
        "source_type": "general",
    }
