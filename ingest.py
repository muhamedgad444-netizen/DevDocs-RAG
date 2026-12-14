"""
DevDocs RAG — Markdown Documentation Ingestion Pipeline (`ingest.py`)
=====================================================================
Loads `.md` files from `./docs`, splits them cleanly by Markdown headings
(`##` / `###`) with a ~500-token cap and 10% overlap, embeds every chunk with
Gemini (`gemini-embedding-001`), and upserts them into Supabase (`doc_chunks`).

Why we write this by hand instead of using a framework:
- You can inspect and tune every decision (heading boundaries, token budget,
  overlap ratio, embedding task_type, and upsert idempotency) in ~150 lines.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from supabase import Client, create_client

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DOCS_DIR = Path(os.getenv("DOCS_DIR", "./docs"))
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))

# ~500 tokens per chunk keeps each passage focused on a single technical concept
# while staying large enough to preserve code snippets and surrounding context.
MAX_CHUNK_TOKENS = 500
OVERLAP_RATIO = 0.10  # 10% overlap prevents losing context at split boundaries
EMBED_BATCH_SIZE = 20

# Regex matching Markdown level-2 (`## `) or level-3 (`### `) headings.
HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$")


@dataclass
class DocChunk:
    """Represents a single embeddable documentation chunk with metadata."""

    chunk_key: str
    source_file: str
    section_title: str
    content: str


# ---------------------------------------------------------------------------
# Step 1: Heading-Aware Markdown Chunking with Token Cap & Overlap
# ---------------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """
    Lightweight token estimator (~1.3 tokens per whitespace-delimited word).
    Using a fast heuristic avoids heavy tokenizer dependencies while keeping
    chunk sizes reliably near the 500-token target.
    """
    return int(len(text.split()) * 1.3)


def split_into_sections(markdown_text: str) -> list[tuple[str, str]]:
    """
    Split a Markdown document into `(section_title, section_body)` pairs
    using `##` and `###` headings.

    Why split on headings first?
    Technical docs are authored by topic. Respecting heading boundaries keeps
    a single API concept and its code example together instead of slicing
    arbitrarily mid-sentence.
    """
    sections: list[tuple[str, str]] = []
    current_title = "Introduction"
    current_lines: list[str] = []

    for line in markdown_text.splitlines():
        match = HEADING_RE.match(line)
        if match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, body))
            current_title = match.group(2).strip()
            current_lines = []
        else:
            # Skip top-level `# Title` if it's the only line in an intro block
            if line.startswith("# ") and not current_lines and current_title == "Introduction":
                current_title = line[2:].strip()
                continue
            current_lines.append(line)

    trailing_body = "\n".join(current_lines).strip()
    if trailing_body:
        sections.append((current_title, trailing_body))

    return sections


def split_large_section(text: str, max_tokens: int, overlap_ratio: float) -> list[str]:
    """
    If a section exceeds `max_tokens`, slice it into overlapping word windows.
    10% overlap ensures sentences or code references near a split boundary
    appear in both adjacent chunks so retrieval doesn't miss them.
    """
    if estimate_tokens(text) <= max_tokens:
        return [text]

    words = text.split()
    max_words = max(1, int(max_tokens / 1.3))
    overlap_words = max(1, int(max_words * overlap_ratio))
    step = max(1, max_words - overlap_words)

    chunks: list[str] = []
    start = 0
    while start < len(words):
        window = " ".join(words[start : start + max_words]).strip()
        if window:
            chunks.append(window)
        if start + max_words >= len(words):
            break
        start += step

    return chunks


def load_and_chunk_docs(docs_dir: Path) -> list[DocChunk]:
    """Read all `.md` files in `docs_dir` and return structured `DocChunk`s."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir.resolve()}")

    md_files = sorted(docs_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in {docs_dir.resolve()}")

    all_chunks: list[DocChunk] = []
    for path in md_files:
        raw_text = path.read_text(encoding="utf-8")
        sections = split_into_sections(raw_text)

        for section_title, body in sections:
            pieces = split_large_section(body, MAX_CHUNK_TOKENS, OVERLAP_RATIO)
            for idx, piece in enumerate(pieces):
                # Deterministic key guarantees idempotent upserts on re-runs.
                chunk_key = f"{path.name}::{section_title}::{idx}"
                all_chunks.append(
                    DocChunk(
                        chunk_key=chunk_key,
                        source_file=path.name,
                        section_title=section_title,
                        content=piece,
                    )
                )

    return all_chunks


# ---------------------------------------------------------------------------
# Step 2: Generate Gemini Embeddings in Batches
# ---------------------------------------------------------------------------
def embed_chunks(genai_client: genai.Client, chunks: list[DocChunk]) -> list[list[float]]:
    """
    Embed chunks with `task_type="RETRIEVAL_DOCUMENT"`.

    Why prepend `section_title` to the embedded text?
    Including the heading alongside the body gives the vector model explicit
    topic context even if the body uses pronouns ("this", "it") instead of
    repeating the API name.
    """
    vectors: list[list[float]] = []

    for i in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = chunks[i : i + EMBED_BATCH_SIZE]
        texts = [f"{c.section_title}\n\n{c.content}" for c in batch]

        response = genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=EMBEDDING_DIM,
            ),
        )
        vectors.extend([emb.values for emb in response.embeddings])

    return vectors


# ---------------------------------------------------------------------------
# Step 3: Upsert into Supabase (`doc_chunks`)
# ---------------------------------------------------------------------------
def upsert_chunks(
    supabase: Client,
    chunks: list[DocChunk],
    vectors: list[list[float]],
) -> int:
    """Upsert all chunks into Supabase using `chunk_key` as the conflict target."""
    rows = [
        {
            "chunk_key": chunk.chunk_key,
            "source_file": chunk.source_file,
            "section_title": chunk.section_title,
            "content": chunk.content,
            "embedding": vector,
        }
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]

    supabase.table("doc_chunks").upsert(rows, on_conflict="chunk_key").execute()
    return len(rows)


def main() -> None:
    supabase_url = os.environ["SUPABASE_URL"]
    supabase_key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
    # `genai.Client()` automatically reads `GEMINI_API_KEY` from the environment.
    genai_client = genai.Client()
    supabase = create_client(supabase_url, supabase_key)

    print(f"Loading Markdown docs from {DOCS_DIR.resolve()}...")
    chunks = load_and_chunk_docs(DOCS_DIR)
    print(f"Created {len(chunks)} chunks across {len({c.source_file for c in chunks})} files.")

    print(f"Generating {EMBEDDING_DIM}-dim embeddings via {EMBEDDING_MODEL}...")
    vectors = embed_chunks(genai_client, chunks)

    print("Upserting chunks into Supabase `doc_chunks`...")
    count = upsert_chunks(supabase, chunks, vectors)
    print(f"Done! Upserted {count} chunks into Supabase.")


if __name__ == "__main__":
    main()
