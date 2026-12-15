"""
DevDocs RAG — FastAPI Backend (`main.py`)
=========================================
Exposes:
  - `GET /health` : lightweight readiness probe
  - `POST /ask`   : runs vector or hybrid RAG and returns grounded answers
                    with inline citations, retrieved chunks, and latency.
"""

from __future__ import annotations

import os
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag import answer_question

load_dotenv()

app = FastAPI(
    title="DevDocs RAG API",
    description="Technical documentation Q&A with hybrid search and inline citations.",
    version="1.0.0",
)

# Allow the Vite React frontend (default localhost:5173) to call this API.
allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000, description="Developer question")
    mode: Literal["hybrid", "vector"] = Field(
        default="hybrid",
        description="Retrieval mode: 'hybrid' (vector + FTS via RRF) or 'vector' (cosine only)",
    )
    history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=20,
        description="Recent conversation turns in chronological order",
    )


class Citation(BaseModel):
    source_file: str
    section_title: str
    label: str
    chunk_id: int | None = None


class RetrievedChunk(BaseModel):
    id: int
    source_file: str
    section_title: str
    content: str
    similarity: float
    keyword_score: float
    rrf_score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    latency_ms: float
    mode: Literal["hybrid", "vector"]
    source_type: Literal["docs", "general", "greeting"]
    standalone_question: str | None = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> dict:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        history = [msg.model_dump() for msg in payload.history]
        return answer_question(question=question, mode=payload.mode, history=history)
    except KeyError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Missing required environment variable: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"RAG pipeline error: {exc}",
        ) from exc
