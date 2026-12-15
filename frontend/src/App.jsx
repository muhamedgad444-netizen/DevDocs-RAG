import React, { useState } from "react";
import AnswerCard from "./components/AnswerCard.jsx";
import ModeToggle from "./components/ModeToggle.jsx";

const API_BASE = import.meta.env.VITE_API_URL || "/api";
const MAX_HISTORY_TURNS = 5;
const MAX_HISTORY_CHARS = 2000;

const SAMPLE_QUESTIONS = [
  {
    tag: "FastAPI Docs",
    text: "How does use_cache=False change FastAPI dependency execution?",
  },
  {
    tag: "Supabase Docs",
    text: "What is the difference between USING and WITH CHECK in Supabase RLS?",
  },
  {
    tag: "Hybrid Search",
    text: "How does Reciprocal Rank Fusion combine vector and full-text search?",
  },
  {
    tag: "General Tech",
    text: "What is RAG and how does it reduce LLM hallucinations?",
  },
];

export default function App() {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState("hybrid");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const askQuestion = async (rawQuestion) => {
    const trimmed = rawQuestion.trim();
    if (!trimmed || loading) return;

    setLoading(true);
    setError(null);

    try {
      const history = messages
        .slice(0, MAX_HISTORY_TURNS)
        .reverse()
        .flatMap((entry) => [
          { role: "user", content: entry.question.slice(0, MAX_HISTORY_CHARS) },
          { role: "assistant", content: (entry.answer || "").slice(0, MAX_HISTORY_CHARS) },
        ])
        .filter((msg) => msg.content.trim().length > 0);

      const response = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: trimmed, mode, history }),
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || `Request failed with status ${response.status}`);
      }

      // Prepend newest answer so it appears immediately below the input bar
      setMessages((prev) => [
        {
          id: Date.now(),
          question: trimmed,
          ...data,
        },
        ...prev,
      ]);
      setQuestion("");
    } catch (err) {
      setError(err.message || "Could not reach the DevDocs RAG backend.");
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    askQuestion(question);
  };

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-white text-slate-900">
      {/* Top Navbar */}
      <header className="shrink-0 border-b border-slate-200/80 bg-white/95 backdrop-blur-md">
        <div className="mx-auto flex max-w-3xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-900 font-mono text-xs font-bold text-emerald-400 shadow-sm">
              {"</>"}
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-semibold tracking-tight text-slate-900">
                  DevDocs RAG
                </h1>
                <span className="hidden rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[10px] font-medium text-slate-500 sm:inline-block">
                  FastAPI · pgvector
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Hybrid Technical Docs Assistant
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {messages.length > 0 && (
              <>
                <span
                  title="Recent Q&A turns kept in session memory for follow-up questions"
                  className="hidden rounded-full border border-emerald-200 bg-emerald-50/90 px-2.5 py-1 font-mono text-[11px] font-medium text-emerald-700 sm:inline-flex"
                >
                  Memory: {Math.min(messages.length, MAX_HISTORY_TURNS)}/{MAX_HISTORY_TURNS}
                </span>
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => {
                    setMessages([]);
                    setError(null);
                  }}
                  className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 transition-colors hover:border-slate-300 hover:bg-slate-50 hover:text-slate-900 disabled:opacity-50"
                >
                  New Chat
                </button>
              </>
            )}
            <ModeToggle mode={mode} onChange={setMode} disabled={loading} />
          </div>
        </div>
      </header>

      {/* Main Scrollable Workspace */}
      <main className="bg-doc-grid flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl px-4 py-8 sm:px-6">
          {/* Hero Header */}
          <div className="flex flex-col items-center text-center">
            <div className="mb-3.5 inline-flex items-center gap-2 rounded-full border border-emerald-200 bg-emerald-50/90 px-3.5 py-1 text-xs font-medium text-emerald-700 shadow-sm shadow-emerald-900/5">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
              4 Docs Indexed · Hybrid RRF Ready
            </div>

            <h2 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
              Ask your technical docs
            </h2>
            <p className="mt-2 max-w-lg text-sm leading-relaxed text-slate-500">
              Cited answers grounded in your FastAPI &amp; Supabase docs, with
              automatic fallback to general engineering knowledge.
            </p>
          </div>

          {/* 4 Starter Options */}
          <div className="mt-6 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {SAMPLE_QUESTIONS.map((sample) => (
              <button
                key={sample.text}
                type="button"
                disabled={loading}
                onClick={() => askQuestion(sample.text)}
                className="card-elevated group flex flex-col items-start rounded-xl p-3.5 text-left transition-all duration-150 hover:-translate-y-0.5 hover:border-emerald-300 hover:shadow-md disabled:opacity-50"
              >
                <span className="mb-1 font-mono text-[10px] font-semibold uppercase tracking-wider text-emerald-600">
                  {sample.tag}
                </span>
                <span className="text-[12.5px] font-medium leading-relaxed text-slate-700 group-hover:text-slate-950">
                  {sample.text}
                </span>
              </button>
            ))}
          </div>

          {/* Question Input — Fixed directly below the 4 options */}
          <form onSubmit={handleSubmit} className="mt-5">
            <div className="flex items-center gap-2 rounded-2xl border border-slate-300/90 bg-white p-1.5 pl-4 shadow-md shadow-slate-900/[0.04] transition-all focus-within:border-emerald-500 focus-within:ring-4 focus-within:ring-emerald-500/10">
              <input
                type="text"
                value={question}
                autoFocus
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask about FastAPI, Supabase, or any engineering topic..."
                disabled={loading}
                className="flex-1 bg-transparent py-2.5 text-sm text-slate-900 placeholder-slate-400 focus:outline-none disabled:opacity-60"
              />
              <button
                type="submit"
                disabled={loading || !question.trim()}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-slate-900 px-4 py-2.5 text-xs font-semibold text-white shadow-sm transition-all hover:bg-emerald-600 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400"
              >
                <span>{loading ? "Asking..." : "Ask"}</span>
                {!loading && <span aria-hidden="true">→</span>}
              </button>
            </div>
          </form>

          {/* Loading Indicator */}
          {loading && (
            <div className="card-elevated animate-fade-up mt-5 flex items-center gap-3 rounded-xl px-4 py-3 text-xs font-medium text-slate-600">
              <span className="relative flex h-2.5 w-2.5">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-emerald-500" />
              </span>
              <span>
                Retrieving top-5 chunks ({mode === "hybrid" ? "Hybrid RRF" : "Vector Only"})
                and generating answer...
              </span>
            </div>
          )}

          {/* Error Banner */}
          {error && (
            <div className="animate-fade-up mt-5 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-700 shadow-sm">
              <strong className="font-semibold">Error:</strong> {error}
            </div>
          )}

          {/* Answers Feed — appears directly underneath the input box */}
          {messages.length > 0 && (
            <div className="mt-7 space-y-7 pb-8">
              {messages.map((entry) => (
                <AnswerCard key={entry.id} entry={entry} />
              ))}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
