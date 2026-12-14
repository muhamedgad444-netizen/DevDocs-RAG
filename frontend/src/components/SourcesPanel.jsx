import React, { useEffect, useRef } from "react";

export default function SourcesPanel({
  chunks,
  mode,
  isOpen,
  onToggle,
  highlightedKey,
}) {
  const chunkRefs = useRef({});

  useEffect(() => {
    if (isOpen && highlightedKey && chunkRefs.current[highlightedKey]) {
      chunkRefs.current[highlightedKey].scrollIntoView({
        behavior: "smooth",
        block: "nearest",
      });
    }
  }, [isOpen, highlightedKey]);

  if (!chunks || chunks.length === 0) {
    return null;
  }

  return (
    <div className="mt-5 overflow-hidden rounded-xl border border-slate-200/90 bg-slate-50/70">
      <button
        type="button"
        onClick={onToggle}
        className="flex w-full items-center justify-between px-4 py-2.5 text-left text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100/80 hover:text-slate-950"
      >
        <span className="flex items-center gap-2">
          <span className="inline-block h-1.5 w-1.5 rounded-full bg-emerald-500" />
          <span>Retrieved Sources &amp; Scores</span>
          <span className="rounded-full bg-white px-2 py-0.5 font-mono text-[10px] font-medium text-slate-600 ring-1 ring-slate-200">
            {chunks.length}
          </span>
        </span>
        <span className="font-mono text-[11px] text-slate-400">
          {isOpen ? "Hide ▲" : "Inspect ▼"}
        </span>
      </button>

      {isOpen && (
        <div className="divide-y divide-slate-200/80 border-t border-slate-200/80 bg-white">
          {chunks.map((chunk, index) => {
            const key = `${chunk.source_file}::${chunk.section_title}`.toLowerCase();
            const isHighlighted = highlightedKey === key;
            const simPct = Math.max(0, Math.min(100, chunk.similarity * 100));

            return (
              <div
                key={chunk.id ?? `${key}-${index}`}
                ref={(el) => {
                  chunkRefs.current[key] = el;
                }}
                className={`p-4 transition-colors ${
                  isHighlighted
                    ? "bg-emerald-50/70 ring-1 ring-inset ring-emerald-300"
                    : "hover:bg-slate-50/70"
                }`}
              >
                <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5 text-xs">
                    <span className="rounded-md bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-medium text-slate-500">
                      #{index + 1}
                    </span>
                    <span className="font-mono font-semibold text-emerald-700">
                      {chunk.source_file}
                    </span>
                    <span className="text-slate-300">/</span>
                    <span className="font-medium text-slate-800">{chunk.section_title}</span>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                    <span className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-slate-700">
                      <span>sim {simPct.toFixed(1)}%</span>
                      <span className="h-1.5 w-10 overflow-hidden rounded-full bg-slate-200">
                        <span
                          className="block h-full rounded-full bg-emerald-500"
                          style={{ width: `${simPct}%` }}
                        />
                      </span>
                    </span>
                    {mode === "hybrid" && (
                      <span className="rounded-md border border-indigo-200/80 bg-indigo-50 px-2 py-0.5 text-indigo-700">
                        rrf {chunk.rrf_score.toFixed(4)}
                      </span>
                    )}
                    {chunk.keyword_score > 0 && (
                      <span className="rounded-md border border-amber-200/80 bg-amber-50 px-2 py-0.5 text-amber-700">
                        fts {chunk.keyword_score.toFixed(3)}
                      </span>
                    )}
                  </div>
                </div>

                <pre className="max-h-52 overflow-x-auto whitespace-pre-wrap rounded-lg border border-slate-200/80 bg-slate-50/90 p-3.5 text-xs leading-relaxed text-slate-700">
                  {chunk.content}
                </pre>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
