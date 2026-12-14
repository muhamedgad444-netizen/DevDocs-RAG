import React from "react";

const MODES = [
  {
    id: "hybrid",
    label: "Hybrid Search",
    hint: "Vector + Full-Text Search (RRF)",
  },
  {
    id: "vector",
    label: "Vector Only",
    hint: "Cosine Similarity Only",
  },
];

export default function ModeToggle({ mode, onChange, disabled = false }) {
  return (
    <div
      role="group"
      aria-label="Retrieval mode"
      className="inline-flex items-center rounded-xl border border-slate-200/90 bg-slate-100/90 p-1"
    >
      {MODES.map((item) => {
        const active = mode === item.id;
        return (
          <button
            key={item.id}
            type="button"
            disabled={disabled}
            onClick={() => onChange(item.id)}
            title={item.hint}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium tracking-tight transition-all duration-150 ${
              active
                ? "bg-white text-slate-900 shadow-sm ring-1 ring-slate-200/80"
                : "text-slate-500 hover:text-slate-900"
            } disabled:cursor-not-allowed disabled:opacity-50`}
          >
            <span className="inline-flex items-center gap-1.5">
              {active && (
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
              )}
              {item.label}
            </span>
          </button>
        );
      })}
    </div>
  );
}
