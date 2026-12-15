import React, { useState } from "react";
import SourcesPanel from "./SourcesPanel.jsx";

// Matches inline citations in the form `[source_file — section_title]`
const CITATION_SPLIT_RE = /(\[[^\[\]]+?\s+[—–-]\s+[^\[\]]+?\])/g;
const CITATION_PARSE_RE = /^\[([^\[\]]+?)\s+[—–-]\s+([^\[\]]+?)\]$/;

function SourceBadge({ sourceType }) {
  if (sourceType === "docs") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold tracking-tight text-emerald-700">
        <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
        Grounded in Docs
      </span>
    );
  }

  if (sourceType === "general") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold tracking-tight text-amber-700">
        <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
        General Knowledge · Not in Docs
      </span>
    );
  }

  return (
    <span className="inline-flex items-center rounded-full border border-slate-200 bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-600">
      Assistant
    </span>
  );
}

function CodeBlock({ language, code }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Ignore clipboard errors in restricted contexts
    }
  };

  return (
    <div className="my-2 overflow-hidden rounded-xl border border-slate-800/90 bg-slate-900 shadow-sm">
      <div className="flex items-center justify-between border-b border-slate-800 bg-slate-950/70 px-3.5 py-2">
        <span className="font-mono text-[11px] font-medium uppercase tracking-wider text-slate-400">
          {language || "code"}
        </span>
        <button
          type="button"
          onClick={handleCopy}
          className="rounded-md px-2 py-0.5 font-mono text-[11px] text-slate-400 transition-colors hover:bg-slate-800 hover:text-slate-100"
        >
          {copied ? "Copied ✓" : "Copy"}
        </button>
      </div>
      <pre className="overflow-x-auto p-4 text-[12.5px] leading-relaxed text-slate-100">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function renderInlineCode(str, keyPrefix) {
  const parts = str.split(/(`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={`${keyPrefix}-code-${idx}`}
          className="rounded-md border border-slate-200/90 bg-slate-100/90 px-1.5 py-0.5 text-[12px] font-medium text-slate-800"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return part;
  });
}

function renderInlineFormatting(text, keyPrefix) {
  const tokens = text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  return tokens.map((token, idx) => {
    if (token.startsWith("`") && token.endsWith("`") && token.length > 2) {
      return (
        <React.Fragment key={`${keyPrefix}-c-${idx}`}>
          {renderInlineCode(token, `${keyPrefix}-c-${idx}`)}
        </React.Fragment>
      );
    }
    if (token.startsWith("**") && token.endsWith("**") && token.length > 4) {
      return (
        <strong key={`${keyPrefix}-b-${idx}`} className="font-semibold text-slate-950">
          {renderInlineCode(token.slice(2, -2), `${keyPrefix}-b-${idx}`)}
        </strong>
      );
    }
    return token;
  });
}

function renderTextWithCitations(text, onCitationClick, allowCitations) {
  if (!allowCitations) {
    return renderInlineFormatting(text, "plain");
  }

  const segments = text.split(CITATION_SPLIT_RE);

  return segments.map((segment, idx) => {
    const match = segment.match(CITATION_PARSE_RE);
    if (match) {
      const sourceFile = match[1].trim();
      const sectionTitle = match[2].trim();
      return (
        <button
          key={`cit-${idx}`}
          type="button"
          onClick={() => onCitationClick(sourceFile, sectionTitle)}
          title={`Inspect source: ${sourceFile} — ${sectionTitle}`}
          className="mx-0.5 inline-flex items-center gap-1 rounded-md border border-emerald-200 bg-emerald-50/90 px-1.5 py-0.5 align-baseline font-mono text-[11px] font-medium text-emerald-700 transition-all hover:border-emerald-400 hover:bg-emerald-100"
        >
          <span>{sourceFile}</span>
          <span className="text-emerald-400">·</span>
          <span className="max-w-[200px] truncate">{sectionTitle}</span>
        </button>
      );
    }

    return (
      <React.Fragment key={`txt-${idx}`}>
        {renderInlineFormatting(segment, `seg-${idx}`)}
      </React.Fragment>
    );
  });
}

function AnswerBody({ answer, onCitationClick, allowCitations }) {
  const blocks = answer.split(/(```[\s\S]*?```)/g);

  return (
    <div className="space-y-3.5 text-[14.5px] leading-7 text-slate-700">
      {blocks.map((block, idx) => {
        if (block.startsWith("```") && block.endsWith("```")) {
          const lines = block.slice(3, -3).split("\n");
          const firstLine = lines[0]?.trim() || "";
          const hasLang = /^[a-zA-Z0-9_+-]+$/.test(firstLine);
          const code = (hasLang ? lines.slice(1) : lines).join("\n").trim();

          return (
            <CodeBlock
              key={`code-${idx}`}
              language={hasLang ? firstLine : ""}
              code={code}
            />
          );
        }

        const paragraphs = block
          .split(/\n{2,}/)
          .map((p) => p.trim())
          .filter(Boolean);

        return paragraphs.map((paragraph, pIdx) => {
          const lines = paragraph.split("\n");
          const isBulletList = lines.every((l) => /^\s*[-*]\s+/.test(l));

          if (isBulletList) {
            return (
              <ul key={`ul-${idx}-${pIdx}`} className="space-y-2 pl-1">
                {lines.map((line, lIdx) => (
                  <li key={`li-${lIdx}`} className="flex items-start gap-2.5">
                    <span className="mt-2.5 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-500/70" />
                    <span className="flex-1">
                      {renderTextWithCitations(
                        line.replace(/^\s*[-*]\s+/, ""),
                        onCitationClick,
                        allowCitations
                      )}
                    </span>
                  </li>
                ))}
              </ul>
            );
          }

          return (
            <p key={`p-${idx}-${pIdx}`} className="whitespace-pre-line">
              {renderTextWithCitations(paragraph, onCitationClick, allowCitations)}
            </p>
          );
        });
      })}
    </div>
  );
}

export default function AnswerCard({ entry }) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [highlightedKey, setHighlightedKey] = useState(null);

  const sourceType = entry.source_type || (entry.retrieved_chunks?.length ? "docs" : "general");

  const handleCitationClick = (sourceFile, sectionTitle) => {
    const key = `${sourceFile}::${sectionTitle}`.toLowerCase();
    setHighlightedKey(key);
    setSourcesOpen(true);
  };

  return (
    <article className="animate-fade-up space-y-3.5">
      {/* User Question */}
      <div className="flex justify-end">
        <div className="max-w-2xl rounded-2xl rounded-br-sm bg-slate-900 px-4 py-2.5 text-sm font-medium leading-relaxed text-white shadow-sm">
          {entry.question}
        </div>
      </div>

      {/* Assistant Response Card */}
      <div className="card-elevated rounded-2xl p-5 sm:p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div className="flex flex-wrap items-center gap-2">
            <SourceBadge sourceType={sourceType} />
            {sourceType === "docs" && (
              <span className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wide text-slate-500">
                {entry.mode === "hybrid" ? "Hybrid RRF" : "Vector Only"}
              </span>
            )}
          </div>
          <span className="font-mono text-[11px] text-slate-400">
            {entry.latency_ms} ms
          </span>
        </div>

        {entry.standalone_question &&
          entry.standalone_question.trim().toLowerCase() !== entry.question.trim().toLowerCase() && (
            <div className="mb-3.5 flex items-center gap-1.5 rounded-lg border border-slate-200/80 bg-slate-50/80 px-2.5 py-1.5 font-mono text-[11px] text-slate-500">
              <span className="shrink-0 font-semibold text-slate-600">Memory query:</span>
              <span className="truncate" title={entry.standalone_question}>
                {entry.standalone_question}
              </span>
            </div>
          )}

        <AnswerBody
          answer={entry.answer}
          onCitationClick={handleCitationClick}
          allowCitations={sourceType === "docs"}
        />

        {/* Quick Citation Chips */}
        {sourceType === "docs" && entry.citations && entry.citations.length > 0 && (
          <div className="mt-5 flex flex-wrap items-center gap-1.5 border-t border-slate-100 pt-3.5">
            <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Sources:
            </span>
            {entry.citations.map((cit, idx) => (
              <button
                key={`${cit.label}-${idx}`}
                type="button"
                onClick={() => handleCitationClick(cit.source_file, cit.section_title)}
                className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 font-mono text-[11px] text-slate-600 transition-all hover:border-emerald-300 hover:bg-emerald-50 hover:text-emerald-700"
              >
                {cit.source_file} — {cit.section_title}
              </button>
            ))}
          </div>
        )}

        <SourcesPanel
          chunks={entry.retrieved_chunks}
          mode={entry.mode}
          isOpen={sourcesOpen}
          onToggle={() => setSourcesOpen((prev) => !prev)}
          highlightedKey={highlightedKey}
        />
      </div>
    </article>
  );
}
