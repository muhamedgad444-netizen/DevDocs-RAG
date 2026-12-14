"""
DevDocs RAG — Automated Retrieval Evaluation (`eval.py`)
========================================================
Runs all 20 developer questions in `eval_dataset.json` against both `vector`
and `hybrid` retrieval modes and prints a comparison table of:
  - Recall@5 (fraction of questions where the expected `source_file` AND
    `section_title` appear in the top-5 retrieved chunks)
  - Average retrieval latency (ms)

Why evaluate retrieval separately from generation?
If the right chunk isn't in the top-5, no prompt engineering can save the
answer. Measuring Recall@5 isolates retrieval quality so you can tune chunking,
RRF weights, or embedding models scientifically.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

from rag import retrieve_chunks

DATASET_PATH = Path(__file__).parent / "eval_dataset.json"
TOP_K = 5


def is_hit(
    chunks: list[dict],
    expected_source_file: str,
    expected_section_title: str,
) -> bool:
    """Return True if the expected `(source_file, section_title)` is in top-k."""
    target = (expected_source_file.strip().lower(), expected_section_title.strip().lower())
    for chunk in chunks:
        candidate = (
            chunk["source_file"].strip().lower(),
            chunk["section_title"].strip().lower(),
        )
        if candidate == target:
            return True
    return False


def evaluate_mode(
    dataset: list[dict],
    mode: Literal["vector", "hybrid"],
) -> dict:
    """Run all questions in `dataset` for one retrieval mode."""
    hits = 0
    latencies_ms: list[float] = []
    misses: list[dict] = []

    for item in dataset:
        start = time.perf_counter()
        # Disable similarity thresholding during Recall@5 eval so we measure
        # pure top-5 ranking quality.
        chunks = retrieve_chunks(
            question=item["question"],
            mode=mode,
            top_k=TOP_K,
            min_similarity=None,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(elapsed_ms)

        if is_hit(chunks, item["expected_source_file"], item["expected_section_title"]):
            hits += 1
        else:
            misses.append(
                {
                    "question": item["question"],
                    "expected": f"{item['expected_source_file']} — {item['expected_section_title']}",
                    "got_top1": (
                        f"{chunks[0]['source_file']} — {chunks[0]['section_title']}"
                        if chunks
                        else "None"
                    ),
                }
            )

    total = len(dataset)
    recall_at_5 = (hits / total) * 100 if total else 0.0
    avg_latency_ms = sum(latencies_ms) / total if total else 0.0

    return {
        "mode": mode,
        "hits": hits,
        "total": total,
        "recall_at_5": recall_at_5,
        "avg_latency_ms": avg_latency_ms,
        "misses": misses,
    }


def print_summary_table(results: list[dict]) -> None:
    """Print a clean Markdown-ready benchmark table to stdout."""
    print("\n=== DevDocs RAG Retrieval Benchmark (Top-5) ===\n")
    header = f"| {'Mode':<10} | {'Hits':<7} | {'Recall@5':<10} | {'Avg Latency (ms)':<16} |"
    divider = f"| {'-' * 10} | {'-' * 7} | {'-' * 10} | {'-' * 16} |"
    print(header)
    print(divider)
    for res in results:
        hits_str = f"{res['hits']}/{res['total']}"
        recall_str = f"{res['recall_at_5']:.1f}%"
        latency_str = f"{res['avg_latency_ms']:.1f} ms"
        print(f"| {res['mode']:<10} | {hits_str:<7} | {recall_str:<10} | {latency_str:<16} |")

    for res in results:
        if res["misses"]:
            print(f"\nMisses in `{res['mode']}` mode ({len(res['misses'])}):")
            for miss in res["misses"]:
                print(f"  - Q: {miss['question']}")
                print(f"    Expected: {miss['expected']}")
                print(f"    Top-1 got: {miss['got_top1']}")


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(dataset)} evaluation questions from {DATASET_PATH.name}.")

    results = []
    for mode in ("vector", "hybrid"):
        print(f"Running evaluation in '{mode}' mode...")
        results.append(evaluate_mode(dataset, mode))

    print_summary_table(results)


if __name__ == "__main__":
    main()
