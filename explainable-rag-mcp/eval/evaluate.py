"""Evaluate retrieval metrics and compare end-to-end provider latency."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from config import PROJECT_ROOT, Settings
from src.rag_agent import RAGAgent


def evaluate_provider(provider: str, cases: Sequence[dict[str, Any]], k: int) -> dict[str, Any]:
    """Run all cases with one provider and aggregate precision, recall, and latency."""
    settings = replace(
        Settings.from_env(provider),
        audit_path=PROJECT_ROOT / ".cache" / f"eval-{provider}-audit.jsonl",
    )
    agent = RAGAgent(settings)
    precisions: list[float] = []
    recalls: list[float] = []
    latencies: list[float] = []
    provider_errors = 0
    for case in cases:
        start = time.perf_counter()
        result = agent.retrieve_and_explain(case["query"], k)
        latencies.append((time.perf_counter() - start) * 1_000)
        retrieved = {source["chunk_id"] for source in result["sources"]}
        expected = set(case["expected_relevant_chunk_ids"])
        hits = len(retrieved & expected)
        precisions.append(hits / k)
        recalls.append(hits / len(expected) if expected else 1.0)
        answer = result["answer"].lower()
        if "unavailable" in answer or "not running" in answer or "error" in answer:
            provider_errors += 1
    return {
        "provider": provider,
        "precision": statistics.fmean(precisions),
        "recall": statistics.fmean(recalls),
        "latency_ms": statistics.fmean(latencies),
        "provider_errors": provider_errors,
    }


def print_report(rows: Sequence[dict[str, Any]], k: int) -> None:
    """Print a compact Markdown-compatible provider comparison table."""
    print(f"\nProvider comparison (k={k})")
    print("| Provider | Precision@k | Recall@k | Mean latency (ms) | Provider errors |")
    print("|---|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {row['provider']} | {row['precision']:.3f} | {row['recall']:.3f} "
            f"| {row['latency_ms']:.1f} | {row['provider_errors']} |"
        )


def main() -> None:
    """Load evaluation cases, run providers, and print the comparison report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--providers",
        nargs="+",
        choices=("anthropic", "ollama"),
        default=["anthropic", "ollama"],
    )
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument(
        "--queries", type=Path, default=PROJECT_ROOT / "eval" / "test_queries.json"
    )
    args = parser.parse_args()
    cases = json.loads(args.queries.read_text(encoding="utf-8"))
    rows = [evaluate_provider(provider, cases, args.k) for provider in args.providers]
    print_report(rows, args.k)


if __name__ == "__main__":
    main()
