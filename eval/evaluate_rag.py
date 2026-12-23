"""Lightweight evaluation harness for the local Insurellm RAG pipeline.

Metrics computed from real pipeline outputs (requires ingested ChromaDB + Ollama):
  - Retrieval Hit@K: whether expected_source appears in the top-K retrieved chunks
  - Retrieval MRR:   mean reciprocal rank of the expected_source across in-scope cases
  - Fact Recall:     fraction of expected_keywords found (case-insensitive) in answers
  - Abstention Rate: fraction of out-of-scope cases answered with the refusal phrase

Use --dry-run to validate the evaluation dataset without calling Ollama or ChromaDB.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES_PATH = Path(__file__).resolve().parent / "test_cases.jsonl"
ABSTENTION_MARKER = "i don't know based on the provided knowledge"


def load_test_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    required_keys = {"id", "category", "question", "expected_source", "expected_keywords", "expect_abstention"}

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            missing = required_keys - record.keys()
            if missing:
                raise ValueError(f"{path}:{line_no} missing keys: {sorted(missing)}")
            if not isinstance(record["expected_keywords"], list):
                raise ValueError(f"{path}:{line_no} expected_keywords must be a list")
            cases.append(record)

    if not cases:
        raise ValueError(f"No test cases found in {path}")
    return cases


def source_rank(chunks: list[Any], expected_source: str) -> int | None:
    target = expected_source.lower()
    for index, chunk in enumerate(chunks, start=1):
        source = str(chunk.metadata.get("source", "")).lower()
        if Path(source).name == target or target in source:
            return index
    return None


def keyword_recall(text: str, keywords: list[str]) -> float | None:
    if not keywords:
        return None
    lowered = text.lower()
    hits = sum(1 for kw in keywords if kw.lower() in lowered)
    return hits / len(keywords)


def is_abstention(answer: str) -> bool:
    lowered = answer.lower()
    return (
        ABSTENTION_MARKER in lowered
        or "cannot be determined from the provided context" in lowered
        or "not mentioned in the provided" in lowered
    )


def evaluate(cases: list[dict[str, Any]], retrieval_only: bool) -> dict[str, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    # Import lazily so --dry-run works without Ollama/ChromaDB installed.
    from pro_implementation.answer import answer_question, fetch_context  # noqa: WPS433

    results: list[dict[str, Any]] = []
    retrieval_hits = 0
    mrr_total = 0.0
    in_scope_count = 0
    fact_recalls: list[float] = []
    abstention_hits = 0
    oos_count = 0

    for case in cases:
        start = time.perf_counter()
        if retrieval_only:
            chunks = fetch_context(case["question"])
            answer = None
        else:
            answer, chunks = answer_question(case["question"], [])
        elapsed_s = round(time.perf_counter() - start, 2)

        row: dict[str, Any] = {
            "id": case["id"],
            "category": case["category"],
            "latency_s": elapsed_s,
            "retrieved_sources": [Path(str(c.metadata.get("source", ""))).name for c in chunks],
        }

        if case["expected_source"]:
            in_scope_count += 1
            rank = source_rank(chunks, case["expected_source"])
            hit = rank is not None
            if hit:
                retrieval_hits += 1
                mrr_total += 1.0 / rank
            row["expected_source"] = case["expected_source"]
            row["source_rank"] = rank
            row["retrieval_hit"] = hit

        if answer is not None:
            row["answer"] = answer
            if case["expect_abstention"]:
                oos_count += 1
                abstained = is_abstention(answer)
                if abstained:
                    abstention_hits += 1
                row["abstained"] = abstained
            else:
                recall = keyword_recall(answer, case["expected_keywords"])
                if recall is not None:
                    fact_recalls.append(recall)
                row["fact_recall"] = round(recall, 3) if recall is not None else None

        results.append(row)

    summary: dict[str, Any] = {
        "total_cases": len(cases),
        "mode": "retrieval_only" if retrieval_only else "end_to_end",
        "retrieval_hit_rate": round(retrieval_hits / in_scope_count, 3) if in_scope_count else None,
        "retrieval_mrr": round(mrr_total / in_scope_count, 3) if in_scope_count else None,
        "avg_fact_recall": round(sum(fact_recalls) / len(fact_recalls), 3) if fact_recalls else None,
        "abstention_rate": round(abstention_hits / oos_count, 3) if oos_count else None,
    }
    return {"summary": summary, "results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the local Insurellm RAG pipeline.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH, help="Path to JSONL test cases.")
    parser.add_argument("--retrieval-only", action="store_true", help="Evaluate retrieval metrics only.")
    parser.add_argument("--dry-run", action="store_true", help="Validate test cases without calling Ollama/ChromaDB.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save JSON report.")
    args = parser.parse_args()

    cases = load_test_cases(args.cases)
    if args.dry_run:
        in_scope = sum(1 for c in cases if not c["expect_abstention"])
        oos = sum(1 for c in cases if c["expect_abstention"])
        print(f"Validated {len(cases)} test cases ({in_scope} in-scope, {oos} abstention) from {args.cases}")
        return 0

    report = evaluate(cases, retrieval_only=args.retrieval_only)
    print(json.dumps(report["summary"], indent=2))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved detailed report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
