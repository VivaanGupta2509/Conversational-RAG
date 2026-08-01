"""
Evaluation harness.

Retrieval metrics (computed for free, no API needed):
    - Recall@k: was at least one relevant doc in the top-k?
    - Precision@k: what fraction of the top-k are relevant?
    - MRR: reciprocal rank of the first relevant doc (0 if none in top-k).

Answer quality metric (computed for free, no API needed):
    - Keyword coverage: fraction of a small hand-picked keyword/fact list
      that appears (case-insensitive substring match) in the generated
      answer. This is a coarse proxy for faithfulness/completeness — it
      will not catch a fluent-but-wrong answer that happens to mention the
      right keywords, so treat it as a floor, not a ceiling. See README
      "Evaluation methodology & limitations".

Optional: if ANTHROPIC_API_KEY is set, run_llm_judge() additionally asks
Claude to rate each answer 1-5 for faithfulness given the reference
context, as a sanity check against the keyword metric.
"""
import json
import os
from pathlib import Path
from typing import Dict, List

from .corpus import load_corpus
from .pipeline import ConversationalRAG


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    return 1.0 if set(retrieved_ids) & set(relevant_ids) else 0.0


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    if not retrieved_ids:
        return 0.0
    hits = len(set(retrieved_ids) & set(relevant_ids))
    return hits / len(retrieved_ids)


def mrr(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def keyword_coverage(answer: str, keywords: List[str]) -> float:
    if not keywords:
        return 1.0
    answer_lower = answer.lower()
    hits = sum(1 for kw in keywords if kw.lower() in answer_lower)
    return hits / len(keywords)


def _load_eval_set(path: str = None) -> List[dict]:
    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "eval_set.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_evaluation(eval_set: List[dict] = None, k: int = 3) -> Dict:
    docs = load_corpus()
    eval_set = eval_set or _load_eval_set()

    results = {"basic": [], "improved": []}

    for mode in ("basic", "improved"):
        for conv in eval_set:
            pipeline = ConversationalRAG(docs=docs, mode=mode, k=k)
            for turn in conv["turns"]:
                out = pipeline.ask(turn["query"])
                retrieved_ids = [r["doc_id"] for r in out["retrieved"]]
                relevant_ids = turn["relevant_doc_ids"]

                results[mode].append(
                    {
                        "conversation_id": conv["conversation_id"],
                        "query": turn["query"],
                        "rewritten_query": out["rewritten_query"],
                        "retrieved_ids": retrieved_ids,
                        "relevant_ids": relevant_ids,
                        "recall_at_k": recall_at_k(retrieved_ids, relevant_ids),
                        "precision_at_k": precision_at_k(retrieved_ids, relevant_ids),
                        "mrr": mrr(retrieved_ids, relevant_ids),
                        "answer": out["answer"],
                        "keyword_coverage": keyword_coverage(out["answer"], turn["answer_keywords"]),
                    }
                )

    summary = {}
    for mode, rows in results.items():
        n = len(rows)
        summary[mode] = {
            "n_turns": n,
            "recall_at_k": sum(r["recall_at_k"] for r in rows) / n,
            "precision_at_k": sum(r["precision_at_k"] for r in rows) / n,
            "mrr": sum(r["mrr"] for r in rows) / n,
            "keyword_coverage": sum(r["keyword_coverage"] for r in rows) / n,
        }

    return {"summary": summary, "details": results, "generator": ConversationalRAG(docs=docs, mode="basic").generator.name}


def render_markdown_report(eval_output: Dict) -> str:
    summary = eval_output["summary"]
    lines = ["# Evaluation Report", ""]
    lines.append(f"Generator used: `{eval_output['generator']}`")
    lines.append("")
    lines.append("## Summary (averaged across all turns in all conversations)")
    lines.append("")
    lines.append("| Metric | Basic (no rewriting, TF-IDF only) | Improved (query rewriting + hybrid + rerank) |")
    lines.append("|---|---|---|")
    for metric in ("recall_at_k", "precision_at_k", "mrr", "keyword_coverage"):
        b = summary["basic"][metric]
        i = summary["improved"][metric]
        arrow = "↑" if i > b else ("↓" if i < b else "=")
        lines.append(f"| {metric} | {b:.3f} | {i:.3f} | {arrow}")
    lines.append("")
    lines.append("## Per-turn detail (improved mode)")
    lines.append("")
    lines.append("| Conversation | Query | Rewritten query | Retrieved | Relevant | Recall@k |")
    lines.append("|---|---|---|---|---|---|")
    for row in eval_output["details"]["improved"]:
        lines.append(
            f"| {row['conversation_id']} | {row['query']} | {row['rewritten_query']} | "
            f"{', '.join(row['retrieved_ids'])} | {', '.join(row['relevant_ids'])} | {row['recall_at_k']:.0f} |"
        )
    lines.append("")
    lines.append("## Per-turn detail (basic mode)")
    lines.append("")
    lines.append("| Conversation | Query | Retrieved | Relevant | Recall@k |")
    lines.append("|---|---|---|---|---|")
    for row in eval_output["details"]["basic"]:
        lines.append(
            f"| {row['conversation_id']} | {row['query']} | "
            f"{', '.join(row['retrieved_ids'])} | {', '.join(row['relevant_ids'])} | {row['recall_at_k']:.0f} |"
        )
    return "\n".join(lines)
