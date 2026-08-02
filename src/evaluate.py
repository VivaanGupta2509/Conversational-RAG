"""
Evaluation harness.

Retrieval metrics (computed for free, no API needed):
    - Recall@k: was at least one relevant doc in the top-k?
    - Precision@k: what fraction of the top-k are relevant?
    - MRR: reciprocal rank of the first relevant doc (0 if none in top-k).

Answer quality metric (computed for free, no API needed):
    - Keyword coverage: fraction of a small hand-picked keyword/fact list
      that appears (case-insensitive substring match) in the generated
      answer. Coarse proxy for faithfulness/completeness - see README
      "Evaluation methodology & limitations".

We run all three pipeline modes (basic / rewrite / extended) over the same
eval set and report two pairwise deltas, each isolating one variable:

    rewrite  - basic     -> effect of query rewriting alone
               (both use BasicRetriever/TF-IDF; only the query differs)

    extended - rewrite    -> effect of the hybrid BM25+embeddings retriever
               (and, optionally, reranking), on top of rewriting
               (both rewrite the query the same way; only the retriever
               differs)

This is the whole point of splitting the pipeline into three modes instead
of one bundled "improved" mode: each delta is attributable to exactly one
change.
"""
import json
from pathlib import Path
from typing import Dict, List

from .corpus import load_corpus
from .pipeline import VALID_MODES, ConversationalRAG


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


def run_evaluation(eval_set: List[dict] = None, k: int = 3, modes=VALID_MODES) -> Dict:
    docs = load_corpus()
    eval_set = eval_set or _load_eval_set()

    results = {mode: [] for mode in modes}

    for mode in modes:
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

    deltas = {}
    if "basic" in summary and "rewrite" in summary:
        deltas["rewrite_vs_basic (effect of query rewriting alone)"] = {
            metric: summary["rewrite"][metric] - summary["basic"][metric]
            for metric in ("recall_at_k", "precision_at_k", "mrr", "keyword_coverage")
        }
    if "rewrite" in summary and "extended" in summary:
        deltas["extended_vs_rewrite (effect of hybrid BM25+embeddings [+rerank] alone)"] = {
            metric: summary["extended"][metric] - summary["rewrite"][metric]
            for metric in ("recall_at_k", "precision_at_k", "mrr", "keyword_coverage")
        }

    return {
        "summary": summary,
        "deltas": deltas,
        "details": results,
        "generator": ConversationalRAG(docs=docs, mode="basic").generator.name,
    }


def render_markdown_report(eval_output: Dict) -> str:
    summary = eval_output["summary"]
    modes = list(summary.keys())
    lines = ["# Evaluation Report", ""]
    lines.append(f"Generator used: `{eval_output['generator']}`")
    lines.append("")
    lines.append("## Summary (averaged across all turns in all conversations)")
    lines.append("")
    header = "| Metric | " + " | ".join(modes) + " |"
    sep = "|---|" + "---|" * len(modes)
    lines.append(header)
    lines.append(sep)
    for metric in ("recall_at_k", "precision_at_k", "mrr", "keyword_coverage"):
        row = f"| {metric} | " + " | ".join(f"{summary[m][metric]:.3f}" for m in modes) + " |"
        lines.append(row)
    lines.append("")

    lines.append("## Isolated deltas (this is the actual ablation)")
    lines.append("")
    for label, delta in eval_output["deltas"].items():
        lines.append(f"**{label}**")
        lines.append("")
        for metric, value in delta.items():
            sign = "+" if value >= 0 else ""
            lines.append(f"- {metric}: {sign}{value:.3f}")
        lines.append("")

    for mode in modes:
        lines.append(f"## Per-turn detail ({mode} mode)")
        lines.append("")
        lines.append("| Conversation | Query | Rewritten query | Retrieved | Relevant | Recall@k |")
        lines.append("|---|---|---|---|---|---|")
        for row in eval_output["details"][mode]:
            lines.append(
                f"| {row['conversation_id']} | {row['query']} | {row['rewritten_query']} | "
                f"{', '.join(row['retrieved_ids'])} | {', '.join(row['relevant_ids'])} | {row['recall_at_k']:.0f} |"
            )
        lines.append("")

    return "\n".join(lines)
