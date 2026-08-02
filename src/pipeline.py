"""
ConversationalRAG ties retrieval + (optional) query rewriting + generation
together and tracks multi-turn history.

Three modes, forming a deliberate ablation ladder:

    ConversationalRAG(docs, mode="basic")
        Query -> TF-IDF (BasicRetriever) -> Answer
        No history awareness at all.

    ConversationalRAG(docs, mode="rewrite")
        Query -> Rewrite -> TF-IDF (BasicRetriever) -> Answer
        Same retriever as "basic". The ONLY difference from "basic" is that
        the query is contextualized against history first. Any metric
        difference between "basic" and "rewrite" is therefore attributable
        to query rewriting alone.

    ConversationalRAG(docs, mode="extended")
        Query -> Rewrite -> Hybrid (BM25 + embeddings) [-> rerank] -> Answer
        The optional extension: swaps the retriever for a more
        sophisticated hybrid+rerank one, on top of rewriting. Comparing
        "rewrite" vs "extended" isolates the effect of the hybrid/rerank
        retriever, independent of rewriting (both modes rewrite the query
        the same way).

All three modes share the same generator, so answer-quality differences
across modes are attributable to retrieval, not generation.
"""
from typing import List

from .corpus import Document, load_corpus
from .generator import get_generator
from .retrieval import BasicRetriever, HybridRetriever, RetrievalResult
from .rewriter import get_rewriter

VALID_MODES = ("basic", "rewrite", "extended")


class ConversationalRAG:
    def __init__(
        self,
        docs: List[Document] = None,
        mode: str = "rewrite",
        k: int = 3,
        extended_use_rerank: bool = True,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode: {mode!r}. Must be one of {VALID_MODES}")

        self.docs = docs or load_corpus()
        self.docs_by_id = {d.id: d for d in self.docs}
        self.mode = mode
        self.k = k
        self.history: List[dict] = []

        if mode == "basic":
            self.retriever = BasicRetriever(self.docs)
            self.rewriter = None
        elif mode == "rewrite":
            self.retriever = BasicRetriever(self.docs)  # same retriever as basic, on purpose
            self.rewriter = get_rewriter()
        else:  # "extended"
            self.retriever = HybridRetriever(self.docs, use_rerank=extended_use_rerank)
            self.rewriter = get_rewriter()

        self.generator = get_generator()

    def reset(self):
        self.history = []

    def ask(self, query: str) -> dict:
        if self.rewriter is not None:
            rewritten = self.rewriter.rewrite(query, self.history)
        else:
            rewritten = query  # basic mode never rewrites

        retrieved: List[RetrievalResult] = self.retriever.retrieve(rewritten, k=self.k)
        answer = self.generator.generate(rewritten, self.docs_by_id, retrieved)

        turn = {
            "query": query,
            "rewritten_query": rewritten,
            "retrieved": [{"doc_id": r.doc_id, "title": r.title, "score": r.score} for r in retrieved],
            "answer": answer,
        }
        self.history.append(turn)
        return turn
