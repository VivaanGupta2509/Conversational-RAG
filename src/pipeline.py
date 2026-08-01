"""
ConversationalRAG ties retrieval + (optional) query rewriting + generation
together and tracks multi-turn history.

Two configurations are used throughout this project:

    ConversationalRAG(docs, mode="basic")
        BasicRetriever, no query rewriting (raw last-turn query only),
        ExtractiveGenerator/LLMGenerator.

    ConversationalRAG(docs, mode="improved")
        Rewriter resolves the query against history first, then
        HybridRerankRetriever runs on the *rewritten* query.

Both modes share the same generator so that answer-quality differences are
attributable to retrieval quality, not generation.
"""
from typing import List

from .corpus import Document, load_corpus
from .generator import get_generator
from .retrieval import BasicRetriever, HybridRerankRetriever, RetrievalResult
from .rewriter import get_rewriter


class ConversationalRAG:
    def __init__(self, docs: List[Document] = None, mode: str = "improved", k: int = 3):
        self.docs = docs or load_corpus()
        self.docs_by_id = {d.id: d for d in self.docs}
        self.mode = mode
        self.k = k
        self.history: List[dict] = []

        if mode == "basic":
            self.retriever = BasicRetriever(self.docs)
            self.rewriter = None
        elif mode == "improved":
            self.retriever = HybridRerankRetriever(self.docs)
            self.rewriter = get_rewriter()
        else:
            raise ValueError(f"Unknown mode: {mode}")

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
