"""
Retrievers.

BasicRetriever
    Single-vector TF-IDF cosine similarity over whatever query string it's
    given. This is the ONLY retriever used by both the "basic" and "rewrite"
    pipeline modes - which is the whole point: those two modes differ only
    in whether the query was rewritten first, so any performance difference
    between them is attributable to query rewriting alone, not to a
    different retrieval algorithm.

HybridRetriever  (the "optional extension")
    A separate, more sophisticated retriever used only by the "extended"
    pipeline mode:
      1. Candidate generation: BM25 (lexical, exact-term-frequency based)
         combined with embedding cosine similarity (semantic - see
         embeddings.py) via a normalized weighted sum. BM25 catches exact
         keyword matches; embeddings can catch matches where the query and
         document express the same idea with different words.
      2. Optional reranking: a cheap lexical-overlap "cross-encoder-style"
         rescoring of the candidate pool (see docstring on _rerank_score).
         This can be toggled off (use_rerank=False) to test hybrid retrieval
         in isolation from reranking.

Both retrievers are independent, swappable components - see src/pipeline.py
for how each pipeline mode wires them up.
"""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None

from .corpus import Document
from .embeddings import get_embedder


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in text.replace("/", " ").split() if t.strip(".,?!:;()\"'")]


@dataclass
class RetrievalResult:
    doc_id: str
    title: str
    score: float


class BasicRetriever:
    """Baseline retriever: TF-IDF cosine similarity over the raw query.

    Used, unmodified, by both 'basic' and 'rewrite' pipeline modes -
    this is what makes the basic-vs-rewrite comparison a clean ablation.
    """

    name = "TF-IDF cosine similarity (baseline retriever)"

    def __init__(self, docs: List[Document]):
        self.docs = docs
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform([d.full_text for d in docs])

    def retrieve(self, query: str, k: int = 3) -> List[RetrievalResult]:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.doc_matrix)[0]
        ranked_idx = np.argsort(-sims)[:k]
        return [
            RetrievalResult(doc_id=self.docs[i].id, title=self.docs[i].title, score=float(sims[i]))
            for i in ranked_idx
        ]


class HybridRetriever:
    """Optional extension: BM25 + embeddings hybrid, with optional reranking.

    Not used by the 'basic' or 'rewrite' modes - only by 'extended'. Kept
    fully separate from BasicRetriever so the basic/rewrite comparison is
    never contaminated by this retriever's behavior.
    """

    name = "hybrid BM25 + embeddings, optional lexical rerank"

    def __init__(self, docs: List[Document], alpha: float = 0.5, use_rerank: bool = True):
        self.docs = docs
        self.alpha = alpha  # weight on BM25 vs embeddings in the hybrid score
        self.use_rerank = use_rerank

        self.tokenized_docs = [_tokenize(d.full_text) for d in docs]
        if BM25Okapi is None:
            raise ImportError("rank_bm25 is required for HybridRetriever. pip install rank_bm25")
        self.bm25 = BM25Okapi(self.tokenized_docs)

        self.embedder = get_embedder(docs)
        self.doc_vectors = self.embedder.embed_docs()

    @staticmethod
    def _normalize(scores: np.ndarray) -> np.ndarray:
        lo, hi = scores.min(), scores.max()
        if hi - lo < 1e-9:
            return np.zeros_like(scores)
        return (scores - lo) / (hi - lo)

    def _rerank_score(self, query: str, doc: Document) -> float:
        """Cheap lexical 'cross-encoder-style' rerank signal (token overlap
        + exact-phrase bonus). A real cross-encoder or LLM-as-reranker call
        could be substituted here without changing the retrieve() interface.
        """
        q_tokens = set(_tokenize(query))
        d_tokens = set(_tokenize(doc.full_text))
        if not q_tokens:
            return 0.0
        overlap = len(q_tokens & d_tokens) / len(q_tokens)

        phrase_bonus = 0.0
        q_words = _tokenize(query)
        doc_text_lower = doc.full_text.lower()
        for i in range(len(q_words) - 1):
            bigram = " ".join(q_words[i : i + 2])
            if len(bigram) > 5 and bigram in doc_text_lower:
                phrase_bonus = 0.3
                break
        return overlap + phrase_bonus

    def retrieve(self, query: str, k: int = 3, candidate_k: int = 8) -> List[RetrievalResult]:
        bm25_scores = np.array(self.bm25.get_scores(_tokenize(query)))

        q_vec = self.embedder.embed_query(query).reshape(1, -1)
        embed_sims = cosine_similarity(q_vec, self.doc_vectors)[0]

        hybrid = self.alpha * self._normalize(bm25_scores) + (1 - self.alpha) * self._normalize(embed_sims)

        if not self.use_rerank:
            ranked_idx = np.argsort(-hybrid)[:k]
            return [
                RetrievalResult(doc_id=self.docs[i].id, title=self.docs[i].title, score=float(hybrid[i]))
                for i in ranked_idx
            ]

        candidate_idx = np.argsort(-hybrid)[:candidate_k]
        reranked: List[Tuple[int, float]] = []
        for i in candidate_idx:
            rerank_signal = self._rerank_score(query, self.docs[i])
            final_score = 0.5 * hybrid[i] + 0.5 * rerank_signal
            reranked.append((i, final_score))
        reranked.sort(key=lambda pair: -pair[1])
        top = reranked[:k]
        return [
            RetrievalResult(doc_id=self.docs[i].id, title=self.docs[i].title, score=float(s))
            for i, s in top
        ]
