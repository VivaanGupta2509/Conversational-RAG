"""
Two retrievers:

BasicRetriever
    Single-vector TF-IDF cosine similarity over the raw (un-rewritten) query.
    This is the "naive" baseline: it has no notion of conversation history,
    so ambiguous follow-up questions ("what about that tier?") retrieve
    whatever happens to share surface vocabulary with the literal query.

HybridRerankRetriever
    1. Candidate generation: TF-IDF cosine + BM25 scores are min-max
       normalized and combined (weighted sum) to pull a candidate pool.
       BM25 helps with exact keyword/term-frequency matches that TF-IDF's
       cosine similarity can under-weight on short queries; TF-IDF captures
       broader distributional similarity. Combining both is a lightweight
       form of hybrid (lexical) retrieval.
    2. Reranking: candidates are rescored with a cheap lexical-overlap
       "cross-encoder-style" signal (token overlap ratio + exact phrase
       bonus) computed directly between the query and each candidate's
       text. This is a stand-in for a real cross-encoder / reranker model,
       which would need a downloaded model or a paid API — the interface
       is written so a real reranker could be dropped in without changing
       callers.

Both retrievers share the same TF-IDF vectorizer fitting logic to keep
comparisons fair (same tokenization, same vocabulary).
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


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in text.replace("/", " ").split() if t.strip(".,?!:;()\"'")]


@dataclass
class RetrievalResult:
    doc_id: str
    title: str
    score: float


class BasicRetriever:
    """Naive baseline: raw query -> TF-IDF cosine similarity. No history awareness."""

    name = "basic (TF-IDF, no query rewriting)"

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


class HybridRerankRetriever:
    """Improvement: hybrid TF-IDF + BM25 candidate generation, then lexical rerank.

    Intended to be called with an already *rewritten* (standalone) query -
    the rewriting step lives in rewriter.py and is applied by the pipeline,
    not here, so this class can be unit tested independently of history.
    """

    name = "improved (hybrid TF-IDF+BM25 + lexical rerank, used with rewritten query)"

    def __init__(self, docs: List[Document], alpha: float = 0.5):
        self.docs = docs
        self.alpha = alpha  # weight on TF-IDF vs BM25 in the hybrid score
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform([d.full_text for d in docs])
        self.tokenized_docs = [_tokenize(d.full_text) for d in docs]
        if BM25Okapi is None:
            raise ImportError("rank_bm25 is required for HybridRerankRetriever. pip install rank_bm25")
        self.bm25 = BM25Okapi(self.tokenized_docs)

    @staticmethod
    def _normalize(scores: np.ndarray) -> np.ndarray:
        lo, hi = scores.min(), scores.max()
        if hi - lo < 1e-9:
            return np.zeros_like(scores)
        return (scores - lo) / (hi - lo)

    def _rerank_score(self, query: str, doc: Document) -> float:
        """Cheap lexical 'cross-encoder-style' rerank signal.

        Combines (a) token overlap ratio between query and doc, and
        (b) a bonus if a >=2-word span of the query appears verbatim in the
        doc text. This is deliberately simple/free (no model download, no
        API key) but demonstrates the reranking *stage* in the pipeline;
        see README for how to swap in a real cross-encoder or an
        LLM-as-reranker call.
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
        q_vec = self.vectorizer.transform([query])
        tfidf_sims = cosine_similarity(q_vec, self.doc_matrix)[0]

        bm25_scores = np.array(self.bm25.get_scores(_tokenize(query)))

        hybrid = self.alpha * self._normalize(tfidf_sims) + (1 - self.alpha) * self._normalize(bm25_scores)
        candidate_idx = np.argsort(-hybrid)[:candidate_k]

        reranked: List[Tuple[int, float]] = []
        for i in candidate_idx:
            rerank_signal = self._rerank_score(query, self.docs[i])
            # Final score blends the retrieval-stage hybrid score with the
            # rerank-stage lexical signal, so a strong hybrid match with poor
            # rerank overlap doesn't get discarded outright.
            final_score = 0.5 * hybrid[i] + 0.5 * rerank_signal
            reranked.append((i, final_score))

        reranked.sort(key=lambda pair: -pair[1])
        top = reranked[:k]
        return [
            RetrievalResult(doc_id=self.docs[i].id, title=self.docs[i].title, score=float(s))
            for i, s in top
        ]
