"""
Embedding backends used by the "extended" hybrid retriever.

The point of using embeddings (as opposed to TF-IDF a second time) is that
they can capture *semantic* similarity - two pieces of text that mean the
same thing but share little/no vocabulary. This is the exact class of
failure documented in README's "Limitations" section (e.g. "notified before
it gets there" vs. "budget threshold alert"), which pure lexical methods
(TF-IDF, BM25) structurally cannot solve.

Two backends, chosen automatically by get_embedder():

LocalSVDEmbedder (default, fully offline, no model download)
    Classic LSA (Latent Semantic Analysis): fit TF-IDF, then project into a
    lower-dimensional space with TruncatedSVD. The SVD projection groups
    together terms that co-occur across documents, so two texts that share
    *related* vocabulary (not necessarily identical words) end up closer in
    the latent space than raw TF-IDF cosine similarity would place them.
    It is a much weaker notion of "semantic" than a trained neural embedding
    model, but it is real, it runs anywhere with only scikit-learn, and it
    requires no network access or API key - which matters because this
    sandbox's network allowlist does not include huggingface.co, so a real
    sentence-transformers model cannot be downloaded here. On a machine with
    normal internet access, swap in SentenceTransformerEmbedder below.

SentenceTransformerEmbedder (optional, requires `sentence-transformers` +
    internet access to download the model on first use)
    A real pretrained sentence embedding model (all-MiniLM-L6-v2 by default).
    Used automatically if the `sentence-transformers` package is importable
    AND the RAG_USE_ST_EMBEDDINGS=1 environment variable is set - it's
    opt-in rather than autodetected-and-used, because the first call
    downloads a ~80MB model, which is not something this prototype should
    do silently.
"""
import os
from typing import List

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .corpus import Document


class LocalSVDEmbedder:
    name = "LSA / TruncatedSVD over TF-IDF (offline, no model download)"

    def __init__(self, docs: List[Document], n_components: int = 8):
        self.docs = docs
        texts = [d.full_text for d in docs]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = self.vectorizer.fit_transform(texts)
        # n_components must be < min(n_samples, n_features)
        n_components = max(1, min(n_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.doc_vectors = self.svd.fit_transform(tfidf)

    def embed_docs(self) -> np.ndarray:
        return self.doc_vectors

    def embed_query(self, query: str) -> np.ndarray:
        q_tfidf = self.vectorizer.transform([query])
        return self.svd.transform(q_tfidf)[0]


class SentenceTransformerEmbedder:
    name = "sentence-transformers (all-MiniLM-L6-v2, real neural embeddings)"

    def __init__(self, docs: List[Document], model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.docs = docs
        self.model = SentenceTransformer(model_name)
        self.doc_vectors = self.model.encode([d.full_text for d in docs], normalize_embeddings=True)

    def embed_docs(self) -> np.ndarray:
        return self.doc_vectors

    def embed_query(self, query: str) -> np.ndarray:
        return self.model.encode([query], normalize_embeddings=True)[0]


def get_embedder(docs: List[Document]):
    """Real embeddings if explicitly opted into and available; otherwise the
    offline LSA fallback. Never raises - always returns something usable."""
    if os.environ.get("RAG_USE_ST_EMBEDDINGS") == "1":
        try:
            return SentenceTransformerEmbedder(docs)
        except Exception:
            pass  # missing package, no internet, etc. - fall through
    return LocalSVDEmbedder(docs)
