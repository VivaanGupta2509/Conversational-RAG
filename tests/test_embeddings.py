import numpy as np

from src.corpus import load_corpus
from src.embeddings import LocalSVDEmbedder, get_embedder


def test_local_svd_embedder_produces_vectors_for_all_docs():
    docs = load_corpus()
    embedder = LocalSVDEmbedder(docs)
    vectors = embedder.embed_docs()
    assert vectors.shape[0] == len(docs)


def test_local_svd_embedder_query_vector_matches_doc_vector_dimensionality():
    docs = load_corpus()
    embedder = LocalSVDEmbedder(docs)
    q_vec = embedder.embed_query("What are the pricing tiers?")
    assert q_vec.shape[0] == embedder.embed_docs().shape[1]


def test_get_embedder_defaults_to_local_svd_without_opt_in_env_var(monkeypatch):
    monkeypatch.delenv("RAG_USE_ST_EMBEDDINGS", raising=False)
    docs = load_corpus()
    embedder = get_embedder(docs)
    assert isinstance(embedder, LocalSVDEmbedder)


def test_svd_embedding_places_pricing_query_closer_to_pricing_doc():
    """Sanity check that the LSA space is doing something reasonable: a
    pricing-related query should be closer (cosine) to the pricing doc than
    to an unrelated doc like networking."""
    docs = load_corpus()
    embedder = LocalSVDEmbedder(docs)
    doc_vecs = embedder.embed_docs()
    q_vec = embedder.embed_query("What does the Starter plan cost?")

    def cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    pricing_idx = [i for i, d in enumerate(docs) if d.id == "d1"][0]
    networking_idx = [i for i, d in enumerate(docs) if d.id == "d9"][0]

    assert cos(q_vec, doc_vecs[pricing_idx]) > cos(q_vec, doc_vecs[networking_idx])
