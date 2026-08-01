from src.corpus import load_corpus
from src.retrieval import BasicRetriever, HybridRerankRetriever


def test_basic_retriever_finds_obvious_match():
    docs = load_corpus()
    r = BasicRetriever(docs)
    results = r.retrieve("What are the pricing tiers for NimbusStack?", k=3)
    assert results[0].doc_id == "d1"


def test_hybrid_retriever_finds_obvious_match():
    docs = load_corpus()
    r = HybridRerankRetriever(docs)
    results = r.retrieve("What are the pricing tiers for NimbusStack?", k=3)
    assert results[0].doc_id == "d1"


def test_hybrid_retriever_returns_k_results():
    docs = load_corpus()
    r = HybridRerankRetriever(docs)
    results = r.retrieve("How does authentication work?", k=3)
    assert len(results) == 3
    assert results[0].doc_id == "d3"


def test_basic_retriever_fails_without_context_for_bare_pronoun_query():
    """Documents the known limitation: a bare 'rotate it' query with no
    history context gets essentially no lexical signal from BasicRetriever
    (this is exactly what query rewriting is meant to fix)."""
    docs = load_corpus()
    r = BasicRetriever(docs)
    results = r.retrieve("How often do I need to rotate it?", k=3)
    # All scores should be at or near zero - there's no shared vocabulary
    # between the bare query and the API-key doc without the word "API"/"key".
    assert all(res.score < 0.05 for res in results)


def test_hybrid_retriever_recovers_with_explicit_context_terms():
    """If the query is properly contextualized (what the rewriter should
    produce), the hybrid retriever should find the right doc."""
    docs = load_corpus()
    r = HybridRerankRetriever(docs)
    results = r.retrieve("How often do I need to rotate it? (regarding: authentication api key)", k=3)
    assert results[0].doc_id == "d3"
