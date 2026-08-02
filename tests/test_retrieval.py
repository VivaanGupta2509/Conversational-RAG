from src.corpus import load_corpus
from src.retrieval import BasicRetriever, HybridRetriever


def test_basic_retriever_finds_obvious_match():
    docs = load_corpus()
    r = BasicRetriever(docs)
    results = r.retrieve("What are the pricing tiers for NimbusStack?", k=3)
    assert results[0].doc_id == "d1"


def test_basic_retriever_fails_without_context_for_bare_pronoun_query():
    """Documents the known limitation that query rewriting is meant to fix:
    a bare 'rotate it' query with no history context gets essentially no
    lexical signal from BasicRetriever."""
    docs = load_corpus()
    r = BasicRetriever(docs)
    results = r.retrieve("How often do I need to rotate it?", k=3)
    assert all(res.score < 0.05 for res in results)


def test_hybrid_retriever_finds_obvious_match():
    docs = load_corpus()
    r = HybridRetriever(docs)
    results = r.retrieve("What are the pricing tiers for NimbusStack?", k=3)
    assert results[0].doc_id == "d1"


def test_hybrid_retriever_returns_k_results():
    docs = load_corpus()
    r = HybridRetriever(docs)
    results = r.retrieve("How does authentication work?", k=3)
    assert len(results) == 3
    assert results[0].doc_id == "d3"


def test_hybrid_retriever_recovers_with_explicit_context_terms():
    """If the query is properly contextualized (what the rewriter should
    produce), the hybrid retriever should find the right doc."""
    docs = load_corpus()
    r = HybridRetriever(docs)
    results = r.retrieve("How often do I need to rotate it? (regarding: authentication api key)", k=3)
    assert results[0].doc_id == "d3"


def test_hybrid_retriever_can_run_without_rerank():
    """use_rerank=False isolates hybrid (BM25+embeddings) retrieval from the
    reranking stage, for testing them independently."""
    docs = load_corpus()
    r = HybridRetriever(docs, use_rerank=False)
    results = r.retrieve("What are the pricing tiers for NimbusStack?", k=3)
    assert len(results) == 3
    assert results[0].doc_id == "d1"
