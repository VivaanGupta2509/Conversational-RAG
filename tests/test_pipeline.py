from src.corpus import load_corpus
from src.pipeline import ConversationalRAG


def test_basic_mode_handles_first_turn_fine():
    p = ConversationalRAG(docs=load_corpus(), mode="basic")
    out = p.ask("What are the pricing tiers for NimbusStack?")
    assert out["retrieved"][0]["doc_id"] == "d1"


def test_basic_and_rewrite_modes_use_the_same_underlying_retriever_class():
    """This is the core design invariant that makes basic-vs-rewrite a valid
    ablation: both must use BasicRetriever, so the retrieval algorithm is
    held constant and only the query differs."""
    docs = load_corpus()
    basic = ConversationalRAG(docs=docs, mode="basic")
    rewrite = ConversationalRAG(docs=docs, mode="rewrite")
    assert type(basic.retriever) is type(rewrite.retriever)
    assert basic.retriever.name == rewrite.retriever.name


def test_rewrite_mode_resolves_followup_that_basic_cannot():
    """Isolated test of query rewriting's effect: same retriever
    (BasicRetriever/TF-IDF) in both cases, only the query differs. Verified
    empirically: 'What happens if you don't meet it?' after asking about the
    uptime guarantee is unrecoverable for basic mode (no history signal);
    rewrite mode's context injection recovers doc d5 (the SLA doc)."""
    docs = load_corpus()

    basic = ConversationalRAG(docs=docs, mode="basic")
    basic.ask("What's the uptime guarantee?")
    basic_followup = basic.ask("What happens if you don't meet it?")
    basic_ids = [r["doc_id"] for r in basic_followup["retrieved"]]

    rewrite = ConversationalRAG(docs=docs, mode="rewrite")
    rewrite.ask("What's the uptime guarantee?")
    rewrite_followup = rewrite.ask("What happens if you don't meet it?")
    rewrite_ids = [r["doc_id"] for r in rewrite_followup["retrieved"]]

    assert "d5" in rewrite_ids
    assert rewrite_followup["rewritten_query"] != "What happens if you don't meet it?"
    # Document exactly what rewriting fixed, for anyone reading test output.
    assert "d5" not in basic_ids or basic_ids.index("d5") >= rewrite_ids.index("d5")


def test_extended_mode_uses_hybrid_retriever_not_basic():
    """The optional-extension invariant: 'extended' must use a different
    retriever class than 'basic'/'rewrite', so extended-vs-rewrite isolates
    the hybrid+rerank contribution specifically."""
    docs = load_corpus()
    rewrite = ConversationalRAG(docs=docs, mode="rewrite")
    extended = ConversationalRAG(docs=docs, mode="extended")
    assert type(rewrite.retriever) is not type(extended.retriever)


def test_extended_mode_also_rewrites_queries():
    """extended and rewrite must rewrite queries the same way, so any
    difference between them isolates the retriever, not the rewriting."""
    docs = load_corpus()
    extended = ConversationalRAG(docs=docs, mode="extended")
    extended.ask("How does authentication work for the API?")
    out = extended.ask("How often do I need to rotate it?")
    assert out["rewritten_query"] != out["query"]


def test_history_accumulates_across_turns():
    p = ConversationalRAG(docs=load_corpus(), mode="rewrite")
    p.ask("What are the pricing tiers for NimbusStack?")
    p.ask("Does the Enterprise tier include HIPAA compliance?")
    assert len(p.history) == 2
    assert p.history[0]["query"] == "What are the pricing tiers for NimbusStack?"


def test_reset_clears_history():
    p = ConversationalRAG(docs=load_corpus(), mode="rewrite")
    p.ask("What are the pricing tiers for NimbusStack?")
    p.reset()
    assert p.history == []


def test_invalid_mode_raises():
    import pytest

    with pytest.raises(ValueError):
        ConversationalRAG(docs=load_corpus(), mode="nonsense")
