from src.rewriter import RuleBasedRewriter, _needs_rewriting


def test_needs_rewriting_detects_pronoun_cues():
    assert _needs_rewriting("How often do I need to rotate it?")
    assert _needs_rewriting("What about that tier?")
    assert not _needs_rewriting("What are the pricing tiers for NimbusStack?")


def test_rewriter_leaves_standalone_query_unchanged():
    rw = RuleBasedRewriter()
    q = "What are the pricing tiers for NimbusStack?"
    assert rw.rewrite(q, history=[]) == q


def test_rewriter_injects_prior_context_terms():
    rw = RuleBasedRewriter()
    history = [
        {
            "query": "How does authentication work for the API?",
            "rewritten_query": "How does authentication work for the API?",
            "retrieved": [{"doc_id": "d3", "title": "API Authentication", "score": 0.4}],
            "answer": "...",
        }
    ]
    rewritten = rw.rewrite("How often do I need to rotate it?", history)
    assert rewritten != "How often do I need to rotate it?"
    # Should pull in salient terms from the prior query/doc title.
    assert "authentication" in rewritten.lower() or "api" in rewritten.lower()


def test_rewriter_no_op_with_no_history_even_if_ambiguous():
    rw = RuleBasedRewriter()
    q = "What about that tier?"
    assert rw.rewrite(q, history=[]) == q
