from src.evaluate import keyword_coverage, mrr, precision_at_k, recall_at_k, run_evaluation


def test_recall_at_k():
    assert recall_at_k(["d1", "d2"], ["d1"]) == 1.0
    assert recall_at_k(["d1", "d2"], ["d9"]) == 0.0


def test_precision_at_k():
    assert precision_at_k(["d1", "d2", "d3"], ["d1"]) == 1 / 3
    assert precision_at_k([], ["d1"]) == 0.0


def test_mrr():
    assert mrr(["d1", "d2"], ["d2"]) == 0.5
    assert mrr(["d1"], ["d1"]) == 1.0
    assert mrr(["d1"], ["d9"]) == 0.0


def test_keyword_coverage():
    assert keyword_coverage("The uptime is 99.95% guaranteed", ["99.95%"]) == 1.0
    assert keyword_coverage("No numbers here", ["99.95%"]) == 0.0
    assert keyword_coverage("Starter and Growth tiers", ["Starter", "Growth", "Enterprise"]) == 2 / 3


def test_run_evaluation_end_to_end_produces_summary_for_both_modes():
    out = run_evaluation()
    assert "basic" in out["summary"] and "improved" in out["summary"]
    for mode in ("basic", "improved"):
        assert 0.0 <= out["summary"][mode]["recall_at_k"] <= 1.0
        assert out["summary"][mode]["n_turns"] > 0
