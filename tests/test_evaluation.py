import numpy as np
import pytest

from python.evaluation.performance_metrics import summary
from python.evaluation.retrieval import normalize, search
from python.evaluation.semantic_metrics import distortion, overlap, relevance
from python.experiments.amortization import break_even, pareto


def test_relevance_manual():
    scores = relevance(["a", "missing", "b"], {"a": 1, "b": 2}, 2)
    assert scores == pytest.approx(dict(recall=0.5, ndcg=1/(3 + 1/np.log2(3)), mrr=1))
    assert relevance(["missing", "b"], {"b": 1}, 2)["mrr"] == 0.5
    with pytest.raises(ValueError):
        relevance(["a"], {"a": 0}, 1)
    assert overlap(["a", "b"], ["b", "c"], 2) == 0.5


def test_ndcg_against_sklearn():
    from sklearn.metrics import ndcg_score

    documents = ["a", "unjudged", "b", "c"]
    qrels = {"a": 1, "b": 3, "c": 2}
    gains = [[2**qrels.get(document, 0) - 1 for document in documents]]
    expected = ndcg_score(gains, [[4, 3, 2, 1]], k=3)
    assert relevance(documents, qrels, 3)["ndcg"] == pytest.approx(expected)


def test_search_ties_and_zero():
    corpus = normalize(np.array([[2., 0.], [1., 0.], [0., 0.]]))
    x = np.array([[0., 0.], [1., 0.]])
    ranking, phases = search(x, corpus, 2, lambda q: q)
    np.testing.assert_array_equal(ranking, [[0, 1], [0, 1]])
    assert phases["queries"] == 2
    assert phases["total_s"] >= sum(phases[key] for key in
                                    ("projection_s", "normalization_s", "similarity_s", "selection_s"))


def test_stats_and_amortization():
    assert summary([1., 2., 3.]) == dict(mean=2., median=2., std=1., min=1., max=3., p25=1.5, p75=2.5)
    assert break_even(1, 4, 3, 1) == 2
    assert break_even(1, 4, 1, 1) is None
    assert break_even(2, 1, 2, 1) == 0
    assert distortion(np.array([1., 2.]), np.array([1., 2.]))["cosine_mae"] == 0
    a = dict(ndcg_at_10=.8, latency_median_s=2, total_bytes=3)
    b = dict(ndcg_at_10=.7, latency_median_s=3, total_bytes=4)
    assert pareto([a, b]) == [a]
