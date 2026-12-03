"""Metric functions checked against values worked out by hand."""

import math

import pytest

from resumematch.evaluation.metrics import claim_scores, dcg, ndcg_at_k, precision_at_k


def test_precision_at_k_counts_grades_at_or_above_the_threshold():
    assert precision_at_k([2, 0, 1, 0, 0, 2], k=5) == 2 / 5
    assert precision_at_k([2, 0, 1, 0, 0], k=5, threshold=2) == 1 / 5
    assert precision_at_k([2, 2], k=5) == 2 / 5  # fewer results than k


def test_precision_at_k_rejects_bad_k():
    with pytest.raises(ValueError):
        precision_at_k([1], k=0)


def test_dcg_matches_the_formula():
    # (2^2-1)/log2(2) + (2^0-1)/log2(3) + (2^1-1)/log2(4) = 3 + 0 + 0.5
    assert dcg([2, 0, 1]) == pytest.approx(3.5)


def test_ndcg_is_one_for_the_ideal_order_and_lower_otherwise():
    pool = [2, 1, 0, 0]
    assert ndcg_at_k([2, 1, 0, 0], pool, k=10) == pytest.approx(1.0)
    worse = ndcg_at_k([0, 1, 2, 0], pool, k=10)
    expected = ((2 ** 1 - 1) / math.log2(3) + (2 ** 2 - 1) / math.log2(4)) / (3 + 1 / math.log2(3))
    assert worse == pytest.approx(expected)
    assert 0 < worse < 1


def test_ndcg_uses_the_whole_pool_for_the_ideal():
    # A relevant posting this run missed (found by another run) lowers the score.
    assert ndcg_at_k([1, 0], pool=[2, 1, 0], k=10) < 1.0


def test_ndcg_without_relevant_postings_is_zero():
    assert ndcg_at_k([0, 0], pool=[0, 0], k=10) == 0.0


def test_claim_scores():
    rows = [(True, 1), (True, 1), (True, 0), (False, 1), (False, 0), (False, 0)]
    s = claim_scores(rows)
    assert (s.proposed, s.passed, s.correct, s.passed_correct, s.rejected_correct) == (6, 3, 3, 2, 1)
    assert s.model_precision == pytest.approx(3 / 6)
    assert s.shown_precision == pytest.approx(2 / 3)
    assert s.check_recall == pytest.approx(2 / 3)


def test_claim_scores_handle_empty_and_bad_labels():
    s = claim_scores([])
    assert s.model_precision is None and s.shown_precision is None and s.check_recall is None
    with pytest.raises(ValueError):
        claim_scores([(True, 2)])
