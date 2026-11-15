"""Hand-computed cases for the retrieval metrics and the intervals."""

import math

import numpy as np
import pytest

from rag_eval_aiact import bootstrap, metrics

RANKED = ["a", "x", "b", "y", "z", "c"]


def test_recall_is_fractional():
    assert metrics.recall_at_k(RANKED, ["a", "b"], k=5) == 1.0
    assert metrics.recall_at_k(RANKED, ["a", "c"], k=5) == 0.5  # c is at rank 6
    assert metrics.recall_at_k(RANKED, ["q"], k=5) == 0.0


def test_mrr_uses_the_first_gold_unit_within_k():
    assert metrics.mrr_at_k(RANKED, ["b", "c"]) == pytest.approx(1 / 3)
    assert metrics.mrr_at_k(RANKED, ["c"], k=5) == 0.0
    assert metrics.mrr_at_k(RANKED, ["a"]) == 1.0


def test_ndcg_binary_with_ideal_normalisation():
    # gold a (rank 1) and b (rank 3): DCG = 1 + 1/log2(4); ideal = 1 + 1/log2(3)
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert metrics.ndcg_at_k(RANKED, ["a", "b"]) == pytest.approx(expected)
    assert metrics.ndcg_at_k(["a", "b"], ["a", "b"]) == 1.0
    assert metrics.ndcg_at_k(["x"], ["a"]) == 0.0


def test_repeated_ids_count_once_at_their_best_rank():
    ranked = ["x", "x", "x", "x", "x", "a"]
    assert metrics.dedupe(ranked) == ["x", "a"]
    assert metrics.recall_at_k(ranked, ["a"], k=5) == 1.0
    assert metrics.mrr_at_k(ranked, ["a"]) == 0.5


def test_empty_ranking_scores_zero():
    assert metrics.recall_at_k([], ["a"]) == 0.0
    assert metrics.mrr_at_k([], ["a"]) == 0.0
    assert metrics.ndcg_at_k([], ["a"]) == 0.0


def test_bootstrap_of_a_constant_has_zero_width():
    interval = bootstrap.bootstrap_mean([0.5] * 30)
    assert (interval.estimate, interval.low, interval.high) == (0.5, 0.5, 0.5)


def test_bootstrap_is_reproducible_and_brackets_the_mean():
    values = np.linspace(0, 1, 40)
    first, second = bootstrap.bootstrap_mean(values), bootstrap.bootstrap_mean(values)
    assert first == second
    assert first.low < first.estimate < first.high
    # standard error of the mean of 40 evenly spaced values in [0, 1] is about 0.047
    assert first.high - first.low == pytest.approx(2 * 1.96 * values.std() / math.sqrt(40), rel=0.1)


def test_paired_bootstrap_resamples_questions_together():
    a = [1.0, 0.0, 1.0, 1.0, 0.0] * 8
    interval = bootstrap.paired_bootstrap(a, a)
    assert (interval.estimate, interval.low, interval.high) == (0.0, 0.0, 0.0)
    assert not interval.excludes_zero()
    better = bootstrap.paired_bootstrap([1.0] * 40, [0.0] * 20 + [1.0] * 20)
    assert better.estimate == 0.5 and better.excludes_zero()


def test_paired_bootstrap_needs_equal_lengths():
    with pytest.raises(ValueError):
        bootstrap.paired_bootstrap([1.0], [1.0, 0.0])


def test_wilson_matches_a_published_value():
    # 8 successes in 10: Wilson 95% interval (0.4902, 0.9433)
    interval = bootstrap.wilson(8, 10)
    assert interval.estimate == 0.8
    assert interval.low == pytest.approx(0.4902, abs=1e-4)
    assert interval.high == pytest.approx(0.9433, abs=1e-4)


def test_wilson_bounds_stay_in_unit_interval():
    assert bootstrap.wilson(0, 12).low == 0.0
    assert bootstrap.wilson(12, 12).high == pytest.approx(1.0)
