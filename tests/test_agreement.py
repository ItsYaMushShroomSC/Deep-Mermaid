import pytest

from deep_mermaid.eval.agreement import agreement, spearman


def test_perfect_and_reversed():
    assert spearman([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)


def test_ties_use_average_ranks():
    # ranks a=[1.5,1.5,3,4], b=[1,2,3.5,3.5] -> cov 4, var 4.5 each -> 8/9
    assert spearman([1, 1, 2, 3], [1, 2, 3, 3]) == pytest.approx(8 / 9)


def test_undefined_cases():
    assert spearman([3, 3, 3], [1, 2, 3]) is None
    assert spearman([1], [1]) is None
    with pytest.raises(ValueError):
        spearman([1, 2], [1])


def test_agreement_rates():
    a = agreement([5, 4, 3, 1], [5, 2, 4, 1])
    assert a["n"] == 4
    assert a["exact"] == 0.5
    assert a["within_1"] == 0.75
    assert a["spearman"] is not None
