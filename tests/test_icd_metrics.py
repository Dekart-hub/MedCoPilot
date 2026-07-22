"""Hand-calculated fixtures for the T30 metric functions.

Every expected number is derived in a comment next to its assertion — the DoD
requires the arithmetic to be checkable without running anything.
"""

from __future__ import annotations

import pytest

from icd.evaluation.metrics import (
    ancestors,
    category,
    category_micro_prf,
    expand_with_ancestors,
    hierarchical_micro_prf,
    macro_prf,
    micro_prf,
    recall_at_k,
)

# Three cases used throughout:
#   A: gold {E11.9},          predicted {E11.9}          -> tp 1
#   B: gold {I10},            predicted {J18.9}          -> fp 1, fn 1
#   C: gold {M54.5, M54.50},  predicted {M54.5}          -> tp 1, fn 1
_PAIRS = [
    (frozenset({"E11.9"}), frozenset({"E11.9"})),
    (frozenset({"I10"}), frozenset({"J18.9"})),
    (frozenset({"M54.5", "M54.50"}), frozenset({"M54.5"})),
]


def test_ancestor_chain_is_derived_from_the_code_itself() -> None:
    assert ancestors("E11.65") == ("E11.6", "E11")
    assert ancestors("M54.50") == ("M54.5", "M54")
    assert ancestors("J18.9") == ("J18",)
    assert ancestors("I10") == ()  # a bare category has no ancestors


def test_expansion_adds_every_ancestor() -> None:
    assert expand_with_ancestors(frozenset({"E11.65"})) == frozenset({"E11.65", "E11.6", "E11"})


def test_category_is_the_three_character_rubric() -> None:
    assert category("E11.65") == "E11"
    assert category("I10") == "I10"


def test_micro_prf_pools_counts_over_all_pairs() -> None:
    # tp=2 (E11.9, M54.5), fp=1 (J18.9), fn=2 (I10, M54.50)
    # P = 2/3, R = 2/4 = 0.5, F1 = 2*(2/3)*(1/2) / (2/3 + 1/2) = 4/7
    prf = micro_prf(_PAIRS)
    assert prf.precision == 2 / 3
    assert prf.recall == 0.5
    assert prf.f1 == pytest.approx(4 / 7)


def test_macro_prf_averages_per_label() -> None:
    # Labels: E11.9 (tp -> 1.0), I10 (fn -> 0), J18.9 (fp -> 0),
    # M54.5 (tp -> 1.0), M54.50 (fn -> 0). Mean of (1,0,0,1,0) = 0.4 for P, R and F1.
    prf = macro_prf(_PAIRS)
    assert prf.precision == 0.4
    assert prf.recall == 0.4
    assert prf.f1 == 0.4


def test_hierarchical_gives_partial_credit_through_shared_ancestors() -> None:
    # gold {E11.65} -> expanded {E11.65, E11.6, E11}
    # predicted {E11.9} -> expanded {E11.9, E11}
    # tp = |{E11}| = 1, fp = |{E11.9}| = 1, fn = |{E11.65, E11.6}| = 2
    # P = 1/2, R = 1/3, F1 = 2*(1/2)*(1/3) / (1/2 + 1/3) = 0.4
    prf = hierarchical_micro_prf([(frozenset({"E11.65"}), frozenset({"E11.9"}))])
    assert prf.precision == 0.5
    assert prf.recall == 1 / 3
    assert prf.f1 == 0.4


def test_hierarchical_exact_match_stays_perfect() -> None:
    prf = hierarchical_micro_prf([(frozenset({"E11.65"}), frozenset({"E11.65"}))])
    assert prf.f1 == 1.0


def test_category_metric_forgives_the_wrong_final_digits() -> None:
    # E11.9 vs gold E11.65: both truncate to E11 -> perfect at category level.
    prf = category_micro_prf([(frozenset({"E11.65"}), frozenset({"E11.9"}))])
    assert prf.precision == 1.0
    assert prf.recall == 1.0


def test_recall_at_k_counts_pool_membership() -> None:
    pools = [
        (frozenset({"I10"}), ["J18.9", "I10", "E11.9"]),  # gold at rank 2
        (frozenset({"M54.5", "M54.50"}), ["M54.5"]),  # one of two gold offered
    ]
    # k=1: found 0 of 1 + 1 of 2 = 1 of 3
    assert recall_at_k(pools, 1) == 1 / 3
    # k=2: found 1 of 1 + 1 of 2 = 2 of 3
    assert recall_at_k(pools, 2) == 2 / 3


def test_empty_inputs_report_zero_not_nan() -> None:
    assert micro_prf([]).f1 == 0.0
    assert macro_prf([]).f1 == 0.0
    assert recall_at_k([], 5) == 0.0
