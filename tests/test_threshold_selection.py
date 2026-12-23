import pandas as pd
import pytest

from config import (
    FRICTION_COST_PER_LEGIT_ACCOUNT,
    PAYOUT_LOSS_PER_RING_ACCOUNT,
    REVIEW_CAPACITY_PER_DAY,
    REVIEW_COST_PER_CLUSTER,
)
from modeling.costs import net_value
from modeling.threshold_selection import select_optimal_threshold, sweep_thresholds


def _scored(rows):
    """rows: (risk_score, ring members, legit members)"""
    frame = pd.DataFrame(rows, columns=["risk_score", "ring_member_count", "legit_member_count"])
    frame["is_ring_cluster"] = frame["ring_member_count"] > frame["legit_member_count"]
    return frame


def test_net_value_counts_payout_review_and_friction():
    frame = _scored([(0.9, 5, 1), (0.8, 0, 4), (0.1, 3, 0)])

    assert net_value(frame, [True, True, False]) == pytest.approx(
        5 * PAYOUT_LOSS_PER_RING_ACCOUNT - 5 * FRICTION_COST_PER_LEGIT_ACCOUNT - 2 * REVIEW_COST_PER_CLUSTER
    )
    assert net_value(frame, [False, False, False]) == 0


def test_low_cut_wins_when_the_ring_is_worth_more_than_the_false_positive():
    best = select_optimal_threshold(sweep_thresholds(_scored([(0.9, 5, 0), (0.3, 0, 2), (0.2, 5, 0), (0.005, 0, 2)])))

    assert best["threshold"] <= 0.20
    assert (best["recall"], best["false_positives"]) == (1.0, 1)


def test_high_cut_wins_when_the_false_positive_costs_more():
    best = select_optimal_threshold(sweep_thresholds(_scored([(0.9, 5, 0), (0.3, 0, 50), (0.2, 3, 0)])))

    assert best["threshold"] > 0.30
    assert best["false_positives"] == 0


def test_threshold_respects_review_capacity():
    crowd = REVIEW_CAPACITY_PER_DAY + 1
    best = select_optimal_threshold(sweep_thresholds(_scored([(0.9, 5, 0)] + [(0.3, 5, 0)] * crowd)))

    assert best["total_flagged"] <= REVIEW_CAPACITY_PER_DAY
    assert best["threshold"] > 0.30
