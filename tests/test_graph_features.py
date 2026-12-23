import pandas as pd
import pytest

from graph.cluster_frame import build_labeled_cluster_frame, extract_cluster_features


def _account(account_id, **overrides):
    row = {
        "account_id": account_id,
        "device_fingerprint": f"dev_{account_id}",
        "ip_subnet": f"ip_{account_id}",
        "bank_account_last4": f"bank_{account_id}",
        "phone_prefix": f"phone_{account_id}",
        "signup_timestamp": "2024-01-01T00:00:00",
        "first_transaction_timestamp": "2024-01-01T01:00:00",
        "cashback_claimed_at": "",
        "cashback_withdrawn_at": "",
        "subsequent_activity_count": 5,
    }
    row.update(overrides)
    return row


def _features(rows):
    return extract_cluster_features(pd.DataFrame(rows))


def test_unlinked_accounts_form_no_cluster():
    assert _features([_account("a"), _account("b")]) == []


def test_blank_signals_do_not_link_accounts():
    assert _features([_account("a", ip_subnet=""), _account("b", ip_subnet="")]) == []


def test_accounts_link_transitively_through_different_signals():
    clusters = _features([
        _account("a", device_fingerprint="shared_dev"),
        _account("b", device_fingerprint="shared_dev", ip_subnet="shared_ip"),
        _account("c", ip_subnet="shared_ip"),
    ])

    assert len(clusters) == 1
    assert sorted(clusters[0].member_account_ids) == ["a", "b", "c"]
    assert clusters[0].signal_type_count == 2
    assert clusters[0].edge_density == pytest.approx(2 / 3)


def test_timing_and_dormancy_features():
    cluster = _features([
        _account(
            "a", ip_subnet="shared",
            cashback_claimed_at="2024-01-01T02:00:00",
            cashback_withdrawn_at="2024-01-01T03:00:00",
            subsequent_activity_count=0,
        ),
        _account(
            "b", ip_subnet="shared",
            signup_timestamp="2024-01-01T06:00:00",
            cashback_claimed_at="2024-01-01T08:00:00",
            cashback_withdrawn_at="2024-01-01T11:00:00",
        ),
    ])[0]

    assert cluster.signup_time_spread_hours == pytest.approx(6.0)
    assert cluster.median_hours_from_claim_to_withdrawal == pytest.approx(2.0)
    assert cluster.fraction_with_single_transaction == pytest.approx(0.5)
    assert cluster.fraction_dormant_after_withdrawal == pytest.approx(0.5)


def test_cluster_without_withdrawals_uses_sentinel():
    cluster = _features([_account("a", ip_subnet="s"), _account("b", ip_subnet="s")])[0]

    assert cluster.median_hours_from_claim_to_withdrawal == -1.0
    assert cluster.fraction_dormant_after_withdrawal == 0.0


def test_multi_signal_edges():
    cluster = _features([
        _account("a", ip_subnet="ip", device_fingerprint="dev"),
        _account("b", ip_subnet="ip", device_fingerprint="dev"),
        _account("c", ip_subnet="ip"),
    ])[0]

    assert cluster.dominant_signal_type == "ip_subnet"
    assert cluster.multi_signal_edge_fraction == pytest.approx(1 / 3)


def test_signup_iqr_resists_one_bridged_user():
    ring = [_account(str(i), ip_subnet="s", signup_timestamp=f"2024-06-01T0{i}:00:00") for i in range(8)]
    cluster = _features(ring + [_account("real", ip_subnet="s", signup_timestamp="2024-01-01T00:00:00")])[0]

    assert cluster.signup_time_spread_hours > 3000
    assert cluster.signup_time_iqr_hours < 8


def test_bridged_ring_is_labeled_by_majority():
    accounts = pd.DataFrame([_account(i, ip_subnet="s") for i in ("a", "b", "c", "real")])
    truth = pd.DataFrame({
        "account_id": ["a", "b", "c", "real"],
        "is_ring_member": [True, True, True, False],
        "population_type": ["ring", "ring", "ring", "bridged_user"],
        "ring_subtype": ["tight_burst"] * 4,
        "ring_tactics": ["bridged"] * 4,
    })
    row = build_labeled_cluster_frame(accounts, truth).iloc[0]

    assert row["is_ring_cluster"]
    assert (row["ring_member_count"], row["legit_member_count"]) == (3, 1)
    assert row["ring_tactics"] == "bridged"
