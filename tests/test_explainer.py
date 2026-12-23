import pytest

from explanation import explainer
from explanation.schemas import RingFlagExplanation
from graph.cluster_features import ClusterFeatures


@pytest.fixture
def cluster():
    return ClusterFeatures(
        cluster_component_id="comp_00001",
        member_account_ids=["a", "b", "c"],
        cluster_size=3,
        edge_density=1.0,
        signal_type_count=1,
        dominant_signal_type="ip_subnet",
        multi_signal_edge_fraction=0.0,
        signup_time_spread_hours=2.0,
        signup_time_iqr_hours=1.0,
        fraction_with_single_transaction=1.0,
        median_subsequent_activity=0.0,
        fraction_claimed_cashback=1.0,
        median_hours_from_first_txn_to_claim=0.2,
        median_hours_from_claim_to_withdrawal=0.5,
        withdrawal_time_iqr_hours=1.0,
        fraction_dormant_after_withdrawal=1.0,
    )


@pytest.mark.parametrize("score, flagged, action", [
    (0.99, False, "monitor"),
    (0.01, True, "manual_review"),
    (0.40, True, "manual_review"),
    (0.85, True, "auto_hold"),
])
def test_flagged_clusters_always_get_an_action(score, flagged, action):
    assert explainer.recommend_action(score, flagged) == action


def test_unflagged_cluster_never_calls_llm(cluster, monkeypatch):
    def fail(_):
        pytest.fail("LLM called for an unflagged cluster")

    monkeypatch.setattr(explainer, "_explain_with_langchain", fail)

    assert explainer.explain_cluster(cluster, 0.01, False).recommended_action == "monitor"


def test_llm_failure_falls_back_to_rules(cluster, monkeypatch):
    def broken(_):
        raise RuntimeError("no key")

    monkeypatch.setattr(explainer, "_explain_with_langchain", broken)
    result = explainer.explain_cluster(cluster, 0.10, True)

    assert result.recommended_action == "manual_review"
    assert any("2.0 hour window" in item for item in result.primary_evidence)


def test_llm_cannot_change_id_score_or_action(cluster, monkeypatch):
    monkeypatch.setattr(explainer, "_explain_with_langchain", lambda _: RingFlagExplanation(
        cluster_id="wrong",
        risk_score=0.0,
        primary_evidence=["from llm"],
        recommended_action="monitor",
    ))
    result = explainer.explain_cluster(cluster, 0.90, True)

    assert result.primary_evidence == ["from llm"]
    assert result.cluster_id == "comp_00001"
    assert result.risk_score == 0.90
    assert result.recommended_action == "auto_hold"
