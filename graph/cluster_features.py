from collections import Counter
from dataclasses import dataclass
from typing import List

import networkx as nx
import pandas as pd


TIMESTAMP_COLUMNS = [
    "signup_timestamp",
    "first_transaction_timestamp",
    "cashback_claimed_at",
    "cashback_withdrawn_at",
]

# used when a cluster has no claims or withdrawals to measure
NO_DATA = -1.0


@dataclass
class ClusterFeatures:
    cluster_component_id: str
    member_account_ids: List[str]
    cluster_size: int
    edge_density: float
    signal_type_count: int
    dominant_signal_type: str
    multi_signal_edge_fraction: float
    signup_time_spread_hours: float
    signup_time_iqr_hours: float
    fraction_with_single_transaction: float
    median_subsequent_activity: float
    fraction_claimed_cashback: float
    median_hours_from_first_txn_to_claim: float
    median_hours_from_claim_to_withdrawal: float
    withdrawal_time_iqr_hours: float
    fraction_dormant_after_withdrawal: float


def _hours(delta: pd.Series) -> pd.Series:
    return delta.dt.total_seconds() / 3600.0


def _median_hours(later: pd.Series, earlier: pd.Series) -> float:
    hours = _hours(later - earlier).dropna()
    return float(hours.median()) if len(hours) else NO_DATA


def _iqr_hours(timestamps: pd.Series, default: float) -> float:
    # unlike max - min, one real user bridged into a ring barely moves this
    valid = timestamps.dropna()
    if len(valid) < 2:
        return default
    return (valid.quantile(0.75) - valid.quantile(0.25)).total_seconds() / 3600.0


def _prepare_accounts(accounts_df: pd.DataFrame) -> pd.DataFrame:
    prepared = accounts_df.set_index("account_id")
    for column in TIMESTAMP_COLUMNS:
        prepared[column] = pd.to_datetime(prepared[column], errors="coerce", format="mixed", utc=True)
    prepared["subsequent_activity_count"] = prepared["subsequent_activity_count"].astype(int)
    return prepared


def _compute_cluster_features(
    component_id: str,
    member_ids: List[str],
    graph: nx.Graph,
    prepared_accounts: pd.DataFrame,
) -> ClusterFeatures:
    cluster_size = len(member_ids)
    edge_signals = [data["signal_types"] for _, _, data in graph.subgraph(member_ids).edges(data=True)]
    # sorted so ties between signals always resolve the same way
    signal_counts = Counter(signal for signals in edge_signals for signal in sorted(signals))

    members = prepared_accounts.loc[member_ids]
    signups = members["signup_timestamp"].dropna()
    claimed = members["cashback_claimed_at"]
    withdrawn = members["cashback_withdrawn_at"]
    is_dormant = members["subsequent_activity_count"] == 0
    has_withdrawn = withdrawn.notna()

    return ClusterFeatures(
        cluster_component_id=component_id,
        member_account_ids=member_ids,
        cluster_size=cluster_size,
        edge_density=len(edge_signals) / (cluster_size * (cluster_size - 1) / 2),
        signal_type_count=len(signal_counts),
        dominant_signal_type=min(signal_counts, key=lambda signal: (-signal_counts[signal], signal)),
        multi_signal_edge_fraction=sum(len(s) > 1 for s in edge_signals) / len(edge_signals),
        signup_time_spread_hours=(
            (signups.max() - signups.min()).total_seconds() / 3600.0 if len(signups) > 1 else 0.0
        ),
        signup_time_iqr_hours=_iqr_hours(signups, default=0.0),
        fraction_with_single_transaction=float(is_dormant.mean()),
        median_subsequent_activity=float(members["subsequent_activity_count"].median()),
        fraction_claimed_cashback=float(claimed.notna().mean()),
        median_hours_from_first_txn_to_claim=_median_hours(claimed, members["first_transaction_timestamp"]),
        median_hours_from_claim_to_withdrawal=_median_hours(withdrawn, claimed),
        withdrawal_time_iqr_hours=_iqr_hours(withdrawn, default=NO_DATA),
        fraction_dormant_after_withdrawal=float(is_dormant[has_withdrawn].mean()) if has_withdrawn.any() else 0.0,
    )


def compute_all_cluster_features(
    components: list,
    graph: nx.Graph,
    accounts_df: pd.DataFrame,
) -> List[ClusterFeatures]:
    if not components:
        return []
    prepared = _prepare_accounts(accounts_df)
    return [
        _compute_cluster_features(f"comp_{idx:05d}", member_ids, graph, prepared)
        for idx, member_ids in enumerate(components)
    ]
