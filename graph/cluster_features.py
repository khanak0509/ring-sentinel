from dataclasses import dataclass
from typing import List

import networkx as nx
import pandas as pd


@dataclass
class ClusterFeatures:
    cluster_component_id: str
    member_account_ids: List[str]
    cluster_size: int
    edge_density: float
    signal_type_count: int
    dominant_signal_type: str
    signup_time_spread_hours: float
    fraction_with_single_transaction: float
    median_hours_from_claim_to_withdrawal: float
    fraction_dormant_after_withdrawal: float


def compute_cluster_features(
    component_id: str,
    member_ids: List[str],
    graph: nx.Graph,
    accounts_df: pd.DataFrame,
) -> ClusterFeatures:
    subgraph = graph.subgraph(member_ids)
    cluster_size = len(member_ids)

    max_edges = cluster_size * (cluster_size - 1) / 2
    edge_density = subgraph.number_of_edges() / max_edges if max_edges > 0 else 0.0

    signal_type_counter: dict = {}
    for _, _, data in subgraph.edges(data=True):
        for st in data.get("signal_types", set()):
            signal_type_counter[st] = signal_type_counter.get(st, 0) + 1

    signal_type_count = len(signal_type_counter)
    dominant_signal_type = max(signal_type_counter, key=signal_type_counter.get) if signal_type_counter else "none"

    member_df = accounts_df[accounts_df["account_id"].isin(member_ids)]

    signup_times = pd.to_datetime(member_df["signup_timestamp"], errors="coerce")
    valid_signups = signup_times.dropna()
    if len(valid_signups) > 1:
        spread_seconds = (valid_signups.max() - valid_signups.min()).total_seconds()
        signup_time_spread_hours = spread_seconds / 3600.0
    else:
        signup_time_spread_hours = 0.0

    single_txn_mask = member_df["subsequent_activity_count"].astype(int) == 0
    fraction_with_single_transaction = single_txn_mask.sum() / cluster_size if cluster_size > 0 else 0.0

    claimed = member_df["cashback_claimed_at"].replace("", pd.NaT)
    withdrawn = member_df["cashback_withdrawn_at"].replace("", pd.NaT)
    claimed_ts = pd.to_datetime(claimed, errors="coerce")
    withdrawn_ts = pd.to_datetime(withdrawn, errors="coerce")

    valid_mask = claimed_ts.notna() & withdrawn_ts.notna()
    if valid_mask.any():
        hours_to_withdraw = (withdrawn_ts[valid_mask] - claimed_ts[valid_mask]).dt.total_seconds() / 3600.0
        median_hours_from_claim_to_withdrawal = float(hours_to_withdraw.median())
    else:
        median_hours_from_claim_to_withdrawal = -1.0

    withdrew_mask = withdrawn_ts.notna()
    if withdrew_mask.any():
        dormant_after = (member_df.loc[withdrew_mask, "subsequent_activity_count"].astype(int) == 0).sum()
        fraction_dormant_after_withdrawal = dormant_after / withdrew_mask.sum()
    else:
        fraction_dormant_after_withdrawal = 0.0

    return ClusterFeatures(
        cluster_component_id=component_id,
        member_account_ids=member_ids,
        cluster_size=cluster_size,
        edge_density=edge_density,
        signal_type_count=signal_type_count,
        dominant_signal_type=dominant_signal_type,
        signup_time_spread_hours=signup_time_spread_hours,
        fraction_with_single_transaction=fraction_with_single_transaction,
        median_hours_from_claim_to_withdrawal=median_hours_from_claim_to_withdrawal,
        fraction_dormant_after_withdrawal=fraction_dormant_after_withdrawal,
    )


def compute_all_cluster_features(
    components: list,
    graph: nx.Graph,
    accounts_df: pd.DataFrame,
) -> List[ClusterFeatures]:
    features = []
    for idx, member_ids in enumerate(components):
        cf = compute_cluster_features(f"comp_{idx:05d}", member_ids, graph, accounts_df)
        features.append(cf)
    return features
