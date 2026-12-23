from dataclasses import asdict
from pathlib import Path
from typing import List

import pandas as pd

from graph.cluster_features import ClusterFeatures, compute_all_cluster_features
from graph.identity_graph import build_identity_graph, extract_connected_components


def extract_cluster_features(accounts_df: pd.DataFrame) -> List[ClusterFeatures]:
    graph = build_identity_graph(accounts_df)
    return compute_all_cluster_features(extract_connected_components(graph), graph, accounts_df)


def build_labeled_cluster_frame(accounts_df: pd.DataFrame, ground_truth_df: pd.DataFrame) -> pd.DataFrame:
    """One row per cluster: features plus labels. Labels are for training and scoring only."""
    labels = ground_truth_df.set_index("account_id")

    rows = []
    for features in extract_cluster_features(accounts_df):
        row = asdict(features)
        members = labels.loc[row.pop("member_account_ids")]
        is_member = members["is_ring_member"].astype(bool)
        ring_rows = members[is_member]
        rows.append({
            **row,
            "is_ring_cluster": bool(is_member.mean() > 0.5),
            "ring_member_count": int(is_member.sum()),
            "legit_member_count": int((~is_member).sum()),
            "population_type": members["population_type"].mode().iloc[0],
            "ring_subtype": ring_rows["ring_subtype"].iloc[0] if len(ring_rows) else None,
            "ring_tactics": ring_rows["ring_tactics"].iloc[0] if len(ring_rows) else None,
        })
    return pd.DataFrame(rows)


def load_cluster_frame(data_dir, split: str) -> pd.DataFrame:
    data_path = Path(data_dir)
    # "none" is a real ring_tactics value, so don't let pandas read it as missing
    ground_truth = pd.read_csv(data_path / f"ground_truth_{split}.csv", keep_default_na=False)
    ground_truth["is_ring_member"] = ground_truth["is_ring_member"].astype(str) == "True"
    return build_labeled_cluster_frame(pd.read_csv(data_path / f"{split}.csv"), ground_truth)
