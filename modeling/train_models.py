import argparse
from pathlib import Path

import pandas as pd

from config import DEFAULT_SEED
from graph.identity_graph import build_identity_graph, extract_connected_components
from graph.cluster_features import compute_all_cluster_features
from modeling.feature_sets import STRUCTURAL_FEATURES, FULL_FEATURES
from modeling.cluster_classifier import train_cluster_classifier


def _build_training_frame(accounts_df: pd.DataFrame, ground_truth_df: pd.DataFrame) -> pd.DataFrame:
    graph = build_identity_graph(accounts_df)
    components = extract_connected_components(graph)
    cluster_features_list = compute_all_cluster_features(components, graph, accounts_df)

    accounts_with_labels = accounts_df.merge(
        ground_truth_df[["account_id", "is_ring_member"]],
        on="account_id",
        how="left",
    )
    accounts_with_labels["is_ring_member"] = accounts_with_labels["is_ring_member"].fillna(False)

    rows = []
    for cf in cluster_features_list:
        member_labels = accounts_with_labels[
            accounts_with_labels["account_id"].isin(cf.member_account_ids)
        ]["is_ring_member"]
        is_ring_cluster = member_labels.astype(int).mean() > 0.5

        rows.append({
            "cluster_component_id": cf.cluster_component_id,
            "cluster_size": cf.cluster_size,
            "edge_density": cf.edge_density,
            "signal_type_count": cf.signal_type_count,
            "dominant_signal_type": cf.dominant_signal_type,
            "signup_time_spread_hours": cf.signup_time_spread_hours,
            "fraction_with_single_transaction": cf.fraction_with_single_transaction,
            "median_hours_from_claim_to_withdrawal": cf.median_hours_from_claim_to_withdrawal,
            "fraction_dormant_after_withdrawal": cf.fraction_dormant_after_withdrawal,
            "is_ring_cluster": is_ring_cluster,
        })

    return pd.DataFrame(rows)


def train_both_models(seed: int = DEFAULT_SEED, data_dir: str = "data", model_dir: str = "models"):
    data_path = Path(data_dir)
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)

    train_accounts = pd.read_csv(data_path / "train.csv")
    train_ground_truth = pd.read_csv(data_path / "ground_truth_train.csv")

    training_frame = _build_training_frame(train_accounts, train_ground_truth)

    print(f"Training frame: {len(training_frame)} clusters, {training_frame['is_ring_cluster'].sum()} ring clusters")

    train_cluster_classifier(
        training_frame,
        STRUCTURAL_FEATURES,
        seed,
        model_path / "structural_only.pkl",
    )
    print(f"Structural-only model saved to {model_path / 'structural_only.pkl'}")

    train_cluster_classifier(
        training_frame,
        FULL_FEATURES,
        seed,
        model_path / "full_feature.pkl",
    )
    print(f"Full-feature model saved to {model_path / 'full_feature.pkl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--model-dir", type=str, default="models")
    args = parser.parse_args()
    train_both_models(seed=args.seed, data_dir=args.data_dir, model_dir=args.model_dir)
