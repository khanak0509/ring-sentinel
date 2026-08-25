import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DEFAULT_SEED,
    REVIEW_COST_PER_CLUSTER,
    AVERAGE_RING_PAYOUT_LOSS,
    REVIEW_CAPACITY_PER_DAY,
)
from graph.identity_graph import build_identity_graph, extract_connected_components
from graph.cluster_features import compute_all_cluster_features
from modeling.cluster_classifier import load_classifier, predict_cluster_scores


MODEL_VARIANTS = (
    ("structural_only", "structural_only.pkl"),
    ("full_feature", "full_feature.pkl"),
)


def _build_cluster_frame(accounts_df, ground_truth_df):
    graph = build_identity_graph(accounts_df)
    components = extract_connected_components(graph)
    cluster_features_list = compute_all_cluster_features(components, graph, accounts_df)

    accounts_with_labels = accounts_df.merge(
        ground_truth_df[["account_id", "is_ring_member", "population_type"]],
        on="account_id",
        how="left",
    )
    accounts_with_labels["is_ring_member"] = accounts_with_labels["is_ring_member"].fillna(False)

    rows = []
    for cf in cluster_features_list:
        member_data = accounts_with_labels[
            accounts_with_labels["account_id"].isin(cf.member_account_ids)
        ]
        is_ring_cluster = member_data["is_ring_member"].astype(int).mean() > 0.5

        pop_types = member_data["population_type"].value_counts()
        dominant_pop_type = pop_types.index[0] if len(pop_types) > 0 else "unknown"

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
            "population_type": dominant_pop_type,
        })

    return pd.DataFrame(rows)


def sweep_thresholds(scored_frame: pd.DataFrame):
    thresholds = np.arange(0.05, 0.96, 0.01)
    sweep_results = []

    for threshold in thresholds:
        flagged = scored_frame["risk_score"] >= threshold
        true_positives = (flagged & scored_frame["is_ring_cluster"]).sum()
        false_positives = (flagged & ~scored_frame["is_ring_cluster"]).sum()
        total_rings = scored_frame["is_ring_cluster"].sum()

        precision = true_positives / flagged.sum() if flagged.sum() > 0 else 1.0
        recall = true_positives / total_rings if total_rings > 0 else 0.0

        false_positive_cost = false_positives * REVIEW_COST_PER_CLUSTER
        recovered_value = true_positives * AVERAGE_RING_PAYOUT_LOSS
        net_value = recovered_value - false_positive_cost

        sweep_results.append({
            "threshold": round(float(threshold), 2),
            "precision": float(precision),
            "recall": float(recall),
            "true_positives": int(true_positives),
            "false_positives": int(false_positives),
            "false_positive_cost": float(false_positive_cost),
            "recovered_value": float(recovered_value),
            "net_value": float(net_value),
            "total_flagged": int(flagged.sum()),
        })

    return pd.DataFrame(sweep_results)


def select_optimal_threshold(sweep_df: pd.DataFrame) -> dict:
    feasible = sweep_df[sweep_df["total_flagged"] <= REVIEW_CAPACITY_PER_DAY]
    if feasible.empty:
        feasible = sweep_df

    best_idx = feasible["net_value"].idxmax()
    optimal = feasible.loc[best_idx].to_dict()
    return {
        "threshold": float(optimal["threshold"]),
        "precision": float(optimal["precision"]),
        "recall": float(optimal["recall"]),
        "true_positives": int(optimal["true_positives"]),
        "false_positives": int(optimal["false_positives"]),
        "false_positive_cost": float(optimal["false_positive_cost"]),
        "recovered_value": float(optimal["recovered_value"]),
        "net_value": float(optimal["net_value"]),
        "total_flagged": int(optimal["total_flagged"]),
    }


def run_threshold_selection(seed: int = DEFAULT_SEED, data_dir: str = "data", model_dir: str = "models"):
    data_path = Path(data_dir)
    model_path = Path(model_dir)

    val_accounts = pd.read_csv(data_path / "validation.csv")
    val_ground_truth = pd.read_csv(data_path / "ground_truth_validation.csv")
    cluster_frame = _build_cluster_frame(val_accounts, val_ground_truth)

    selected = {}
    for model_name, model_filename in MODEL_VARIANTS:
        clf, feature_columns = load_classifier(model_path / model_filename)
        scored_frame = cluster_frame.copy()
        scored_frame["risk_score"] = predict_cluster_scores(clf, scored_frame, feature_columns)
        sweep_df = sweep_thresholds(scored_frame)
        optimal = select_optimal_threshold(sweep_df)
        selected[model_name] = optimal
        print(f"{model_name} threshold: {optimal['threshold']:.2f}")
        print(f"  Precision: {optimal['precision']:.3f}, Recall: {optimal['recall']:.3f}")
        print(
            f"  Net value: {optimal['net_value']:.0f} "
            f"(recovered {optimal['recovered_value']:.0f} - FP cost {optimal['false_positive_cost']:.0f})"
        )

    output_path = model_path / "threshold.json"
    with open(output_path, "w") as f:
        json.dump(selected, f, indent=2)
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--model-dir", type=str, default="models")
    args = parser.parse_args()
    run_threshold_selection(seed=args.seed, data_dir=args.data_dir, model_dir=args.model_dir)
