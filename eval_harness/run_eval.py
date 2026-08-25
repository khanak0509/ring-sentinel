import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from graph.identity_graph import build_identity_graph, extract_connected_components
from graph.cluster_features import compute_all_cluster_features
from modeling.cluster_classifier import load_classifier, predict_cluster_scores
from eval_harness.metrics import (
    overall_precision_recall,
    segmented_false_positive_rate,
    segmented_recall,
)


def _build_eval_frame(accounts_df, ground_truth_df):
    graph = build_identity_graph(accounts_df)
    components = extract_connected_components(graph)
    cluster_features_list = compute_all_cluster_features(components, graph, accounts_df)

    accounts_with_labels = accounts_df.merge(
        ground_truth_df[["account_id", "is_ring_member", "population_type", "ring_subtype"]],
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

        ring_subtypes = member_data.loc[member_data["ring_subtype"].notna(), "ring_subtype"]
        dominant_ring_subtype = ring_subtypes.mode().iloc[0] if len(ring_subtypes) > 0 else None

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
            "ring_subtype": dominant_ring_subtype,
        })

    return pd.DataFrame(rows)


def _evaluate_model(eval_frame, clf, feature_columns, threshold):
    scores = predict_cluster_scores(clf, eval_frame, feature_columns)
    eval_frame = eval_frame.copy()
    eval_frame["risk_score"] = scores
    eval_frame["flagged"] = scores >= threshold

    ground_truth = eval_frame[["cluster_component_id", "is_ring_cluster", "population_type", "ring_subtype"]]
    predictions = eval_frame[["cluster_component_id", "flagged"]]

    pr = overall_precision_recall(predictions, ground_truth)

    innocent_fpr = segmented_false_positive_rate(predictions, ground_truth, "innocent_cluster")
    cgnat_fpr = segmented_false_positive_rate(predictions, ground_truth, "cgnat_hub")

    tight_burst_recall = segmented_recall(predictions, ground_truth, "tight_burst")
    staggered_recall = segmented_recall(predictions, ground_truth, "staggered")

    return {
        "overall_precision": pr["precision"],
        "overall_recall": pr["recall"],
        "innocent_cluster_false_positive_rate": innocent_fpr,
        "cgnat_hub_false_positive_rate": cgnat_fpr,
        "ring_tight_burst_recall": tight_burst_recall,
        "ring_staggered_recall": staggered_recall,
    }


def _compute_pr_points(eval_frame, clf, feature_columns):
    scores = predict_cluster_scores(clf, eval_frame, feature_columns)
    is_ring = eval_frame["is_ring_cluster"].values

    thresholds = np.arange(0.005, 1.0, 0.005)
    precisions = []
    recalls = []

    for t in thresholds:
        flagged = scores >= t
        tp = (flagged & is_ring).sum()
        fp = (flagged & ~is_ring).sum()
        fn = (~flagged & is_ring).sum()

        p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)

    return recalls, precisions, scores, is_ring


def _generate_pr_curve(eval_frame, structural_clf, structural_cols, full_clf, full_cols, output_path):
    s_recalls, s_precisions, s_scores, is_ring = _compute_pr_points(eval_frame, structural_clf, structural_cols)
    f_recalls, f_precisions, f_scores, _ = _compute_pr_points(eval_frame, full_clf, full_cols)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax_pr = axes[0]
    ax_pr.plot(s_recalls, s_precisions, linewidth=2, color="#dc2626", label="Structural-only", alpha=0.85)
    ax_pr.plot(f_recalls, f_precisions, linewidth=2, color="#2563eb", label="Full-feature", alpha=0.85)
    ax_pr.set_xlabel("Recall", fontsize=12)
    ax_pr.set_ylabel("Precision", fontsize=12)
    ax_pr.set_title("Precision-Recall Curves (Held-Out Set)", fontsize=13)
    ax_pr.set_xlim(0, 1.05)
    ax_pr.set_ylim(0, 1.05)
    ax_pr.legend(fontsize=11, loc="lower left")
    ax_pr.grid(True, alpha=0.3)

    ax_dist = axes[1]
    ring_mask = is_ring.astype(bool)
    bins = np.linspace(0, 1, 40)
    ax_dist.hist(f_scores[ring_mask], bins=bins, alpha=0.7, color="#2563eb", label="Ring clusters", edgecolor="white")
    ax_dist.hist(f_scores[~ring_mask], bins=bins, alpha=0.7, color="#64748b", label="Non-ring clusters", edgecolor="white")
    ax_dist.set_xlabel("Full-Feature Risk Score", fontsize=12)
    ax_dist.set_ylabel("Cluster Count", fontsize=12)
    ax_dist.set_title("Score Distribution (Held-Out Set)", fontsize=13)
    ax_dist.legend(fontsize=11)
    ax_dist.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_eval(data_dir: str = "data", model_dir: str = "models"):
    data_path = Path(data_dir)
    model_path = Path(model_dir)
    output_path = Path("eval_harness/output")
    output_path.mkdir(parents=True, exist_ok=True)

    held_out_accounts = pd.read_csv(data_path / "held_out.csv")
    held_out_ground_truth = pd.read_csv(data_path / "ground_truth_held_out.csv")

    eval_frame = _build_eval_frame(held_out_accounts, held_out_ground_truth)

    with open(model_path / "threshold.json") as f:
        thresholds = json.load(f)

    structural_clf, structural_cols = load_classifier(model_path / "structural_only.pkl")
    full_clf, full_cols = load_classifier(model_path / "full_feature.pkl")

    structural_results = _evaluate_model(
        eval_frame,
        structural_clf,
        structural_cols,
        thresholds["structural_only"]["threshold"],
    )
    full_results = _evaluate_model(
        eval_frame,
        full_clf,
        full_cols,
        thresholds["full_feature"]["threshold"],
    )

    report = pd.DataFrame([
        {"model": "structural_only", **structural_results},
        {"model": "full_feature", **full_results},
    ])

    report.to_csv(output_path / "ablation_report.csv", index=False)

    print("\n=== Ablation Report (Held-Out Set) ===\n")
    print(report.to_string(index=False, float_format="%.4f"))
    print()

    _generate_pr_curve(eval_frame, structural_clf, structural_cols, full_clf, full_cols, output_path / "pr_curve.png")
    print(f"PR curve saved to {output_path / 'pr_curve.png'}")
    print(f"Ablation report saved to {output_path / 'ablation_report.csv'}")


if __name__ == "__main__":
    run_eval()
