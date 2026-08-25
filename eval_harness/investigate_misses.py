import json
from pathlib import Path

import pandas as pd

from eval_harness.run_eval import _build_eval_frame
from modeling.cluster_classifier import load_classifier, predict_cluster_scores


def _score_frame(eval_frame: pd.DataFrame, clf, feature_columns) -> pd.DataFrame:
    scored = eval_frame.copy()
    scored["risk_score"] = predict_cluster_scores(clf, scored, feature_columns)
    return scored


def _format_missed_clusters(model_name: str, scored_frame: pd.DataFrame, threshold: float) -> list[str]:
    missed = scored_frame[
        scored_frame["is_ring_cluster"] & (scored_frame["risk_score"] < threshold)
    ].sort_values("cluster_component_id")

    lines = [
        f"=== {model_name} ===",
        f"threshold: {threshold:.4f}",
        f"missed_ring_clusters: {len(missed)}",
    ]

    if missed.empty:
        lines.append("No actual ring cluster scored below this model's threshold.")
        return lines

    for _, cluster in missed.iterrows():
        lines.append("")
        lines.append(f"cluster_id: {cluster['cluster_component_id']}")
        lines.append(f"ring_subtype: {cluster['ring_subtype']}")
        lines.append(f"cluster_size: {int(cluster['cluster_size'])}")
        lines.append(f"edge_density: {cluster['edge_density']:.6f}")
        lines.append(f"signal_type_count: {int(cluster['signal_type_count'])}")
        lines.append(f"signup_time_spread_hours: {cluster['signup_time_spread_hours']:.6f}")
        lines.append(f"fraction_with_single_transaction: {cluster['fraction_with_single_transaction']:.6f}")
        lines.append(
            f"median_hours_from_claim_to_withdrawal: {cluster['median_hours_from_claim_to_withdrawal']:.6f}"
        )
        lines.append(f"fraction_dormant_after_withdrawal: {cluster['fraction_dormant_after_withdrawal']:.6f}")
        lines.append(f"risk_score: {cluster['risk_score']:.6f}")
        lines.append(f"threshold: {threshold:.4f}")

    return lines


def investigate_misses(data_dir: str = "data", model_dir: str = "models"):
    data_path = Path(data_dir)
    model_path = Path(model_dir)
    output_path = Path("eval_harness/output")
    output_path.mkdir(parents=True, exist_ok=True)

    held_out_accounts = pd.read_csv(data_path / "held_out.csv")
    held_out_ground_truth = pd.read_csv(data_path / "ground_truth_held_out.csv")
    eval_frame = _build_eval_frame(held_out_accounts, held_out_ground_truth)

    with open(model_path / "threshold.json") as f:
        thresholds = json.load(f)

    lines = ["Missed held-out ring clusters", ""]

    for model_name, model_filename in (
        ("full_feature", "full_feature.pkl"),
        ("structural_only", "structural_only.pkl"),
    ):
        clf, feature_columns = load_classifier(model_path / model_filename)
        scored_frame = _score_frame(eval_frame, clf, feature_columns)
        threshold = thresholds[model_name]["threshold"]
        lines.extend(_format_missed_clusters(model_name, scored_frame, threshold))
        lines.append("")

    report = "\n".join(lines).rstrip() + "\n"
    print(report, end="")
    (output_path / "missed_clusters.txt").write_text(report)


if __name__ == "__main__":
    investigate_misses()
