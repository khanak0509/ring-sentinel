import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import REVIEW_CAPACITY_PER_DAY
from graph.cluster_frame import load_cluster_frame
from modeling.cluster_classifier import load_classifier, predict_cluster_scores
from modeling.costs import net_value
from modeling.train_models import MODEL_FEATURES


def sweep_thresholds(scored_frame: pd.DataFrame) -> pd.DataFrame:
    is_ring = scored_frame["is_ring_cluster"].astype(bool)
    sweep_results = []

    # round first so the saved threshold is exactly the one we evaluated
    for threshold in np.round(np.arange(0.01, 1.0, 0.01), 2):
        flagged = scored_frame["risk_score"] >= threshold
        true_positives = int((flagged & is_ring).sum())
        total_flagged = int(flagged.sum())
        sweep_results.append({
            "threshold": float(threshold),
            "precision": true_positives / total_flagged if total_flagged else 1.0,
            "recall": true_positives / int(is_ring.sum()) if is_ring.any() else 0.0,
            "true_positives": true_positives,
            "false_positives": total_flagged - true_positives,
            "net_value": net_value(scored_frame, flagged),
            "total_flagged": total_flagged,
        })

    return pd.DataFrame(sweep_results)


def select_optimal_threshold(sweep_df: pd.DataFrame) -> dict:
    feasible = sweep_df[sweep_df["total_flagged"] <= REVIEW_CAPACITY_PER_DAY]
    if feasible.empty:
        # over capacity at every cut: take the strictest one
        return sweep_df.sort_values("threshold").iloc[-1].to_dict()
    return feasible.loc[feasible["net_value"].idxmax()].to_dict()


def choose_threshold(validation_frame: pd.DataFrame, scores: np.ndarray) -> dict:
    optimal = select_optimal_threshold(sweep_thresholds(validation_frame.assign(risk_score=scores)))
    for key in ("true_positives", "false_positives", "total_flagged"):
        optimal[key] = int(optimal[key])
    return optimal


def run_threshold_selection(data_dir: str = "data", model_dir: str = "models"):
    validation_frame = load_cluster_frame(data_dir, "validation")

    selected = {}
    for model_name in MODEL_FEATURES:
        clf, feature_columns = load_classifier(Path(model_dir) / f"{model_name}.pkl")
        optimal = choose_threshold(validation_frame, predict_cluster_scores(clf, validation_frame, feature_columns))
        selected[model_name] = optimal
        print(
            f"{model_name} threshold: {optimal['threshold']:.2f} "
            f"(precision {optimal['precision']:.3f}, recall {optimal['recall']:.3f}, "
            f"net value {optimal['net_value']:.0f})"
        )

    output_path = Path(model_dir) / "threshold.json"
    with open(output_path, "w") as f:
        json.dump(selected, f, indent=2)
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--model-dir", type=str, default="models")
    args = parser.parse_args()
    run_threshold_selection(data_dir=args.data_dir, model_dir=args.model_dir)
