"""Evaluate the saved models, the ones the API serves, against the baselines on the held-out set."""
import json
from pathlib import Path

import pandas as pd

from eval_harness.detectors import fit_baselines, thresholded, with_combined
from eval_harness.metrics import evaluate_flags
from eval_harness.plots import plot_precision_recall
from graph.cluster_frame import load_cluster_frame
from modeling.cluster_classifier import load_classifier, predict_cluster_scores


OUTPUT_DIR = Path("eval_harness/output")


def load_saved_models(model_dir: str = "models") -> dict:
    """Return {model_name: (classifier, feature_columns, threshold)}."""
    with open(Path(model_dir) / "threshold.json") as f:
        thresholds = json.load(f)
    return {
        name: (*load_classifier(Path(model_dir) / f"{name}.pkl"), selected["threshold"])
        for name, selected in thresholds.items()
    }


def run_eval(data_dir: str = "data", model_dir: str = "models"):
    held_out = load_cluster_frame(data_dir, "held_out")
    models = load_saved_models(model_dir)
    detectors = {
        **fit_baselines(load_cluster_frame(data_dir, "train"), load_cluster_frame(data_dir, "validation")),
        **with_combined({name: thresholded(*model) for name, model in models.items()}),
    }
    report = pd.DataFrame([
        {"detector": name, **evaluate_flags(held_out, detect(held_out))}
        for name, detect in detectors.items()
    ])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT_DIR / "ablation_report.csv", index=False)
    plot_precision_recall(
        held_out["is_ring_cluster"].to_numpy(),
        {
            name: predict_cluster_scores(clf, held_out, features)
            for name, (clf, features, _) in sorted(models.items())
        },
        OUTPUT_DIR / "pr_curve.png",
    )

    print(f"=== Held-out report: {len(held_out)} clusters, {held_out['is_ring_cluster'].sum()} rings ===")
    print(report.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    run_eval()
