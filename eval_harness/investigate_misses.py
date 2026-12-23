"""List every held-out ring the saved models missed, with the features they saw."""
import pandas as pd

from eval_harness.run_eval import OUTPUT_DIR, load_saved_models
from graph.cluster_frame import load_cluster_frame
from modeling.cluster_classifier import predict_cluster_scores
from modeling.feature_sets import FULL_FEATURES


def _format_missed_clusters(model_name: str, scored_frame: pd.DataFrame, threshold: float) -> list[str]:
    missed = scored_frame[scored_frame["is_ring_cluster"] & (scored_frame["risk_score"] < threshold)]
    lines = [f"=== {model_name} ===", f"threshold: {threshold:.2f}", f"missed_ring_clusters: {len(missed)}"]
    for _, cluster in missed.iterrows():
        lines += [
            "",
            f"cluster_id: {cluster['cluster_component_id']}",
            f"ring_subtype: {cluster['ring_subtype']}",
            f"ring_tactics: {cluster['ring_tactics']}",
            f"risk_score: {cluster['risk_score']:.4f}",
            *(f"{feature}: {cluster[feature]:.3f}" for feature in FULL_FEATURES),
        ]
    return lines


def investigate_misses(data_dir: str = "data", model_dir: str = "models"):
    held_out = load_cluster_frame(data_dir, "held_out")
    lines = ["Missed held-out ring clusters"]
    for name, (clf, features, threshold) in sorted(load_saved_models(model_dir).items()):
        scored = held_out.assign(risk_score=predict_cluster_scores(clf, held_out, features))
        lines += ["", *_format_missed_clusters(name, scored, threshold)]

    report = "\n".join(lines) + "\n"
    print(report, end="")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "missed_clusters.txt").write_text(report)


if __name__ == "__main__":
    investigate_misses()
